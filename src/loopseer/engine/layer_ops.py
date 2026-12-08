from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
from safetensors import safe_open

from ..alignment import stage_aligned_dflash_visits, stage_aligned_mtp_visits
from ..kernels import (
    DECODE_SPLITS,
    InklingMarlinWorkspace,
    MarlinMoELayerSM90,
    apply_msg_ctrl_fused,
    attn_prologue_ring_triton,
    block_attn_res_triton,
    compact_tree_kv_hist_triton,
    decode_attn_sm90_triton,
    mtp_attn_sm90_triton,
    mtp_markov_step_triton,
    philox_gumbel_torch,
    rms_norm_bf16_triton,
    sconv_static_ring_triton,
    softcap_and_top2_triton,
)
from ..kernels.moe_layer import _route_exact_topk
from ..kernels.union_ops import (
    _capped_swiglu_slots_kernel,
    _mxfp8_union_wbatch_kernel,
    _nvfp4_union_wbatch_kernel,
    _reduce_slots_kernel,
    pack_active_experts,
)
from ..model_utils import Inkling2Layer, Inkling2MTPStandalone, _E2M1_LUT, _qk_l2_clip, _rms_norm_bf16, block_attn_res


def _pad16(w: int) -> int:
    return 16 if w <= 16 else 32


class InklingLayerOpsMixin:
    """Single-layer execution for SM90 attention, path-only causal ShortConv, Marlin MoE, and feature capture."""

    def _run_layer_fast_le8(
        self,
        layer: Inkling2Layer,
        pass_idx: int,
        n_blocks: int,
        partial: torch.Tensor,
        msg_count: int,
        base_pos: torch.Tensor,
        T: int,
        out_partial: torch.Tensor,
        lambda_cold: float = 0.0,
        gate_w_override: torch.Tensor | None = None,
        gate_b_override: torch.Tensor | None = None,
        active_w_ptr: torch.Tensor | None = None,
        use_det_align: bool = False,
        tree_depth: torch.Tensor | None = None,
        tree_mask: torch.Tensor | None = None,
        tree_lags: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor]:
        """SM90 fast layer execution for T <= 8 (CUDA-Graph-safe, zero allocations)."""
        v_id = self._visit_id(layer.layer_idx, pass_idx)

        if msg_count == 0 and layer.is_local:
            if n_blocks == 0:
                q_s = rms_norm_bf16_triton(partial, layer.attn_norm_w, self.eps, out=self._attn_raw_buf[:T])
            else:
                q_s = block_attn_res_triton(
                    self._run_blocks_buf,
                    n_blocks,
                    partial,
                    self.attn_queries_scaled[layer.layer_idx - 1],
                    self.eps,
                    norm_w=layer.attn_norm_w,
                    out=self._attn_raw_buf[:T],
                )
            torch.matmul(q_s, layer.qkv_merged.T, out=self._qkv_merged_buf[:T])
            q_raw, k_raw, v_raw, r_raw, gate, sinks = self._qkv_merged_buf[:T].split(
                [3072, 1024, 1024, 384, 3072, 24], dim=-1
            )
            k_dyn = v_dyn = None
        else:
            if n_blocks == 0:
                streams = partial.unsqueeze(0)
            else:
                streams = block_attn_res_triton(
                    self._run_blocks_buf,
                    n_blocks,
                    partial,
                    self.attn_queries_scaled[layer.layer_idx - 1],
                    self.eps,
                )
            if msg_count > 0:
                if layer.is_local:
                    streams = streams.expand(3, T, self.H).contiguous()
                core_off = layer.layer_idx - self.core_start
                msgs = block_attn_res_triton(
                    self._msg_bank_buf,
                    msg_count - 1,
                    self._msg_bank_buf[msg_count - 1, :T],
                    self.loop_scaled_q_attn[core_off],
                    self.eps,
                )
                mixed_n = apply_msg_ctrl_fused(
                    streams, msgs, layer.ctrl_down_3, layer.ctrl_gf_3, layer.qkv_in_norm_w, self.eps, same_norm=layer.is_local
                )
                q_s, k_s, v_s = mixed_n[0], mixed_n[1], mixed_n[2]
            else:
                q_s = rms_norm_bf16_triton(streams[0], layer.q_in_norm_w, self.eps)
                k_s = rms_norm_bf16_triton(streams[1], layer.k_in_norm_w, self.eps)
                v_s = rms_norm_bf16_triton(streams[2], layer.v_in_norm_w, self.eps)

            torch.matmul(q_s, layer.wq_r_gate_sink.T, out=self._qrg_s_buf[:T])
            q_raw, r_raw, gate, sinks = self._qrg_s_buf[:T].split([3072, 384, 3072, 24], dim=-1)
            if layer.is_local:
                k_raw = F.linear(k_s, layer.wk_dv)
                v_raw = F.linear(v_s, layer.wv_dv)
                k_dyn = v_dyn = None
            else:
                torch.matmul(k_s, layer.wk_dyn.T, out=self._kd_buf[:T])
                k_raw, k_dyn = self._kd_buf[:T].split([1024, 32], dim=-1)
                torch.matmul(v_s, layer.wv_dyn.T, out=self._vd_buf[:T])
                v_raw, v_dyn = self._vd_buf[:T].split([1024, 32], dim=-1)

        q_clip = self._q_clip_buf[:T]
        rel_lg = self._rel_lg_buf[:T, :, : layer.rel_extent]
        attn_prologue_ring_triton(
            q_raw,
            k_raw,
            v_raw,
            r_raw,
            k_dyn,
            v_dyn,
            layer,
            self.ks_hist[v_id],
            self.vs_hist[v_id],
            self.k_cache[v_id],
            self.v_cache[v_id],
            base_pos,
            q_clip,
            rel_lg,
            tree_depth=tree_depth,
            tree_lags=tree_lags,
        )

        ag_out = self._attn_gated_buf[:T]
        decode_attn_sm90_triton(
            q_clip,
            self.k_cache[v_id],
            self.v_cache[v_id],
            rel_lg,
            gate,
            sinks,
            base_pos,
            self._o_part_buf[:, :T],
            self._m_part_buf[:, :T],
            self._l_part_buf[:, :T],
            ag_out,
            layer.is_local,
            layer.window_size,
            tree_depth=tree_depth,
            tree_mask=tree_mask,
        )
        torch.matmul(ag_out, layer.wo_ud.T, out=self._attn_raw_buf[:T])
        attn_out = sconv_static_ring_triton(
            self.as_hist[v_id],
            self._attn_raw_buf[:T],
            layer.attn_sconv_w,
            5.0 ** -0.5,
            base_pos,
            out=self._attn_out_buf[:T],
            tree_lags=tree_lags,
        )

        boundary = (layer.layer_idx % self.block_size) == 0
        if boundary:
            self._run_blocks_buf[n_blocks, :T].copy_(partial)
            new_n_blocks = n_blocks + 1
            mlp_part, mlp_add = attn_out, None
        else:
            new_n_blocks = n_blocks
            mlp_part, mlp_add = partial, attn_out

        if msg_count > 0:
            mlp_in = block_attn_res_triton(
                self._run_blocks_buf,
                new_n_blocks,
                mlp_part,
                self.mlp_queries_scaled[layer.layer_idx],
                self.eps,
                addend=mlp_add,
                norm_w=None,
            )
            core_off = layer.layer_idx - self.core_start
            m_msg = block_attn_res_triton(
                self._msg_bank_buf,
                msg_count - 1,
                self._msg_bank_buf[msg_count - 1, :T],
                self.loop_scaled_q_mlp[core_off],
                self.eps,
            )
            mlp_normed = apply_msg_ctrl_fused(
                mlp_in.unsqueeze(0),
                m_msg.unsqueeze(0),
                layer.ctrl_down_mlp,
                layer.ctrl_gf_mlp,
                layer.mlp_norm_w.unsqueeze(0),
                self.eps,
                same_norm=True,
            )[0]
        else:
            mlp_normed = block_attn_res_triton(
                self._run_blocks_buf,
                new_n_blocks,
                mlp_part,
                self.mlp_queries_scaled[layer.layer_idx],
                self.eps,
                addend=mlp_add,
                norm_w=layer.mlp_norm_w,
                out=self._mlp_norm_buf[:T],
            )

        self.marlin_moe[layer.layer_idx].forward_t_le8(
            mlp_normed,
            lambda_cold=lambda_cold,
            ms_hist_v=self.ms_hist[v_id],
            base_pos_t=base_pos,
            attn_out=attn_out,
            partial=partial,
            boundary=boundary,
            out=out_partial,
            gate_w_override=gate_w_override,
            gate_b_override=gate_b_override,
            active_w_ptr=active_w_ptr,
            use_det_align=use_det_align,
            tree_lags=tree_lags,
        )
        return new_n_blocks, out_partial

    def _run_layer_fast_prefill(
        self,
        layer: Inkling2Layer,
        pass_idx: int,
        blocks: list[torch.Tensor],
        partial: torch.Tensor,
        msg_bank: tuple[torch.Tensor, ...] | None,
        base_pos: torch.Tensor,
        T: int,
        lambda_cold: float = 0.0,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Fast eager layer execution for T > 8 using merged projections, tight kv_len, and Marlin MoE."""
        v_id = self._visit_id(layer.layer_idx, pass_idx)
        pos = base_pos + torch.arange(T, device=self.device, dtype=torch.long)

        if not blocks:
            streams = (partial,) * (1 if layer.is_local else 3)
        else:
            streams = block_attn_res([*blocks, partial], self.attn_queries[layer.layer_idx - 1], self.scale_res, self.eps)

        if msg_bank is not None:
            core_off = layer.layer_idx - self.core_start
            msgs = block_attn_res(list(msg_bank), self.loop_scaled_q[core_off, :3], 1.0, self.eps)
            mixed = layer._apply_message_ctrl(streams * 3 if layer.is_local else streams, msgs, slice(0, 3))
            if layer.is_local:
                q_s, k_s, v_s = (_rms_norm_bf16(m, layer.attn_norm_w, self.eps) for m in mixed)
            else:
                q_s = _rms_norm_bf16(mixed[0], layer.q_in_norm_w, self.eps)
                k_s = _rms_norm_bf16(mixed[1], layer.k_in_norm_w, self.eps)
                v_s = _rms_norm_bf16(mixed[2], layer.v_in_norm_w, self.eps)
        elif layer.is_local:
            q_s = k_s = v_s = _rms_norm_bf16(streams[0], layer.attn_norm_w, self.eps)
        else:
            q_s = _rms_norm_bf16(streams[0], layer.q_in_norm_w, self.eps)
            k_s = _rms_norm_bf16(streams[1], layer.k_in_norm_w, self.eps)
            v_s = _rms_norm_bf16(streams[2], layer.v_in_norm_w, self.eps)

        if msg_bank is None and layer.is_local:
            qkv = F.linear(q_s, layer.qkv_merged)
            q_raw, k_raw, v_raw, r_raw, gate, sinks = qkv.split([3072, 1024, 1024, 384, 3072, 24], dim=-1)
            k_dyn = v_dyn = None
        else:
            qrgs = F.linear(q_s, layer.wq_r_gate_sink)
            q_raw, r_raw, gate, sinks = qrgs.split([3072, 384, 3072, 24], dim=-1)
            if layer.is_local:
                k_raw = F.linear(k_s, layer.wk_dv)
                v_raw = F.linear(v_s, layer.wv_dv)
                k_dyn = v_dyn = None
            else:
                kd = F.linear(k_s, layer.wk_dyn)
                k_raw, k_dyn = kd.split([1024, 32], dim=-1)
                vd = F.linear(v_s, layer.wv_dyn)
                v_raw, v_dyn = vd.split([1024, 32], dim=-1)

        tau = None
        if not layer.is_local:
            eff_n = (pos + 1).float().clamp(min=float(layer.log_floor))
            tau = (1.0 + layer.log_alpha * torch.log(eff_n / float(layer.log_floor))).view(T, 1, 1)

        q = _qk_l2_clip(q_raw.view(T, layer.n_heads, layer.head_dim), layer.q_clip_scale, layer.qk_clip, 1e-6, tau)
        r = _qk_l2_clip(r_raw.view(T, layer.n_heads, layer.d_rel), layer.rel_clip_scale, layer.rel_clip, 1e-6, tau)

        if layer.is_local:
            k = sconv_static_ring_triton(self.ks_hist[v_id], k_raw, layer.k_sconv_w, 5.0 ** -0.5, base_pos)
            v = sconv_static_ring_triton(self.vs_hist[v_id], v_raw, layer.v_sconv_w, 5.0 ** -0.5, base_pos)
        else:
            def _sconv_dyn_from_proj(hist_buf, x, dyn_proj, static_w):
                dyn = dyn_proj.view(T, layer.n_kv, 4).repeat_interleave(layer.head_dim, dim=1).float()
                write_idx = (4 + base_pos) + torch.arange(T, device=x.device)
                hist_buf.index_copy_(0, write_idx, x)
                read_idx = (1 + base_pos) + torch.arange(3 + T, device=x.device)
                hist = hist_buf.index_select(0, read_idx).float()
                out_c = x.float()
                for lag in range(4):
                    src = hist[(3 - lag) : (3 - lag + T), :]
                    w_eff = static_w[lag].float().unsqueeze(0) + dyn[:, :, lag]
                    out_c = out_c + src * w_eff
                return (out_c * (9.0 ** -0.5)).to(x.dtype)

            k = _sconv_dyn_from_proj(self.ks_hist[v_id], k_raw, k_dyn, layer.k_sconv_static)
            v = _sconv_dyn_from_proj(self.vs_hist[v_id], v_raw, v_dyn, layer.v_sconv_static)

        k = _qk_l2_clip(k.view(T, layer.n_kv, layer.head_dim), None, layer.qk_clip, 1e-6, None)
        v = _rms_norm_bf16(v.view(T, layer.n_kv, layer.head_dim), None, layer.eps, out_dtype=torch.bfloat16)
        self.k_cache[v_id].index_copy_(0, pos, k)
        self.v_cache[v_id].index_copy_(0, pos, v)

        kv_end = int(base_pos.item()) + T
        n_rep = layer.n_heads // layer.n_kv
        k_exp = self.k_cache[v_id, :kv_end].unsqueeze(2).expand(kv_end, layer.n_kv, n_rep, layer.head_dim).reshape(kv_end, layer.n_heads, layer.head_dim)
        v_exp = self.v_cache[v_id, :kv_end].unsqueeze(2).expand(kv_end, layer.n_kv, n_rep, layer.head_dim).reshape(kv_end, layer.n_heads, layer.head_dim)
        scores = torch.einsum("qhd,khd->hqk", q.float(), k_exp.float()) * (layer.head_dim ** -0.5)
        rel_logits = torch.einsum("qhd,de->hqe", r.float(), layer.rel_proj.float())
        rel_dist = pos.view(T, 1) - torch.arange(kv_end, device=self.device, dtype=torch.long).view(1, kv_end)
        valid = rel_dist >= 0
        if layer.is_local:
            valid = valid & (rel_dist < layer.window_size)
        rel_mask = (rel_dist >= 0) & (rel_dist < layer.rel_extent)
        gathered_rel = torch.gather(
            rel_logits, dim=-1, index=rel_dist.clamp(0, layer.rel_extent - 1).unsqueeze(0).expand(layer.n_heads, T, kv_end)
        )
        scores = (scores + torch.where(rel_mask.unsqueeze(0), gathered_rel, 0.0)).masked_fill(~valid.unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        attn_v = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_exp.float()).reshape(T, -1)
        sink_gate = torch.sigmoid(lse.transpose(0, 1) - sinks.float()).repeat_interleave(layer.head_dim, dim=-1)
        attn_gated = (attn_v * torch.sigmoid(gate.float()) * sink_gate).to(torch.bfloat16)
        attn_out = sconv_static_ring_triton(
            self.as_hist[v_id], F.linear(attn_gated, layer.wo_ud), layer.attn_sconv_w, 5.0 ** -0.5, base_pos
        )

        boundary = (layer.layer_idx % self.block_size) == 0
        mlp_sources = [*blocks, partial, attn_out] if boundary else [*blocks, partial.float() + attn_out.float()]
        mlp_in = block_attn_res(mlp_sources, self.mlp_queries[layer.layer_idx], self.scale_res, self.eps)[0]
        if msg_bank is not None:
            core_off = layer.layer_idx - self.core_start
            m_msg = block_attn_res(list(msg_bank), self.loop_scaled_q[core_off, 3:4], 1.0, self.eps)
            mlp_in = layer._apply_message_ctrl((mlp_in,), m_msg, slice(3, 4))[0]
        mlp_normed = _rms_norm_bf16(mlp_in, layer.mlp_norm_w, self.eps)
        mlp_raw = self.marlin_moe[layer.layer_idx].forward_eager(mlp_normed, lambda_cold=lambda_cold)
        mlp_out = sconv_static_ring_triton(self.ms_hist[v_id], mlp_raw, layer.mlp_sconv_w, 5.0 ** -0.5, base_pos)

        if boundary:
            return [*blocks, partial], attn_out + mlp_out
        return blocks, (partial.float() + attn_out.float() + mlp_out.float()).to(torch.bfloat16)

    def _run_layer_static(
        self,
        layer: Inkling2Layer,
        pass_idx: int,
        blocks: list[torch.Tensor],
        partial: torch.Tensor,
        msg_bank: tuple[torch.Tensor, ...] | None,
        base_pos: torch.Tensor,
        T: int,
        lambda_cold: float = 0.0,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        v_id = self._visit_id(layer.layer_idx, pass_idx)
        pos = base_pos + torch.arange(T, device=self.device, dtype=torch.long)

        if not blocks:
            streams = (partial,) * (1 if layer.is_local else 3)
        else:
            q_vec = self.attn_queries[layer.layer_idx - 1]
            streams = block_attn_res([*blocks, partial], q_vec, self.scale_res, self.eps)

        if msg_bank is not None:
            core_off = layer.layer_idx - self.core_start
            msgs = block_attn_res(list(msg_bank), self.loop_scaled_q[core_off, :3], 1.0, self.eps)
            mixed = layer._apply_message_ctrl(streams * 3 if layer.is_local else streams, msgs, slice(0, 3))
            if layer.is_local:
                q_s, k_s, v_s = (_rms_norm_bf16(m, layer.attn_norm_w, self.eps) for m in mixed)
            else:
                q_s = _rms_norm_bf16(mixed[0], layer.q_in_norm_w, self.eps)
                k_s = _rms_norm_bf16(mixed[1], layer.k_in_norm_w, self.eps)
                v_s = _rms_norm_bf16(mixed[2], layer.v_in_norm_w, self.eps)
        elif layer.is_local:
            q_s = k_s = v_s = _rms_norm_bf16(streams[0], layer.attn_norm_w, self.eps)
        else:
            q_s = _rms_norm_bf16(streams[0], layer.q_in_norm_w, self.eps)
            k_s = _rms_norm_bf16(streams[1], layer.k_in_norm_w, self.eps)
            v_s = _rms_norm_bf16(streams[2], layer.v_in_norm_w, self.eps)

        q = F.linear(q_s, layer.wq_du).view(T, layer.n_heads, layer.head_dim)
        r = F.linear(q_s, layer.wr_du).view(T, layer.n_heads, layer.d_rel)
        gate = F.linear(q_s, layer.gate_attn)
        sinks = F.linear(q_s, layer.attn_sink_proj)
        k = F.linear(k_s, layer.wk_dv)
        v = F.linear(v_s, layer.wv_dv)

        tau = None
        if not layer.is_local:
            eff_n = (pos + 1).float().clamp(min=float(layer.log_floor))
            tau = (1.0 + layer.log_alpha * torch.log(eff_n / float(layer.log_floor))).view(T, 1, 1)

        q = _qk_l2_clip(q, layer.q_clip_scale, layer.qk_clip, 1e-6, tau)
        r = _qk_l2_clip(r, layer.rel_clip_scale, layer.rel_clip, 1e-6, tau)

        if layer.is_local:
            k = self._sconv_static_ring(self.ks_hist[v_id], k, layer.k_sconv_w, (4 + 1) ** -0.5, base_pos, T)
            v = self._sconv_static_ring(self.vs_hist[v_id], v, layer.v_sconv_w, (4 + 1) ** -0.5, base_pos, T)
        else:
            k = self._sconv_dynamic_ring(self.ks_hist[v_id], k, k_s, layer, layer.k_sconv_static, layer.k_sconv_proj, base_pos, T)
            v = self._sconv_dynamic_ring(self.vs_hist[v_id], v, v_s, layer, layer.v_sconv_static, layer.v_sconv_proj, base_pos, T)

        k_head = _qk_l2_clip(k.view(T, layer.n_kv, layer.head_dim), None, layer.qk_clip, 1e-6, None)
        v_head = _rms_norm_bf16(v.view(T, layer.n_kv, layer.head_dim), None, layer.eps, out_dtype=torch.bfloat16)
        self.k_cache[v_id].index_copy_(0, pos, k_head)
        self.v_cache[v_id].index_copy_(0, pos, v_head)

        S = self.max_seq
        n_rep = layer.n_heads // layer.n_kv
        k_exp = self.k_cache[v_id].unsqueeze(2).expand(S, layer.n_kv, n_rep, layer.head_dim).reshape(S, layer.n_heads, layer.head_dim)
        v_exp = self.v_cache[v_id].unsqueeze(2).expand(S, layer.n_kv, n_rep, layer.head_dim).reshape(S, layer.n_heads, layer.head_dim)

        scores = torch.einsum("qhd,khd->hqk", q.float(), k_exp.float()) * (layer.head_dim ** -0.5)
        rel_logits = torch.einsum("qhd,de->hqe", r.float(), layer.rel_proj.float())
        rel_dist = pos.view(T, 1) - self.k_pos_all.view(1, S)
        valid = rel_dist >= 0
        if layer.is_local:
            valid = valid & (rel_dist < layer.window_size)
        rel_mask = (rel_dist >= 0) & (rel_dist < layer.rel_extent)
        rel_idx_clamped = rel_dist.clamp(0, layer.rel_extent - 1)
        gathered_rel = torch.gather(
            rel_logits, dim=-1, index=rel_idx_clamped.unsqueeze(0).expand(layer.n_heads, T, S)
        )
        scores = scores + torch.where(rel_mask.unsqueeze(0), gathered_rel, 0.0)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))

        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        attn_v = torch.einsum("hqk,khd->qhd", probs, v_exp.float()).reshape(T, layer.n_heads * layer.head_dim)
        sink_gate = torch.sigmoid(lse.transpose(0, 1) - sinks.float()).repeat_interleave(layer.head_dim, dim=-1)
        attn_gated = (attn_v * torch.sigmoid(gate.float()) * sink_gate).to(torch.bfloat16)
        attn_out = F.linear(attn_gated, layer.wo_ud)
        attn_out = self._sconv_static_ring(self.as_hist[v_id], attn_out, layer.attn_sconv_w, 5.0 ** -0.5, base_pos, T)

        boundary = (layer.layer_idx % self.block_size) == 0
        if boundary:
            mlp_sources = [*blocks, partial, attn_out]
        else:
            mlp_sources = [*blocks, partial.float() + attn_out.float()]
        mlp_in = block_attn_res(mlp_sources, self.mlp_queries[layer.layer_idx], self.scale_res, self.eps)[0]
        if msg_bank is not None:
            core_off = layer.layer_idx - self.core_start
            m_msg = block_attn_res(list(msg_bank), self.loop_scaled_q[core_off, 3:4], 1.0, self.eps)
            mlp_in = layer._apply_message_ctrl((mlp_in,), m_msg, slice(3, 4))[0]
        mlp_normed = _rms_norm_bf16(mlp_in, layer.mlp_norm_w, self.eps)

        if T > 8:
            mlp_out = layer._moe_forward(mlp_normed, self.e2m1_lut, use_triton_matvec=False)[0]
        else:
            mlp_out = self._moe_union_step_safe(layer, mlp_normed, T, lambda_cold=lambda_cold)
        mlp_out = self._sconv_static_ring(self.ms_hist[v_id], mlp_out, layer.mlp_sconv_w, 5.0 ** -0.5, base_pos, T)

        if boundary:
            new_blocks = [*blocks, partial]
            new_partial = attn_out + mlp_out
        else:
            new_blocks = blocks
            new_partial = (partial.float() + attn_out.float() + mlp_out.float()).to(torch.bfloat16)
        return new_blocks, new_partial

    def _moe_union_step_safe(
        self,
        layer: Inkling2Layer,
        h: torch.Tensor,
        T: int,
        lambda_cold: float = 0.0,
    ) -> torch.Tensor:
        router_logits = F.linear(h, layer.gate_w).float()
        top_ids, top_w = _route_exact_topk(router_logits, layer.gate_b, layer.top_k, use_sigmoid=True)
        top_w = top_w * layer.route_scale
        max_u = min(layer.E, T * layer.top_k)

        pack_active_experts(
            top_ids.to(torch.int32),
            top_w,
            layer.E,
            self.uniq_buf[:max_u],
            self.slot_w_buf[:max_u, :T],
            self.num_u_buf,
        )

        gu_view = self.gu_buf[:max_u, :T, :]
        act_view = self.act_buf[:max_u, :T, :]
        dn_view = self.dn_buf[:max_u, :T, :]
        out_view = self.moe_out_buf[:T, :]
        w_pad = _pad16(T)

        if layer.quant_mode == "nvfp4":
            _nvfp4_union_wbatch_kernel[(max_u, triton.cdiv(2 * layer.inter, 64))](
                h, self.uniq_buf, self.num_u_buf, layer.w13_w, layer.w13_sc, layer.w13_amax, layer.w13_denom,
                gu_view, 0, T, 2 * layer.inter, layer.H, 64, 64, w_pad
            )
        else:
            _mxfp8_union_wbatch_kernel[(max_u, triton.cdiv(2 * layer.inter, 64))](
                h, self.uniq_buf, self.num_u_buf, layer.w13_w, layer.w13_sc,
                gu_view, 0, T, 2 * layer.inter, layer.H, 64, 64, w_pad
            )

        _capped_swiglu_slots_kernel[(max_u, T, triton.cdiv(layer.inter, 128))](
            gu_view, self.slot_w_buf[:max_u, :T], self.num_u_buf, act_view, T, layer.inter, True, 4, 25, 128
        )

        if layer.quant_mode == "nvfp4":
            _nvfp4_union_wbatch_kernel[(max_u, triton.cdiv(layer.H, 64))](
                act_view, self.uniq_buf, self.num_u_buf, layer.w2_w, layer.w2_sc, layer.w2_amax, layer.w2_denom,
                dn_view, T * layer.inter, T, layer.H, layer.inter, 64, 64, w_pad
            )
        else:
            _mxfp8_union_wbatch_kernel[(max_u, triton.cdiv(layer.H, 64))](
                act_view, self.uniq_buf, self.num_u_buf, layer.w2_w, layer.w2_sc,
                dn_view, T * layer.inter, T, layer.H, layer.inter, 64, 64, w_pad
            )

        _reduce_slots_kernel[(T, triton.cdiv(layer.H, 128))](
            dn_view, self.num_u_buf, out_view, T, layer.H, 128
        )
        return out_view

    def _cap_fast_taps(self, v_num: int, tensor: torch.Tensor, T: int) -> None:
        a0, a1, a2, a3 = self.anchors
        if v_num == a0:
            self.mid_tap_a0[:T].copy_(tensor)
        if v_num == a1:
            self.mid_tap_a1[:T].copy_(tensor)
        if v_num == a2:
            self.mid_tap_a2[:T].copy_(tensor)
        if v_num == a3:
            self.mid_tap_a3[:T].copy_(tensor)
        if self.enable_dflash_taps:
            d0, d1, d2, d3, d4 = self._dflash_visits
            H = self.H
            buf = self._dflash_tap_buf
            if v_num == d0:
                buf[:T, 0:H].copy_(tensor)
            if v_num == d1:
                buf[:T, H : 2 * H].copy_(tensor)
            if v_num == d2:
                buf[:T, 2 * H : 3 * H].copy_(tensor)
            if v_num == d3:
                buf[:T, 3 * H : 4 * H].copy_(tensor)
            if v_num == d4:
                buf[:T, 4 * H : 5 * H].copy_(tensor)
            if self._collecting_dflash_prefill:
                for ji, dv in enumerate(self._dflash_visits):
                    if v_num == dv:
                        self._dflash_prefill_parts[ji] = tensor.clone()

    def _cap_prefill_dflash(self, v_num: int, tensor: torch.Tensor) -> None:
        if self._collecting_dflash_prefill:
            for ji, dv in enumerate(self._dflash_visits):
                if v_num == dv:
                    self._dflash_prefill_parts[ji] = tensor.clone()
