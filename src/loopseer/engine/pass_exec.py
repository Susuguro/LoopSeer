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


class InklingPassExecMixin:
    """Looped pass orchestration (Prelude+Pass0, Core passes 1..R-1, Coda+Head, and prefill)."""

    def _run_prelude_and_pass0_le8(
        self,
        input_ids: torch.Tensor,
        base_pos: torch.Tensor,
        lambda_cold: float = 0.0,
        folded_m1_gates: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        gate_rows: int | None = None,
        use_det_align: bool = False,
        tree_depth: torch.Tensor | None = None,
        tree_mask: torch.Tensor | None = None,
        tree_lags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute Prelude(0..5) + Core Pass 0(6..17) at T=W, stage Pass-1 bank, return Pass-0 output_query state."""
        T = int(input_ids.numel())
        emb = F.embedding(input_ids.view(-1), self.embed_w)
        pbufs = (self._partial_ping[:T], self._partial_pong[:T])
        cur_p = 0
        partial = rms_norm_bf16_triton(emb, self.embed_norm_w, self.eps, out=pbufs[cur_p])
        n_blocks = 0

        for l_idx in range(self.core_start):
            self._cap_fast_taps(l_idx, partial, T)
            gw_ov, gb_ov = folded_m1_gates[l_idx] if folded_m1_gates is not None else (None, None)
            n_blocks, partial = self._run_layer_fast_le8(
                self.layers[l_idx], 0, n_blocks, partial, 0, base_pos, T, pbufs[1 - cur_p],
                lambda_cold=lambda_cold, gate_w_override=gw_ov, gate_b_override=gb_ov, use_det_align=use_det_align,
                tree_depth=tree_depth, tree_mask=tree_mask, tree_lags=tree_lags,
            )
            cur_p = 1 - cur_p

        self._prelude_n_blocks = n_blocks
        self._prelude_part_buf[:T].copy_(partial)
        for off, l_idx in enumerate(range(self.core_start, self.core_end)):
            v_id = self.core_start + off
            self._cap_fast_taps(v_id, partial, T)
            gw_ov, gb_ov = folded_m1_gates[v_id] if folded_m1_gates is not None else (None, None)
            n_blocks, partial = self._run_layer_fast_le8(
                self.layers[l_idx], 0, n_blocks, partial, 0, base_pos, T, pbufs[1 - cur_p],
                lambda_cold=lambda_cold, gate_w_override=gw_ov, gate_b_override=gb_ov, use_det_align=use_det_align,
                tree_depth=tree_depth, tree_mask=tree_mask, tree_lags=tree_lags,
            )
            cur_p = 1 - cur_p

        n_sl = max(0, n_blocks - (self._prelude_n_blocks + 1))
        self._p0_msg_count = n_sl + 1
        self._pass_msg_count = self._p0_msg_count
        if n_sl > 0:
            self._p0_msg_bank_buf[:n_sl, :T].copy_(
                self._run_blocks_buf[self._prelude_n_blocks + 1 : n_blocks, :T]
            )
        self._p0_msg_bank_buf[n_sl, :T].copy_(partial)
        self._core_end_n_blocks = n_blocks
        gr = T if gate_rows is None else min(int(gate_rows), T)
        return block_attn_res_triton(
            self._run_blocks_buf, n_blocks, partial[:gr], self.output_query_scaled, self.eps, out=self._gate_h_buf[:gr]
        )

    def _run_core_pass_le8(
        self,
        p_idx: int,
        T: int,
        base_pos: torch.Tensor,
        lambda_cold: float = 0.0,
        folded_m1_gates: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        compute_gate_h: bool = False,
        save_next_bank: bool = True,
        active_w_ptr: torch.Tensor | None = None,
        use_det_align: bool = False,
        tree_depth: torch.Tensor | None = None,
        tree_mask: torch.Tensor | None = None,
        tree_lags: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor, torch.Tensor | None]:
        """Restore message bank & prelude state, execute Core Pass ``p_idx >= 1`` at width ``T``."""
        pbufs = (self._partial_ping[:T], self._partial_pong[:T])
        cur_p = 0
        src_bank = self._p0_msg_bank_buf if p_idx == 1 else self._pass_msg_bank_buf
        msg_count = self._p0_msg_count if p_idx == 1 else self._pass_msg_count
        self._msg_bank_buf[:msg_count, :T].copy_(src_bank[:msg_count, :T])
        n_blocks = self._prelude_n_blocks
        pbufs[cur_p].copy_(self._prelude_part_buf[:T])
        partial = pbufs[cur_p]

        first_visit = self.core_start + p_idx * self.core_len
        for off, l_idx in enumerate(range(self.core_start, self.core_end)):
            v_num = first_visit + off
            self._cap_fast_taps(v_num, partial, T)
            v_id = self._visit_id(l_idx, p_idx)
            gw_ov, gb_ov = folded_m1_gates[v_id] if folded_m1_gates is not None else (None, None)
            n_blocks, partial = self._run_layer_fast_le8(
                self.layers[l_idx], p_idx, n_blocks, partial, msg_count, base_pos, T, pbufs[1 - cur_p],
                lambda_cold=lambda_cold, gate_w_override=gw_ov, gate_b_override=gb_ov,
                active_w_ptr=active_w_ptr, use_det_align=use_det_align,
                tree_depth=tree_depth, tree_mask=tree_mask, tree_lags=tree_lags,
            )
            cur_p = 1 - cur_p

        if save_next_bank and p_idx + 1 < self.num_passes:
            n_sl = max(0, n_blocks - (self._prelude_n_blocks + 1))
            self._pass_msg_count = n_sl + 1
            if n_sl > 0:
                self._pass_msg_bank_buf[:n_sl, :T].copy_(
                    self._run_blocks_buf[self._prelude_n_blocks + 1 : n_blocks, :T]
                )
            self._pass_msg_bank_buf[n_sl, :T].copy_(partial)

        gate_h = None
        if compute_gate_h:
            gate_h = block_attn_res_triton(
                self._run_blocks_buf, n_blocks, partial, self.output_query_scaled, self.eps, out=self._gate_h_buf[:T]
            )
        return n_blocks, partial, gate_h

    def _run_coda_and_head_full_le8(
        self,
        n_blocks: int,
        partial: torch.Tensor,
        base_pos: torch.Tensor,
        T: int,
        lambda_cold: float = 0.0,
        folded_m1_gates: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        out_logits: torch.Tensor | None = None,
        out_top1: torch.Tensor | None = None,
        out_margin: torch.Tensor | None = None,
        active_w_ptr: torch.Tensor | None = None,
        use_det_align: bool = False,
        tree_depth: torch.Tensor | None = None,
        tree_mask: torch.Tensor | None = None,
        tree_lags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Coda 18..23 + final AttnRes + unembed + fused softcap/top2 and update mid_tap_a3[:T]."""
        pbufs = (self._partial_ping[:T], self._partial_pong[:T])
        cur_p = 1 if partial.data_ptr() == pbufs[1].data_ptr() else 0
        coda_first = self.core_start + self.num_passes * self.core_len
        for off, l_idx in enumerate(range(self.core_end, self.n_layers)):
            self._cap_fast_taps(coda_first + off, partial, T)
            v_id = self._visit_id(l_idx, 0)
            gw_ov, gb_ov = folded_m1_gates[v_id] if folded_m1_gates is not None else (None, None)
            n_blocks, partial = self._run_layer_fast_le8(
                self.layers[l_idx], 0, n_blocks, partial, 0, base_pos, T, pbufs[1 - cur_p],
                lambda_cold=lambda_cold, gate_w_override=gw_ov, gate_b_override=gb_ov,
                active_w_ptr=active_w_ptr, use_det_align=use_det_align,
                tree_depth=tree_depth, tree_mask=tree_mask, tree_lags=tree_lags,
            )
            cur_p = 1 - cur_p
        fh_dst = self.mid_tap_a3[:T] if self.anchors[3] >= self.n_visits else self._coda_out_raw_buf[:T]
        final_h = block_attn_res_triton(
            self._run_blocks_buf, n_blocks, partial, self.output_query_scaled, self.eps, norm_w=self.final_norm_w, out=fh_dst
        )
        raw_lg = self._raw_logits_bf16[:T]
        torch.matmul(final_h, self.unembed_w.T, out=raw_lg)
        if out_top1 is not None and out_margin is not None:
            softcap_and_top2_triton(
                raw_lg, self.softcap, out_logits, out_top1, out_margin,
                self.marlin_ws.vocab_pmax1, self.marlin_ws.vocab_pidx1, self.marlin_ws.vocab_pmax2,
                base_pos_ptr=base_pos, inv_temp_ptr=self._inv_temp_buf, seed_ptr=self._gumbel_seed_buf,
                tree_depth=tree_depth,
            )
        return final_h

    def forward_pre_mxfp8(
        self,
        input_ids: torch.Tensor,
        base_pos: torch.Tensor,
        lambda_cold: float = 0.0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Execute Prelude(0..5), Core(6..17 * R), and NVFP4 Coda(18..19); stop right before layer 20 MXFP8 Coda."""
        T = int(input_ids.numel())
        a0, a1, a2, a3 = self.anchors
        emb = F.embedding(input_ids.view(-1), self.embed_w)

        if self.use_sm90_fast_path and T <= 8:
            pbufs = (self._partial_ping[:T], self._partial_pong[:T])
            cur_p = 0
            partial = rms_norm_bf16_triton(emb, self.embed_norm_w, self.eps, out=pbufs[cur_p])
            n_blocks = 0

            for l_idx in range(self.core_start):
                self._cap_fast_taps(l_idx, partial, T)
                n_blocks, partial = self._run_layer_fast_le8(
                    self.layers[l_idx], 0, n_blocks, partial, 0, base_pos, T, pbufs[1 - cur_p], lambda_cold=lambda_cold
                )
                cur_p = 1 - cur_p

            n_prelude_blocks = n_blocks
            self._prelude_part_buf[:T].copy_(partial)
            msg_count = 0
            for p_idx in range(self.num_passes):
                if p_idx > 0:
                    msg_slices = list(range(n_prelude_blocks + 1, n_blocks))
                    msg_count = len(msg_slices) + 1
                    for mi, bi in enumerate(msg_slices):
                        self._msg_bank_buf[mi, :T].copy_(self._run_blocks_buf[bi, :T])
                    self._msg_bank_buf[msg_count - 1, :T].copy_(partial)
                    n_blocks = n_prelude_blocks
                    pbufs[cur_p].copy_(self._prelude_part_buf[:T])
                    partial = pbufs[cur_p]
                first_visit = self.core_start + p_idx * self.core_len
                for off, l_idx in enumerate(range(self.core_start, self.core_end)):
                    self._cap_fast_taps(first_visit + off, partial, T)
                    n_blocks, partial = self._run_layer_fast_le8(
                        self.layers[l_idx],
                        p_idx,
                        n_blocks,
                        partial,
                        msg_count,
                        base_pos,
                        T,
                        pbufs[1 - cur_p],
                        lambda_cold=lambda_cold,
                    )
                    cur_p = 1 - cur_p

            coda_first = self.core_start + self.num_passes * self.core_len
            for off, l_idx in enumerate(range(self.core_end, 20)):
                self._cap_fast_taps(coda_first + off, partial, T)
                n_blocks, partial = self._run_layer_fast_le8(
                    self.layers[l_idx], 0, n_blocks, partial, 0, base_pos, T, pbufs[1 - cur_p], lambda_cold=lambda_cold
                )
                cur_p = 1 - cur_p

            blks_list = [self._run_blocks_buf[bi, :T] for bi in range(n_blocks)]
            taps = (self.mid_tap_a0[:T], self.mid_tap_a1[:T], self.mid_tap_a2[:T], self.mid_tap_a3[:T])
            return blks_list, partial, taps

        run_fn = self._run_layer_fast_prefill if self.use_sm90_fast_path else self._run_layer_static
        hidden = _rms_norm_bf16(emb, self.embed_norm_w, self.eps)
        blocks: list[torch.Tensor] = []
        partial = hidden
        tap0 = tap1 = tap2 = tap3 = hidden

        def _cap(v_num: int, tensor: torch.Tensor):
            nonlocal tap0, tap1, tap2, tap3
            if v_num == a0:
                tap0 = tensor
            if v_num == a1:
                tap1 = tensor
            if v_num == a2:
                tap2 = tensor
            if v_num == a3:
                tap3 = tensor
            if self._collecting_dflash_prefill:
                self._cap_prefill_dflash(v_num, tensor)

        for l_idx in range(self.core_start):
            _cap(l_idx, partial)
            blocks, partial = run_fn(self.layers[l_idx], 0, blocks, partial, None, base_pos, T, lambda_cold=lambda_cold)

        prelude_partial, prelude_blocks = partial, list(blocks)
        msg_bank = None
        for p_idx in range(self.num_passes):
            if p_idx > 0:
                msg_bank = (*blocks[len(prelude_blocks) + 1 :], partial)
                partial, blocks = prelude_partial, list(prelude_blocks)
            first_visit = self.core_start + p_idx * self.core_len
            for off, l_idx in enumerate(range(self.core_start, self.core_end)):
                _cap(first_visit + off, partial)
                blocks, partial = run_fn(
                    self.layers[l_idx], p_idx, blocks, partial, msg_bank, base_pos, T, lambda_cold=lambda_cold
                )

        coda_first = self.core_start + self.num_passes * self.core_len
        for off, l_idx in enumerate(range(self.core_end, 20)):
            _cap(coda_first + off, partial)
            blocks, partial = run_fn(self.layers[l_idx], 0, blocks, partial, None, base_pos, T, lambda_cold=lambda_cold)

        return blocks, partial, (tap0, tap1, tap2, tap3)

    def forward_mxfp8_coda_and_head_fast_le8(
        self,
        blocks_buf: torch.Tensor,
        n_blocks: int,
        partial: torch.Tensor,
        base_pos: torch.Tensor,
        T: int,
        lambda_cold: float = 0.0,
        out_logits: torch.Tensor | None = None,
        out_fh: torch.Tensor | None = None,
        out_top1: torch.Tensor | None = None,
        out_margin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """SM90 Coda 20..23 + output_query + unembed + fused softcap/top2 for T <= 8."""
        pbufs = (self._partial_ping[:T], self._partial_pong[:T])
        cur_p = 1 if partial.data_ptr() == pbufs[1].data_ptr() else 0
        if blocks_buf.data_ptr() != self._run_blocks_buf.data_ptr():
            for bi in range(n_blocks):
                self._run_blocks_buf[bi, :T].copy_(blocks_buf[bi, :T])
        coda_first = self.core_start + self.num_passes * self.core_len
        for l_idx in range(20, self.n_layers):
            self._cap_fast_taps(coda_first + (l_idx - self.core_end), partial, T)
            n_blocks, partial = self._run_layer_fast_le8(
                self.layers[l_idx], 0, n_blocks, partial, 0, base_pos, T, pbufs[1 - cur_p], lambda_cold=lambda_cold
            )
            cur_p = 1 - cur_p
        fh_dst = out_fh if out_fh is not None else self._coda_out_raw_buf[:T]
        final_h = block_attn_res_triton(
            self._run_blocks_buf,
            n_blocks,
            partial,
            self.output_query_scaled,
            self.eps,
            norm_w=self.final_norm_w,
            out=fh_dst,
        )
        raw_lg = self._raw_logits_bf16[:T]
        torch.matmul(final_h, self.unembed_w.T, out=raw_lg)
        if out_top1 is not None and out_margin is not None:
            softcap_and_top2_triton(
                raw_lg,
                self.softcap,
                out_logits,
                out_top1,
                out_margin,
                self.marlin_ws.vocab_pmax1,
                self.marlin_ws.vocab_pidx1,
                self.marlin_ws.vocab_pmax2,
                base_pos_ptr=base_pos,
                inv_temp_ptr=self._inv_temp_buf,
                seed_ptr=self._gumbel_seed_buf,
            )
            return out_logits, final_h
        lg = self.softcap * torch.tanh(raw_lg.float() / self.softcap)
        if out_logits is not None:
            out_logits.copy_(lg)
            return out_logits, final_h
        return lg, final_h

    def forward_mxfp8_coda_and_head(
        self,
        blocks: list[torch.Tensor],
        partial: torch.Tensor,
        base_pos: torch.Tensor,
        T: int,
        lambda_cold: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run MXFP8 Coda layers 20..23 + output_query + unembed on ``T`` tokens only."""
        if self.use_sm90_fast_path:
            if T <= 8:
                if blocks and blocks[0].data_ptr() != self._run_blocks_buf.data_ptr():
                    for bi, b in enumerate(blocks):
                        self._run_blocks_buf[bi, :T].copy_(b)
                lg = torch.empty((T, self.unpadded_vocab), dtype=torch.float32, device=self.device)
                _, fh = self.forward_mxfp8_coda_and_head_fast_le8(
                    self._run_blocks_buf, len(blocks), partial, base_pos, T, lambda_cold=lambda_cold, out_logits=lg
                )
                return lg, fh
            coda_first = self.core_start + self.num_passes * self.core_len
            for l_idx in range(20, self.n_layers):
                self._cap_prefill_dflash(coda_first + (l_idx - self.core_end), partial)
                blocks, partial = self._run_layer_fast_prefill(
                    self.layers[l_idx], 0, blocks, partial, None, base_pos, T, lambda_cold=lambda_cold
                )
            out_raw = block_attn_res([*blocks, partial], self.output_query, self.scale_res, self.eps)[0]
            final_h = _rms_norm_bf16(out_raw, self.final_norm_w, self.eps)
            logits = F.linear(final_h, self.unembed_w).float()
            logits = self.softcap * torch.tanh(logits / self.softcap)
            return logits, final_h

        coda_first = self.core_start + self.num_passes * self.core_len
        for l_idx in range(20, self.n_layers):
            self._cap_prefill_dflash(coda_first + (l_idx - self.core_end), partial)
            blocks, partial = self._run_layer_static(self.layers[l_idx], 0, blocks, partial, None, base_pos, T, lambda_cold=lambda_cold)
        out_raw = block_attn_res([*blocks, partial], self.output_query, self.scale_res, self.eps)[0]
        final_h = _rms_norm_bf16(out_raw, self.final_norm_w, self.eps)
        logits = F.linear(final_h, self.unembed_w).float()
        logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits, final_h

    @torch.no_grad()
    def prefill(
        self,
        prompt_ids: torch.Tensor,
        varloop_adapter: object | None = None,
        update_drafter: bool = True,
    ) -> tuple[torch.Tensor, int]:
        """Reset static KV/conv buffers and run eager prefill over ``prompt_ids [P]``."""
        self.reset_kv_cache()
        P = int(prompt_ids.numel())
        assert P + 16 < self.max_seq, f"Prompt length {P} too close to max_seq={self.max_seq}"
        if self.enable_dflash_taps:
            self._dflash_prefill_parts = [None] * 5
            self._collecting_dflash_prefill = True
        try:
            blocks, partial, (t0, t1, t2, t3) = self.forward_pre_mxfp8(prompt_ids, self.seq_len_t, lambda_cold=0.0)
            logits, final_h = self.forward_mxfp8_coda_and_head(blocks, partial, self.seq_len_t, P, lambda_cold=0.0)
        finally:
            self._collecting_dflash_prefill = False
        if self.enable_dflash_taps:
            assert all(x is not None for x in self._dflash_prefill_parts), "Missing DFlash2 prefill feature taps"
            self._last_dflash_prefill_feat = torch.cat(self._dflash_prefill_parts, dim=-1).contiguous()
            self._dflash_prefill_parts = [None] * 5
        if self.mtp is not None and update_drafter:
            t3_use = t3 if self.anchors[3] < self.n_visits else final_h
            taps = torch.stack([t0, t1, t2, t3_use], dim=1)
            if varloop_adapter is not None:
                taps = varloop_adapter(taps)
            self.append_mtp_ctx_taps(taps, 0)
        self.seq_len_t.fill_(P)
        return logits, P
