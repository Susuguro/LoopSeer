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


class InklingCoreMixin(nn.Module):
    """Engine initialization, static KV/sconv caches, SM90 fast-path setup, and ring helpers."""

    def __init__(
        self,
        repo_dir: Path,
        device: torch.device,
        num_passes_override: int | None = None,
        max_seq: int = 1024,
        load_mtp: bool = True,
        anchors_override: tuple[int, int, int, int] | None = None,
        use_sm90_fast_path: bool = True,
        max_verify_w: int = 16,
        enable_dflash_taps: bool = False,
        naive_fixed_taps: bool = False,
    ):
        super().__init__()
        self.repo_dir = Path(repo_dir)
        self.device = device
        self.max_seq = int(max_seq)
        self.use_sm90_fast_path = bool(use_sm90_fast_path)
        self.max_verify_w = max(8, int(max_verify_w))
        self.enable_dflash_taps = bool(enable_dflash_taps)
        self._collecting_dflash_prefill = False
        self._dflash_prefill_parts: list[torch.Tensor | None] = [None] * 5
        self._last_dflash_prefill_feat: torch.Tensor | None = None
        full_cfg = json.loads((self.repo_dir / "config.json").read_text("utf-8"))
        cfg = dict(full_cfg["text_config"])
        if num_passes_override is not None:
            cfg["loop_config"] = {**cfg["loop_config"], "num_passes": int(num_passes_override)}
        self.cfg = cfg
        self.mtp_cfg = full_cfg.get("mtp_config")

        self.H = int(cfg["hidden_size"])
        self.n_layers = int(cfg["num_hidden_layers"])
        self.core_start = int(cfg["loop_config"]["core_start"])
        self.core_end = int(cfg["loop_config"]["core_end"])
        self.num_passes = int(cfg["loop_config"]["num_passes"])
        self.core_len = self.core_end - self.core_start
        self.block_size = int(cfg["n_layers_per_attn_res_block"])
        self.eps = float(cfg["rms_norm_eps"])
        self.softcap = float(cfg["final_logit_softcapping"])
        self.unpadded_vocab = int(cfg["unpadded_vocab_size"])
        self.scale_res = self.H ** -0.5
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.E = int(cfg["n_routed_experts"])
        self.top_k = int(cfg["num_experts_per_tok"])
        self.inter = int(cfg["intermediate_size"])
        self.n_visits = self.n_layers + (self.num_passes - 1) * self.core_len
        cl = self.core_len
        np_c = self.num_passes
        self._dflash_visits = stage_aligned_dflash_visits(self.num_passes, self.core_start, self.core_end, self.n_layers)
        if anchors_override is not None:
            self.anchors = tuple(int(x) for x in anchors_override)
        elif naive_fixed_taps:
            self.anchors = tuple(min(int(a), self.n_visits) for a in (5, 23, 41, 48))
        else:
            self.anchors = stage_aligned_mtp_visits(self.num_passes, self.core_start, self.core_end, self.n_layers)
        if max(self.anchors) > self.n_visits or min(self.anchors) < 0:
            raise ValueError(f"Anchor {self.anchors} out of bounds for n_visits={self.n_visits}")

        sf_path = self.repo_dir / "model-00001-of-00001.safetensors"
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            getter = f.get_tensor
            self.embed_w = getter("model.llm.embed.weight").to(device)
            self.embed_norm_w = getter("model.llm.embed_norm.weight").to(device)
            self.final_norm_w = getter("model.llm.norm.weight").to(device)
            self.unembed_w = getter("model.llm.unembed.weight").to(device)[: self.unpadded_vocab].contiguous()

            self.attn_queries = [getter(f"model.llm.attn_res.attn_queries.{i}").to(device).float() for i in range(self.n_layers - 1)]
            self.mlp_queries = [getter(f"model.llm.attn_res.mlp_queries.{i}").to(device).float() for i in range(self.n_layers)]
            self.output_query = getter("model.llm.attn_res.output_query").to(device).float()

            cq = getter("model.llm.middle_cycle_cross_pass_queries").to(device).float()
            ckv = getter("model.llm.middle_cycle_cross_pass_kv_queries").to(device).float()
            self.loop_scaled_q = torch.stack([cq[0::2], ckv[0::2], ckv[1::2], cq[1::2]], dim=1) * self.scale_res

            self.layers = nn.ModuleList()
            for l in range(self.n_layers):
                qmode = "mxfp8" if l >= 20 else "nvfp4"
                layer = Inkling2Layer(cfg, l, qmode, device)
                layer.load_weights(getter)
                self.layers.append(layer)

        self.register_buffer("e2m1_lut", torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device), persistent=False)

        self.mtp = None
        if load_mtp and (self.repo_dir / "mtp.safetensors").exists() and self.mtp_cfg is not None:
            self.mtp = Inkling2MTPStandalone(
                self.repo_dir / "mtp.safetensors",
                self.mtp_cfg,
                self.embed_w,
                self.unembed_w,
                self.unpadded_vocab,
                self.softcap,
                device,
                embed_norm_w=self.embed_norm_w,
            )

        self._alloc_static_caches()
        if self.use_sm90_fast_path:
            self._init_sm90_fast_path()
        self._graphs_w1: dict | None = None
        self._graphs_w8: dict | None = None
        self._mtp_tap_graphs: dict | None = None
        self._mtp_tap_mid_raw: dict | None = None


        self._mtp_fold_w: torch.Tensor | None = None
        self._mtp_fold_b: torch.Tensor | None = None
        self._graph_full_w8: dict | None = None
        self._skip_legacy_split_graphs: bool = False

    def _alloc_static_caches(self) -> None:
        dev = self.device
        V, S, n_kv, hd, H = self.n_visits, self.max_seq, self.n_kv, self.head_dim, self.H
        kv_d = n_kv * hd
        self.k_cache = torch.zeros((V, S, n_kv, hd), dtype=torch.bfloat16, device=dev)
        self.v_cache = torch.zeros((V, S, n_kv, hd), dtype=torch.bfloat16, device=dev)
        self.ks_hist = torch.zeros((V, S + 4, kv_d), dtype=torch.bfloat16, device=dev)
        self.vs_hist = torch.zeros((V, S + 4, kv_d), dtype=torch.bfloat16, device=dev)
        self.as_hist = torch.zeros((V, S + 4, H), dtype=torch.bfloat16, device=dev)
        self.ms_hist = torch.zeros((V, S + 4, H), dtype=torch.bfloat16, device=dev)
        self.seq_len_t = torch.zeros((1,), dtype=torch.long, device=dev)
        self.k_pos_all = torch.arange(S, dtype=torch.long, device=dev)
        self.sconv_rel = torch.arange(1, 4, dtype=torch.long, device=dev)

        mw = self.max_verify_w
        max_u = min(self.E, mw * self.top_k)
        self.uniq_buf = torch.empty((max_u,), dtype=torch.int32, device=dev)
        self.slot_w_buf = torch.empty((max_u, mw), dtype=torch.float32, device=dev)
        self.num_u_buf = torch.empty((1,), dtype=torch.int32, device=dev)
        self.gu_buf = torch.empty((max_u, mw, 2 * self.inter), dtype=torch.bfloat16, device=dev)
        self.act_buf = torch.empty((max_u, mw, self.inter), dtype=torch.bfloat16, device=dev)
        self.dn_buf = torch.empty((max_u, mw, H), dtype=torch.bfloat16, device=dev)
        self.moe_out_buf = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)

        max_blocks = self.n_layers // self.block_size + 2
        self.mid_blocks_buf = torch.empty((max_blocks, mw, H), dtype=torch.bfloat16, device=dev)
        self.mid_partial_buf = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self.mid_tap_a0 = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self.mid_tap_a1 = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self.mid_tap_a2 = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self.mid_tap_a3 = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self._dflash_tap_buf = (
            torch.zeros((mw, 5 * H), dtype=torch.bfloat16, device=dev) if self.enable_dflash_taps else None
        )
        if self.mtp is not None:
            n_mtp = self.mtp.n_layers
            self.mtp_ctx_taps = torch.zeros((S, 4, H), dtype=torch.bfloat16, device=dev)
            self.mtp_k_ctx = torch.zeros((n_mtp, S, self.mtp.n_kv, self.mtp.head_dim), dtype=torch.bfloat16, device=dev)
            self.mtp_v_ctx = torch.zeros((n_mtp, S, self.mtp.n_kv, self.mtp.head_dim), dtype=torch.bfloat16, device=dev)
            self._mtp_graph: dict | None = None

        self.mtp_tap_in = torch.empty((mw, 4, H), dtype=torch.bfloat16, device=dev)
        self.mtp_tap_pos_t = torch.zeros((1,), dtype=torch.long, device=dev)
        self.mtp_tap_arange = torch.arange(mw, dtype=torch.long, device=dev)

    def set_sampling_mode(self, temperature: float = 0.0, seed: int = 42) -> None:
        """Configure runtime temperature (``0.0`` = exact greedy) and Philox Gumbel-Max seed."""
        if hasattr(self, "_inv_temp_buf"):
            t = float(temperature)
            self._inv_temp_buf[0] = (1.0 / t) if t > 0.0 else 0.0
            self._gumbel_seed_buf[0] = int(seed)

    def _sample_prefill_tok(self, lg_row: torch.Tensor, target_pos: int, temperature: float, seed: int) -> int:
        if temperature <= 0.0:
            return int(lg_row.argmax().item())
        cols = torch.arange(lg_row.numel(), device=lg_row.device, dtype=torch.long)
        pos_t = torch.tensor([int(target_pos)], device=lg_row.device, dtype=torch.long)
        seed_t = torch.tensor([int(seed)], device=lg_row.device, dtype=torch.long)
        g = philox_gumbel_torch(pos_t, cols, seed_t)
        return int((lg_row.float() / float(temperature) + g).argmax().item())

    def _init_sm90_fast_path(self) -> None:
        dev = self.device
        H, E, top_k, inter = self.H, self.E, self.top_k, self.inter
        self.attn_queries_scaled = [q * self.scale_res for q in self.attn_queries]
        self.mlp_queries_scaled = [q * self.scale_res for q in self.mlp_queries]
        self.output_query_scaled = self.output_query * self.scale_res
        self.loop_scaled_q_attn = [self.loop_scaled_q[off, :3].contiguous() for off in range(self.core_len)]
        self.loop_scaled_q_mlp = [self.loop_scaled_q[off, 3].contiguous() for off in range(self.core_len)]

        for layer in self.layers:
            if layer.is_local:
                layer.qkv_merged = torch.cat(
                    [layer.wq_du, layer.wk_dv, layer.wv_dv, layer.wr_du, layer.gate_attn, layer.attn_sink_proj],
                    dim=0,
                ).contiguous()
                if layer.has_controllers:
                    layer.wq_r_gate_sink = torch.cat(
                        [layer.wq_du, layer.wr_du, layer.gate_attn, layer.attn_sink_proj], dim=0
                    ).contiguous()
                    del layer.wq_du, layer.wr_du, layer.gate_attn, layer.attn_sink_proj
                else:
                    del layer.wq_du, layer.wk_dv, layer.wv_dv, layer.wr_du, layer.gate_attn, layer.attn_sink_proj
            else:
                layer.wq_r_gate_sink = torch.cat(
                    [layer.wq_du, layer.wr_du, layer.gate_attn, layer.attn_sink_proj], dim=0
                ).contiguous()
                layer.wk_dyn = torch.cat([layer.wk_dv, layer.k_sconv_proj], dim=0).contiguous()
                layer.wv_dyn = torch.cat([layer.wv_dv, layer.v_sconv_proj], dim=0).contiguous()
                del layer.wq_du, layer.wk_dv, layer.wv_dv, layer.wr_du, layer.gate_attn, layer.attn_sink_proj
                del layer.k_sconv_proj, layer.v_sconv_proj

            if layer.has_controllers:
                cgf = torch.cat([layer.ctrl_gain, layer.ctrl_forget], dim=1).contiguous()
                layer.ctrl_down_3 = layer.ctrl_down[:3].contiguous()
                layer.ctrl_gf_3 = cgf[:3].contiguous()
                layer.ctrl_down_mlp = layer.ctrl_down[3:4].contiguous()
                layer.ctrl_gf_mlp = cgf[3:4].contiguous()
                layer.qkv_in_norm_w = (
                    layer.attn_norm_w.unsqueeze(0)
                    if layer.is_local
                    else torch.stack([layer.q_in_norm_w, layer.k_in_norm_w, layer.v_in_norm_w], dim=0)
                ).contiguous()

        mw = self.max_verify_w
        self.marlin_ws = InklingMarlinWorkspace(dev, H, inter, E, top_k, max_w=mw)
        self.marlin_ws.ensure_vocab_scratch(self.unpadded_vocab)
        self.marlin_moe = [MarlinMoELayerSM90(layer, self.marlin_ws, free_orig=True) for layer in self.layers]

        for attr in ("uniq_buf", "slot_w_buf", "num_u_buf", "gu_buf", "act_buf", "dn_buf", "moe_out_buf"):
            if hasattr(self, attr):
                delattr(self, attr)

        max_blk = self.n_layers // self.block_size + 2
        max_ext = max(layer.rel_extent for layer in self.layers)
        self._run_blocks_buf = torch.empty((max_blk, mw, H), dtype=torch.bfloat16, device=dev)
        self._partial_ping = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self._partial_pong = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self._prelude_part_buf = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self._msg_bank_buf = torch.empty((self.block_size + 2, mw, H), dtype=torch.bfloat16, device=dev)
        self._tap_buf = torch.empty((4, mw, H), dtype=torch.bfloat16, device=dev)
        self._qkv_merged_buf = torch.empty((mw, 3072 + 1024 + 1024 + 384 + 3072 + 24), dtype=torch.bfloat16, device=dev)
        self._qrg_s_buf = torch.empty((mw, 3072 + 384 + 3072 + 24), dtype=torch.bfloat16, device=dev)
        self._kd_buf = torch.empty((mw, 1024 + 32), dtype=torch.bfloat16, device=dev)
        self._vd_buf = torch.empty((mw, 1024 + 32), dtype=torch.bfloat16, device=dev)
        self._q_clip_buf = torch.empty((mw, self.n_heads, self.head_dim), dtype=torch.bfloat16, device=dev)
        self._rel_lg_buf = torch.empty((mw, self.n_heads, max_ext), dtype=torch.float32, device=dev)
        self._o_part_buf = torch.empty((DECODE_SPLITS, mw, self.n_heads, self.head_dim), dtype=torch.float32, device=dev)
        self._m_part_buf = torch.empty((DECODE_SPLITS, mw, self.n_heads), dtype=torch.float32, device=dev)
        self._l_part_buf = torch.empty((DECODE_SPLITS, mw, self.n_heads), dtype=torch.float32, device=dev)
        self._attn_gated_buf = torch.empty((mw, self.n_heads * self.head_dim), dtype=torch.bfloat16, device=dev)
        self._attn_raw_buf = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self._attn_out_buf = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self._mlp_norm_buf = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self._coda_out_raw_buf = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self._raw_logits_bf16 = torch.empty((mw, self.unpadded_vocab), dtype=torch.bfloat16, device=dev)
        self._cpu_blk8 = torch.empty((8,), dtype=torch.long, pin_memory=True)
        self._p0_msg_bank_buf = torch.empty((self.block_size + 2, mw, H), dtype=torch.bfloat16, device=dev)
        self._p0_msg_count = 0
        self._pass_msg_bank_buf = torch.empty((self.block_size + 2, mw, H), dtype=torch.bfloat16, device=dev)
        self._gate_h_buf = torch.empty((mw, H), dtype=torch.bfloat16, device=dev)
        self._spec_blk8_gpu = torch.ones((8,), dtype=torch.long, device=dev)
        self._gpu_verify_out = torch.empty((16,), dtype=torch.long, device=dev)
        self._cpu_verify_out = torch.empty((16,), dtype=torch.long, pin_memory=True)
        self._draft_margins_gpu = torch.zeros((7,), dtype=torch.float32, device=dev)
        self._inv_temp_buf = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._gumbel_seed_buf = torch.tensor([42], dtype=torch.long, device=dev)
        if self.mtp is not None:
            r = self.mtp.rank
            self._mtp_rnn_in_buf = torch.empty((2 * r + 2 * H,), dtype=torch.bfloat16, device=dev)
            self._mtp_rnn_proj_buf = torch.empty((3 * r,), dtype=torch.bfloat16, device=dev)
            self._mtp_rnn_s_buf = torch.zeros((r,), dtype=torch.bfloat16, device=dev)
            self._mtp_latent_buf = torch.empty((r,), dtype=torch.bfloat16, device=dev)
            self._mtp_bias_buf = torch.empty((self.unpadded_vocab,), dtype=torch.bfloat16, device=dev)

    def reset_kv_cache(self) -> None:
        self.seq_len_t.zero_()
        self.ks_hist[:, :4, :].zero_()
        self.vs_hist[:, :4, :].zero_()
        self.as_hist[:, :4, :].zero_()
        self.ms_hist[:, :4, :].zero_()

    def _visit_id(self, layer_id: int, pass_idx: int) -> int:
        if pass_idx == 0:
            return layer_id
        return self.n_layers + (pass_idx - 1) * self.core_len + (layer_id - self.core_start)

    def _sconv_static_ring(
        self,
        hist_buf: torch.Tensor,
        x: torch.Tensor,
        w: torch.Tensor,
        scale: float,
        base_pos: torch.Tensor,
        T: int,
    ) -> torch.Tensor:
        """Exact causal short conv width=4 reading prev 3 tokens from ring buffer without mutating past slots."""
        write_idx = (4 + base_pos) + torch.arange(T, device=x.device)
        hist_buf.index_copy_(0, write_idx, x)
        read_idx = (1 + base_pos) + torch.arange(3 + T, device=x.device)
        hist = hist_buf.index_select(0, read_idx).float()
        out = x.float()
        for tap in range(4):
            out = out + hist[tap : tap + T, :] * w[:, tap].float().unsqueeze(0)
        return (out * scale).to(x.dtype)

    def _sconv_dynamic_ring(
        self,
        hist_buf: torch.Tensor,
        x: torch.Tensor,
        src_dyn: torch.Tensor,
        layer: Inkling2Layer,
        static_w: torch.Tensor,
        weight_proj: torch.Tensor,
        base_pos: torch.Tensor,
        T: int,
    ) -> torch.Tensor:
        dyn = F.linear(src_dyn.to(weight_proj.dtype), weight_proj).view(T, layer.n_kv, 4).repeat_interleave(layer.head_dim, dim=1).float()
        write_idx = (4 + base_pos) + torch.arange(T, device=x.device)
        hist_buf.index_copy_(0, write_idx, x)
        read_idx = (1 + base_pos) + torch.arange(3 + T, device=x.device)
        hist = hist_buf.index_select(0, read_idx).float()
        out = x.float()
        for lag in range(4):
            src = hist[(3 - lag) : (3 - lag + T), :]
            w_eff = static_w[lag].float().unsqueeze(0) + dyn[:, :, lag]
            out = out + src * w_eff
        return (out * (9.0 ** -0.5)).to(x.dtype)
