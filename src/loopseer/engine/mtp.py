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


class InklingMTPMixin:
    """Built-in MTP context feature caching and folded Markov projection setup."""

    def _prepare_mtp_markov_weights(self) -> None:
        """Precompute the folded unembedding-Markov projection weights used by NativeMTPDrafter."""
        if self.mtp is None or self._mtp_fold_w is not None:
            return
        mtp = self.mtp
        proj_d = mtp.hidden_out_w.double()
        bias_d = mtp.hidden_out_b.double()
        fold_w = torch.empty((mtp.unembed_w.shape[0], mtp.rank), dtype=torch.bfloat16, device=self.device)
        fold_b = torch.empty((mtp.unembed_w.shape[0],), dtype=torch.bfloat16, device=self.device)
        for st in range(0, mtp.unembed_w.shape[0], 4096):
            sl = slice(st, min(st + 4096, mtp.unembed_w.shape[0]))
            hd = mtp.unembed_w[sl].double()
            fold_w[sl].copy_(hd @ proj_d)
            fold_b[sl].copy_(hd @ bias_d)
        self._mtp_fold_w = fold_w
        self._mtp_fold_b = fold_b

    def _compile_mtp_tap_graphs(self) -> None:
        if self.mtp is None or self._mtp_tap_graphs is not None or not self.use_sm90_fast_path:
            return
        self._mtp_tap_graphs = {}
        self._mtp_tap_mid_raw = {}

        def _tap_exec(n_tok: int, src_tensor: torch.Tensor | None, adapter: object | None):
            pos = self.mtp_tap_pos_t[0] + self.mtp_tap_arange[:n_tok]
            taps = (
                src_tensor[:n_tok]
                if src_tensor is not None
                else torch.stack(
                    [self.mid_tap_a0[:n_tok], self.mid_tap_a1[:n_tok], self.mid_tap_a2[:n_tok], self.mid_tap_a3[:n_tok]],
                    dim=1,
                )
            )
            if adapter is not None:
                taps = adapter(taps)
            self.mtp_ctx_taps.index_copy_(0, pos, taps)
            for l_idx, lw in enumerate(self.mtp.layers_w):
                mixed = torch.einsum("thc,h->tc", taps.float(), self.mtp.fuse_alpha[l_idx]).to(torch.bfloat16)
                ctx_normed = rms_norm_bf16_triton(mixed, lw["dflare_w"], self.mtp.eps)
                k_ctx = F.linear(ctx_normed, lw["k_proj_ctx"]).view(n_tok, self.mtp.n_kv, self.mtp.head_dim)
                k_ctx = self.mtp._apply_rope(rms_norm_bf16_triton(k_ctx, lw["k_norm_ctx"], self.mtp.eps), pos)
                v_ctx = F.linear(ctx_normed, lw["v_proj_ctx"]).view(n_tok, self.mtp.n_kv, self.mtp.head_dim)
                self.mtp_k_ctx[l_idx].index_copy_(0, pos, k_ctx)
                self.mtp_v_ctx[l_idx].index_copy_(0, pos, v_ctx)

        for n in range(1, 9):
            def _tap_body(n_tok=n):
                _tap_exec(n_tok, self.mtp_tap_in, None)

            for _ in range(2):
                _tap_body()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _tap_body()
            self._mtp_tap_graphs[n] = g

            def _mid_body(n_tok=n):
                _tap_exec(n_tok, None, None)

            for _ in range(2):
                _mid_body()
            torch.cuda.synchronize()
            gm = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gm):
                _mid_body()
            self._mtp_tap_mid_raw[n] = gm


    @torch.no_grad()
    def append_mtp_ctx_from_mid(self, n_tok: int, start_pos: int, use_adapted: bool = False) -> None:
        """Zero-eager-op CUDA-Graph MTP context update reading directly from ``mid_tap_a0..a3[:n_tok]``."""
        if self.mtp is None or n_tok <= 0:
            return
        self.mtp_tap_pos_t[0] = int(start_pos)
        self._mtp_tap_mid_raw[n_tok].replay()

    @torch.no_grad()
    def append_mtp_ctx_taps(self, taps: torch.Tensor, start_pos: int) -> None:
        """Append accepted ``taps [N, 4, H]`` at ``start_pos`` and incrementally cache MTP ctx KV."""
        if self.mtp is None:
            return
        n = int(taps.shape[0])
        if n <= 0:
            return
        if self._mtp_tap_graphs is not None and n <= 8:
            self.mtp_tap_in[:n].copy_(taps)
            self.mtp_tap_pos_t[0] = int(start_pos)
            self._mtp_tap_graphs[n].replay()
            return
        self.mtp_ctx_taps[start_pos : start_pos + n].copy_(taps)
        pos = torch.arange(start_pos, start_pos + n, device=self.device, dtype=torch.long)
        for l_idx, lw in enumerate(self.mtp.layers_w):
            mixed = torch.einsum("thc,h->tc", taps.float(), self.mtp.fuse_alpha[l_idx])
            ctx_normed = _rms_norm_bf16(mixed, lw["dflare_w"], self.mtp.eps)
            k_ctx = F.linear(ctx_normed, lw["k_proj_ctx"]).view(n, self.mtp.n_kv, self.mtp.head_dim)
            k_ctx = self.mtp._apply_rope(_rms_norm_bf16(k_ctx, lw["k_norm_ctx"], self.mtp.eps), pos)
            v_ctx = F.linear(ctx_normed, lw["v_proj_ctx"]).view(n, self.mtp.n_kv, self.mtp.head_dim)
            self.mtp_k_ctx[l_idx, start_pos : start_pos + n].copy_(k_ctx)
            self.mtp_v_ctx[l_idx, start_pos : start_pos + n].copy_(v_ctx)
