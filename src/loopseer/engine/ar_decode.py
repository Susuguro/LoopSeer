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


class InklingARDecodeMixin:
    """CUDA-Graphed single-token autoregressive baseline and graph compilation."""

    @torch.no_grad()
    def compile_graphs(self, skip_legacy_split_graphs: bool = False) -> None:
        """Capture CUDA graphs for W=1 AR, optional legacy W=8 split coda_graphs, and monolithic fast verify."""
        if self._graphs_w1 is not None:
            return
        self._skip_legacy_split_graphs = bool(skip_legacy_split_graphs)
        self._prepare_mtp_markov_weights()
        self._compile_mtp_tap_graphs()
        dev = self.device
        self.reset_kv_cache()
        base_pos = self.seq_len_t

        in_w1 = torch.ones((1,), dtype=torch.long, device=dev)
        out_lg1 = torch.empty((1, self.unpadded_vocab), dtype=torch.float32, device=dev)
        out_taps1 = torch.empty((1, 4, self.H), dtype=torch.bfloat16, device=dev)
        out_top1_1 = torch.empty((1,), dtype=torch.long, device=dev)
        out_margin_1 = torch.empty((1,), dtype=torch.float32, device=dev)

        def _body_w1():
            blks, part, (t0, t1, t2, t3) = self.forward_pre_mxfp8(in_w1, base_pos)
            if self.use_sm90_fast_path:
                _, fh = self.forward_mxfp8_coda_and_head_fast_le8(
                    self._run_blocks_buf, len(blks), part, base_pos, 1,
                    out_logits=out_lg1, out_top1=out_top1_1, out_margin=out_margin_1,
                )
            else:
                lg, fh = self.forward_mxfp8_coda_and_head(blks, part, base_pos, 1)
                out_lg1.copy_(lg)
            if self.anchors[3] >= self.n_visits:
                self.mid_tap_a3[:1].copy_(fh)
            t3_use = t3 if self.anchors[3] < self.n_visits else fh
            out_taps1.copy_(torch.stack([t0, t1, t2, t3_use], dim=1))

        for _ in range(3):
            _body_w1()
        torch.cuda.synchronize()
        g_w1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_w1):
            _body_w1()
        self._graphs_w1 = {
            "graph": g_w1, "in_ids": in_w1, "logits": out_lg1, "taps": out_taps1,
            "top1": out_top1_1, "margin": out_margin_1,
        }

        self.reset_kv_cache()

    @torch.no_grad()
    def step_w1_graphed(
        self,
        tok_id: int,
        cur_len: int,
        varloop_adapter: object | None = None,
        update_drafter: bool = False,
    ) -> torch.Tensor:
        """Run one exact CUDA-Graphed AR decode step at ``cur_len`` -> updates caches & returns logits [V]."""
        self.seq_len_t.fill_(cur_len)
        g = self._graphs_w1
        g["in_ids"][0] = int(tok_id)
        g["graph"].replay()
        if self.mtp is not None and update_drafter:
            if self.use_sm90_fast_path:
                if varloop_adapter is not None and self._varloop_adapter_compiled is not varloop_adapter:
                    self.compile_varloop_tap_graphs(varloop_adapter)
                self.append_mtp_ctx_from_mid(1, cur_len, use_adapted=(varloop_adapter is not None))
            else:
                taps = g["taps"]
                if varloop_adapter is not None:
                    taps = varloop_adapter(taps)
                self.append_mtp_ctx_taps(taps, cur_len)
        return g["logits"][0]


    @torch.no_grad()
    def decode_greedy_ar(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        eos_ids: set[int] | None = None,
        varloop_adapter: object | None = None,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> dict:
        """Run 100% CUDA-Graphed AR decoding (greedy at ``T=0`` or Gumbel-Max coupled at ``T>0``)."""
        self.compile_graphs()
        eos = eos_ids or set()
        ev_p0, ev_p1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_d0, ev_d1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        try:
            self.set_sampling_mode(temperature, seed)
            torch.cuda.synchronize()
            ev_p0.record()
            pref_lg, cur_len = self.prefill(prompt_ids, varloop_adapter=varloop_adapter, update_drafter=False)
            ev_p1.record()

            next_tok = self._sample_prefill_tok(pref_lg[-1], cur_len, temperature, seed)
            out_tokens = [next_tok]
            ev_d0.record()
            if self.use_sm90_fast_path:
                g1 = self._graphs_w1
                in_ids1 = g1["in_ids"]
                top1_1 = g1["top1"]
                g1_graph = g1["graph"]
                while len(out_tokens) < max_new_tokens and next_tok not in eos and cur_len + 2 < self.max_seq:
                    self.seq_len_t.fill_(cur_len)
                    in_ids1[0] = next_tok
                    g1_graph.replay()
                    cur_len += 1
                    next_tok = int(top1_1[0].item())
                    out_tokens.append(next_tok)
            else:
                while len(out_tokens) < max_new_tokens and next_tok not in eos and cur_len + 2 < self.max_seq:
                    lg = self.step_w1_graphed(next_tok, cur_len, varloop_adapter=varloop_adapter, update_drafter=False)
                    cur_len += 1
                    next_tok = self._sample_prefill_tok(lg, cur_len, temperature, seed)
                    out_tokens.append(next_tok)
            ev_d1.record()
            torch.cuda.synchronize()
        finally:
            self.set_sampling_mode(0.0, 42)

        prefill_ms = float(ev_p0.elapsed_time(ev_p1))
        decode_ms = float(ev_d0.elapsed_time(ev_d1))
        return {
            "tokens": out_tokens,
            "num_generated": len(out_tokens),
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "total_ms": prefill_ms + decode_ms,
            "decode_tok_s": (max(1, len(out_tokens) - 1) * 1000.0 / decode_ms) if decode_ms > 0 else 0.0,
        }
