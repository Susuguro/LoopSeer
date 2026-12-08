from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    _nvfp4_compute_scale_factor,
    nvfp4_marlin_process_global_scale,
    nvfp4_marlin_process_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    mxfp8_marlin_process_scales,
    pack_fp8_to_int32,
)
from vllm.scalar_type import scalar_types

def _route_exact_topk(
    raw_logits: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    use_sigmoid: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_f = raw_logits.float()
    if use_sigmoid:
        sel = torch.sigmoid(logits_f)
        if bias is not None:
            sel = sel + bias.float().unsqueeze(0)
        _, ids = torch.topk(sel, k=top_k, dim=-1, largest=True, sorted=True)
        weights = torch.softmax(F.logsigmoid(logits_f.gather(-1, ids)), dim=-1)
    else:
        probs = F.softmax(logits_f, dim=-1)
        _, ids = torch.topk(probs, k=top_k, dim=-1, largest=True, sorted=True)
        picked = probs.gather(-1, ids)
        weights = picked / picked.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return ids, weights
from .marlin_compat import (
    _choose_moe_block_size,
    _compat_gptq_marlin_repack,
    _compat_moe_align_block_size,
    _compat_moe_wna16_marlin_gemm,
    _compat_repack_marlin_experts,
    _moe_align_block_size_det,
)
from .moe_kernels import (
    _moe_align_masked_det,
    _reduce_w2_rows_kernel,
    _reduce_w2_sconv_epilogue_le8_kernel,
    _route_topk8_kernel,
    _route_topk8_m1_kernel,
    _scaled_capped_swiglu_kernel,
)


class InklingMarlinWorkspace:
    """Shared static CUDA-Graph buffers for Marlin MoE steps T <= max_w."""

    def __init__(self, device: torch.device, H: int = 2304, inter: int = 1152, E: int = 128, top_k: int = 8, max_w: int = 8):
        self.device = device
        self.H = H
        self.inter = inter
        self.E = E
        self.top_k = top_k
        mw = max(8, int(max_w))
        self.max_w = mw
        bs = 8
        max_s = min(mw * top_k * bs, mw * top_k + E * (bs - 1))
        self.marlin_ws = marlin_make_workspace_new(device, 4)
        self.s_ids = torch.empty((max_s,), dtype=torch.int32, device=device)
        self.e_ids = torch.zeros((max_s // bs,), dtype=torch.int32, device=device)
        self.num_pad = torch.empty((1,), dtype=torch.int32, device=device)
        self.topk_ids = torch.empty((mw, top_k), dtype=torch.int32, device=device)
        self.topk_w = torch.empty((mw, top_k), dtype=torch.float32, device=device)
        self.router_logits = torch.empty((mw, E), dtype=torch.bfloat16, device=device)
        self.c1 = torch.empty((mw * top_k, 2 * inter), dtype=torch.bfloat16, device=device)
        self.c2 = torch.empty((mw * top_k, inter), dtype=torch.bfloat16, device=device)
        self.c3 = torch.empty((mw * top_k, H), dtype=torch.bfloat16, device=device)
        self.mlp_raw = torch.empty((mw, H), dtype=torch.bfloat16, device=device)
        self.dummy_ones = torch.ones((mw * top_k,), dtype=torch.float32, device=device)
        self.vocab_pmax1: torch.Tensor | None = None
        self.vocab_pidx1: torch.Tensor | None = None
        self.vocab_pmax2: torch.Tensor | None = None
        self.vocab_pidx2: torch.Tensor | None = None

    def ensure_vocab_scratch(self, vocab_size: int) -> None:
        if self.vocab_pmax1 is not None:
            return
        nchunks = triton.cdiv(vocab_size, 1024)
        self.vocab_pmax1 = torch.empty((self.max_w, nchunks), dtype=torch.float32, device=self.device)
        self.vocab_pidx1 = torch.empty((self.max_w, nchunks), dtype=torch.int64, device=self.device)
        self.vocab_pmax2 = torch.empty((self.max_w, nchunks), dtype=torch.float32, device=self.device)
        self.vocab_pidx2 = torch.empty((self.max_w, nchunks), dtype=torch.int64, device=self.device)


class MarlinMoELayerSM90:
    """Offline-repacked Hopper Marlin MoE wrapper (NVFP4 + MXFP8) bound to an Inkling2Layer."""

    def __init__(self, layer, ws: InklingMarlinWorkspace, free_orig: bool = True):
        self.ws = ws
        self.E = layer.E
        self.top_k = layer.top_k
        self.inter = layer.inter
        self.H = layer.H
        self.route_scale = layer.route_scale
        self.quant_mode = layer.quant_mode
        self.gate_w = layer.gate_w
        self.gate_b = layer.gate_b
        self.mlp_sconv_w = layer.mlp_sconv_w
        dev = layer.gate_w.device
        E, N, K, N2 = self.E, self.inter, self.H, 2 * self.inter

        if self.quant_mode == "nvfp4":
            self.qtype = scalar_types.float4_e2m1f
            self.w13_w = _compat_repack_marlin_experts(layer.w13_w, N2, K, False)
            self.w2_w = _compat_repack_marlin_experts(layer.w2_w, K, N, False)

            s13 = layer.w13_sc.to(torch.bfloat16)
            sf13 = _nvfp4_compute_scale_factor(s13, torch.bfloat16)
            self.w13_sc = torch.stack(
                [nvfp4_marlin_process_scales(marlin_permute_scales(s13[e].T.contiguous(), K, N2, 16, False), sf13, torch.bfloat16)[0] for e in range(E)]
            )
            self.g13 = (
                nvfp4_marlin_process_global_scale(torch.ones((E,), device=dev, dtype=torch.bfloat16), torch.bfloat16) / sf13
            ).to(torch.float32)

            s2 = layer.w2_sc.to(torch.bfloat16)
            sf2 = _nvfp4_compute_scale_factor(s2, torch.bfloat16)
            self.w2_sc = torch.stack(
                [nvfp4_marlin_process_scales(marlin_permute_scales(s2[e].T.contiguous(), N, K, 16, False), sf2, torch.bfloat16)[0] for e in range(E)]
            )
            self.g2 = (
                nvfp4_marlin_process_global_scale(torch.ones((E,), device=dev, dtype=torch.bfloat16), torch.bfloat16) / sf2
            ).to(torch.float32)

            self.w13_outer = (layer.w13_amax.float() / layer.w13_denom).contiguous()
            self.w2_outer = (layer.w2_amax.float() / layer.w2_denom).contiguous()
            if free_orig:
                del layer.w13_w, layer.w13_sc, layer.w13_amax, layer.w2_w, layer.w2_sc, layer.w2_amax
        else:
            self.qtype = scalar_types.float8_e4m3fn
            self.w13_w = torch.stack(
                [_compat_gptq_marlin_repack(pack_fp8_to_int32(layer.w13_w[e], False).T.contiguous(), K, N2, 8) for e in range(E)]
            )
            self.w2_w = torch.stack(
                [_compat_gptq_marlin_repack(pack_fp8_to_int32(layer.w2_w[e], False).T.contiguous(), N, K, 8) for e in range(E)]
            )
            self.w13_sc = torch.stack(
                [mxfp8_marlin_process_scales(marlin_permute_scales(layer.w13_sc[e].view(torch.float8_e8m0fnu).to(torch.bfloat16).T.contiguous(), K, N2, 32)) for e in range(E)]
            )
            self.w2_sc = torch.stack(
                [mxfp8_marlin_process_scales(marlin_permute_scales(layer.w2_sc[e].view(torch.float8_e8m0fnu).to(torch.bfloat16).T.contiguous(), N, K, 32)) for e in range(E)]
            )
            self.g13 = None
            self.g2 = None
            self.w13_outer = None
            self.w2_outer = None
            if free_orig:
                del layer.w13_w, layer.w13_sc, layer.w2_w, layer.w2_sc

    def _route_t_le8(
        self,
        h: torch.Tensor,
        T: int,
        lambda_cold: float,
        gate_w_override: torch.Tensor | None = None,
        gate_b_override: torch.Tensor | None = None,
        active_w_ptr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ws = self.ws
        rl_out = ws.router_logits[:T]
        if gate_w_override is not None and T > 1:
            torch.matmul(h[:1], self.gate_w.T, out=rl_out[:1])
            if gate_b_override is not None:
                torch.addmm(gate_b_override, h[1:], gate_w_override.T, out=rl_out[1:])
            else:
                torch.matmul(h[1:], gate_w_override.T, out=rl_out[1:])
        else:
            torch.matmul(h, self.gate_w.T, out=rl_out)
        ids_view = ws.topk_ids[:T]
        w_view = ws.topk_w[:T]
        has_aw = active_w_ptr is not None
        if lambda_cold == 0.0:
            _route_topk8_kernel[(T,)](
                rl_out,
                self.gate_b,
                ids_view,
                w_view,
                active_w_ptr if has_aw else ws.num_pad,
                self.route_scale,
                HAS_ACTIVE_W=has_aw,
                E=self.E,
                E_POW2=triton.next_power_of_2(self.E),
                num_warps=4,
                enable_fp_fusion=False,
            )
        else:
            _route_topk8_m1_kernel[(T,)](
                rl_out,
                self.gate_b,
                self.gate_b,
                ids_view,
                w_view,
                self.route_scale,
                float(lambda_cold),
                HAS_EXTRA_BIAS=False,
                E=self.E,
                E_POW2=triton.next_power_of_2(self.E),
                num_warps=4,
                enable_fp_fusion=False,
            )
        return ids_view, w_view

    def forward_t_le8(
        self,
        h: torch.Tensor,
        lambda_cold: float = 0.0,
        ms_hist_v: torch.Tensor | None = None,
        base_pos_t: torch.Tensor | None = None,
        attn_out: torch.Tensor | None = None,
        partial: torch.Tensor | None = None,
        boundary: bool = False,
        out: torch.Tensor | None = None,
        gate_w_override: torch.Tensor | None = None,
        gate_b_override: torch.Tensor | None = None,
        active_w_ptr: torch.Tensor | None = None,
        use_det_align: bool = False,
        tree_lags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe MoE forward with optional GPU-resident active_w_ptr masking."""
        T = int(h.shape[0])
        ws = self.ws
        bs = 8
        tk = self.top_k
        N, K, N2 = self.inter, self.H, 2 * self.inter
        has_aw = active_w_ptr is not None
        ids_v, w_v = self._route_t_le8(
            h, T, lambda_cold, gate_w_override=gate_w_override, gate_b_override=gate_b_override,
            active_w_ptr=active_w_ptr if lambda_cold == 0.0 else None,
        )
        max_pad = min(T * tk * bs, T * tk + self.E * (bs - 1))
        s_ids = ws.s_ids[:max_pad]
        e_ids = ws.e_ids[: max_pad // bs]
        if use_det_align or has_aw:
            _moe_align_masked_det(ids_v, self.E, bs, s_ids, e_ids, ws.num_pad, active_w_ptr, T, tk, max_pad)
        else:
            _compat_moe_align_block_size(ids_v, self.E, bs, s_ids, e_ids, ws.num_pad)

        c1 = ws.c1[: T * tk]
        c2 = ws.c2[: T * tk]
        c3 = ws.c3[: T * tk]
        ones = ws.dummy_ones[: T * tk]

        _compat_moe_wna16_marlin_gemm(
            h, c1, self.w13_w, self.w13_sc, self.g13,
            ws.marlin_ws, s_ids, e_ids, ws.num_pad, ones, bs, tk, self.qtype, T, N2, K,
        )
        has_outer = self.w13_outer is not None
        _scaled_capped_swiglu_kernel[(T * tk, triton.cdiv(N, 256))](
            c1,
            ids_v,
            w_v,
            self.w13_outer if has_outer else c1,
            c2,
            active_w_ptr if has_aw else ws.num_pad,
            TOPK=tk,
            HAS_ACTIVE_W=has_aw,
            N=N,
            BLOCK=256,
            HAS_OUTER=has_outer,
            GATE_CAP=4.0,
            UP_CAP=25.0,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _compat_moe_wna16_marlin_gemm(
            c2, c3, self.w2_w, self.w2_sc, self.g2,
            ws.marlin_ws, s_ids, e_ids, ws.num_pad, ones, bs, 1, self.qtype, T * tk, K, N,
        )

        if ms_hist_v is not None:
            dst = out if out is not None else ws.mlp_raw[:T]
            mode = 0 if attn_out is None else (2 if boundary else 1)
            has_tree = tree_lags is not None
            _reduce_w2_sconv_epilogue_le8_kernel[(triton.cdiv(K, 256),)](
                c3,
                ids_v,
                self.w2_outer if self.w2_outer is not None else c3,
                ms_hist_v,
                self.mlp_sconv_w,
                base_pos_t,
                partial if partial is not None else c3,
                attn_out if attn_out is not None else c3,
                dst,
                active_w_ptr if has_aw else ws.num_pad,
                tree_lags if has_tree else base_pos_t,
                HAS_ACTIVE_W=has_aw,
                HAS_TREE=has_tree,
                stride_p=partial.stride(0) if partial is not None else 0,
                stride_a=attn_out.stride(0) if attn_out is not None else 0,
                stride_o=dst.stride(0),
                T_CONST=T,
                TOPK=tk,
                H=K,
                BLOCK=256,
                HAS_OUTER=(self.w2_outer is not None),
                EPILOGUE_MODE=mode,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return dst

        raw_dst = out if out is not None else ws.mlp_raw[:T]
        _reduce_w2_rows_kernel[(T, triton.cdiv(K, 256))](
            c3,
            ids_v,
            self.w2_outer if self.w2_outer is not None else c3,
            raw_dst,
            active_w_ptr if has_aw else ws.num_pad,
            HAS_ACTIVE_W=has_aw,
            TOPK=tk,
            H=K,
            BLOCK=256,
            HAS_OUTER=(self.w2_outer is not None),
            num_warps=4,
            enable_fp_fusion=False,
        )
        return raw_dst

    def forward_eager(self, h: torch.Tensor, lambda_cold: float = 0.0) -> torch.Tensor:
        """Eager prefill / large-T Marlin MoE forward (returns raw pre-sconv MoE output [T, H])."""
        T = int(h.shape[0])
        if T <= 8:
            return self.forward_t_le8(h, lambda_cold=lambda_cold)
        tk, N, K, N2 = self.top_k, self.inter, self.H, 2 * self.inter
        dev = h.device
        rl = F.linear(h, self.gate_w).float()
        t_ids, t_w = _route_exact_topk(rl, self.gate_b, tk, use_sigmoid=True)
        topk_ids = t_ids.to(torch.int32).contiguous()
        topk_w = (t_w * self.route_scale).to(torch.float32).contiguous()

        bs = _choose_moe_block_size(T, tk, self.E)
        max_pad = T * tk + self.E * (bs - 1)
        if T * tk < self.E:
            max_pad = min(T * tk * bs, max_pad)
        s_ids, e_ids, num_pad = _moe_align_block_size_det(topk_ids, self.E, bs, max_pad)

        c1 = torch.empty((T * tk, N2), dtype=torch.bfloat16, device=dev)
        c2 = torch.empty((T * tk, N), dtype=torch.bfloat16, device=dev)
        c3 = torch.empty((T * tk, K), dtype=torch.bfloat16, device=dev)
        ones = torch.ones((T * tk,), dtype=torch.float32, device=dev)
        _compat_moe_wna16_marlin_gemm(
            h, c1, self.w13_w, self.w13_sc, self.g13,
            self.ws.marlin_ws, s_ids, e_ids, num_pad, ones, bs, tk, self.qtype, T, N2, K,
        )
        has_outer = self.w13_outer is not None
        _scaled_capped_swiglu_kernel[(T * tk, triton.cdiv(N, 256))](
            c1, topk_ids, topk_w, self.w13_outer if has_outer else c1, c2, self.ws.num_pad,
            TOPK=tk, HAS_ACTIVE_W=False, N=N, BLOCK=256, HAS_OUTER=has_outer, GATE_CAP=4.0, UP_CAP=25.0,
            num_warps=4, enable_fp_fusion=False,
        )
        _compat_moe_wna16_marlin_gemm(
            c2, c3, self.w2_w, self.w2_sc, self.g2,
            self.ws.marlin_ws, s_ids, e_ids, num_pad, ones, bs, 1, self.qtype, T * tk, K, N,
        )
        out = torch.empty((T, K), dtype=torch.bfloat16, device=dev)
        _reduce_w2_rows_kernel[(T, triton.cdiv(K, 256))](
            c3, topk_ids, self.w2_outer if self.w2_outer is not None else c3, out, self.ws.num_pad,
            HAS_ACTIVE_W=False, TOPK=tk, H=K, BLOCK=256, HAS_OUTER=(self.w2_outer is not None),
            num_warps=4, enable_fp_fusion=False,
        )
        return out
