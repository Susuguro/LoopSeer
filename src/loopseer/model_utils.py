from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6, out_dtype=torch.bfloat16) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd
    if weight is not None:
        return (y.to(weight.dtype) * weight).to(out_dtype)
    return y.to(out_dtype)


def _qk_l2_clip(x: torch.Tensor, scale: torch.Tensor | None, threshold: float, eps: float = 1e-6, tau: torch.Tensor | None = None) -> torch.Tensor:
    xf = x.float()
    if scale is not None:
        xf = xf * scale.float()
    norm = torch.sqrt(xf.pow(2).sum(dim=-1, keepdim=True) + 0.0)
    coeff = torch.clamp(threshold / (eps + norm), max=1.0)
    y = (xf * coeff).to(x.dtype)
    if tau is not None:
        y = (y.float() * tau).to(x.dtype)
    return y


@triton.jit
def _nvfp4_matvec_kernel(
    X_ptr,
    E_ids_ptr,
    W_ptr,
    WS_ptr,
    WAmax_ptr,
    Denom_val,
    Out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Zero-materialization W4A16 matrix-vector kernel reading compressed NVFP4 bytes from HBM."""
    slot = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert_id = tl.load(E_ids_ptr + slot).to(tl.int64)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    packed_k: tl.constexpr = K // 2
    scale_k: tl.constexpr = K // 16

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x_vec = tl.load(X_ptr + slot * K + cols).to(tl.float32)

        pcols = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        p = tl.load(
            W_ptr + expert_id * N * packed_k + rows[:, None] * packed_k + pcols[None, :],
            rmask[:, None],
            other=0,
        ).to(tl.int32)
        lo_n = p & 0xF
        hi_n = (p >> 4) & 0xF
        nib = tl.reshape(tl.join(lo_n, hi_n), (BLOCK_N, BLOCK_K))
        bits = (((nib & 8) << 12) | ((nib & 7) << 9)).to(tl.uint16)
        vals = bits.to(tl.float16, bitcast=True).to(tl.float32) * 16384.0

        scols = k0 // 16 + tl.arange(0, BLOCK_K // 16)
        sc = tl.load(
            WS_ptr + expert_id * N * scale_k + rows[:, None] * scale_k + scols[None, :],
            rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        w = tl.reshape(tl.reshape(vals, (BLOCK_N, BLOCK_K // 16, 16)) * sc[:, :, None], (BLOCK_N, BLOCK_K))
        acc += tl.sum(w * x_vec[None, :], axis=1)

    alpha = tl.load(WAmax_ptr + expert_id).to(tl.float32) / Denom_val
    tl.store(Out_ptr + slot * N + rows, (acc * alpha).to(Out_ptr.dtype.element_ty), rmask)


@triton.jit
def _mxfp8_matvec_kernel(
    X_ptr,
    E_ids_ptr,
    W_ptr,
    WS_ptr,
    Out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Zero-materialization W8A16 matrix-vector kernel reading compressed MXFP8 bytes from HBM."""
    slot = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert_id = tl.load(E_ids_ptr + slot).to(tl.int64)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    scale_k: tl.constexpr = K // 32

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x_vec = tl.load(X_ptr + slot * K + cols).to(tl.float32)
        w_f8 = tl.load(
            W_ptr + expert_id * N * K + rows[:, None] * K + cols[None, :],
            rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        scols = k0 // 32 + tl.arange(0, BLOCK_K // 32)
        exp_u8 = tl.load(
            WS_ptr + expert_id * N * scale_k + rows[:, None] * scale_k + scols[None, :],
            rmask[:, None],
            other=127,
        ).to(tl.int32)
        sc = tl.where(exp_u8 == 0, 2.0**-127, (exp_u8 << 23).to(tl.float32, bitcast=True))
        w = tl.reshape(tl.reshape(w_f8, (BLOCK_N, BLOCK_K // 32, 32)) * sc[:, :, None], (BLOCK_N, BLOCK_K))
        acc += tl.sum(w * x_vec[None, :], axis=1)

    tl.store(Out_ptr + slot * N + rows, acc.to(Out_ptr.dtype.element_ty), rmask)


def dequant_nvfp4_slice(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_amax: torch.Tensor,
    denom: float,
    lut: torch.Tensor,
) -> torch.Tensor:
    """Reference PyTorch NVFP4 dequantizer for active expert slice [U, N, K//2]."""
    U, N, half_k = w_packed.shape
    p = w_packed.to(torch.int32)
    nibbles = torch.stack([p & 0xF, (p >> 4) & 0xF], dim=-1).reshape(U, N, half_k * 2)
    vals = lut[nibbles].view(U, N, -1, 16)
    scales = w_scale.to(torch.float32).unsqueeze(-1)
    alpha = (w_amax.float() / denom).view(U, 1, 1)
    return (vals * scales).reshape(U, N, half_k * 2) * alpha


def dequant_mxfp8_slice(w_fp8: torch.Tensor, w_exp: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch MXFP8 dequantizer for active expert slice [U, N, K]."""
    U, N, K = w_fp8.shape
    exp_i32 = w_exp.to(torch.int32)
    scale = torch.where(exp_i32 == 0, 2.0**-127, torch.ldexp(torch.ones_like(exp_i32, dtype=torch.float32), exp_i32 - 127))
    w = w_fp8.to(torch.float32).view(U, N, K // 32, 32) * scale.unsqueeze(-1)
    return w.view(U, N, K)


def _capped_swiglu_bf16(gate_up: torch.Tensor, gammas: torch.Tensor, gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    gate, up = gate_up.float().unflatten(-1, (-1, 2)).unbind(-1)
    sig = torch.sigmoid(gate)
    if gate_cap > 0:
        gate = gate_cap * torch.tanh(gate / gate_cap)
    if up_cap > 0:
        up = up_cap * torch.tanh(up / up_cap)
    return (gate * sig * up * gammas.float().unsqueeze(-1)).to(torch.bfloat16)


def block_attn_res(
    sources: list[torch.Tensor],
    queries: torch.Tensor,
    scale: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Exact unweighted-RMSNorm key/value AttnRes over residual blocks (Inkling2AttnRes)."""
    if queries.ndim == 1:
        queries = queries.unsqueeze(0)
    q_scaled = queries.float() * scale
    stacked = torch.stack(sources, dim=0).float()
    rstd = torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = stacked * rstd
    logits = torch.einsum("ntd,qd->qnt", normed, q_scaled)
    probs = torch.softmax(logits, dim=1)
    merged = torch.einsum("qnt,ntd->qtd", probs, normed)
    return tuple(merged.unbind(0))


class Inkling2Layer(nn.Module):
    def __init__(self, cfg: dict, layer_idx: int, quant_mode: str, device: torch.device):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_local = layer_idx in set(cfg["local_layer_ids"])
        self.H = int(cfg["hidden_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.d_rel = int(cfg["d_rel"])
        self.rel_extent = int(cfg["sliding_window_size"] if self.is_local else cfg["rel_extent"])
        self.window_size = int(cfg["sliding_window_size"])
        self.E = int(cfg["n_routed_experts"])
        self.top_k = int(cfg["num_experts_per_tok"])
        self.inter = int(cfg["intermediate_size"])
        self.route_scale = float(cfg["route_scale"])
        self.eps = float(cfg["rms_norm_eps"])
        self.qk_clip = float(cfg["qk_l2_clip_threshold"])
        self.rel_clip = float(cfg["rel_l2_clip_threshold"])
        self.log_floor = int(cfg["log_scaling_n_floor"])
        self.log_alpha = float(cfg["log_scaling_alpha"])
        self.quant_mode = quant_mode
        self.has_controllers = cfg["loop_config"]["core_start"] <= layer_idx < cfg["loop_config"]["core_end"]
        self.device = device

    def load_weights(self, getter) -> None:
        p = f"model.llm.layers.{self.layer_idx}"
        dev = self.device
        self.wq_du = getter(f"{p}.attn.wq_du.weight").to(dev)
        self.wk_dv = getter(f"{p}.attn.wk_dv.weight").to(dev)
        self.wv_dv = getter(f"{p}.attn.wv_dv.weight").to(dev)
        self.wr_du = getter(f"{p}.attn.wr_du.weight").to(dev)
        self.gate_attn = getter(f"{p}.attn.gate_attn.weight").to(dev)
        self.attn_sink_proj = getter(f"{p}.attn.attn_sink_proj.weight").to(dev)
        self.wo_ud = getter(f"{p}.attn.wo_ud.weight").to(dev)

        self.q_clip_scale = getter(f"{p}.attn.q_l2_clip.scale").to(dev)
        self.rel_clip_scale = getter(f"{p}.attn.rel_l2_clip.scale").to(dev)
        self.rel_proj = getter(f"{p}.attn.rel_logits_proj.proj").to(dev)

        if self.is_local:
            self.attn_norm_w = getter(f"{p}.attn_norm.weight").to(dev)
            self.k_sconv_w = getter(f"{p}.attn.k_sconv.weight").squeeze(1).to(dev)
            self.v_sconv_w = getter(f"{p}.attn.v_sconv.weight").squeeze(1).to(dev)
        else:
            self.q_in_norm_w = getter(f"{p}.q_input_norm.weight").to(dev)
            self.k_in_norm_w = getter(f"{p}.k_input_norm.weight").to(dev)
            self.v_in_norm_w = getter(f"{p}.v_input_norm.weight").to(dev)
            self.k_sconv_static = getter(f"{p}.attn.k_sconv.static_w").to(dev)
            self.k_sconv_proj = getter(f"{p}.attn.k_sconv.weight_proj").to(dev)
            self.v_sconv_static = getter(f"{p}.attn.v_sconv.static_w").to(dev)
            self.v_sconv_proj = getter(f"{p}.attn.v_sconv.weight_proj").to(dev)

        self.attn_sconv_w = getter(f"{p}.attn_sconv.weight").squeeze(1).to(dev)
        self.mlp_norm_w = getter(f"{p}.mlp_norm.weight").to(dev)
        self.mlp_sconv_w = getter(f"{p}.mlp_sconv.weight").squeeze(1).to(dev)
        self.gate_w = getter(f"{p}.mlp.gate.weight").to(dev)
        self.gate_b = getter(f"{p}.mlp.gate.bias").to(dev).float()

        if self.has_controllers:
            mods = ("attn", "k", "v", "mlp")
            self.ctrl_down = torch.stack([getter(f"{p}.controllers.{m}.down_weight") for m in mods]).to(dev)
            self.ctrl_gain = torch.stack([getter(f"{p}.controllers.{m}.gain_weight") for m in mods]).to(dev)
            self.ctrl_forget = torch.stack([getter(f"{p}.controllers.{m}.forget_weight") for m in mods]).to(dev)

        if self.quant_mode == "nvfp4":
            self.w13_w = getter(f"{p}.mlp.experts.w13_weight").to(dev)
            self.w13_sc = getter(f"{p}.mlp.experts.w13_weight_scale").to(dev)
            self.w13_amax = getter(f"{p}.mlp.experts.w13_weight_amax").to(dev)
            self.w13_denom = float(getter(f"{p}.mlp.experts.w13_weight_outer_scale_denominator").item())
            self.w2_w = getter(f"{p}.mlp.experts.w2_weight").to(dev)
            self.w2_sc = getter(f"{p}.mlp.experts.w2_weight_scale").to(dev)
            self.w2_amax = getter(f"{p}.mlp.experts.w2_weight_amax").to(dev)
            self.w2_denom = float(getter(f"{p}.mlp.experts.w2_weight_outer_scale_denominator").item())
        else:
            self.w13_w = getter(f"{p}.mlp.experts.w13_weight").to(dev)
            self.w13_sc = getter(f"{p}.mlp.experts.w13_weight_scale").to(dev)
            self.w2_w = getter(f"{p}.mlp.experts.w2_weight").to(dev)
            self.w2_sc = getter(f"{p}.mlp.experts.w2_weight_scale").to(dev)

    def _sconv_static(self, x: torch.Tensor, w: torch.Tensor, cache: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal static short conv of width 4 with residual (+current) and scale."""
        T, D = x.shape
        W = w.shape[1]
        hist = torch.cat([cache, x], dim=0).float()
        out = x.float()
        for tap in range(W):
            src = hist[tap : tap + T, :]
            out = out + src * w[:, tap].float().unsqueeze(0)
        new_cache = hist[-(W - 1) :, :].to(x.dtype).clone()
        return (out * scale).to(x.dtype), new_cache

    def _sconv_dynamic(
        self, x: torch.Tensor, src_dyn: torch.Tensor, static_w: torch.Tensor, weight_proj: torch.Tensor, cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal dynamic per-KV-head short conv (lags 0..3; scale = (4*2+1)**-0.5 = 1/3)."""
        T, D = x.shape
        W = static_w.shape[0]
        dyn = F.linear(src_dyn.to(weight_proj.dtype), weight_proj).view(T, self.n_kv, W).repeat_interleave(self.head_dim, dim=1).float()
        hist = torch.cat([cache, x], dim=0).float()
        out = x.float()
        for lag in range(W):
            src = hist[(W - 1 - lag) : (W - 1 - lag + T), :]
            w_eff = static_w[lag].float().unsqueeze(0) + dyn[:, :, lag]
            out = out + src * w_eff
        scale = (W * 2 + 1) ** -0.5
        new_cache = hist[-(W - 1) :, :].to(x.dtype).clone()
        return (out * scale).to(x.dtype), new_cache

    def _apply_message_ctrl(self, dests: tuple[torch.Tensor, ...], msgs: tuple[torch.Tensor, ...], side: slice) -> tuple[torch.Tensor, ...]:
        down = self.ctrl_down[side]
        gain = self.ctrl_gain[side]
        forget = self.ctrl_forget[side]
        outs = []
        for idx in range(len(dests)):
            d = dests[idx].float()
            m = msgs[idx].float()
            d_n = d * torch.rsqrt(d.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            m_n = m * torch.rsqrt(m.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            normed = torch.cat([d_n, m_n], dim=-1).to(torch.bfloat16)
            h = F.linear(normed, down[idx])
            g = torch.tanh(F.linear(h, gain[idx]).float())
            f = torch.tanh(F.linear(h, forget[idx]).float())
            outs.append((1.0 - f) * d + g * m)
        return tuple(outs)

    def _moe_forward(
        self,
        h: torch.Tensor,
        lut: torch.Tensor,
        override_ids: torch.Tensor | None = None,
        override_w: torch.Tensor | None = None,
        use_triton_matvec: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T, D = h.shape
        router_logits = F.linear(h, self.gate_w).float()
        if override_ids is None:
            sel = torch.sigmoid(router_logits) + self.gate_b.unsqueeze(0)
            _, top_ids = torch.topk(sel, k=self.top_k, dim=-1, largest=True, sorted=True)
            lp = F.logsigmoid(router_logits.gather(-1, top_ids))
            top_w = torch.softmax(lp, dim=-1) * self.route_scale
        else:
            top_ids, top_w = override_ids, override_w.float()

        if use_triton_matvec and T == 1:
            e_ids = top_ids.view(self.top_k).to(torch.int32).contiguous()
            x_rep = h.expand(self.top_k, D).contiguous()
            gate_up = torch.empty((self.top_k, 2 * self.inter), dtype=torch.bfloat16, device=h.device)
            if self.quant_mode == "nvfp4":
                _nvfp4_matvec_kernel[(self.top_k, triton.cdiv(2 * self.inter, 64))](
                    x_rep, e_ids, self.w13_w, self.w13_sc, self.w13_amax, self.w13_denom, gate_up, 2 * self.inter, D, 64, 128
                )
            else:
                _mxfp8_matvec_kernel[(self.top_k, triton.cdiv(2 * self.inter, 64))](
                    x_rep, e_ids, self.w13_w, self.w13_sc, gate_up, 2 * self.inter, D, 64, 128
                )
            act = _capped_swiglu_bf16(gate_up, top_w.view(self.top_k))
            down = torch.empty((self.top_k, D), dtype=torch.bfloat16, device=h.device)
            if self.quant_mode == "nvfp4":
                _nvfp4_matvec_kernel[(self.top_k, triton.cdiv(D, 64))](
                    act, e_ids, self.w2_w, self.w2_sc, self.w2_amax, self.w2_denom, down, D, self.inter, 64, 128
                )
            else:
                _mxfp8_matvec_kernel[(self.top_k, triton.cdiv(D, 64))](
                    act, e_ids, self.w2_w, self.w2_sc, down, D, self.inter, 64, 128
                )
            return down.sum(dim=0, keepdim=True, dtype=torch.float32).to(torch.bfloat16), top_ids, router_logits

        unique_e, inv = torch.unique(top_ids.reshape(-1), sorted=True, return_inverse=True)
        if self.quant_mode == "nvfp4":
            w13_u = dequant_nvfp4_slice(
                self.w13_w.index_select(0, unique_e),
                self.w13_sc.index_select(0, unique_e),
                self.w13_amax.index_select(0, unique_e),
                self.w13_denom,
                lut,
            ).to(torch.bfloat16)
            w2_u = dequant_nvfp4_slice(
                self.w2_w.index_select(0, unique_e),
                self.w2_sc.index_select(0, unique_e),
                self.w2_amax.index_select(0, unique_e),
                self.w2_denom,
                lut,
            ).to(torch.bfloat16)
        else:
            w13_u = dequant_mxfp8_slice(self.w13_w.index_select(0, unique_e), self.w13_sc.index_select(0, unique_e)).to(torch.bfloat16)
            w2_u = dequant_mxfp8_slice(self.w2_w.index_select(0, unique_e), self.w2_sc.index_select(0, unique_e)).to(torch.bfloat16)

        out = torch.zeros((T, D), dtype=torch.bfloat16, device=h.device)
        inv_2d = inv.view(T, self.top_k)
        for u_idx in range(unique_e.numel()):
            tok_idx, k_pos = torch.where(inv_2d == u_idx)
            inp = h.index_select(0, tok_idx)
            gu = F.linear(inp, w13_u[u_idx])
            act = _capped_swiglu_bf16(gu, top_w[tok_idx, k_pos])
            y = F.linear(act, w2_u[u_idx])
            out.index_add_(0, tok_idx, y)
        return out, top_ids, router_logits


class Inkling2MTPStandalone(nn.Module):
    """Exact standalone loader and predictor for Inkling2ForConditionalGenerationMTP (DSpark)."""

    def __init__(
        self,
        path: Path,
        cfg: dict,
        embed_w: torch.Tensor,
        unembed_w: torch.Tensor,
        vocab_limit: int,
        softcap: float,
        device: torch.device,
        embed_norm_w: torch.Tensor | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.embed_w = embed_w
        self.embed_norm_w = embed_norm_w
        self.unembed_w = unembed_w[:vocab_limit]
        self.softcap = softcap
        self.H = int(cfg["hidden_size"])
        self.n_layers = int(cfg["num_hidden_layers"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.eps = float(cfg["rms_norm_eps"])
        self.block_size = int(cfg["block_size"])
        self.gamma = self.block_size - 1
        self.rank = int(cfg["markov_rank"])
        self.local_layers = set(cfg["local_layer_ids"])
        self.win = int(cfg["sliding_window_size"])
        self.theta = float(cfg["rope_theta"])
        inv = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

        with safe_open(path, framework="pt", device="cpu") as f:
            g = f.get_tensor
            self.fuse_alpha = torch.softmax(g("fuse_weight").float(), dim=-1).to(device)
            self.mask_embed = g("mask_embed").to(device)
            self.norm_w = g("norm.weight").to(device)
            self.dflare_norm_w = g("markov_head.dflare_norm.weight").to(device)
            self.markov_w1 = g("markov_head.markov_w1.weight").to(device)
            self.rnn_proj_w = g("markov_head.rnn_proj.weight").to(device)
            self.rnn_proj_b = g("markov_head.rnn_proj.bias").to(device)
            self.hidden_out_w = g("markov_head.hidden_out.weight").to(device)
            self.hidden_out_b = g("markov_head.hidden_out.bias").to(device)
            self.layers_w = []
            for l in range(self.n_layers):
                p = f"layers.{l}"
                self.layers_w.append(
                    {
                        "dflare_w": g(f"{p}.dflare_norm.weight").to(device),
                        "in_norm": g(f"{p}.input_layernorm.weight").to(device),
                        "post_norm": g(f"{p}.post_attention_layernorm.weight").to(device),
                        "q_proj": g(f"{p}.self_attn.q_proj.weight").to(device),
                        "k_proj": g(f"{p}.self_attn.k_proj.weight").to(device),
                        "v_proj": g(f"{p}.self_attn.v_proj.weight").to(device),
                        "o_proj": g(f"{p}.self_attn.o_proj.weight").to(device),
                        "q_norm": g(f"{p}.self_attn.q_norm.weight").to(device),
                        "k_norm": g(f"{p}.self_attn.k_norm.weight").to(device),
                        "k_proj_ctx": g(f"{p}.self_attn.k_proj_ctx.weight").to(device),
                        "v_proj_ctx": g(f"{p}.self_attn.v_proj_ctx.weight").to(device),
                        "k_norm_ctx": g(f"{p}.self_attn.k_norm_ctx.weight").to(device),
                        "gate": g(f"{p}.mlp.gate_proj.weight").to(device),
                        "up": g(f"{p}.mlp.up_proj.weight").to(device),
                        "down": g(f"{p}.mlp.down_proj.weight").to(device),
                    }
                )

    def _apply_rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        freqs = torch.einsum("d,t->td", self.inv_freq, pos.float())
        emb = torch.cat([freqs, freqs], dim=-1)
        c, s = emb.cos().unsqueeze(1).to(x.dtype), emb.sin().unsqueeze(1).to(x.dtype)
        x1, x2 = x[..., : self.head_dim // 2], x[..., self.head_dim // 2 :]
        return (x * c) + (torch.cat([-x2, x1], dim=-1) * s)

    @torch.no_grad()
    def propose_block(self, ctx_targets: torch.Tensor, ctx_pos: torch.Tensor, anchor_token: int) -> list[int]:
        """Draft gamma=7 candidate tokens following anchor_token given target context [T_ctx, 4, H]."""
        T_ctx = ctx_targets.shape[0]
        last_pos = int(ctx_pos[-1].item())
        blk_pos = torch.arange(last_pos + 1, last_pos + 1 + self.block_size, device=self.device, dtype=torch.long)

        h = self.mask_embed.unsqueeze(0).expand(self.block_size, self.H).clone()
        h0_emb = F.embedding(torch.tensor([anchor_token], device=self.device), self.embed_w)
        h[0] = _rms_norm_bf16(h0_emb, self.embed_norm_w, self.eps)[0] if self.embed_norm_w is not None else h0_emb[0]

        for l_idx, lw in enumerate(self.layers_w):
            alpha_ctx = self.fuse_alpha[l_idx]
            mixed_ctx = torch.einsum("thc,h->tc", ctx_targets.float(), alpha_ctx)
            ctx_normed = _rms_norm_bf16(mixed_ctx, lw["dflare_w"], self.eps)
            k_ctx = F.linear(ctx_normed, lw["k_proj_ctx"]).view(T_ctx, self.n_kv, self.head_dim)
            k_ctx = self._apply_rope(_rms_norm_bf16(k_ctx, lw["k_norm_ctx"], self.eps), ctx_pos)
            v_ctx = F.linear(ctx_normed, lw["v_proj_ctx"]).view(T_ctx, self.n_kv, self.head_dim)

            res = h
            h_in = _rms_norm_bf16(h, lw["in_norm"], self.eps)
            q = self._apply_rope(_rms_norm_bf16(F.linear(h_in, lw["q_proj"]).view(self.block_size, self.n_heads, self.head_dim), lw["q_norm"], self.eps), blk_pos)
            kd = self._apply_rope(_rms_norm_bf16(F.linear(h_in, lw["k_proj"]).view(self.block_size, self.n_kv, self.head_dim), lw["k_norm"], self.eps), blk_pos)
            vd = F.linear(h_in, lw["v_proj"]).view(self.block_size, self.n_kv, self.head_dim)

            k_all = torch.cat([k_ctx, kd], dim=0)
            v_all = torch.cat([v_ctx, vd], dim=0)
            n_rep = self.n_heads // self.n_kv
            k_e = k_all.unsqueeze(2).expand(-1, self.n_kv, n_rep, self.head_dim).reshape(-1, self.n_heads, self.head_dim)
            v_e = v_all.unsqueeze(2).expand(-1, self.n_kv, n_rep, self.head_dim).reshape(-1, self.n_heads, self.head_dim)

            scores = torch.einsum("qhd,khd->hqk", q.float(), k_e.float()) * (self.head_dim ** -0.5)
            if l_idx in self.local_layers:
                all_pos = torch.cat([ctx_pos, blk_pos], dim=0)
                dist = blk_pos.view(-1, 1) - all_pos.view(1, -1)
                scores = scores.masked_fill((dist >= self.win).unsqueeze(0), float("-inf"))
            attn_out = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_e.float()).reshape(self.block_size, -1).to(torch.bfloat16)
            h = res + F.linear(attn_out, lw["o_proj"])

            res2 = h
            h_m = _rms_norm_bf16(h, lw["post_norm"], self.eps)
            h = res2 + F.linear(F.silu(F.linear(h_m, lw["gate"])) * F.linear(h_m, lw["up"]), lw["down"])

        draft_h = _rms_norm_bf16(h, self.norm_w, self.eps)
        f_rnn = _rms_norm_bf16(torch.einsum("hc,h->c", ctx_targets[-1].float(), self.fuse_alpha[-1]).unsqueeze(0), self.dflare_norm_w, self.eps).squeeze(0)
        rnn_s = torch.zeros((self.rank,), dtype=torch.bfloat16, device=self.device)
        prev_tok = anchor_token
        drafted = []
        for s in range(1, self.block_size):
            tok_e = self.markov_w1[prev_tok].to(torch.bfloat16)
            inp = torch.cat([rnn_s, tok_e, draft_h[s], f_rnn], dim=-1)
            proj = F.linear(inp, self.rnn_proj_w, self.rnn_proj_b).float()
            g_r, c_r, o_r = proj.chunk(3, dim=-1)
            g = torch.sigmoid(g_r)
            rnn_s = (g * rnn_s.float() + (1.0 - g) * torch.tanh(c_r)).to(torch.bfloat16)
            latent = torch.tanh(o_r).to(torch.bfloat16)
            step_h = draft_h[s] + F.linear(latent, self.hidden_out_w, self.hidden_out_b)
            logits = self.softcap * torch.tanh(F.linear(step_h, self.unembed_w).float() / self.softcap)
            prev_tok = int(logits.argmax().item())
            drafted.append(prev_tok)
        return drafted


def resolve_model_dir(model_id_or_path: str | Path) -> Path:
    """Resolve a local checkpoint directory or download weights from Hugging Face Hub."""
    p = Path(model_id_or_path)
    if p.exists():
        return p.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(model_id_or_path)))


def render_chat_prompt(tokenizer, user_text: str, effort: float = 0.2) -> list[int]:
    """Render a single-turn user prompt with the official Inkling 2 thinking-effort chat template."""
    msgs = [{"role": "user", "content": user_text.strip()}]
    try:
        ids = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=False,
            reasoning_effort=float(effort),
        )
        return list(ids if isinstance(ids, list) else ids["input_ids"])
    except Exception:
        eff_str = "0" if effort == 0.0 else f"{effort:g}"
        raw = (
            f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"
            f"<|message_user|><|content_text|>{user_text.strip()}<|end_message|>"
        )
        return list(tokenizer.encode(raw, add_special_tokens=False))
