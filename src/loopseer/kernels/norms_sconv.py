from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _rms_norm_kernel(
    X,
    W,
    Out,
    stride_x,
    stride_o,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(X + row * stride_x + cols, mask, other=0.0).to(tl.float32)
    rstd = libdevice.rsqrt(tl.sum(x * x, 0) / D + eps)
    y = x * rstd
    if HAS_W:
        w = tl.load(W + cols, mask, other=1.0)
        y = y.to(w.dtype).to(tl.float32) * w.to(tl.float32)
    tl.store(Out + row * stride_o + cols, y.to(Out.dtype.element_ty), mask)


def rms_norm_bf16_triton(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact RMSNorm matching ``probe_inkling._rms_norm_bf16`` over last dim."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    T, D = x2d.shape
    if out is None:
        out = torch.empty_like(x, dtype=torch.bfloat16)
    out2d = out.reshape(T, D)
    BLOCK = triton.next_power_of_2(D)
    _rms_norm_kernel[(T,)](
        x2d,
        weight if weight is not None else x2d,
        out2d,
        x2d.stride(0),
        out2d.stride(0),
        eps,
        D=D,
        BLOCK=BLOCK,
        HAS_W=(weight is not None),
        num_warps=4 if D <= 256 else 8,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _block_attn_res_fused_kernel(
    Blocks,
    Partial,
    Addend,
    Queries,
    NormW,
    Out,
    stride_b_blk,
    stride_b_tok,
    stride_p,
    stride_a,
    stride_q,
    stride_o_q,
    stride_o_tok,
    eps,
    N_BLK: tl.constexpr,
    HAS_ADD: tl.constexpr,
    HAS_NORM: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact unweighted-RMSNorm AttnRes across [Blocks[:N_BLK], Partial (+ Addend)] -> optional RMSNorm."""
    tok = tl.program_id(0).to(tl.int64)
    q_idx = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    q_vec = tl.load(Queries + q_idx * stride_q + cols, mask, other=0.0).to(tl.float32)

    m_val = float("-inf")
    sum_exp = 0.0
    acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for i in range(N_BLK + 1):
        if i < N_BLK:
            src = tl.load(
                Blocks + i * stride_b_blk + tok * stride_b_tok + cols, mask, other=0.0
            ).to(tl.float32)
        else:
            src = tl.load(Partial + tok * stride_p + cols, mask, other=0.0).to(tl.float32)
            if HAS_ADD:
                src = src + tl.load(Addend + tok * stride_a + cols, mask, other=0.0).to(tl.float32)
        rstd = libdevice.rsqrt(tl.sum(src * src, 0) / D + eps)
        normed = src * rstd
        logit = tl.sum(normed * q_vec, 0)
        m_new = tl.maximum(m_val, logit)
        alpha = tl.where(i == 0, 0.0, libdevice.exp(m_val - m_new))
        p = libdevice.exp(logit - m_new)
        sum_exp = sum_exp * alpha + p
        acc = acc * alpha + p * normed
        m_val = m_new

    merged = acc / sum_exp
    if HAS_NORM:
        rstd_out = libdevice.rsqrt(tl.sum(merged * merged, 0) / D + eps)
        nw = tl.load(NormW + cols, mask, other=1.0)
        merged = (merged * rstd_out).to(nw.dtype).to(tl.float32) * nw.to(tl.float32)

    tl.store(
        Out + q_idx * stride_o_q + tok * stride_o_tok + cols,
        merged.to(Out.dtype.element_ty),
        mask,
    )


def block_attn_res_triton(
    blocks_buf: torch.Tensor,
    n_blocks: int,
    partial: torch.Tensor,
    q_scaled: torch.Tensor,
    eps: float = 1e-6,
    addend: torch.Tensor | None = None,
    norm_w: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact Block AttnRes over ``blocks_buf[:n_blocks, :T, H]`` + ``partial`` (+ optional ``addend``).

    Returns ``[N_Q, T, H]`` BF16 (or ``[T, H]`` when ``q_scaled.ndim == 1`` and ``out`` is 2D).
    """
    T, D = partial.shape
    q2d = q_scaled.unsqueeze(0) if q_scaled.ndim == 1 else q_scaled
    nq = q2d.shape[0]
    if out is None:
        shape = (T, D) if q_scaled.ndim == 1 else (nq, T, D)
        out = torch.empty(shape, dtype=torch.bfloat16, device=partial.device)
    out3d = out.unsqueeze(0) if out.ndim == 2 else out
    _block_attn_res_fused_kernel[(T, nq)](
        blocks_buf,
        partial,
        addend if addend is not None else partial,
        q2d,
        norm_w if norm_w is not None else partial,
        out3d,
        blocks_buf.stride(0),
        blocks_buf.stride(1),
        partial.stride(0),
        addend.stride(0) if addend is not None else 0,
        q2d.stride(0),
        out3d.stride(0),
        out3d.stride(1),
        eps,
        N_BLK=n_blocks,
        HAS_ADD=(addend is not None),
        HAS_NORM=(norm_w is not None),
        D=D,
        BLOCK=triton.next_power_of_2(D),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _ctrl_norm_pack_kernel(
    Dests,
    Msgs,
    Normed,
    T,
    eps,
    HAS_ADD: tl.constexpr,
    NUM: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Normalize NUM pairs (dest[m, t], msg[m, t]) and pack as [m, t, 2*D] BF16 for strided bmm."""
    t = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    d = tl.load(Dests + (m * T + t) * D + cols, mask, other=0.0).to(tl.float32)
    ms = tl.load(Msgs + (m * T + t) * D + cols, mask, other=0.0).to(tl.float32)
    d_n = d * libdevice.rsqrt(tl.sum(d * d, 0) / D + eps)
    m_n = ms * libdevice.rsqrt(tl.sum(ms * ms, 0) / D + eps)
    base = (m * T + t) * (2 * D)
    tl.store(Normed + base + cols, d_n.to(tl.bfloat16), mask)
    tl.store(Normed + base + D + cols, m_n.to(tl.bfloat16), mask)


@triton.jit
def _ctrl_mix_rmsnorm_kernel(
    Dests,
    Msgs,
    GainForget,
    NormWeights,
    Out,
    T,
    eps,
    APPLY_NORM: tl.constexpr,
    SAME_NORM: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Apply (1 - tanh(f)) * dest + tanh(g) * msg, plus RMSNorm(norm_w[m]) for all m simultaneously."""
    t = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    off = (m * T + t) * D + cols
    d = tl.load(Dests + off, mask, other=0.0).to(tl.float32)
    ms = tl.load(Msgs + off, mask, other=0.0).to(tl.float32)
    gf_base = (m * T + t) * (2 * D)
    g = libdevice.tanh(tl.load(GainForget + gf_base + cols, mask, other=0.0).to(tl.float32))
    f = libdevice.tanh(tl.load(GainForget + gf_base + D + cols, mask, other=0.0).to(tl.float32))
    y = (1.0 - f) * d + g * ms
    if APPLY_NORM:
        rstd = libdevice.rsqrt(tl.sum(y * y, 0) / D + eps)
        w_row = 0 if SAME_NORM else m
        nw = tl.load(NormWeights + w_row * D + cols, mask, other=1.0)
        y = (y * rstd).to(nw.dtype).to(tl.float32) * nw.to(tl.float32)
    tl.store(Out + off, y.to(Out.dtype.element_ty), mask)


def apply_msg_ctrl_fused(
    dests: torch.Tensor,
    msgs: torch.Tensor,
    ctrl_down: torch.Tensor,
    ctrl_gain_forget: torch.Tensor,
    norm_weights: torch.Tensor | None,
    eps: float = 1e-6,
    same_norm: bool = False,
) -> torch.Tensor:
    """Fused cross-pass message controller over ``dests [M, T, H]``, ``msgs [M, T, H]``.

    ``ctrl_down``: ``[M, R, 2*H]``, ``ctrl_gain_forget``: ``[M, 2*H, R]`` (gain stacked atop forget).
    """
    M, T, H = dests.shape
    normed = torch.empty((M, T, 2 * H), dtype=torch.bfloat16, device=dests.device)
    _ctrl_norm_pack_kernel[(T, M)](
        dests,
        msgs,
        normed,
        T,
        eps,
        HAS_ADD=False,
        NUM=M,
        D=H,
        BLOCK=triton.next_power_of_2(H),
        num_warps=8,
        enable_fp_fusion=False,
    )
    h_ctrl = torch.bmm(normed, ctrl_down.transpose(1, 2))
    gf = torch.bmm(h_ctrl, ctrl_gain_forget.transpose(1, 2))
    out = torch.empty((M, T, H), dtype=torch.bfloat16, device=dests.device)
    _ctrl_mix_rmsnorm_kernel[(T, M)](
        dests,
        msgs,
        gf,
        norm_weights if norm_weights is not None else dests,
        out,
        T,
        eps,
        APPLY_NORM=(norm_weights is not None),
        SAME_NORM=same_norm,
        D=H,
        BLOCK=triton.next_power_of_2(H),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _sconv_static_ring_kernel(
    X,
    Hist,
    W,
    BasePosPtr,
    Partial,
    AttnOut,
    Out,
    TreeLags,
    stride_x,
    stride_h,
    stride_w,
    stride_p,
    stride_a,
    stride_o,
    scale,
    T,
    HAS_TREE: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPILOGUE_MODE: tl.constexpr,
):
    """Race-free causal width-4 static sconv + optional TreeLags & AttnRes boundary epilogue."""
    t = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    bp = tl.load(BasePosPtr).to(tl.int64)

    x_cur = tl.load(X + t * stride_x + col, mask, other=0.0)
    acc = x_cur.to(tl.float32)

    for tap in tl.static_range(4):
        lag = 3 - tap
        if lag == 0:
            val = x_cur.to(tl.float32)
        elif HAS_TREE:
            slot = tl.load(TreeLags + t * 4 + lag).to(tl.int64)
            x_val = tl.load(X + tl.maximum(slot, 0) * stride_x + col, mask & (slot >= 0), other=0.0).to(tl.float32)
            h_val = tl.load(Hist + (4 + bp + slot) * stride_h + col, mask & (slot < 0), other=0.0).to(tl.float32)
            val = tl.where(slot >= 0, x_val, h_val)
        else:
            src_t = t - lag
            if src_t >= 0:
                val = tl.load(X + src_t * stride_x + col, mask, other=0.0).to(tl.float32)
            else:
                val = tl.load(Hist + (4 + bp + src_t) * stride_h + col, mask, other=0.0).to(tl.float32)
        wt = tl.load(W + col * stride_w + tap, mask, other=0.0).to(tl.float32)
        acc += val * wt

    tl.store(Hist + (4 + bp + t) * stride_h + col, x_cur, mask)
    conv_out = (acc * scale).to(Out.dtype.element_ty)

    if EPILOGUE_MODE == 0:
        tl.store(Out + t * stride_o + col, conv_out, mask)
    elif EPILOGUE_MODE == 1:
        y = (
            tl.load(Partial + t * stride_p + col, mask, other=0.0).to(tl.float32)
            + tl.load(AttnOut + t * stride_a + col, mask, other=0.0).to(tl.float32)
            + conv_out.to(tl.float32)
        )
        tl.store(Out + t * stride_o + col, y.to(Out.dtype.element_ty), mask)
    else:
        y = (
            tl.load(AttnOut + t * stride_a + col, mask, other=0.0).to(tl.float32)
            + conv_out.to(tl.float32)
        )
        tl.store(Out + t * stride_o + col, y.to(Out.dtype.element_ty), mask)


def sconv_static_ring_triton(
    hist_buf: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    scale: float,
    base_pos_t: torch.Tensor,
    out: torch.Tensor | None = None,
    tree_lags: torch.Tensor | None = None,
) -> torch.Tensor:
    T, D = x.shape
    if out is None:
        out = torch.empty_like(x)
    BLOCK = 256 if D >= 256 else D
    has_tree = tree_lags is not None
    _sconv_static_ring_kernel[(T, triton.cdiv(D, BLOCK))](
        x,
        hist_buf,
        w,
        base_pos_t,
        x,
        x,
        out,
        tree_lags if has_tree else base_pos_t,
        x.stride(0),
        hist_buf.stride(0),
        w.stride(0),
        0,
        0,
        out.stride(0),
        scale,
        T,
        HAS_TREE=has_tree,
        D=D,
        BLOCK=BLOCK,
        EPILOGUE_MODE=0,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def sconv_static_ring_epilogue_triton(
    hist_buf: torch.Tensor,
    mlp_out: torch.Tensor,
    w: torch.Tensor,
    base_pos_t: torch.Tensor,
    attn_out: torch.Tensor,
    partial: torch.Tensor,
    boundary: bool,
    out: torch.Tensor | None = None,
    tree_lags: torch.Tensor | None = None,
) -> torch.Tensor:
    T, D = mlp_out.shape
    if out is None:
        out = torch.empty_like(mlp_out)
    BLOCK = 256
    has_tree = tree_lags is not None
    _sconv_static_ring_kernel[(T, triton.cdiv(D, BLOCK))](
        mlp_out,
        hist_buf,
        w,
        base_pos_t,
        partial,
        attn_out,
        out,
        tree_lags if has_tree else base_pos_t,
        mlp_out.stride(0),
        hist_buf.stride(0),
        w.stride(0),
        partial.stride(0),
        attn_out.stride(0),
        out.stride(0),
        5.0 ** -0.5,
        T,
        HAS_TREE=has_tree,
        D=D,
        BLOCK=BLOCK,
        EPILOGUE_MODE=2 if boundary else 1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
