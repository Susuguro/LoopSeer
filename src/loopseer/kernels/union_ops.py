from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_active_experts_kernel(
    TopIds_ptr,
    TopW_ptr,
    UniqueE_ptr,
    SlotW_ptr,
    NumUnique_ptr,
    BLOCK_E: tl.constexpr,
    W_CONST: tl.constexpr,
    TOP_K: tl.constexpr,
    P_PAD: tl.constexpr,
):
    """Compact selected ``[W_CONST, TOP_K]`` expert IDs into ``UniqueE[0:U]`` and ``SlotW[0:U, W_CONST]`` with zero host sync."""
    e_idx = tl.arange(0, BLOCK_E)
    pairs_idx = tl.arange(0, P_PAD)
    mask_p = pairs_idx < (W_CONST * TOP_K)

    ids = tl.load(TopIds_ptr + pairs_idx, mask=mask_p, other=-1).to(tl.int32)
    ws = tl.load(TopW_ptr + pairs_idx, mask=mask_p, other=0.0).to(tl.float32)

    eq = e_idx[:, None] == ids[None, :]
    active = (tl.sum(eq.to(tl.int32), axis=1) > 0).to(tl.int32)
    slot_of_e = tl.cumsum(active, axis=0) - 1
    u_cnt = tl.sum(active, axis=0)
    tl.store(NumUnique_ptr, u_cnt)

    tl.store(UniqueE_ptr + slot_of_e, e_idx, mask=(active == 1))
    tok_ids = pairs_idx // TOP_K
    for w in tl.static_range(W_CONST):
        w_mask = eq & ((tok_ids == w)[None, :] & mask_p[None, :])
        w_sum = tl.sum(tl.where(w_mask, ws[None, :], 0.0), axis=1)
        tl.store(SlotW_ptr + slot_of_e * W_CONST + w, w_sum, mask=(active == 1))


@triton.jit
def _nvfp4_union_w1_kernel(
    X_ptr,
    UniqueE_ptr,
    NumUnique_ptr,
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
    """Single-token NVFP4 GEMV over dynamic active union ``0..NumUnique-1``."""
    slot = tl.program_id(0)
    if slot >= tl.load(NumUnique_ptr):
        return
    pid_n = tl.program_id(1)
    expert_id = tl.load(UniqueE_ptr + slot).to(tl.int64)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    packed_k: tl.constexpr = K // 2
    scale_k: tl.constexpr = K // 16

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x_vec = tl.load(X_ptr + cols).to(tl.float32)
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
def _nvfp4_union_wbatch_kernel(
    X_ptr,
    UniqueE_ptr,
    NumUnique_ptr,
    W_ptr,
    WS_ptr,
    WAmax_ptr,
    Denom_val,
    Out_ptr,
    X_SLOT_STRIDE: tl.constexpr,
    W_CONST: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    W_PAD: tl.constexpr,
):
    """Multi-token batched NVFP4 union TensorCore kernel reading each unique expert once."""
    slot = tl.program_id(0)
    if slot >= tl.load(NumUnique_ptr):
        return
    pid_n = tl.program_id(1)
    expert_id = tl.load(UniqueE_ptr + slot).to(tl.int64)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    w_idx = tl.arange(0, W_PAD)
    w_mask = w_idx < W_CONST
    acc = tl.zeros((BLOCK_N, W_PAD), dtype=tl.float32)
    packed_k: tl.constexpr = K // 2
    scale_k: tl.constexpr = K // 16
    x_base = slot * X_SLOT_STRIDE

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x_kw = tl.load(
            X_ptr + x_base + w_idx[None, :] * K + cols[:, None],
            mask=w_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)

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
        w = tl.reshape(tl.reshape(vals, (BLOCK_N, BLOCK_K // 16, 16)) * sc[:, :, None], (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc += tl.dot(w, x_kw)

    alpha = tl.load(WAmax_ptr + expert_id).to(tl.float32) / Denom_val
    res = (acc * alpha).to(Out_ptr.dtype.element_ty)
    tl.store(
        Out_ptr + slot * W_CONST * N + w_idx[None, :] * N + rows[:, None],
        res,
        mask=rmask[:, None] & w_mask[None, :],
    )


@triton.jit
def _mxfp8_union_w1_kernel(
    X_ptr,
    UniqueE_ptr,
    NumUnique_ptr,
    W_ptr,
    WS_ptr,
    Out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-token MXFP8 GEMV over dynamic active union ``0..NumUnique-1``."""
    slot = tl.program_id(0)
    if slot >= tl.load(NumUnique_ptr):
        return
    pid_n = tl.program_id(1)
    expert_id = tl.load(UniqueE_ptr + slot).to(tl.int64)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    scale_k: tl.constexpr = K // 32

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x_vec = tl.load(X_ptr + cols).to(tl.float32)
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


@triton.jit
def _mxfp8_union_wbatch_kernel(
    X_ptr,
    UniqueE_ptr,
    NumUnique_ptr,
    W_ptr,
    WS_ptr,
    Out_ptr,
    X_SLOT_STRIDE: tl.constexpr,
    W_CONST: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    W_PAD: tl.constexpr,
):
    """Multi-token batched MXFP8 union TensorCore kernel reading each unique expert once."""
    slot = tl.program_id(0)
    if slot >= tl.load(NumUnique_ptr):
        return
    pid_n = tl.program_id(1)
    expert_id = tl.load(UniqueE_ptr + slot).to(tl.int64)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    w_idx = tl.arange(0, W_PAD)
    w_mask = w_idx < W_CONST
    acc = tl.zeros((BLOCK_N, W_PAD), dtype=tl.float32)
    scale_k: tl.constexpr = K // 32
    x_base = slot * X_SLOT_STRIDE

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x_kw = tl.load(
            X_ptr + x_base + w_idx[None, :] * K + cols[:, None],
            mask=w_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)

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
        w = tl.reshape(tl.reshape(w_f8, (BLOCK_N, BLOCK_K // 32, 32)) * sc[:, :, None], (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc += tl.dot(w, x_kw)

    res = acc.to(Out_ptr.dtype.element_ty)
    tl.store(
        Out_ptr + slot * W_CONST * N + w_idx[None, :] * N + rows[:, None],
        res,
        mask=rmask[:, None] & w_mask[None, :],
    )


@triton.jit
def _bf16_union_w1_kernel(
    X_ptr,
    UniqueE_ptr,
    NumUnique_ptr,
    W_ptr,
    Out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-token BF16 GEMV over dynamic active union ``0..NumUnique-1``."""
    slot = tl.program_id(0)
    if slot >= tl.load(NumUnique_ptr):
        return
    pid_n = tl.program_id(1)
    expert_id = tl.load(UniqueE_ptr + slot).to(tl.int64)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        kmask = cols < K
        x_vec = tl.load(X_ptr + cols, mask=kmask, other=0.0).to(tl.float32)
        w = tl.load(
            W_ptr + expert_id * N * K + rows[:, None] * K + cols[None, :],
            mask=rmask[:, None] & kmask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x_vec[None, :], axis=1)

    tl.store(Out_ptr + slot * N + rows, acc.to(Out_ptr.dtype.element_ty), rmask)


@triton.jit
def _bf16_union_wbatch_kernel(
    X_ptr,
    UniqueE_ptr,
    NumUnique_ptr,
    W_ptr,
    Out_ptr,
    X_SLOT_STRIDE: tl.constexpr,
    W_CONST: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    W_PAD: tl.constexpr,
):
    """Multi-token batched BF16 union TensorCore kernel reading each unique expert once."""
    slot = tl.program_id(0)
    if slot >= tl.load(NumUnique_ptr):
        return
    pid_n = tl.program_id(1)
    expert_id = tl.load(UniqueE_ptr + slot).to(tl.int64)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    w_idx = tl.arange(0, W_PAD)
    w_mask = w_idx < W_CONST
    acc = tl.zeros((BLOCK_N, W_PAD), dtype=tl.float32)
    x_base = slot * X_SLOT_STRIDE

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        kmask = cols < K
        x_kw = tl.load(
            X_ptr + x_base + w_idx[None, :] * K + cols[:, None],
            mask=w_mask[None, :] & kmask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w = tl.load(
            W_ptr + expert_id * N * K + rows[:, None] * K + cols[None, :],
            mask=rmask[:, None] & kmask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        acc += tl.dot(w, x_kw)

    res = acc.to(Out_ptr.dtype.element_ty)
    tl.store(
        Out_ptr + slot * W_CONST * N + w_idx[None, :] * N + rows[:, None],
        res,
        mask=rmask[:, None] & w_mask[None, :],
    )


@triton.jit
def _capped_swiglu_slots_kernel(
    GateUp_ptr,
    SlotW_ptr,
    NumUnique_ptr,
    OutAct_ptr,
    W_CONST: tl.constexpr,
    INTER: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Apply SwiGLU + routing slot weight across only ``0..NumUnique-1`` active slots."""
    slot = tl.program_id(0)
    if slot >= tl.load(NumUnique_ptr):
        return
    w = tl.program_id(1)
    pid_i = tl.program_id(2)
    offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    imask = offs < INTER

    gamma = tl.load(SlotW_ptr + slot * W_CONST + w).to(tl.float32)
    base = (slot * W_CONST + w) * (2 * INTER)
    if INTERLEAVED:
        gate = tl.load(GateUp_ptr + base + offs * 2, mask=imask, other=0.0).to(tl.float32)
        up = tl.load(GateUp_ptr + base + offs * 2 + 1, mask=imask, other=0.0).to(tl.float32)
    else:
        gate = tl.load(GateUp_ptr + base + offs, mask=imask, other=0.0).to(tl.float32)
        up = tl.load(GateUp_ptr + base + INTER + offs, mask=imask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(gate)
    if GATE_CAP > 0:
        g_div = tl.minimum(tl.maximum(gate / GATE_CAP, -20.0), 20.0)
        e2 = tl.exp(2.0 * g_div)
        gate = GATE_CAP * ((e2 - 1.0) / (e2 + 1.0))
    if UP_CAP > 0:
        u_div = tl.minimum(tl.maximum(up / UP_CAP, -20.0), 20.0)
        e2u = tl.exp(2.0 * u_div)
        up = UP_CAP * ((e2u - 1.0) / (e2u + 1.0))
    act = (gate * sig * up * gamma).to(OutAct_ptr.dtype.element_ty)
    tl.store(OutAct_ptr + (slot * W_CONST + w) * INTER + offs, act, mask=imask)


@triton.jit
def _reduce_slots_kernel(
    SlotOut_ptr,
    NumUnique_ptr,
    Out_ptr,
    W_CONST: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Deterministically sum ``SlotOut[0:NumUnique, w, :]`` into ``Out[w, :]``."""
    w = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = offs < H
    u_cnt = tl.load(NumUnique_ptr)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for slot in range(u_cnt):
        val = tl.load(SlotOut_ptr + (slot * W_CONST + w) * H + offs, mask=hmask, other=0.0).to(tl.float32)
        acc += val
    tl.store(Out_ptr + w * H + offs, acc.to(Out_ptr.dtype.element_ty), mask=hmask)


def pack_active_experts(
    top_ids: torch.Tensor,
    top_w: torch.Tensor,
    num_experts: int,
    unique_buf: torch.Tensor,
    slot_w_buf: torch.Tensor,
    num_unique_buf: torch.Tensor,
) -> None:
    """Invoke ``_pack_active_experts_kernel`` with zero host sync."""
    W_CONST, TOP_K = int(top_ids.shape[0]), int(top_ids.shape[1])
    block_e = max(8, 1 << (num_experts - 1).bit_length())
    p_pad = max(8, 1 << (W_CONST * TOP_K - 1).bit_length())
    _pack_active_experts_kernel[(1,)](
        top_ids.contiguous(),
        top_w.float().contiguous(),
        unique_buf,
        slot_w_buf,
        num_unique_buf,
        BLOCK_E=block_e,
        W_CONST=W_CONST,
        TOP_K=TOP_K,
        P_PAD=p_pad,
    )


@triton.jit
def _route_and_pack_m1_kernel(
    Logits_ptr,
    Bias_ptr,
    UniqueE_ptr,
    SlotW_ptr,
    NumUnique_ptr,
    LAMBDA_COLD,
    HAS_BIAS: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    ROUTE_SCALE,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    W_CONST: tl.constexpr,
    TOP_K: tl.constexpr,
):
    """Fused 1-CTA M1 hot-expert coalescing and active-union compaction kernel."""
    e = tl.arange(0, BLOCK_E)
    emask = e < E
    lg0 = tl.load(Logits_ptr + e, mask=emask, other=-1e9).to(tl.float32)
    if USE_SIGMOID:
        s0 = tl.sigmoid(lg0)
        if HAS_BIAS:
            s0 = s0 + tl.load(Bias_ptr + e, mask=emask, other=0.0).to(tl.float32)
    else:
        m0 = tl.max(lg0, axis=0)
        ex0 = tl.where(emask, tl.exp(lg0 - m0), 0.0)
        s0 = ex0 / tl.sum(ex0, axis=0)

    hot = tl.zeros((BLOCK_E,), dtype=tl.int32)
    s0_w = tl.where(emask, s0, -1e9)
    for _ in tl.static_range(TOP_K):
        be = tl.argmax(s0_w, axis=0)
        hot = hot | (e == be).to(tl.int32)
        s0_w = tl.where(e == be, -1e9, s0_w)

    if USE_SIGMOID:
        lp0 = tl.where(hot == 1, -tl.log(1.0 + tl.exp(-lg0)), -1e9)
        mx0 = tl.max(lp0, axis=0)
        ew0 = tl.where(hot == 1, tl.exp(lp0 - mx0), 0.0)
        w0_vec = (ew0 / tl.sum(ew0, axis=0)) * ROUTE_SCALE
    else:
        pk0 = tl.where(hot == 1, s0, 0.0)
        w0_vec = pk0 / tl.maximum(tl.sum(pk0, axis=0), 1e-12)

    active = hot
    pen = (1 - hot).to(tl.float32) * LAMBDA_COLD
    for w in tl.static_range(1, W_CONST):
        lgw = tl.load(Logits_ptr + w * E + e, mask=emask, other=-1e9).to(tl.float32)
        if USE_SIGMOID:
            sw = tl.sigmoid(lgw)
            if HAS_BIAS:
                sw = sw + tl.load(Bias_ptr + e, mask=emask, other=0.0).to(tl.float32)
        else:
            mw = tl.max(lgw, axis=0)
            exw = tl.where(emask, tl.exp(lgw - mw), 0.0)
            sw = exw / tl.sum(exw, axis=0)
        sw_adj = tl.where(emask, sw - pen, -1e9)
        for _ in tl.static_range(TOP_K):
            be = tl.argmax(sw_adj, axis=0)
            active = active | (e == be).to(tl.int32)
            sw_adj = tl.where(e == be, -1e9, sw_adj)

    slot_of_e = tl.cumsum(active, axis=0) - 1
    tl.store(NumUnique_ptr, tl.sum(active, axis=0))
    tl.store(UniqueE_ptr + slot_of_e, e, mask=(active == 1))
    tl.store(SlotW_ptr + slot_of_e * W_CONST + 0, w0_vec, mask=(active == 1))

    for w in tl.static_range(1, W_CONST):
        lgw = tl.load(Logits_ptr + w * E + e, mask=emask, other=-1e9).to(tl.float32)
        if USE_SIGMOID:
            sw = tl.sigmoid(lgw)
            if HAS_BIAS:
                sw = sw + tl.load(Bias_ptr + e, mask=emask, other=0.0).to(tl.float32)
        else:
            mw = tl.max(lgw, axis=0)
            exw = tl.where(emask, tl.exp(lgw - mw), 0.0)
            sw = exw / tl.sum(exw, axis=0)
        sw_adj = tl.where(emask, sw - pen, -1e9)
        selw = tl.zeros((BLOCK_E,), dtype=tl.int32)
        for _ in tl.static_range(TOP_K):
            be = tl.argmax(sw_adj, axis=0)
            selw = selw | (e == be).to(tl.int32)
            sw_adj = tl.where(e == be, -1e9, sw_adj)
        if USE_SIGMOID:
            lpw = tl.where(selw == 1, -tl.log(1.0 + tl.exp(-lgw)), -1e9)
            mxw = tl.max(lpw, axis=0)
            eww = tl.where(selw == 1, tl.exp(lpw - mxw), 0.0)
            ww_vec = (eww / tl.sum(eww, axis=0)) * ROUTE_SCALE
        else:
            pkw = tl.where(selw == 1, sw, 0.0)
            ww_vec = pkw / tl.maximum(tl.sum(pkw, axis=0), 1e-12)
        tl.store(SlotW_ptr + slot_of_e * W_CONST + w, ww_vec, mask=(active == 1))


def route_and_pack_m1(
    router_logits: torch.Tensor,
    num_experts: int,
    top_k: int,
    lambda_cold: float,
    unique_buf: torch.Tensor,
    slot_w_buf: torch.Tensor,
    num_unique_buf: torch.Tensor,
    bias: torch.Tensor | None = None,
    use_sigmoid: bool = False,
    route_scale: float = 1.0,
) -> None:
    """Invoke fused 1-CTA ``_route_and_pack_m1_kernel`` with zero extra launch overhead."""
    W_CONST = int(router_logits.shape[0])
    block_e = max(16, 1 << (int(num_experts) - 1).bit_length())
    has_bias = bias is not None
    r_contig = router_logits.contiguous()
    b_ptr = bias.contiguous() if has_bias else r_contig
    _route_and_pack_m1_kernel[(1,)](
        r_contig,
        b_ptr,
        unique_buf,
        slot_w_buf,
        num_unique_buf,
        float(lambda_cold),
        HAS_BIAS=has_bias,
        USE_SIGMOID=use_sigmoid,
        ROUTE_SCALE=float(route_scale),
        E=int(num_experts),
        BLOCK_E=block_e,
        W_CONST=W_CONST,
        TOP_K=int(top_k),
    )
