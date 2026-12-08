from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _fp32_to_order_u64(x):
    bits = x.to(tl.uint32, bitcast=True)
    sign_mask = (bits >> 31) != 0
    ordered = tl.where(sign_mask, bits ^ 0xFFFFFFFF, bits | 0x80000000)
    return ordered.to(tl.uint64)


@triton.jit
def _route_topk8_kernel(
    RawLogits,
    Bias,
    OutIds,
    OutWeights,
    ActiveWPtr,
    route_scale,
    HAS_ACTIVE_W: tl.constexpr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
):
    """Exact sigmoid+bias top-8 with deterministic lowest-index tiebreak + optional active_w mask."""
    tok = tl.program_id(0).to(tl.int64)
    if HAS_ACTIVE_W:
        aw = tl.load(ActiveWPtr).to(tl.int64)
        is_act = (((aw >> tok) & 1) != 0) if (aw >= 65536) else (tok < aw)
        if not is_act:
            for k in tl.static_range(8):
                tl.store(OutIds + tok * 8 + k, E)
                tl.store(OutWeights + tok * 8 + k, 0.0)
            return
    cols = tl.arange(0, E_POW2)
    mask = cols < E
    raw = tl.load(RawLogits + tok * E + cols, mask, other=float("-inf")).to(tl.float32)
    sel = tl.where(
        mask,
        (1.0 / (1.0 + libdevice.exp(-raw))) + tl.load(Bias + cols, mask, other=0.0).to(tl.float32),
        float("-inf"),
    )
    keys = (_fp32_to_order_u64(sel) << 8) | (E_POW2 - 1 - cols).to(tl.uint64)
    picked_raw = tl.zeros((8,), dtype=tl.float32)
    ids_vec = tl.zeros((8,), dtype=tl.int32)
    for k in tl.static_range(8):
        best = tl.max(keys, 0)
        idx = (E_POW2 - 1) - (best & 0xFF).to(tl.int32)
        tl.store(OutIds + tok * 8 + k, idx)
        r_val = tl.sum(tl.where(cols == idx, raw, 0.0), 0)
        lp_k = tl.minimum(r_val, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(r_val)))
        picked_raw = tl.where(tl.arange(0, 8) == k, lp_k, picked_raw)
        ids_vec = tl.where(tl.arange(0, 8) == k, idx, ids_vec)
        keys = tl.where(cols == idx, tl.cast(0, tl.uint64), keys)

    m_lp = tl.max(picked_raw, 0)
    ex = libdevice.exp(picked_raw - m_lp)
    w = (ex / tl.sum(ex, 0)) * route_scale
    tl.store(OutWeights + tok * 8 + tl.arange(0, 8), w)


@triton.jit
def _moe_align_masked_det_kernel(
    TopKIds,
    ActiveWPtr,
    SortedIds,
    ExpertIds,
    NumPadPtr,
    T_CONST: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    N_TILE: tl.constexpr,
    BS: tl.constexpr,
    MAX_PAD: tl.constexpr,
    HAS_ACTIVE_W: tl.constexpr,
):
    """Zero-loop vectorized masked block alignment (<2 us) for T <= 16, E <= 128."""
    numel = T_CONST * TOPK
    for off in tl.static_range(0, MAX_PAD, 128):
        idx = off + tl.arange(0, 128)
        tl.store(SortedIds + idx, numel, mask=idx < MAX_PAD)

    aw = tl.load(ActiveWPtr).to(tl.int32) if HAS_ACTIVE_W else T_CONST
    offs = tl.arange(0, N_TILE)
    e_cols = tl.arange(0, E_POW2)
    tok_idx = offs // TOPK
    aw_lim = tl.maximum(1, tl.minimum(T_CONST, aw))
    tok_ok = tl.where(aw >= 65536, ((aw >> tok_idx) & 1) != 0, tok_idx < aw_lim)
    act_mask = (offs < (T_CONST * TOPK)) & tok_ok
    e_mask = e_cols < E
    eids = tl.load(TopKIds + offs, mask=act_mask, other=-1).to(tl.int32)

    match = (eids[:, None] == e_cols[None, :]) & act_mask[:, None] & e_mask[None, :]
    cnts = tl.sum(match.to(tl.int32), axis=0)
    pad_cnts = ((cnts + BS - 1) // BS) * BS
    cum_pad = tl.cumsum(pad_cnts, axis=0)
    starts = cum_pad - pad_cnts
    total_pad = tl.sum(tl.where(e_cols == (E - 1), cum_pad, 0), 0)
    tl.store(NumPadPtr, total_pad)

    ranks = tl.cumsum(match.to(tl.int32), axis=0) - 1
    item_slot = tl.sum(tl.where(match, starts[None, :] + ranks, 0), axis=1)
    tl.store(SortedIds + item_slot, offs, mask=act_mask)

    n_blks = total_pad // BS
    max_blks: tl.constexpr = MAX_PAD // BS
    for off_b in tl.static_range(0, max_blks, 128):
        b_offs = off_b + tl.arange(0, 128)
        b_mask = b_offs < max_blks
        pos_b = b_offs * BS
        eid_b = tl.sum((e_mask[None, :] & (cum_pad[None, :] <= pos_b[:, None])).to(tl.int32), axis=1)
        eid_b = tl.where(b_offs < n_blks, eid_b, 0)
        tl.store(ExpertIds + b_offs, eid_b, mask=b_mask)


def _moe_align_masked_det(
    ids_v: torch.Tensor,
    num_experts: int,
    bs: int,
    s_ids: torch.Tensor,
    e_ids: torch.Tensor,
    num_pad: torch.Tensor,
    active_w_ptr: torch.Tensor | None,
    T: int,
    tk: int,
    max_pad: int,
) -> None:
    _moe_align_masked_det_kernel[(1,)](
        ids_v,
        active_w_ptr if active_w_ptr is not None else num_pad,
        s_ids,
        e_ids,
        num_pad,
        T_CONST=int(T),
        TOPK=int(tk),
        E=int(num_experts),
        E_POW2=triton.next_power_of_2(int(num_experts)),
        N_TILE=triton.next_power_of_2(max(16, int(T) * int(tk))),
        BS=int(bs),
        MAX_PAD=int(max_pad),
        HAS_ACTIVE_W=(active_w_ptr is not None),
        num_warps=8,
        enable_fp_fusion=False,
    )


@triton.jit
def _route_topk8_m1_kernel(
    RawLogits,
    Bias,
    ExtraBias,
    OutIds,
    OutWeights,
    route_scale,
    lambda_cold,
    HAS_EXTRA_BIAS: tl.constexpr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
):
    """Single-launch deterministic M1/Anti-M1 top-8 router: row 0 exact, rows > 0 coalesce onto row 0 hot-set."""
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, E_POW2)
    mask = cols < E
    bias = tl.load(Bias + cols, mask, other=0.0).to(tl.float32)
    if HAS_EXTRA_BIAS:
        bias = bias + tl.load(ExtraBias + cols, mask, other=0.0).to(tl.float32)

    raw0 = tl.load(RawLogits + cols, mask, other=float("-inf")).to(tl.float32)
    sel0 = tl.where(mask, (1.0 / (1.0 + libdevice.exp(-raw0))) + bias, float("-inf"))
    keys0 = (_fp32_to_order_u64(sel0) << 8) | (E_POW2 - 1 - cols).to(tl.uint64)

    hot_mask = tl.zeros((E_POW2,), dtype=tl.int32)
    picked_raw = tl.zeros((8,), dtype=tl.float32)
    for k in tl.static_range(8):
        best0 = tl.max(keys0, 0)
        idx0 = (E_POW2 - 1) - (best0 & 0xFF).to(tl.int32)
        hot_mask = hot_mask | (cols == idx0).to(tl.int32)
        if tok == 0:
            tl.store(OutIds + k, idx0)
            r0 = tl.sum(tl.where(cols == idx0, raw0, 0.0), 0)
            lp0 = tl.minimum(r0, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(r0)))
            picked_raw = tl.where(tl.arange(0, 8) == k, lp0, picked_raw)
        keys0 = tl.where(cols == idx0, tl.cast(0, tl.uint64), keys0)

    if tok > 0:
        raw = tl.load(RawLogits + tok * E + cols, mask, other=float("-inf")).to(tl.float32)
        pen = tl.where(hot_mask == 1, 0.0, lambda_cold)
        sel = tl.where(mask, (1.0 / (1.0 + libdevice.exp(-raw))) + bias - pen, float("-inf"))
        keys = (_fp32_to_order_u64(sel) << 8) | (E_POW2 - 1 - cols).to(tl.uint64)
        for k in tl.static_range(8):
            best = tl.max(keys, 0)
            idx = (E_POW2 - 1) - (best & 0xFF).to(tl.int32)
            tl.store(OutIds + tok * 8 + k, idx)
            rk = tl.sum(tl.where(cols == idx, raw, 0.0), 0)
            lpk = tl.minimum(rk, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(rk)))
            picked_raw = tl.where(tl.arange(0, 8) == k, lpk, picked_raw)
            keys = tl.where(cols == idx, tl.cast(0, tl.uint64), keys)

    m_lp = tl.max(picked_raw, 0)
    ex = libdevice.exp(picked_raw - m_lp)
    w = (ex / tl.sum(ex, 0)) * route_scale
    tl.store(OutWeights + tok * 8 + tl.arange(0, 8), w)


@triton.jit
def _scaled_capped_swiglu_kernel(
    C1,
    TopKIds,
    TopKW,
    W13Outer,
    C2,
    ActiveWPtr,
    TOPK: tl.constexpr,
    HAS_ACTIVE_W: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_OUTER: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_ACTIVE_W:
        aw = tl.load(ActiveWPtr).to(tl.int64)
        tok = row // TOPK
        is_act = (((aw >> tok) & 1) != 0) if (aw >= 65536) else (tok < aw)
        if not is_act:
            return
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < N

    gate = tl.load(C1 + row * (2 * N) + 2 * col, mask, other=0.0).to(tl.float32)
    up = tl.load(C1 + row * (2 * N) + 2 * col + 1, mask, other=0.0).to(tl.float32)
    if HAS_OUTER:
        e = tl.load(TopKIds + row).to(tl.int64)
        sc = tl.load(W13Outer + e).to(tl.float32)
        gate = (gate * sc).to(tl.bfloat16).to(tl.float32)
        up = (up * sc).to(tl.bfloat16).to(tl.float32)

    sig = 1.0 / (1.0 + libdevice.exp(-gate))
    gate_c = GATE_CAP * libdevice.tanh(gate / GATE_CAP)
    up_c = UP_CAP * libdevice.tanh(up / UP_CAP)
    gamma = tl.load(TopKW + row).to(tl.float32)
    y = (gate_c * sig * up_c * gamma).to(tl.bfloat16)
    tl.store(C2 + row * N + col, y, mask)


@triton.jit
def _reduce_w2_sconv_epilogue_le8_kernel(
    C3,
    TopKIds,
    W2Outer,
    Hist,
    W,
    BasePosPtr,
    Partial,
    AttnOut,
    Out,
    ActiveWPtr,
    TreeLags,
    HAS_ACTIVE_W: tl.constexpr,
    HAS_TREE: tl.constexpr,
    stride_p,
    stride_a,
    stride_o,
    T_CONST: tl.constexpr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_OUTER: tl.constexpr,
    EPILOGUE_MODE: tl.constexpr,
):
    """Fused T<=16 reduce over top-k slots + NVFP4 outer scale + sequential/tree sconv + AttnRes partial."""
    col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H
    bp = tl.load(BasePosPtr).to(tl.int64)
    aw = tl.load(ActiveWPtr).to(tl.int32) if HAS_ACTIVE_W else T_CONST

    w0 = tl.load(W + col * 4 + 0, mask, other=0.0).to(tl.float32)
    w1 = tl.load(W + col * 4 + 1, mask, other=0.0).to(tl.float32)
    w2 = tl.load(W + col * 4 + 2, mask, other=0.0).to(tl.float32)
    w3 = tl.load(W + col * 4 + 3, mask, other=0.0).to(tl.float32)

    if not HAS_TREE:
        h0 = tl.load(Hist + (1 + bp) * H + col, mask, other=0.0).to(tl.float32)
        h1 = tl.load(Hist + (2 + bp) * H + col, mask, other=0.0).to(tl.float32)
        h2 = tl.load(Hist + (3 + bp) * H + col, mask, other=0.0).to(tl.float32)
        for t in tl.static_range(T_CONST):
            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            t_act = (((aw >> t) & 1) != 0) if (aw >= 65536) else (t < aw)
            if t_act:
                for k in tl.static_range(TOPK):
                    row = t * TOPK + k
                    x = tl.load(C3 + row * H + col, mask, other=0.0).to(tl.float32)
                    if HAS_OUTER:
                        e = tl.load(TopKIds + row).to(tl.int64)
                        sc = tl.load(W2Outer + e).to(tl.float32)
                        x = (x * sc).to(tl.bfloat16).to(tl.float32)
                    acc += x
            mlp_raw = acc.to(tl.bfloat16)
            tl.store(Hist + (4 + bp + t) * H + col, mlp_raw, mask)
            t3 = mlp_raw.to(tl.float32)
            conv_out = ((t3 + h0 * w0 + h1 * w1 + h2 * w2 + t3 * w3) * (5.0 ** -0.5)).to(tl.bfloat16)
            h0 = h1
            h1 = h2
            h2 = t3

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
                y = tl.load(AttnOut + t * stride_a + col, mask, other=0.0).to(tl.float32) + conv_out.to(tl.float32)
                tl.store(Out + t * stride_o + col, y.to(Out.dtype.element_ty), mask)
        return

    for t in tl.static_range(T_CONST):
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        t_act = (((aw >> t) & 1) != 0) if (aw >= 65536) else (t < aw)
        if t_act:
            for k in tl.static_range(TOPK):
                row = t * TOPK + k
                x = tl.load(C3 + row * H + col, mask, other=0.0).to(tl.float32)
                if HAS_OUTER:
                    e = tl.load(TopKIds + row).to(tl.int64)
                    sc = tl.load(W2Outer + e).to(tl.float32)
                    x = (x * sc).to(tl.bfloat16).to(tl.float32)
                acc += x
        tl.store(Hist + (4 + bp + t) * H + col, acc.to(tl.bfloat16), mask)
    for t in tl.static_range(T_CONST):
        t_act = (((aw >> t) & 1) != 0) if (aw >= 65536) else (t < aw)
        if t_act:
            s0 = tl.load(Hist + (4 + bp + t) * H + col, mask, other=0.0).to(tl.float32)
            s3_idx = tl.load(TreeLags + t * 4 + 3).to(tl.int64)
            s2_idx = tl.load(TreeLags + t * 4 + 2).to(tl.int64)
            s1_idx = tl.load(TreeLags + t * 4 + 1).to(tl.int64)
            h0_t = tl.load(Hist + (4 + bp + s3_idx) * H + col, mask, other=0.0).to(tl.float32)
            h1_t = tl.load(Hist + (4 + bp + s2_idx) * H + col, mask, other=0.0).to(tl.float32)
            h2_t = tl.load(Hist + (4 + bp + s1_idx) * H + col, mask, other=0.0).to(tl.float32)
            conv_out = ((s0 + h0_t * w0 + h1_t * w1 + h2_t * w2 + s0 * w3) * (5.0 ** -0.5)).to(tl.bfloat16)
        else:
            conv_out = tl.zeros((BLOCK,), dtype=tl.bfloat16)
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
            y = tl.load(AttnOut + t * stride_a + col, mask, other=0.0).to(tl.float32) + conv_out.to(tl.float32)
            tl.store(Out + t * stride_o + col, y.to(Out.dtype.element_ty), mask)


@triton.jit
def _reduce_w2_rows_kernel(
    C3,
    TopKIds,
    W2Outer,
    Out,
    ActiveWPtr,
    HAS_ACTIVE_W: tl.constexpr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_OUTER: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    is_active = True
    if HAS_ACTIVE_W:
        aw = tl.load(ActiveWPtr).to(tl.int64)
        is_active = (((aw >> tok) & 1) != 0) if (aw >= 65536) else (tok < aw)
    if is_active:
        for k in tl.static_range(TOPK):
            row = tok * TOPK + k
            x = tl.load(C3 + row * H + col, mask, other=0.0).to(tl.float32)
            if HAS_OUTER:
                e = tl.load(TopKIds + row).to(tl.int64)
                sc = tl.load(W2Outer + e).to(tl.float32)
                x = (x * sc).to(tl.bfloat16).to(tl.float32)
            acc += x
    tl.store(Out + tok * H + col, acc.to(Out.dtype.element_ty), mask)
