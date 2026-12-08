from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

DECODE_SPLITS = 16


@triton.jit
def _attn_prologue_merged_kernel(
    QRaw,
    KRaw,
    VRaw,
    RRaw,
    KDyn,
    VDyn,
    QScale,
    RScale,
    RelProj,
    KConvW,
    VConvW,
    KSHist,
    VSHist,
    KCache,
    VCache,
    QOut,
    RelOut,
    BasePosPtr,
    TreeDepth,
    TreeLags,
    stride_qr,
    stride_kr,
    stride_vr,
    stride_rr,
    stride_kd,
    stride_vd,
    stride_ks,
    stride_vs,
    stride_kc,
    stride_vc,
    stride_ro0,
    stride_ro1,
    qk_clip,
    rel_clip,
    eps,
    log_floor,
    log_alpha,
    T_ACTUAL,
    T_MAX: tl.constexpr,
    H_Q: tl.constexpr,
    H_Q_P: tl.constexpr,
    H_KV: tl.constexpr,
    HD: tl.constexpr,
    D_REL: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    IS_LOCAL: tl.constexpr,
    HAS_TREE: tl.constexpr,
):
    """Single-launch prologue for T <= 16 (with optional TreeDepth + TreeLags)."""
    pid = tl.program_id(0)
    bp = tl.load(BasePosPtr).to(tl.int64)

    if pid < H_KV:
        hk = pid
        cols = tl.arange(0, HD)
        h_off = hk * HD + cols
        for t in range(T_ACTUAL):
            xk = tl.load(KRaw + t * stride_kr + h_off).to(tl.bfloat16)
            tl.store(KSHist + (4 + bp + t) * stride_ks + h_off, xk)
        tl.debug_barrier()
        scale_c = (5.0 ** -0.5) if IS_LOCAL else (9.0 ** -0.5)
        for t in range(T_ACTUAL):
            x_cur = tl.load(KSHist + (4 + bp + t) * stride_ks + h_off).to(tl.float32)
            acc = x_cur
            for idx in tl.static_range(4):
                if IS_LOCAL:
                    lag = 3 - idx
                    slot = (tl.load(TreeLags + t * 4 + lag).to(tl.int64)) if HAS_TREE else (t - lag)
                    val = tl.load(KSHist + (4 + bp + slot) * stride_ks + h_off).to(tl.float32)
                    wt = tl.load(KConvW + h_off * 4 + idx).to(tl.float32)
                else:
                    lag = idx
                    slot = (tl.load(TreeLags + t * 4 + lag).to(tl.int64)) if HAS_TREE else (t - lag)
                    val = tl.load(KSHist + (4 + bp + slot) * stride_ks + h_off).to(tl.float32)
                    dyn_w = tl.load(KDyn + t * stride_kd + hk * 4 + lag).to(tl.float32)
                    wt = tl.load(KConvW + lag * (H_KV * HD) + h_off).to(tl.float32) + dyn_w
                acc += val * wt
            k_conv = (acc * scale_c).to(tl.bfloat16).to(tl.float32)
            norm = tl.sqrt(tl.sum(k_conv * k_conv, 0))
            coeff = tl.minimum(qk_clip / (1e-6 + norm), 1.0)
            y = (k_conv * coeff).to(KCache.dtype.element_ty)
            tl.store(KCache + (bp + t) * stride_kc + hk * HD + cols, y)
        return

    pid2 = pid - H_KV
    if pid2 < H_KV:
        hk = pid2
        cols = tl.arange(0, HD)
        h_off = hk * HD + cols
        for t in range(T_ACTUAL):
            xv = tl.load(VRaw + t * stride_vr + h_off).to(tl.bfloat16)
            tl.store(VSHist + (4 + bp + t) * stride_vs + h_off, xv)
        tl.debug_barrier()
        scale_c = (5.0 ** -0.5) if IS_LOCAL else (9.0 ** -0.5)
        for t in range(T_ACTUAL):
            x_cur = tl.load(VSHist + (4 + bp + t) * stride_vs + h_off).to(tl.float32)
            acc = x_cur
            for idx in tl.static_range(4):
                if IS_LOCAL:
                    lag = 3 - idx
                    slot = (tl.load(TreeLags + t * 4 + lag).to(tl.int64)) if HAS_TREE else (t - lag)
                    val = tl.load(VSHist + (4 + bp + slot) * stride_vs + h_off).to(tl.float32)
                    wt = tl.load(VConvW + h_off * 4 + idx).to(tl.float32)
                else:
                    lag = idx
                    slot = (tl.load(TreeLags + t * 4 + lag).to(tl.int64)) if HAS_TREE else (t - lag)
                    val = tl.load(VSHist + (4 + bp + slot) * stride_vs + h_off).to(tl.float32)
                    dyn_w = tl.load(VDyn + t * stride_vd + hk * 4 + lag).to(tl.float32)
                    wt = tl.load(VConvW + lag * (H_KV * HD) + h_off).to(tl.float32) + dyn_w
                acc += val * wt
            v_conv = (acc * scale_c).to(tl.bfloat16).to(tl.float32)
            rstd = libdevice.rsqrt(tl.sum(v_conv * v_conv, 0) / HD + eps)
            y = (v_conv * rstd).to(VCache.dtype.element_ty)
            tl.store(VCache + (bp + t) * stride_vc + hk * HD + cols, y)
        return

    pid3 = pid2 - H_KV
    if pid3 < T_ACTUAL:
        t = pid3
        heads = tl.arange(0, H_Q_P)
        cols = tl.arange(0, HD)
        mask = (heads < H_Q)[:, None]
        xq = tl.load(QRaw + t * stride_qr + heads[:, None] * HD + cols[None, :], mask, other=0.0).to(tl.float32)
        qs = tl.load(QScale + heads[:, None] * HD + cols[None, :], mask, other=1.0).to(tl.float32)
        x = xq * qs
        norm = tl.sqrt(tl.sum(x * x, 1))
        coeff = tl.minimum(qk_clip / (1e-6 + norm), 1.0)
        y = (x * coeff[:, None]).to(tl.bfloat16)
        if not IS_LOCAL:
            d_t = tl.load(TreeDepth + t).to(tl.int64) if HAS_TREE else t
            eff_n = tl.maximum((bp + d_t + 1).to(tl.float32), log_floor)
            tau = 1.0 + log_alpha * libdevice.log(eff_n / log_floor)
            y = (y.to(tl.float32) * tau).to(tl.bfloat16)
        tl.store(QOut + t * (H_Q * HD) + heads[:, None] * HD + cols[None, :], y, mask)
        return

    BLOCKS_E: tl.constexpr = REL_EXTENT // 128
    pid4 = pid3 - T_ACTUAL
    t = pid4 // BLOCKS_E
    eb = pid4 % BLOCKS_E
    heads = tl.arange(0, H_Q_P)
    dr = tl.arange(0, D_REL)
    hmask = (heads < H_Q)[:, None]
    xr = tl.load(RRaw + t * stride_rr + heads[:, None] * D_REL + dr[None, :], hmask, other=0.0).to(tl.float32)
    rs = tl.load(RScale + heads[:, None] * D_REL + dr[None, :], hmask, other=1.0).to(tl.float32)
    x = xr * rs
    norm = tl.sqrt(tl.sum(x * x, 1))
    coeff = tl.minimum(rel_clip / (1e-6 + norm), 1.0)
    r_c = (x * coeff[:, None]).to(tl.bfloat16)
    if not IS_LOCAL:
        d_t = tl.load(TreeDepth + t).to(tl.int64) if HAS_TREE else t
        eff_n = tl.maximum((bp + d_t + 1).to(tl.float32), log_floor)
        tau = 1.0 + log_alpha * libdevice.log(eff_n / log_floor)
        r_c = (r_c.to(tl.float32) * tau).to(tl.bfloat16)
    e_cols = eb * 128 + tl.arange(0, 128)
    emask = (e_cols < REL_EXTENT)[None, :]
    proj = tl.load(RelProj + dr[:, None] * REL_EXTENT + e_cols[None, :], emask, other=0.0).to(tl.float32)
    rel_val = tl.dot(r_c.to(tl.float32), proj, input_precision="ieee")
    tl.store(
        RelOut + t * stride_ro0 + heads[:, None] * stride_ro1 + e_cols[None, :],
        rel_val,
        hmask & emask,
    )


def attn_prologue_ring_triton(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    r_raw: torch.Tensor,
    k_dyn: torch.Tensor | None,
    v_dyn: torch.Tensor | None,
    layer,
    ks_hist_v: torch.Tensor,
    vs_hist_v: torch.Tensor,
    k_cache_v: torch.Tensor,
    v_cache_v: torch.Tensor,
    base_pos_t: torch.Tensor,
    q_out: torch.Tensor,
    rel_out: torch.Tensor,
    tree_depth: torch.Tensor | None = None,
    tree_lags: torch.Tensor | None = None,
) -> None:
    """Merged attention prologue + sconv ring + rel_logits_proj for T <= 16."""
    T = int(q_raw.shape[0])
    blocks_e = layer.rel_extent // 128
    grid = (2 * layer.n_kv + T + T * blocks_e,)
    has_tree = (tree_depth is not None) and (tree_lags is not None)
    _attn_prologue_merged_kernel[grid](
        q_raw,
        k_raw,
        v_raw,
        r_raw,
        k_dyn if k_dyn is not None else q_raw,
        v_dyn if v_dyn is not None else q_raw,
        layer.q_clip_scale,
        layer.rel_clip_scale,
        layer.rel_proj,
        layer.k_sconv_w if layer.is_local else layer.k_sconv_static,
        layer.v_sconv_w if layer.is_local else layer.v_sconv_static,
        ks_hist_v,
        vs_hist_v,
        k_cache_v,
        v_cache_v,
        q_out,
        rel_out,
        base_pos_t,
        tree_depth if has_tree else base_pos_t,
        tree_lags if has_tree else base_pos_t,
        q_raw.stride(0),
        k_raw.stride(0),
        v_raw.stride(0),
        r_raw.stride(0),
        k_dyn.stride(0) if k_dyn is not None else 0,
        v_dyn.stride(0) if v_dyn is not None else 0,
        ks_hist_v.stride(0),
        vs_hist_v.stride(0),
        k_cache_v.stride(0),
        v_cache_v.stride(0),
        rel_out.stride(0),
        rel_out.stride(1),
        layer.qk_clip,
        layer.rel_clip,
        layer.eps,
        float(layer.log_floor),
        layer.log_alpha,
        T_ACTUAL=T,
        T_MAX=max(8, T),
        H_Q=layer.n_heads,
        H_Q_P=triton.next_power_of_2(layer.n_heads),
        H_KV=layer.n_kv,
        HD=layer.head_dim,
        D_REL=layer.d_rel,
        REL_EXTENT=layer.rel_extent,
        IS_LOCAL=layer.is_local,
        HAS_TREE=has_tree,
        num_warps=4,
        enable_fp_fusion=False,
    )


@triton.jit
def _static_decode_partials_kernel(
    Q,
    KCache,
    VCache,
    BasePosPtr,
    RelBias,
    OPartial,
    MPartial,
    LPartial,
    TreeDepth,
    TreeMask,
    scale,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SB0: tl.constexpr,
    SB1: tl.constexpr,
    HEADS_K: tl.constexpr,
    QLEN: tl.constexpr,
    GROUP: tl.constexpr,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_TREE: tl.constexpr,
):
    hk = tl.program_id(0)
    split = tl.program_id(1)
    splits = tl.num_programs(1)
    bp = tl.load(BasePosPtr).to(tl.int32)
    seqlen = bp + QLEN
    first = 0
    if WINDOW >= 0:
        first = tl.maximum(bp - (WINDOW - 1), 0)
    first_tile = first // BLOCK_N
    last_tile = tl.cdiv(seqlen, BLOCK_N)
    tiles = tl.maximum(last_tile - first_tile, 0)
    per_split = tl.cdiv(tiles, splits)
    tile_lo = first_tile + split * per_split
    tile_hi = tl.minimum(tile_lo + per_split, last_tile)

    rows = tl.arange(0, ROWS)
    head_mask = rows < QLEN * GROUP
    token = rows // GROUP
    qh = hk * GROUP + rows % GROUP
    if HAS_TREE:
        d_q = tl.load(TreeDepth + token, mask=head_mask, other=0).to(tl.int32)
        anc_bits = tl.load(TreeMask + token, mask=head_mask, other=0).to(tl.int32)
        q_pos = bp + d_q
    else:
        anc_bits = tl.zeros((ROWS,), dtype=tl.int32)
        q_pos = bp + token
    d = tl.arange(0, D)

    q = tl.load(
        Q + token[:, None] * SQ0 + qh[:, None] * SQ1 + d[None, :],
        head_mask[:, None],
        other=0.0,
    )
    m = tl.full((ROWS,), float("-inf"), tl.float32)
    l = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, D), tl.float32)
    cols = tl.arange(0, BLOCK_N)

    for tile in range(tile_lo, tile_hi):
        pos = tile * BLOCK_N + cols
        kv_valid = (pos < seqlen) & (pos >= first)
        kv_offs = pos[:, None] * SK0 + hk * SK1 + d[None, :]
        k = tl.load(KCache + kv_offs, kv_valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        if HAS_TREE:
            in_blk = pos >= bp
            blk_j = tl.where(in_blk, pos - bp, 0)
            d_k = tl.load(TreeDepth + blk_j, mask=kv_valid & in_blk, other=0).to(tl.int32)
            k_pos = tl.where(in_blk, bp + d_k, pos)
            is_anc = (~in_blk[None, :]) | (((anc_bits[:, None] >> blk_j[None, :]) & 1) != 0)
            dist = q_pos[:, None] - k_pos[None, :]
            keep = kv_valid[None, :] & is_anc & (dist >= 0)
        else:
            dist = q_pos[:, None] - pos[None, :]
            keep = kv_valid[None, :] & (dist >= 0)
        if WINDOW >= 0:
            keep = keep & (dist < WINDOW)
        rel_ok = head_mask[:, None] & keep & (dist < EXTENT)
        rel_idx = tl.where(rel_ok, dist, 0)
        bias = tl.load(
            RelBias + token[:, None] * SB0 + qh[:, None] * SB1 + rel_idx,
            rel_ok,
            other=0.0,
        ).to(tl.float32)
        s = tl.where(keep, s + bias, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = libdevice.exp(m - m_ref)
        p = tl.where(keep, libdevice.exp(s - m_ref[:, None]), 0.0)
        l = l * alpha + tl.sum(p, 1)
        v = tl.load(VCache + kv_offs, kv_valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    stat = (split * QLEN + token) * (HEADS_K * GROUP) + qh
    tl.store(MPartial + stat, m, head_mask)
    tl.store(LPartial + stat, l, head_mask)
    tl.store(OPartial + stat[:, None] * D + d[None, :], acc, head_mask[:, None])


@triton.jit
def _combine_gate_sink_exact_kernel(
    OPartial,
    MPartial,
    LPartial,
    Gate,
    Sink,
    Out,
    SG: tl.constexpr,
    SS: tl.constexpr,
    SY: tl.constexpr,
    QLEN: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    cols = tl.arange(0, D)
    stat = tok * H + head

    split_ids = tl.arange(0, SPLITS)
    maxes = tl.load(MPartial + split_ids * (QLEN * H) + stat)
    max_final = tl.max(maxes, 0)

    total = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)
    for split in tl.static_range(SPLITS):
        s_off = split * (QLEN * H) + stat
        mp = tl.load(MPartial + s_off)
        active = mp > float("-inf")
        corr = tl.where(active, libdevice.exp(mp - max_final), 0.0)
        lp = tl.load(LPartial + s_off, active, other=0.0)
        op = tl.load(OPartial + s_off * D + cols, active, other=0.0)
        total += corr * lp
        acc += corr * op

    norm_out = tl.where(total > 0.0, acc / total, 0.0)
    lse = max_final + libdevice.log(total)
    gate = tl.load(Gate + tok * SG + head * D + cols).to(tl.float32)
    sink = tl.load(Sink + tok * SS + head).to(tl.float32)
    sig_g = 1.0 / (1.0 + libdevice.exp(-gate))
    sig_s = 1.0 / (1.0 + libdevice.exp(-(lse - sink)))
    result = (norm_out * sig_g * sig_s).to(Out.dtype.element_ty)
    tl.store(Out + tok * SY + head * D + cols, result)


def decode_attn_sm90_triton(
    q: torch.Tensor,
    k_cache_v: torch.Tensor,
    v_cache_v: torch.Tensor,
    rel_bias: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    base_pos_t: torch.Tensor,
    o_part: torch.Tensor,
    m_part: torch.Tensor,
    l_part: torch.Tensor,
    out_gated: torch.Tensor,
    is_local: bool,
    window_size: int = 1024,
    tree_depth: torch.Tensor | None = None,
    tree_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Split-KV static-cache attention for T <= 16 (with optional causal TreeMask & TreeDepth)."""
    QLEN, H_Q, D = q.shape
    H_KV = k_cache_v.shape[1]
    group = H_Q // H_KV
    rows_p = max(16, triton.next_power_of_2(QLEN * group))
    block_n = 64 if QLEN == 1 else 32
    has_tree = (tree_depth is not None) and (tree_mask is not None)
    _static_decode_partials_kernel[(H_KV, DECODE_SPLITS)](
        q,
        k_cache_v,
        v_cache_v,
        base_pos_t,
        rel_bias,
        o_part,
        m_part,
        l_part,
        tree_depth if has_tree else base_pos_t,
        tree_mask if has_tree else base_pos_t,
        D ** -0.5,
        SQ0=q.stride(0),
        SQ1=q.stride(1),
        SK0=k_cache_v.stride(0),
        SK1=k_cache_v.stride(1),
        SB0=rel_bias.stride(0),
        SB1=rel_bias.stride(1),
        HEADS_K=H_KV,
        QLEN=QLEN,
        GROUP=group,
        ROWS=rows_p,
        D=D,
        EXTENT=rel_bias.shape[-1],
        WINDOW=window_size if is_local else -1,
        BLOCK_N=block_n,
        HAS_TREE=has_tree,
        num_warps=4,
        num_stages=2 if QLEN == 1 else 3,
        enable_fp_fusion=False,
    )
    _combine_gate_sink_exact_kernel[(QLEN, H_Q)](
        o_part,
        m_part,
        l_part,
        gate,
        sinks,
        out_gated,
        SG=gate.stride(0),
        SS=sinks.stride(0),
        SY=out_gated.stride(0),
        QLEN=QLEN,
        H=H_Q,
        D=D,
        SPLITS=DECODE_SPLITS,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out_gated


@triton.jit
def _mtp_block_attn_kernel(
    Q,
    KCtx,
    VCtx,
    KD,
    VD,
    CtxLenPtr,
    Out,
    scale,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SKC0: tl.constexpr,
    SKC1: tl.constexpr,
    SKD0: tl.constexpr,
    SKD1: tl.constexpr,
    BS: tl.constexpr,
    HEADS_K: tl.constexpr,
    GROUP: tl.constexpr,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Attention for MTP block BS=8 attending to KCtx[0..ctx_len-1] + KD[0..BS-1]."""
    hk = tl.program_id(0)
    ctx_len = tl.load(CtxLenPtr).to(tl.int32)
    first = 0
    if WINDOW >= 0:
        first = tl.maximum(ctx_len - (WINDOW - 1), 0)
    first_tile = first // BLOCK_N
    last_tile = tl.cdiv(ctx_len, BLOCK_N)

    rows = tl.arange(0, ROWS)
    head_mask = rows < BS * GROUP
    tok = rows // GROUP
    qh = hk * GROUP + rows % GROUP
    q_pos = ctx_len + tok
    d = tl.arange(0, D)

    q = tl.load(Q + tok[:, None] * SQ0 + qh[:, None] * SQ1 + d[None, :], head_mask[:, None], other=0.0)
    m = tl.full((ROWS,), float("-inf"), tl.float32)
    l = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, D), tl.float32)
    cols = tl.arange(0, BLOCK_N)

    for tile in range(first_tile, last_tile):
        pos = tile * BLOCK_N + cols
        kv_valid = (pos < ctx_len) & (pos >= first)
        offs = pos[:, None] * SKC0 + hk * SKC1 + d[None, :]
        k = tl.load(KCtx + offs, kv_valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        dist = q_pos[:, None] - pos[None, :]
        keep = kv_valid[None, :] & (dist >= 0)
        if WINDOW >= 0:
            keep = keep & (dist < WINDOW)
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = libdevice.exp(m - m_ref)
        p = tl.where(keep, libdevice.exp(s - m_ref[:, None]), 0.0)
        l = l * alpha + tl.sum(p, 1)
        v = tl.load(VCtx + offs, kv_valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    dcols = tl.arange(0, 16)
    dmask = dcols < BS
    k_d = tl.load(KD + dcols[:, None] * SKD0 + hk * SKD1 + d[None, :], dmask[:, None], other=0.0)
    s_d = tl.dot(q, tl.trans(k_d)) * scale
    s_d = tl.where(dmask[None, :], s_d, float("-inf"))
    m_new = tl.maximum(m, tl.max(s_d, 1))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = libdevice.exp(m - m_ref)
    p_d = tl.where(dmask[None, :], libdevice.exp(s_d - m_ref[:, None]), 0.0)
    l = l * alpha + tl.sum(p_d, 1)
    v_d = tl.load(VD + dcols[:, None] * SKD0 + hk * SKD1 + d[None, :], dmask[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(p_d.to(v_d.dtype), v_d)
    norm_out = (acc / l[:, None]).to(Out.dtype.element_ty)
    tl.store(Out + tok[:, None] * (HEADS_K * GROUP * D) + qh[:, None] * D + d[None, :], norm_out, head_mask[:, None])


def mtp_attn_sm90_triton(
    q: torch.Tensor,
    k_ctx_l: torch.Tensor,
    v_ctx_l: torch.Tensor,
    kd: torch.Tensor,
    vd: torch.Tensor,
    ctx_len_t: torch.Tensor,
    is_local: bool,
    window: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    bs, h_q, d = q.shape
    h_kv = k_ctx_l.shape[1]
    group = h_q // h_kv
    if out is None:
        out = torch.empty((bs, h_q * d), dtype=q.dtype, device=q.device)
    rows_p = max(16, triton.next_power_of_2(bs * group))
    _mtp_block_attn_kernel[(h_kv,)](
        q,
        k_ctx_l,
        v_ctx_l,
        kd,
        vd,
        ctx_len_t,
        out,
        d ** -0.5,
        SQ0=q.stride(0),
        SQ1=q.stride(1),
        SKC0=k_ctx_l.stride(0),
        SKC1=k_ctx_l.stride(1),
        SKD0=kd.stride(0),
        SKD1=kd.stride(1),
        BS=bs,
        HEADS_K=h_kv,
        GROUP=group,
        ROWS=rows_p,
        D=d,
        WINDOW=window if is_local else -1,
        BLOCK_N=64,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return out
