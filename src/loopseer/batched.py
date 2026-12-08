from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .kernels import (
    DECODE_SPLITS,
    _combine_gate_sink_exact_kernel,
    apply_msg_ctrl_fused,
    block_attn_res_triton,
    compact_tree_kv_hist_triton,
    rms_norm_bf16_triton,
)
from .tree import CandidateTree, build_topology_tensors
from .verifier import prefill_prompt


@triton.jit
def _sconv_batched_ragged_kernel(
    X,
    Hist,
    W,
    BasePosB,
    ReqId,
    LocalSlot,
    ReqOffset,
    Partial,
    AttnOut,
    Out,
    TreeLags,
    stride_x,
    stride_hb,
    stride_h,
    stride_w,
    stride_p,
    stride_a,
    stride_o,
    scale,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPILOGUE_MODE: tl.constexpr,
):
    """Race-free ragged-batched width-4 ancestor-indexed ShortConv + optional AttnRes residual epilogue."""
    t = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < D

    b = tl.load(ReqId + t).to(tl.int64)
    ls = tl.load(LocalSlot + t).to(tl.int64)
    off = tl.load(ReqOffset + b).to(tl.int64)
    bp = tl.load(BasePosB + b).to(tl.int64)
    h_base = b * stride_hb

    x_cur = tl.load(X + t * stride_x + col, mask, other=0.0)
    acc = x_cur.to(tl.float32)

    for tap in tl.static_range(4):
        lag = 3 - tap
        if lag == 0:
            val = x_cur.to(tl.float32)
        else:
            slot = tl.load(TreeLags + t * 4 + lag).to(tl.int64)
            src_gt = off + tl.maximum(slot, 0)
            x_val = tl.load(X + src_gt * stride_x + col, mask & (slot >= 0), other=0.0).to(tl.float32)
            h_val = tl.load(Hist + h_base + (4 + bp + slot) * stride_h + col, mask & (slot < 0), other=0.0).to(tl.float32)
            val = tl.where(slot >= 0, x_val, h_val)
        wt = tl.load(W + col * stride_w + tap, mask, other=0.0).to(tl.float32)
        acc += val * wt

    tl.store(Hist + h_base + (4 + bp + ls) * stride_h + col, x_cur, mask)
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


@triton.jit
def _kv_prologue_batched_kernel(
    KRaw,
    VRaw,
    KDyn,
    VDyn,
    KConvW,
    VConvW,
    KSHist,
    VSHist,
    KCache,
    VCache,
    BasePosB,
    ReqOffset,
    ReqWidth,
    TreeLags,
    stride_kr,
    stride_vr,
    stride_kd,
    stride_vd,
    stride_ksb,
    stride_ks,
    stride_vsb,
    stride_vs,
    stride_kcb,
    stride_kc,
    stride_vcb,
    stride_vc,
    qk_clip,
    eps,
    H_KV: tl.constexpr,
    HD: tl.constexpr,
    IS_LOCAL: tl.constexpr,
):
    """Batched K/V ShortConv ring + QK-clip / V-RMSNorm cache write across B dynamic-width requests."""
    b = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    bp = tl.load(BasePosB + b).to(tl.int64)
    off = tl.load(ReqOffset + b).to(tl.int64)
    wb = tl.load(ReqWidth + b).to(tl.int32)
    cols = tl.arange(0, HD)
    scale_c = (5.0 ** -0.5) if IS_LOCAL else (9.0 ** -0.5)

    if pid < H_KV:
        hk = pid
        h_off = hk * HD + cols
        ks_base = b * stride_ksb
        kc_base = b * stride_kcb
        for ls in range(wb):
            gt = off + ls
            xk = tl.load(KRaw + gt * stride_kr + h_off).to(tl.bfloat16)
            tl.store(KSHist + ks_base + (4 + bp + ls) * stride_ks + h_off, xk)
        tl.debug_barrier()
        for ls in range(wb):
            gt = off + ls
            x_cur = tl.load(KSHist + ks_base + (4 + bp + ls) * stride_ks + h_off).to(tl.float32)
            acc = x_cur
            for idx in tl.static_range(4):
                if IS_LOCAL:
                    lag = 3 - idx
                    slot = tl.load(TreeLags + gt * 4 + lag).to(tl.int64)
                    val = tl.load(KSHist + ks_base + (4 + bp + slot) * stride_ks + h_off).to(tl.float32)
                    wt = tl.load(KConvW + h_off * 4 + idx).to(tl.float32)
                else:
                    lag = idx
                    slot = tl.load(TreeLags + gt * 4 + lag).to(tl.int64)
                    val = tl.load(KSHist + ks_base + (4 + bp + slot) * stride_ks + h_off).to(tl.float32)
                    dyn_w = tl.load(KDyn + gt * stride_kd + hk * 4 + lag).to(tl.float32)
                    wt = tl.load(KConvW + lag * (H_KV * HD) + h_off).to(tl.float32) + dyn_w
                acc += val * wt
            k_conv = (acc * scale_c).to(tl.bfloat16).to(tl.float32)
            norm = tl.sqrt(tl.sum(k_conv * k_conv, 0))
            coeff = tl.minimum(qk_clip / (1e-6 + norm), 1.0)
            y = (k_conv * coeff).to(KCache.dtype.element_ty)
            tl.store(KCache + kc_base + (bp + ls) * stride_kc + hk * HD + cols, y)
    else:
        hk = pid - H_KV
        h_off = hk * HD + cols
        vs_base = b * stride_vsb
        vc_base = b * stride_vcb
        for ls in range(wb):
            gt = off + ls
            xv = tl.load(VRaw + gt * stride_vr + h_off).to(tl.bfloat16)
            tl.store(VSHist + vs_base + (4 + bp + ls) * stride_vs + h_off, xv)
        tl.debug_barrier()
        for ls in range(wb):
            gt = off + ls
            x_cur = tl.load(VSHist + vs_base + (4 + bp + ls) * stride_vs + h_off).to(tl.float32)
            acc = x_cur
            for idx in tl.static_range(4):
                if IS_LOCAL:
                    lag = 3 - idx
                    slot = tl.load(TreeLags + gt * 4 + lag).to(tl.int64)
                    val = tl.load(VSHist + vs_base + (4 + bp + slot) * stride_vs + h_off).to(tl.float32)
                    wt = tl.load(VConvW + h_off * 4 + idx).to(tl.float32)
                else:
                    lag = idx
                    slot = tl.load(TreeLags + gt * 4 + lag).to(tl.int64)
                    val = tl.load(VSHist + vs_base + (4 + bp + slot) * stride_vs + h_off).to(tl.float32)
                    dyn_w = tl.load(VDyn + gt * stride_vd + hk * 4 + lag).to(tl.float32)
                    wt = tl.load(VConvW + lag * (H_KV * HD) + h_off).to(tl.float32) + dyn_w
                acc += val * wt
            v_conv = (acc * scale_c).to(tl.bfloat16).to(tl.float32)
            rstd = libdevice.rsqrt(tl.sum(v_conv * v_conv, 0) / HD + eps)
            y = (v_conv * rstd).to(VCache.dtype.element_ty)
            tl.store(VCache + vc_base + (bp + ls) * stride_vc + hk * HD + cols, y)


@triton.jit
def _qr_prologue_batched_kernel(
    QRaw,
    RRaw,
    QScale,
    RScale,
    RelProj,
    QOut,
    RelOut,
    BasePosB,
    ReqId,
    TreeDepth,
    stride_qr,
    stride_rr,
    stride_ro0,
    stride_ro1,
    qk_clip,
    rel_clip,
    log_floor,
    log_alpha,
    T_ACTUAL: tl.constexpr,
    H_Q: tl.constexpr,
    H_Q_P: tl.constexpr,
    HD: tl.constexpr,
    D_REL: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    IS_LOCAL: tl.constexpr,
):
    """Batched Q-clip and Relative-Bias projection across all T slots."""
    pid = tl.program_id(0)
    if pid < T_ACTUAL:
        t = pid
        b = tl.load(ReqId + t).to(tl.int64)
        bp = tl.load(BasePosB + b).to(tl.int64)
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
            d_t = tl.load(TreeDepth + t).to(tl.int64)
            eff_n = tl.maximum((bp + d_t + 1).to(tl.float32), log_floor)
            tau = 1.0 + log_alpha * libdevice.log(eff_n / log_floor)
            y = (y.to(tl.float32) * tau).to(tl.bfloat16)
        tl.store(QOut + t * (H_Q * HD) + heads[:, None] * HD + cols[None, :], y, mask)
        return

    BLOCKS_E: tl.constexpr = REL_EXTENT // 128
    pid2 = pid - T_ACTUAL
    t = pid2 // BLOCKS_E
    eb = pid2 % BLOCKS_E
    b = tl.load(ReqId + t).to(tl.int64)
    bp = tl.load(BasePosB + b).to(tl.int64)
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
        d_t = tl.load(TreeDepth + t).to(tl.int64)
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


@triton.jit
def _decode_attn_batched_ragged_kernel(
    Q,
    KCache,
    VCache,
    BasePosB,
    ReqOffset,
    ReqWidth,
    RelBias,
    OPartial,
    MPartial,
    LPartial,
    TreeDepth,
    TreeMask,
    scale,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SKB: tl.constexpr,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SB0: tl.constexpr,
    SB1: tl.constexpr,
    T_TOTAL: tl.constexpr,
    HEADS_K: tl.constexpr,
    W_MAX: tl.constexpr,
    GROUP: tl.constexpr,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Ragged split-KV static-cache tree decode attention across B requests with W_b <= W_MAX."""
    b = tl.program_id(0).to(tl.int64)
    hk = tl.program_id(1)
    split = tl.program_id(2)
    splits = tl.num_programs(2)

    bp = tl.load(BasePosB + b).to(tl.int32)
    off = tl.load(ReqOffset + b).to(tl.int32)
    wb = tl.load(ReqWidth + b).to(tl.int32)
    seqlen = bp + wb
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
    token = rows // GROUP
    head_mask = (token < wb) & (rows < W_MAX * GROUP)
    qh = hk * GROUP + rows % GROUP
    gt = tl.where(head_mask, off + token, 0)

    d_q = tl.load(TreeDepth + gt, mask=head_mask, other=0).to(tl.int32)
    anc_bits = tl.load(TreeMask + gt, mask=head_mask, other=0).to(tl.int32)
    q_pos = bp + d_q
    d = tl.arange(0, D)

    q = tl.load(
        Q + gt[:, None] * SQ0 + qh[:, None] * SQ1 + d[None, :],
        head_mask[:, None],
        other=0.0,
    )
    m = tl.full((ROWS,), float("-inf"), tl.float32)
    l = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, D), tl.float32)
    cols = tl.arange(0, BLOCK_N)
    kv_base = b * SKB

    for tile in range(tile_lo, tile_hi):
        pos = tile * BLOCK_N + cols
        kv_valid = (pos < seqlen) & (pos >= first)
        kv_offs = kv_base + pos[:, None] * SK0 + hk * SK1 + d[None, :]
        k = tl.load(KCache + kv_offs, kv_valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        in_blk = pos >= bp
        blk_j = tl.where(in_blk, pos - bp, 0)
        d_k = tl.load(TreeDepth + off + blk_j, mask=kv_valid & in_blk, other=0).to(tl.int32)
        k_pos = tl.where(in_blk, bp + d_k, pos)
        is_anc = (~in_blk[None, :]) | (((anc_bits[:, None] >> blk_j[None, :]) & 1) != 0)
        dist = q_pos[:, None] - k_pos[None, :]
        keep = kv_valid[None, :] & is_anc & (dist >= 0)
        if WINDOW >= 0:
            keep = keep & (dist < WINDOW)
        rel_ok = head_mask[:, None] & keep & (dist < EXTENT)
        rel_idx = tl.where(rel_ok, dist, 0)
        bias = tl.load(
            RelBias + gt[:, None] * SB0 + qh[:, None] * SB1 + rel_idx,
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

    stat = (split * T_TOTAL + gt) * (HEADS_K * GROUP) + qh
    tl.store(MPartial + stat, m, head_mask)
    tl.store(LPartial + stat, l, head_mask)
    tl.store(OPartial + stat[:, None] * D + d[None, :], acc, head_mask[:, None])


@triton.jit
def _mtp_block_attn_batched_kernel(
    Q,
    KCtx,
    VCtx,
    KD,
    VD,
    CtxLenB,
    Out,
    scale,
    SQB: tl.constexpr,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SKCB: tl.constexpr,
    SKC0: tl.constexpr,
    SKC1: tl.constexpr,
    SKDB: tl.constexpr,
    SKD0: tl.constexpr,
    SKD1: tl.constexpr,
    SOB: tl.constexpr,
    BS: tl.constexpr,
    HEADS_K: tl.constexpr,
    GROUP: tl.constexpr,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Batched MTP block attention across B requests simultaneously (grid=(B, H_KV))."""
    b = tl.program_id(0).to(tl.int64)
    hk = tl.program_id(1)
    ctx_len = tl.load(CtxLenB + b).to(tl.int32)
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

    q = tl.load(Q + b * SQB + tok[:, None] * SQ0 + qh[:, None] * SQ1 + d[None, :], head_mask[:, None], other=0.0)
    m = tl.full((ROWS,), float("-inf"), tl.float32)
    l = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, D), tl.float32)
    cols = tl.arange(0, BLOCK_N)

    for tile in range(first_tile, last_tile):
        pos = tile * BLOCK_N + cols
        kv_valid = (pos < ctx_len) & (pos >= first)
        offs = b * SKCB + pos[:, None] * SKC0 + hk * SKC1 + d[None, :]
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
    k_d = tl.load(KD + b * SKDB + dcols[:, None] * SKD0 + hk * SKD1 + d[None, :], dmask[:, None], other=0.0)
    s_d = tl.dot(q, tl.trans(k_d)) * scale
    s_d = tl.where(dmask[None, :], s_d, float("-inf"))
    m_new = tl.maximum(m, tl.max(s_d, 1))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = libdevice.exp(m - m_ref)
    p_d = tl.where(dmask[None, :], libdevice.exp(s_d - m_ref[:, None]), 0.0)
    l = l * alpha + tl.sum(p_d, 1)
    v_d = tl.load(VD + b * SKDB + dcols[:, None] * SKD0 + hk * SKD1 + d[None, :], dmask[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(p_d.to(v_d.dtype), v_d)
    norm_out = (acc / l[:, None]).to(Out.dtype.element_ty)
    tl.store(Out + b * SOB + tok[:, None] * (HEADS_K * GROUP * D) + qh[:, None] * D + d[None, :], norm_out, head_mask[:, None])


class GraphedBatchedMoEVerifier:
    """CUDA-Graphed ragged-slot batched pass-synchronous MoE verifier + batched Native MTP drafter."""

    def __init__(
        self,
        eng,
        max_batch: int = 8,
        req_max_seq: int = 1024,
        w_max: int = 8,
        with_native_mtp: bool = False,
    ) -> None:
        self.eng = eng
        self.dev = eng.device
        self.max_batch = int(max_batch)
        self.req_max_seq = int(req_max_seq)
        self.w_max = int(w_max)
        self.with_native_mtp = bool(with_native_mtp and eng.mtp is not None)

        V, S, n_kv, hd, H = eng.n_visits, self.req_max_seq, eng.n_kv, eng.head_dim, eng.H
        kv_d = n_kv * hd
        Bmax = self.max_batch

        self.k_cache = torch.zeros((Bmax, V, S, n_kv, hd), dtype=torch.bfloat16, device=self.dev)
        self.v_cache = torch.zeros((Bmax, V, S, n_kv, hd), dtype=torch.bfloat16, device=self.dev)
        self.ks_hist = torch.zeros((Bmax, V, S + 4, kv_d), dtype=torch.bfloat16, device=self.dev)
        self.vs_hist = torch.zeros((Bmax, V, S + 4, kv_d), dtype=torch.bfloat16, device=self.dev)
        self.as_hist = torch.zeros((Bmax, V, S + 4, H), dtype=torch.bfloat16, device=self.dev)
        self.ms_hist = torch.zeros((Bmax, V, S + 4, H), dtype=torch.bfloat16, device=self.dev)

        Tmax = int(eng.max_verify_w)
        self.ids_buf = torch.zeros((Tmax,), dtype=torch.long, device=self.dev)
        self.req_id_buf = torch.zeros((Tmax,), dtype=torch.int32, device=self.dev)
        self.local_slot_buf = torch.zeros((Tmax,), dtype=torch.int32, device=self.dev)
        self.req_offset_buf = torch.zeros((Bmax,), dtype=torch.int32, device=self.dev)
        self.req_width_buf = torch.ones((Bmax,), dtype=torch.int32, device=self.dev)
        self.base_pos_buf = torch.zeros((Bmax,), dtype=torch.long, device=self.dev)
        self.tree_depth_buf = torch.zeros((Tmax,), dtype=torch.int32, device=self.dev)
        self.tree_mask_buf = torch.ones((Tmax,), dtype=torch.int32, device=self.dev)
        self.tree_lags_buf = torch.zeros((Tmax, 4), dtype=torch.int32, device=self.dev)

        self._o_part = torch.empty((DECODE_SPLITS, Tmax, eng.n_heads, hd), dtype=torch.float32, device=self.dev)
        self._m_part = torch.empty((DECODE_SPLITS, Tmax, eng.n_heads), dtype=torch.float32, device=self.dev)
        self._l_part = torch.empty((DECODE_SPLITS, Tmax, eng.n_heads), dtype=torch.float32, device=self.dev)

        tk_dtype = eng.marlin_moe[0].ws.topk_ids.dtype
        self._topk_cap = torch.zeros((V, Tmax, eng.top_k), dtype=tk_dtype, device=self.dev)
        self._b_arange = torch.arange(Bmax, dtype=torch.long, device=self.dev)

        self._compact_base = torch.empty((1,), dtype=torch.long, device=self.dev)
        self._compact_len = torch.empty((1,), dtype=torch.int32, device=self.dev)
        self._compact_path = torch.empty((32,), dtype=torch.int32, device=self.dev)

        self.cur_lens: list[int] = [0] * Bmax
        self.cur_toks: list[int] = [0] * Bmax
        self.native_prefix_feat: list[torch.Tensor | None] = [None] * Bmax
        self.dflash_prefix_feat: list[torch.Tensor | None] = [None] * Bmax
        self.dflash_pending_feat: list[torch.Tensor | None] = [None] * Bmax
        self.dflash_feat_start: list[int] = [0] * Bmax

        self.mtp_ctx_taps: torch.Tensor | None = None
        self.mtp_k_ctx: torch.Tensor | None = None
        self.mtp_v_ctx: torch.Tensor | None = None
        if self.with_native_mtp:
            mtp = eng.mtp
            bs = mtp.block_size
            self.mtp_ctx_taps = torch.zeros((Bmax, S, 4, H), dtype=torch.bfloat16, device=self.dev)
            self.mtp_k_ctx = torch.zeros((mtp.n_layers, Bmax, S, mtp.n_kv, mtp.head_dim), dtype=torch.bfloat16, device=self.dev)
            self.mtp_v_ctx = torch.zeros((mtp.n_layers, Bmax, S, mtp.n_kv, mtp.head_dim), dtype=torch.bfloat16, device=self.dev)
            self._mtp_anchor_buf = torch.zeros((Bmax,), dtype=torch.long, device=self.dev)
            self._mtp_draft_hs = torch.empty((Bmax, bs, H), dtype=torch.bfloat16, device=self.dev)
            self._mtp_base_lgs = torch.empty((Bmax, bs - 1, int(mtp.unembed_w.shape[0])), dtype=torch.bfloat16, device=self.dev)
            self._mtp_f_rnns = torch.empty((Bmax, H), dtype=torch.bfloat16, device=self.dev)
            self._mtp_attn_out = torch.empty((Bmax, bs, mtp.n_heads * mtp.head_dim), dtype=torch.bfloat16, device=self.dev)

        self._verify_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._mtp_graphs: dict[int, torch.cuda.CUDAGraph] = {}

    @torch.no_grad()
    def prefill_batch(
        self,
        prompts: list[list[int]],
        with_native_mtp: bool = False,
        with_dflash_taps: bool = False,
        with_native_taps: bool = False,
    ) -> int:
        """Prefill B independent prompts into stacked per-request GPU caches."""
        eng, dev = self.eng, self.dev
        B = len(prompts)
        assert B <= self.max_batch
        need_native = bool(with_native_mtp or with_native_taps)
        for b, p in enumerate(prompts):
            pt = torch.tensor(p, dtype=torch.long, device=dev)
            first_tok, cur_len, native_taps, dflash_taps = prefill_prompt(
                eng, pt, collect_native_taps=need_native, collect_dflash_taps=with_dflash_taps,
            )
            assert cur_len + 64 < self.req_max_seq
            self.k_cache[b, :, :cur_len].copy_(eng.k_cache[:, :cur_len])
            self.v_cache[b, :, :cur_len].copy_(eng.v_cache[:, :cur_len])
            self.ks_hist[b, :, : cur_len + 4].copy_(eng.ks_hist[:, : cur_len + 4])
            self.vs_hist[b, :, : cur_len + 4].copy_(eng.vs_hist[:, : cur_len + 4])
            self.as_hist[b, :, : cur_len + 4].copy_(eng.as_hist[:, : cur_len + 4])
            self.ms_hist[b, :, : cur_len + 4].copy_(eng.ms_hist[:, : cur_len + 4])
            self.cur_lens[b] = int(cur_len)
            self.cur_toks[b] = int(first_tok)

            if need_native and native_taps is not None:
                for k in range(3):
                    if eng.anchors[k] >= eng.n_visits:
                        native_taps[:, k, :].copy_(native_taps[:, 3, :])
                self.native_prefix_feat[b] = native_taps.reshape(cur_len, 4 * eng.H).contiguous().clone()

            if with_native_mtp and self.with_native_mtp and native_taps is not None:
                eng.append_mtp_ctx_taps(native_taps, 0)
                self.mtp_ctx_taps[b, :cur_len].copy_(eng.mtp_ctx_taps[:cur_len])
                for l_idx in range(eng.mtp.n_layers):
                    self.mtp_k_ctx[l_idx, b, :cur_len].copy_(eng.mtp_k_ctx[l_idx, :cur_len])
                    self.mtp_v_ctx[l_idx, b, :cur_len].copy_(eng.mtp_v_ctx[l_idx, :cur_len])

            if with_dflash_taps and dflash_taps is not None:
                pf = dflash_taps.reshape(cur_len, 5 * eng.H).contiguous().clone()
                self.dflash_prefix_feat[b] = pf
                self.dflash_pending_feat[b] = pf[:0]
                self.dflash_feat_start[b] = int(cur_len)

        self.base_pos_buf[:B].copy_(torch.tensor(self.cur_lens[:B], dtype=torch.long, device=dev))
        return B

    def _run_layer_static(
        self,
        layer,
        pass_idx: int,
        n_blocks: int,
        partial: torch.Tensor,
        msg_count: int,
        B: int,
        T: int,
        out_partial: torch.Tensor,
        v_seq: int,
    ) -> tuple[int, torch.Tensor]:
        eng = self.eng
        v_id = eng._visit_id(layer.layer_idx, pass_idx)

        if msg_count == 0 and layer.is_local:
            if n_blocks == 0:
                q_s = rms_norm_bf16_triton(partial, layer.attn_norm_w, eng.eps, out=eng._attn_raw_buf[:T])
            else:
                q_s = block_attn_res_triton(
                    eng._run_blocks_buf, n_blocks, partial,
                    eng.attn_queries_scaled[layer.layer_idx - 1], eng.eps,
                    norm_w=layer.attn_norm_w, out=eng._attn_raw_buf[:T],
                )
            torch.matmul(q_s, layer.qkv_merged.T, out=eng._qkv_merged_buf[:T])
            q_raw, k_raw, v_raw, r_raw, gate, sinks = eng._qkv_merged_buf[:T].split(
                [3072, 1024, 1024, 384, 3072, 24], dim=-1
            )
            k_dyn = v_dyn = None
        else:
            if n_blocks == 0:
                streams = partial.unsqueeze(0)
            else:
                streams = block_attn_res_triton(
                    eng._run_blocks_buf, n_blocks, partial,
                    eng.attn_queries_scaled[layer.layer_idx - 1], eng.eps,
                )
            if msg_count > 0:
                if layer.is_local:
                    streams = streams.expand(3, T, eng.H).contiguous()
                core_off = layer.layer_idx - eng.core_start
                msgs = block_attn_res_triton(
                    eng._msg_bank_buf, msg_count - 1,
                    eng._msg_bank_buf[msg_count - 1, :T],
                    eng.loop_scaled_q_attn[core_off], eng.eps,
                )
                mixed_n = apply_msg_ctrl_fused(
                    streams, msgs, layer.ctrl_down_3, layer.ctrl_gf_3,
                    layer.qkv_in_norm_w, eng.eps, same_norm=layer.is_local,
                )
                q_s, k_s, v_s = mixed_n[0], mixed_n[1], mixed_n[2]
            else:
                q_s = rms_norm_bf16_triton(streams[0], layer.q_in_norm_w, eng.eps)
                k_s = rms_norm_bf16_triton(streams[1], layer.k_in_norm_w, eng.eps)
                v_s = rms_norm_bf16_triton(streams[2], layer.v_in_norm_w, eng.eps)

            torch.matmul(q_s, layer.wq_r_gate_sink.T, out=eng._qrg_s_buf[:T])
            q_raw, r_raw, gate, sinks = eng._qrg_s_buf[:T].split([3072, 384, 3072, 24], dim=-1)
            if layer.is_local:
                k_raw = F.linear(k_s, layer.wk_dv)
                v_raw = F.linear(v_s, layer.wv_dv)
                k_dyn = v_dyn = None
            else:
                torch.matmul(k_s, layer.wk_dyn.T, out=eng._kd_buf[:T])
                k_raw, k_dyn = eng._kd_buf[:T].split([1024, 32], dim=-1)
                torch.matmul(v_s, layer.wv_dyn.T, out=eng._vd_buf[:T])
                v_raw, v_dyn = eng._vd_buf[:T].split([1024, 32], dim=-1)

        ks_v = self.ks_hist[:, v_id]
        vs_v = self.vs_hist[:, v_id]
        kc_v = self.k_cache[:, v_id]
        vc_v = self.v_cache[:, v_id]
        q_clip = eng._q_clip_buf[:T]
        rel_lg = eng._rel_lg_buf[:T, :, : layer.rel_extent]

        _kv_prologue_batched_kernel[(B, 2 * layer.n_kv)](
            k_raw, v_raw,
            k_dyn if k_dyn is not None else k_raw,
            v_dyn if v_dyn is not None else v_raw,
            layer.k_sconv_w if layer.is_local else layer.k_sconv_static,
            layer.v_sconv_w if layer.is_local else layer.v_sconv_static,
            ks_v, vs_v, kc_v, vc_v,
            self.base_pos_buf, self.req_offset_buf, self.req_width_buf, self.tree_lags_buf,
            k_raw.stride(0), v_raw.stride(0),
            k_dyn.stride(0) if k_dyn is not None else 0,
            v_dyn.stride(0) if v_dyn is not None else 0,
            ks_v.stride(0), ks_v.stride(1),
            vs_v.stride(0), vs_v.stride(1),
            kc_v.stride(0), kc_v.stride(1),
            vc_v.stride(0), vc_v.stride(1),
            layer.qk_clip, layer.eps,
            H_KV=layer.n_kv, HD=layer.head_dim, IS_LOCAL=layer.is_local,
            num_warps=4, enable_fp_fusion=False,
        )

        blocks_e = layer.rel_extent // 128
        _qr_prologue_batched_kernel[(T + T * blocks_e,)](
            q_raw, r_raw, layer.q_clip_scale, layer.rel_clip_scale, layer.rel_proj,
            q_clip, rel_lg, self.base_pos_buf, self.req_id_buf, self.tree_depth_buf,
            q_raw.stride(0), r_raw.stride(0), rel_lg.stride(0), rel_lg.stride(1),
            layer.qk_clip, layer.rel_clip, float(layer.log_floor), layer.log_alpha,
            T_ACTUAL=T, H_Q=layer.n_heads, H_Q_P=triton.next_power_of_2(layer.n_heads),
            HD=layer.head_dim, D_REL=layer.d_rel, REL_EXTENT=layer.rel_extent,
            IS_LOCAL=layer.is_local, num_warps=4, enable_fp_fusion=False,
        )

        group = layer.n_heads // layer.n_kv
        rows_p = max(16, triton.next_power_of_2(self.w_max * group))
        ag_out = eng._attn_gated_buf[:T]
        o_part = self._o_part[:, :T]
        m_part = self._m_part[:, :T]
        l_part = self._l_part[:, :T]

        _decode_attn_batched_ragged_kernel[(B, layer.n_kv, DECODE_SPLITS)](
            q_clip, kc_v, vc_v,
            self.base_pos_buf, self.req_offset_buf, self.req_width_buf,
            rel_lg, o_part, m_part, l_part,
            self.tree_depth_buf, self.tree_mask_buf,
            layer.head_dim ** -0.5,
            SQ0=q_clip.stride(0), SQ1=q_clip.stride(1),
            SKB=kc_v.stride(0), SK0=kc_v.stride(1), SK1=kc_v.stride(2),
            SB0=rel_lg.stride(0), SB1=rel_lg.stride(1),
            T_TOTAL=T, HEADS_K=layer.n_kv, W_MAX=self.w_max,
            GROUP=group, ROWS=rows_p, D=layer.head_dim,
            EXTENT=layer.rel_extent,
            WINDOW=layer.window_size if layer.is_local else -1,
            BLOCK_N=32, num_warps=4, num_stages=3, enable_fp_fusion=False,
        )
        _combine_gate_sink_exact_kernel[(T, layer.n_heads)](
            o_part, m_part, l_part, gate, sinks, ag_out,
            SG=gate.stride(0), SS=sinks.stride(0), SY=ag_out.stride(0),
            QLEN=T, H=layer.n_heads, D=layer.head_dim, SPLITS=DECODE_SPLITS,
            num_warps=4, enable_fp_fusion=False,
        )

        torch.matmul(ag_out, layer.wo_ud.T, out=eng._attn_raw_buf[:T])
        attn_out = eng._attn_out_buf[:T]
        as_v = self.as_hist[:, v_id]
        _sconv_batched_ragged_kernel[(T, triton.cdiv(eng.H, 256))](
            eng._attn_raw_buf[:T], as_v, layer.attn_sconv_w,
            self.base_pos_buf, self.req_id_buf, self.local_slot_buf, self.req_offset_buf,
            partial, attn_out, attn_out, self.tree_lags_buf,
            eng._attn_raw_buf.stride(0), as_v.stride(0), as_v.stride(1),
            layer.attn_sconv_w.stride(0), partial.stride(0), attn_out.stride(0), attn_out.stride(0),
            5.0 ** -0.5, D=eng.H, BLOCK=256, EPILOGUE_MODE=0, num_warps=4, enable_fp_fusion=False,
        )

        boundary = (layer.layer_idx % eng.block_size) == 0
        if boundary:
            eng._run_blocks_buf[n_blocks, :T].copy_(partial)
            new_n_blocks = n_blocks + 1
            mlp_part, mlp_add = attn_out, None
        else:
            new_n_blocks = n_blocks
            mlp_part, mlp_add = partial, attn_out

        if msg_count > 0:
            mlp_in = block_attn_res_triton(
                eng._run_blocks_buf, new_n_blocks, mlp_part,
                eng.mlp_queries_scaled[layer.layer_idx], eng.eps,
                addend=mlp_add, norm_w=None,
            )
            core_off = layer.layer_idx - eng.core_start
            m_msg = block_attn_res_triton(
                eng._msg_bank_buf, msg_count - 1,
                eng._msg_bank_buf[msg_count - 1, :T],
                eng.loop_scaled_q_mlp[core_off], eng.eps,
            )
            mlp_normed = apply_msg_ctrl_fused(
                mlp_in.unsqueeze(0), m_msg.unsqueeze(0),
                layer.ctrl_down_mlp, layer.ctrl_gf_mlp,
                layer.mlp_norm_w.unsqueeze(0), eng.eps, same_norm=True,
            )[0]
        else:
            mlp_normed = block_attn_res_triton(
                eng._run_blocks_buf, new_n_blocks, mlp_part,
                eng.mlp_queries_scaled[layer.layer_idx], eng.eps,
                addend=mlp_add, norm_w=layer.mlp_norm_w, out=eng._mlp_norm_buf[:T],
            )

        moe = eng.marlin_moe[layer.layer_idx]
        moe_raw = moe.forward_t_le8(mlp_normed)
        self._topk_cap[v_seq, :T].copy_(moe.ws.topk_ids[:T])

        ms_v = self.ms_hist[:, v_id]
        _sconv_batched_ragged_kernel[(T, triton.cdiv(eng.H, 256))](
            moe_raw, ms_v, layer.mlp_sconv_w,
            self.base_pos_buf, self.req_id_buf, self.local_slot_buf, self.req_offset_buf,
            partial, attn_out, out_partial, self.tree_lags_buf,
            moe_raw.stride(0), ms_v.stride(0), ms_v.stride(1),
            layer.mlp_sconv_w.stride(0), partial.stride(0), attn_out.stride(0), out_partial.stride(0),
            5.0 ** -0.5, D=eng.H, BLOCK=256, EPILOGUE_MODE=(2 if boundary else 1),
            num_warps=4, enable_fp_fusion=False,
        )
        return new_n_blocks, out_partial

    def _forward_static_bt(self, B: int, T: int) -> None:
        """Full multi-pass Looped-MoE forward over static [B]/[T] buffers (100% CUDA-graph capturable)."""
        eng = self.eng
        emb = F.embedding(self.ids_buf[:T], eng.embed_w)
        pbufs = (eng._partial_ping[:T], eng._partial_pong[:T])
        cur_p = 0
        partial = rms_norm_bf16_triton(emb, eng.embed_norm_w, eng.eps, out=pbufs[cur_p])
        n_blocks = 0
        v_seq = 0

        for l_idx in range(eng.core_start):
            eng._cap_fast_taps(l_idx, partial, T)
            n_blocks, partial = self._run_layer_static(
                eng.layers[l_idx], 0, n_blocks, partial, 0, B, T, pbufs[1 - cur_p], v_seq
            )
            cur_p = 1 - cur_p
            v_seq += 1

        prelude_n_blocks = n_blocks
        eng._prelude_part_buf[:T].copy_(partial)

        for off, l_idx in enumerate(range(eng.core_start, eng.core_end)):
            eng._cap_fast_taps(eng.core_start + off, partial, T)
            n_blocks, partial = self._run_layer_static(
                eng.layers[l_idx], 0, n_blocks, partial, 0, B, T, pbufs[1 - cur_p], v_seq
            )
            cur_p = 1 - cur_p
            v_seq += 1

        n_sl = max(0, n_blocks - (prelude_n_blocks + 1))
        p0_msg_count = n_sl + 1
        pass_msg_count = p0_msg_count
        if n_sl > 0:
            eng._p0_msg_bank_buf[:n_sl, :T].copy_(eng._run_blocks_buf[prelude_n_blocks + 1 : n_blocks, :T])
        eng._p0_msg_bank_buf[n_sl, :T].copy_(partial)

        for p_idx in range(1, eng.num_passes):
            src_bank = eng._p0_msg_bank_buf if p_idx == 1 else eng._pass_msg_bank_buf
            msg_count = p0_msg_count if p_idx == 1 else pass_msg_count
            eng._msg_bank_buf[:msg_count, :T].copy_(src_bank[:msg_count, :T])
            n_blocks = prelude_n_blocks
            cur_p = 0
            pbufs[cur_p].copy_(eng._prelude_part_buf[:T])
            partial = pbufs[cur_p]
            first_visit = eng.core_start + p_idx * eng.core_len
            for off, l_idx in enumerate(range(eng.core_start, eng.core_end)):
                eng._cap_fast_taps(first_visit + off, partial, T)
                n_blocks, partial = self._run_layer_static(
                    eng.layers[l_idx], p_idx, n_blocks, partial, msg_count, B, T, pbufs[1 - cur_p], v_seq
                )
                cur_p = 1 - cur_p
                v_seq += 1
            if p_idx + 1 < eng.num_passes:
                n_sl = max(0, n_blocks - (prelude_n_blocks + 1))
                pass_msg_count = n_sl + 1
                if n_sl > 0:
                    eng._pass_msg_bank_buf[:n_sl, :T].copy_(eng._run_blocks_buf[prelude_n_blocks + 1 : n_blocks, :T])
                eng._pass_msg_bank_buf[n_sl, :T].copy_(partial)

        coda_first = eng.core_start + eng.num_passes * eng.core_len
        for off, l_idx in enumerate(range(eng.core_end, eng.n_layers)):
            eng._cap_fast_taps(coda_first + off, partial, T)
            n_blocks, partial = self._run_layer_static(
                eng.layers[l_idx], 0, n_blocks, partial, 0, B, T, pbufs[1 - cur_p], v_seq
            )
            cur_p = 1 - cur_p
            v_seq += 1

        fh_dst = eng.mid_tap_a3[:T] if eng.anchors[3] >= eng.n_visits else eng._coda_out_raw_buf[:T]
        final_h = block_attn_res_triton(
            eng._run_blocks_buf, n_blocks, partial, eng.output_query_scaled, eng.eps,
            norm_w=eng.final_norm_w, out=fh_dst,
        )
        torch.matmul(final_h, eng.unembed_w.T, out=eng._raw_logits_bf16[:T])

    @torch.no_grad()
    def ensure_verify_graph(self, B: int, T: int) -> torch.cuda.CUDAGraph:
        key = (B, T)
        if key in self._verify_graphs:
            return self._verify_graphs[key]
        saved_bp = self.base_pos_buf[:B].clone()
        base_w = T // B
        rem = T % B
        ws = [base_w + (1 if b < rem else 0) for b in range(B)]
        assert all(1 <= w <= self.w_max for w in ws), f"Cannot capture (B={B}, T={T}) with w_max={self.w_max}"
        dummy_trees = [
            CandidateTree([10] * w, list(range(-1, w - 1)), list(range(w)), [0.0] * w) for w in ws
        ]
        self._load_forest_metadata(dummy_trees)
        self.base_pos_buf[:B].fill_(self.req_max_seq - self.w_max - 2)
        torch.cuda.synchronize()

        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                self._forward_static_bt(B, T)
        torch.cuda.current_stream(self.dev).wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._forward_static_bt(B, T)
        torch.cuda.synchronize()
        self.base_pos_buf[:B].copy_(saved_bp)
        self._verify_graphs[key] = g
        return g

    def _load_forest_metadata(self, subtrees: list[CandidateTree]) -> tuple[list[int], list[int], int]:
        B = len(subtrees)
        widths = [tr.width for tr in subtrees]
        T = sum(widths)
        assert T <= self.eng.max_verify_w
        offsets: list[int] = []
        flat_ids: list[int] = []
        flat_req: list[int] = []
        flat_ls: list[int] = []
        flat_td: list[int] = []
        flat_tm: list[int] = []
        flat_tl: list[list[int]] = []
        acc_off = 0
        for b, tr in enumerate(subtrees):
            wb = tr.width
            assert 1 <= wb <= self.w_max, f"Request width {wb} exceeds w_max={self.w_max}"
            offsets.append(acc_off)
            flat_ids.extend(tr.token_ids)
            flat_req.extend([b] * wb)
            flat_ls.extend(range(wb))
            pars = tr.parents
            for i in range(wb):
                d = 0
                m = 1 << i
                p = pars[i]
                anc = [i]
                while p >= 0:
                    d += 1
                    m |= 1 << p
                    anc.append(p)
                    p = pars[p]
                flat_td.append(d)
                flat_tm.append(m)
                lags = [i, 0, 0, 0]
                for lg in (1, 2, 3):
                    if lg < len(anc):
                        lags[lg] = anc[lg]
                    else:
                        lags[lg] = -(lg - (len(anc) - 1))
                flat_tl.append(lags)
            acc_off += wb

        self.ids_buf[:T].copy_(torch.tensor(flat_ids, dtype=torch.long))
        self.req_id_buf[:T].copy_(torch.tensor(flat_req, dtype=torch.int32))
        self.local_slot_buf[:T].copy_(torch.tensor(flat_ls, dtype=torch.int32))
        self.req_offset_buf[:B].copy_(torch.tensor(offsets, dtype=torch.int32))
        self.req_width_buf[:B].copy_(torch.tensor(widths, dtype=torch.int32))
        self.tree_depth_buf[:T].copy_(torch.tensor(flat_td, dtype=torch.int32))
        self.tree_mask_buf[:T].copy_(torch.tensor(flat_tm, dtype=torch.int32))
        self.tree_lags_buf[:T].copy_(torch.tensor(flat_tl, dtype=torch.int32))
        return offsets, widths, T

    @torch.no_grad()
    def verify_forest_batch(
        self,
        subtrees: list[CandidateTree],
        measure_experts: bool = False,
        use_graph: bool = True,
    ) -> tuple[torch.Tensor, list[int], list[int], float]:
        """Replay the CUDA-graphed ragged-batched MoE verifier over B dynamic-width trees."""
        B = len(subtrees)
        T = sum(tr.width for tr in subtrees)
        if use_graph:
            g = self.ensure_verify_graph(B, T)
            offsets, widths, _ = self._load_forest_metadata(subtrees)
            g.replay()
        else:
            offsets, widths, _ = self._load_forest_metadata(subtrees)
            self._forward_static_bt(B, T)
        mean_u = 0.0
        if measure_experts:
            V = self.eng.n_visits
            tk = self._topk_cap[:V, :T].reshape(V, -1)
            mean_u = float(sum(int(torch.unique(tk[v]).numel()) for v in range(V))) / float(V)
        return self.eng._raw_logits_bf16[:T], offsets, widths, mean_u

    def _mtp_base_forward_static(self, B: int) -> None:
        """Batched Native MTP 4-layer transformer + unembed across B requests (100% CUDA-graph capturable)."""
        eng = self.eng
        mtp = eng.mtp
        bs = mtp.block_size
        H = mtp.H
        bp = self.base_pos_buf[:B]
        blk_pos = bp.unsqueeze(1) + eng.mtp_tap_arange[:bs].unsqueeze(0)
        h = mtp.mask_embed.view(1, 1, H).expand(B, bs, H).clone()
        emb0 = F.embedding(self._mtp_anchor_buf[:B], mtp.embed_w)
        h[:, 0, :].copy_(rms_norm_bf16_triton(emb0, eng.embed_norm_w, eng.eps))

        flat_pos = blk_pos.reshape(B * bs)
        group = mtp.n_heads // mtp.n_kv
        rows_p = max(16, triton.next_power_of_2(bs * group))

        for l_idx, lw in enumerate(mtp.layers_w):
            res = h
            h_flat = h.reshape(B * bs, H)
            h_in = rms_norm_bf16_triton(h_flat, lw["in_norm"], mtp.eps)
            q = mtp._apply_rope(
                rms_norm_bf16_triton(F.linear(h_in, lw["q_proj"]).view(B * bs, mtp.n_heads, mtp.head_dim), lw["q_norm"], mtp.eps),
                flat_pos,
            ).view(B, bs, mtp.n_heads, mtp.head_dim)
            kd = mtp._apply_rope(
                rms_norm_bf16_triton(F.linear(h_in, lw["k_proj"]).view(B * bs, mtp.n_kv, mtp.head_dim), lw["k_norm"], mtp.eps),
                flat_pos,
            ).view(B, bs, mtp.n_kv, mtp.head_dim)
            vd = F.linear(h_in, lw["v_proj"]).view(B, bs, mtp.n_kv, mtp.head_dim)

            kc_l = self.mtp_k_ctx[l_idx]
            vc_l = self.mtp_v_ctx[l_idx]
            a_out = self._mtp_attn_out[:B]
            _mtp_block_attn_batched_kernel[(B, mtp.n_kv)](
                q, kc_l, vc_l, kd, vd, bp, a_out,
                mtp.head_dim ** -0.5,
                SQB=q.stride(0), SQ0=q.stride(1), SQ1=q.stride(2),
                SKCB=kc_l.stride(0), SKC0=kc_l.stride(1), SKC1=kc_l.stride(2),
                SKDB=kd.stride(0), SKD0=kd.stride(1), SKD1=kd.stride(2),
                SOB=a_out.stride(0),
                BS=bs, HEADS_K=mtp.n_kv, GROUP=group, ROWS=rows_p, D=mtp.head_dim,
                WINDOW=mtp.win if (l_idx in mtp.local_layers) else -1,
                BLOCK_N=64, num_warps=4, num_stages=2, enable_fp_fusion=False,
            )
            h = res + F.linear(a_out.reshape(B * bs, -1), lw["o_proj"]).view(B, bs, H)
            h_m = rms_norm_bf16_triton(h.reshape(B * bs, H), lw["post_norm"], mtp.eps)
            h = h + F.linear(F.silu(F.linear(h_m, lw["gate"])) * F.linear(h_m, lw["up"]), lw["down"]).view(B, bs, H)

        dh = rms_norm_bf16_triton(h.reshape(B * bs, H), mtp.norm_w, mtp.eps).view(B, bs, H)
        self._mtp_draft_hs[:B].copy_(dh)
        self._mtp_base_lgs[:B].copy_(F.linear(dh[:, 1:, :].reshape(B * (bs - 1), H), mtp.unembed_w).view(B, bs - 1, -1))
        last_taps = self.mtp_ctx_taps[self._b_arange[:B], (bp - 1).clamp(min=0)]
        mixed = torch.einsum("bhc,h->bc", last_taps.float(), mtp.fuse_alpha[-1]).to(torch.bfloat16)
        self._mtp_f_rnns[:B].copy_(rms_norm_bf16_triton(mixed, mtp.dflare_norm_w, mtp.eps))

    @torch.no_grad()
    def run_batched_native_mtp_base(self, B: int, use_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run CUDA-graphed batched Native MTP base transformer for all B requests in < 1 ms."""
        assert self.with_native_mtp
        self._mtp_anchor_buf[:B].copy_(torch.tensor(self.cur_toks[:B], dtype=torch.long))
        if use_graph:
            if B not in self._mtp_graphs:
                self.base_pos_buf[:B].clamp_(min=1)
                s = torch.cuda.Stream(device=self.dev)
                s.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self._mtp_base_forward_static(B)
                torch.cuda.current_stream(self.dev).wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._mtp_base_forward_static(B)
                torch.cuda.synchronize()
                self._mtp_graphs[B] = g
            self._mtp_graphs[B].replay()
        else:
            self._mtp_base_forward_static(B)
        return self._mtp_draft_hs[:B], self._mtp_base_lgs[:B], self._mtp_f_rnns[:B]

    @torch.no_grad()
    def commit_batch_fast(
        self,
        offsets: list[int],
        paths: list[list[int]],
        bonus_toks: list[int],
        with_native_mtp: bool = False,
        with_dflash_taps: bool = False,
    ) -> None:
        """Fast batched commit: compacts off-spine KV/ShortConv and updates drafter context caches."""
        eng, dev = self.eng, self.dev
        B = len(paths)
        all_gidx: list[int] = []
        all_b: list[int] = []
        all_pos: list[int] = []

        for b in range(B):
            path_idx = paths[b]
            adv = len(path_idx)
            cur_len = self.cur_lens[b]
            if path_idx != list(range(adv)):
                self._compact_base.fill_(cur_len)
                self._compact_len.fill_(adv)
                self._compact_path[:adv].copy_(torch.tensor(path_idx, dtype=torch.int32, device=dev))
                compact_tree_kv_hist_triton(
                    self.k_cache[b], self.v_cache[b],
                    self.ks_hist[b], self.vs_hist[b],
                    self.as_hist[b], self.ms_hist[b],
                    self._compact_base, self._compact_path[:adv], self._compact_len,
                )
            off = offsets[b]
            for j, pi in enumerate(path_idx):
                all_gidx.append(off + pi)
                all_b.append(b)
                all_pos.append(cur_len + j)

            if with_dflash_taps and eng._dflash_tap_buf is not None:
                gidx_b = torch.tensor([off + pi for pi in path_idx], dtype=torch.long, device=dev)
                new_feat = eng._dflash_tap_buf.index_select(0, gidx_b).clone()
                self.dflash_pending_feat[b] = new_feat
                self.dflash_feat_start[b] = cur_len
                if self.dflash_prefix_feat[b] is not None:
                    self.dflash_prefix_feat[b] = torch.cat([self.dflash_prefix_feat[b], new_feat], dim=0)

            self.cur_lens[b] = cur_len + adv
            self.cur_toks[b] = int(bonus_toks[b])

        if with_native_mtp and self.with_native_mtp and all_gidx:
            mtp = eng.mtp
            g_t = torch.tensor(all_gidx, dtype=torch.long, device=dev)
            b_t = torch.tensor(all_b, dtype=torch.long, device=dev)
            p_t = torch.tensor(all_pos, dtype=torch.long, device=dev)
            taps = torch.stack(
                [
                    eng.mid_tap_a0.index_select(0, g_t),
                    eng.mid_tap_a1.index_select(0, g_t),
                    eng.mid_tap_a2.index_select(0, g_t),
                    eng.mid_tap_a3.index_select(0, g_t),
                ],
                dim=1,
            )
            self.mtp_ctx_taps[b_t, p_t] = taps
            n_tot = len(all_gidx)
            for l_idx, lw in enumerate(mtp.layers_w):
                mixed = torch.einsum("thc,h->tc", taps.float(), mtp.fuse_alpha[l_idx]).to(torch.bfloat16)
                cn = rms_norm_bf16_triton(mixed, lw["dflare_w"], mtp.eps)
                kc = F.linear(cn, lw["k_proj_ctx"]).view(n_tot, mtp.n_kv, mtp.head_dim)
                kc = mtp._apply_rope(rms_norm_bf16_triton(kc, lw["k_norm_ctx"], mtp.eps), p_t)
                vc = F.linear(cn, lw["v_proj_ctx"]).view(n_tot, mtp.n_kv, mtp.head_dim)
                self.mtp_k_ctx[l_idx, b_t, p_t] = kc
                self.mtp_v_ctx[l_idx, b_t, p_t] = vc

        self.base_pos_buf[:B].copy_(torch.tensor(self.cur_lens[:B], dtype=torch.long))
