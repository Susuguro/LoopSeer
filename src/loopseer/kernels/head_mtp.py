from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _philox_gumbel_1d(pos_i64, cols_i64, seed_i64):
    """Counter-based Gumbel(0, 1) variate bit-identical to ``philox_gumbel_torch``."""
    M32: tl.constexpr = 4294967295
    c32 = cols_i64 & M32
    p32 = pos_i64 & M32
    s32 = seed_i64 & M32
    h = ((c32 * 1597334677) ^ (p32 * 951274213) ^ s32) & M32
    h = ((h ^ (h >> 16)) * 1812433253) & M32
    h = ((h ^ (h >> 15)) * 1597334677) & M32
    h = (h ^ (h >> 16)) & M32
    u = ((h >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
    u = tl.minimum(tl.maximum(u, 1e-6), 0.999999)
    return -libdevice.log(-libdevice.log(u))


def philox_gumbel_torch(pos: torch.Tensor, cols: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch Gumbel(0, 1) variate matching Triton ``_philox_gumbel_1d``."""
    m32 = 4294967295
    c32 = cols.to(torch.int64) & m32
    p32 = pos.to(torch.int64) & m32
    s32 = seed.to(torch.int64) & m32
    h = ((c32 * 1597334677) ^ (p32 * 951274213) ^ s32) & m32
    h = ((h ^ (h >> 16)) * 1812433253) & m32
    h = ((h ^ (h >> 15)) * 1597334677) & m32
    h = (h ^ (h >> 16)) & m32
    u = ((h >> 8).to(torch.float32) + 0.5) * (1.0 / 16777216.0)
    u = torch.clamp(u, 1e-6, 0.999999)
    return -torch.log(-torch.log(u))


@triton.jit
def _softcap_top2_stage1_kernel(
    RawLogits,
    OutLogits,
    PMax1,
    PIdx1,
    PMax2,
    BasePosPtr,
    InvTempPtr,
    SeedPtr,
    TreeDepth,
    softcap,
    V,
    NCHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    USE_SAMPLING: tl.constexpr,
    HAS_TREE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chk = tl.program_id(1).to(tl.int64)
    cols = chk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < V
    raw = tl.load(RawLogits + row * V + cols, mask, other=float("-inf")).to(tl.float32)
    cap_lg = tl.where(mask, softcap * libdevice.tanh(raw / softcap), float("-inf"))
    if WRITE_OUT:
        tl.store(OutLogits + row * V + cols, cap_lg, mask)
    if USE_SAMPLING:
        inv_t = tl.load(InvTempPtr).to(tl.float32)
        if inv_t > 0.0:
            bp = tl.load(BasePosPtr).to(tl.int64)
            sd = tl.load(SeedPtr).to(tl.int64)
            d_row = tl.load(TreeDepth + row).to(tl.int64) if HAS_TREE else row
            g = _philox_gumbel_1d(bp + 1 + d_row, cols, sd)
            score = tl.where(mask, cap_lg * inv_t + g, float("-inf"))
        else:
            score = cap_lg
    else:
        score = cap_lg
    v1 = tl.max(score, 0)
    has1 = score == v1
    idx1 = tl.min(tl.where(has1, cols, V + 1), 0)
    sc_no1 = tl.where(cols == idx1, float("-inf"), score)
    v2 = tl.max(sc_no1, 0)
    off = row * NCHUNKS + chk
    tl.store(PMax1 + off, v1)
    tl.store(PIdx1 + off, idx1.to(tl.int64))
    tl.store(PMax2 + off, v2)


@triton.jit
def _softcap_top2_stage2_kernel(
    PMax1,
    PIdx1,
    PMax2,
    OutTop1,
    OutMargin,
    InvTempPtr,
    NCHUNKS: tl.constexpr,
    NCHUNKS_P: tl.constexpr,
    USE_SAMPLING: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cs = tl.arange(0, NCHUNKS_P)
    mask = cs < NCHUNKS
    offs = row * NCHUNKS + cs
    m1 = tl.load(PMax1 + offs, mask, other=float("-inf"))
    i1 = tl.load(PIdx1 + offs, mask, other=999999999)
    m2 = tl.load(PMax2 + offs, mask, other=float("-inf"))

    g_m1 = tl.max(m1, 0)
    win_idx = tl.min(tl.where(m1 == g_m1, i1, 999999999), 0)
    cand2 = tl.where(i1 == win_idx, m2, m1)
    g_m2 = tl.max(cand2, 0)
    margin = g_m1 - g_m2
    if USE_SAMPLING:
        inv_t = tl.load(InvTempPtr).to(tl.float32)
        if inv_t > 0.0:
            margin = margin / inv_t
    tl.store(OutTop1 + row, win_idx)
    tl.store(OutMargin + row, margin)


@triton.jit
def _mtp_rnn_pack_kernel(
    RnnS,
    MarkovW1,
    PrevTokPtr,
    DraftHs,
    FRnn,
    OutInp,
    RANK: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Pack [rnn_s (256), markov_w1[prev_tok] (256), draft_h[s+1] (H), f_rnn (H)] into OutInp."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    if pid == 0:
        mask = cols < RANK
        v = tl.load(RnnS + cols, mask, other=0.0)
        tl.store(OutInp + cols, v, mask)
    elif pid == 1:
        mask = cols < RANK
        tok = tl.load(PrevTokPtr).to(tl.int64)
        v = tl.load(MarkovW1 + tok * RANK + cols, mask, other=0.0).to(tl.bfloat16)
        tl.store(OutInp + RANK + cols, v, mask)
    elif pid < 2 + (H // BLOCK):
        c0 = (pid - 2) * BLOCK + cols
        mask = c0 < H
        v = tl.load(DraftHs + c0, mask, other=0.0)
        tl.store(OutInp + 2 * RANK + c0, v, mask)
    else:
        c0 = (pid - 2 - (H // BLOCK)) * BLOCK + cols
        mask = c0 < H
        v = tl.load(FRnn + c0, mask, other=0.0)
        tl.store(OutInp + 2 * RANK + H + c0, v, mask)


@triton.jit
def _mtp_rnn_gates_kernel(
    Proj,
    RnnS,
    LatentOut,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Update rnn_s in-place and produce BF16 latent = tanh(o_r) in 1 launch."""
    cols = tl.arange(0, BLOCK)
    mask = cols < RANK
    g_r = tl.load(Proj + cols, mask, other=0.0).to(tl.float32)
    c_r = tl.load(Proj + RANK + cols, mask, other=0.0).to(tl.float32)
    o_r = tl.load(Proj + 2 * RANK + cols, mask, other=0.0).to(tl.float32)
    rs = tl.load(RnnS + cols, mask, other=0.0).to(tl.float32)
    g = 1.0 / (1.0 + libdevice.exp(-g_r))
    rs_new = (g * rs + (1.0 - g) * libdevice.tanh(c_r)).to(tl.bfloat16)
    lat = libdevice.tanh(o_r).to(tl.bfloat16)
    tl.store(RnnS + cols, rs_new, mask)
    tl.store(LatentOut + cols, lat, mask)


@triton.jit
def _mtp_markov_argmax_stage1_kernel(
    BaseLgRow,
    BiasLgRow,
    PMax1,
    PIdx1,
    PMax2,
    PIdx2,
    CtxLenPtr,
    InvTempPtr,
    SeedPtr,
    s_idx,
    softcap,
    V,
    BLOCK: tl.constexpr,
    WRITE_MARGIN: tl.constexpr,
    USE_SAMPLING: tl.constexpr,
    SAVE_TOP2: tl.constexpr,
):
    chk = tl.program_id(0).to(tl.int64)
    cols = chk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < V
    a = tl.load(BaseLgRow + cols, mask, other=float("-inf")).to(tl.float32)
    b = tl.load(BiasLgRow + cols, mask, other=0.0).to(tl.float32)
    raw = a + b
    if USE_SAMPLING:
        inv_t = tl.load(InvTempPtr).to(tl.float32)
        if inv_t > 0.0:
            cap_lg = softcap * libdevice.tanh(raw / softcap)
            ctx_len = tl.load(CtxLenPtr).to(tl.int64)
            sd = tl.load(SeedPtr).to(tl.int64)
            g = _philox_gumbel_1d(ctx_len + 1 + s_idx, cols, sd)
            lg = tl.where(mask, cap_lg * inv_t + g, float("-inf"))
        else:
            lg = tl.where(mask, raw, float("-inf"))
    else:
        lg = tl.where(mask, raw, float("-inf"))
    v1 = tl.max(lg, 0)
    idx1 = tl.min(tl.where(lg == v1, cols, V + 1), 0)
    tl.store(PMax1 + chk, v1)
    tl.store(PIdx1 + chk, idx1.to(tl.int64))
    if WRITE_MARGIN or SAVE_TOP2:
        sc2 = tl.where(cols == idx1, float("-inf"), lg)
        v2 = tl.max(sc2, 0)
        tl.store(PMax2 + chk, v2)
        if SAVE_TOP2:
            idx2 = tl.min(tl.where(sc2 == v2, cols, V + 1), 0)
            tl.store(PIdx2 + chk, idx2.to(tl.int64))


@triton.jit
def _mtp_markov_argmax_stage2_kernel(
    PMax1,
    PIdx1,
    PMax2,
    PIdx2,
    OutDraftPtr,
    OutBlk8Ptr,
    OutMarginPtr,
    OutTop2Ptr,
    InvTempPtr,
    softcap,
    s_idx,
    NCHUNKS: tl.constexpr,
    NCHUNKS_P: tl.constexpr,
    WRITE_MARGIN: tl.constexpr,
    USE_SAMPLING: tl.constexpr,
    SAVE_TOP2: tl.constexpr,
):
    cs = tl.arange(0, NCHUNKS_P)
    mask = cs < NCHUNKS
    m1 = tl.load(PMax1 + cs, mask, other=float("-inf"))
    i1 = tl.load(PIdx1 + cs, mask, other=999999999)
    gm = tl.max(m1, 0)
    win = tl.min(tl.where(m1 == gm, i1, 999999999), 0)
    tl.store(OutDraftPtr + s_idx, win)
    tl.store(OutBlk8Ptr + 1 + s_idx, win)
    if WRITE_MARGIN or SAVE_TOP2:
        m2 = tl.load(PMax2 + cs, mask, other=float("-inf"))
        cand2 = tl.where(i1 == win, m2, m1)
        gm2 = tl.max(cand2, 0)
        if SAVE_TOP2:
            i2 = tl.load(PIdx2 + cs, mask, other=999999999)
            cand2_i = tl.where(i1 == win, i2, i1)
            win2 = tl.min(tl.where(cand2 == gm2, cand2_i, 999999999), 0)
            tl.store(OutTop2Ptr + s_idx, win2)
        if WRITE_MARGIN:
            if USE_SAMPLING:
                inv_t = tl.load(InvTempPtr).to(tl.float32)
                if inv_t > 0.0:
                    margin = (gm - gm2) / inv_t
                else:
                    margin = softcap * (libdevice.tanh(gm / softcap) - libdevice.tanh(gm2 / softcap))
            else:
                margin = softcap * (libdevice.tanh(gm / softcap) - libdevice.tanh(gm2 / softcap))
            tl.store(OutMarginPtr + s_idx, margin)


def mtp_markov_step_triton(
    s_idx: int,
    prev_tok_ptr: torch.Tensor,
    rnn_s: torch.Tensor,
    markov_w1: torch.Tensor,
    draft_h_s: torch.Tensor,
    f_rnn: torch.Tensor,
    inp_buf: torch.Tensor,
    rnn_proj_w: torch.Tensor,
    rnn_proj_b: torch.Tensor,
    proj_buf: torch.Tensor,
    latent_buf: torch.Tensor,
    fold_w_t: torch.Tensor,
    fold_b: torch.Tensor,
    bias_buf: torch.Tensor,
    base_lg_row: torch.Tensor,
    draft_out: torch.Tensor,
    blk8_gpu: torch.Tensor,
    pmax1_row: torch.Tensor,
    pidx1_row: torch.Tensor,
    pmax2_row: torch.Tensor | None = None,
    draft_margin_out: torch.Tensor | None = None,
    ctx_len_ptr: torch.Tensor | None = None,
    inv_temp_ptr: torch.Tensor | None = None,
    seed_ptr: torch.Tensor | None = None,
    softcap: float = 30.0,
    pidx2_row: torch.Tensor | None = None,
    top2_out: torch.Tensor | None = None,
    out_slot: int | None = None,
    out_buf_offset: int = 1,
) -> torch.Tensor:
    """Fused Markov RNN + addmm + 2-stage vocab argmax writing draft_out/blk8_gpu/margin/top2."""
    rank = int(rnn_s.numel())
    H = int(draft_h_s.numel())
    V = int(base_lg_row.numel())
    n_ctas = 2 + 2 * (H // 256)
    _mtp_rnn_pack_kernel[(n_ctas,)](
        rnn_s,
        markov_w1,
        prev_tok_ptr,
        draft_h_s,
        f_rnn,
        inp_buf,
        RANK=rank,
        H=H,
        BLOCK=256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    torch.addmm(rnn_proj_b, inp_buf.unsqueeze(0), rnn_proj_w.T, out=proj_buf.unsqueeze(0))
    _mtp_rnn_gates_kernel[(1,)](
        proj_buf,
        rnn_s,
        latent_buf,
        RANK=rank,
        BLOCK=triton.next_power_of_2(rank),
        num_warps=4,
        enable_fp_fusion=False,
    )
    torch.addmm(fold_b, latent_buf.unsqueeze(0), fold_w_t, out=bias_buf.unsqueeze(0))
    BLOCK = 1024
    nchunks = triton.cdiv(V, BLOCK)
    slot_w = int(s_idx if out_slot is None else out_slot)
    write_margin = pmax2_row is not None and draft_margin_out is not None
    save_top2 = pmax2_row is not None and pidx2_row is not None and top2_out is not None
    use_sampling = ctx_len_ptr is not None and inv_temp_ptr is not None and seed_ptr is not None
    _mtp_markov_argmax_stage1_kernel[(nchunks,)](
        base_lg_row,
        bias_buf,
        pmax1_row,
        pidx1_row,
        pmax2_row if (write_margin or save_top2) else pmax1_row,
        pidx2_row if save_top2 else pidx1_row,
        ctx_len_ptr if use_sampling else pidx1_row,
        inv_temp_ptr if use_sampling else pmax1_row,
        seed_ptr if use_sampling else pidx1_row,
        s_idx,
        float(softcap),
        V,
        BLOCK=BLOCK,
        WRITE_MARGIN=write_margin,
        USE_SAMPLING=use_sampling,
        SAVE_TOP2=save_top2,
        num_warps=8,
        enable_fp_fusion=False,
    )
    _mtp_markov_argmax_stage2_kernel[(1,)](
        pmax1_row,
        pidx1_row,
        pmax2_row if (write_margin or save_top2) else pmax1_row,
        pidx2_row if save_top2 else pidx1_row,
        draft_out,
        blk8_gpu[out_buf_offset - 1 :],
        draft_margin_out if write_margin else pmax1_row,
        top2_out if save_top2 else pidx1_row,
        inv_temp_ptr if use_sampling else pmax1_row,
        float(softcap),
        slot_w,
        NCHUNKS=nchunks,
        NCHUNKS_P=triton.next_power_of_2(nchunks),
        WRITE_MARGIN=write_margin,
        USE_SAMPLING=use_sampling,
        SAVE_TOP2=save_top2,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return draft_out[slot_w : slot_w + 1]


def softcap_and_top2_triton(
    raw_logits: torch.Tensor,
    softcap: float,
    logits_fp32_out: torch.Tensor | None,
    top1_out: torch.Tensor,
    margin_out: torch.Tensor,
    pmax1: torch.Tensor,
    pidx1: torch.Tensor,
    pmax2: torch.Tensor,
    base_pos_ptr: torch.Tensor | None = None,
    inv_temp_ptr: torch.Tensor | None = None,
    seed_ptr: torch.Tensor | None = None,
    tree_depth: torch.Tensor | None = None,
) -> None:
    """Single-pass ``softcap * tanh(x / softcap)`` + exact top-1 / margin (with TreeDepth Gumbel-Max)."""
    T, V = raw_logits.shape
    BLOCK = 1024
    nchunks = triton.cdiv(V, BLOCK)
    use_sampling = base_pos_ptr is not None and inv_temp_ptr is not None and seed_ptr is not None
    has_tree = tree_depth is not None
    _softcap_top2_stage1_kernel[(T, nchunks)](
        raw_logits,
        logits_fp32_out if logits_fp32_out is not None else raw_logits,
        pmax1,
        pidx1,
        pmax2,
        base_pos_ptr if use_sampling else top1_out,
        inv_temp_ptr if use_sampling else pmax1,
        seed_ptr if use_sampling else top1_out,
        tree_depth if has_tree else top1_out,
        softcap,
        V,
        NCHUNKS=nchunks,
        BLOCK=BLOCK,
        WRITE_OUT=(logits_fp32_out is not None),
        USE_SAMPLING=use_sampling,
        HAS_TREE=has_tree,
        num_warps=8,
        enable_fp_fusion=False,
    )
    _softcap_top2_stage2_kernel[(T,)](
        pmax1,
        pidx1,
        pmax2,
        top1_out,
        margin_out,
        inv_temp_ptr if use_sampling else pmax1,
        NCHUNKS=nchunks,
        NCHUNKS_P=triton.next_power_of_2(nchunks),
        USE_SAMPLING=use_sampling,
        num_warps=4,
        enable_fp_fusion=False,
    )
