from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _build_topology_kernel(
    parents_ptr,
    depth_ptr,
    mask_ptr,
    lags_ptr,
    W: tl.constexpr,
):
    """Single-threadblock exact causal topology builder (depth, bitmask, 4-tap ShortConv lags)."""
    tl.store(depth_ptr + 0, 0)
    tl.store(mask_ptr + 0, 1)
    tl.store(lags_ptr + 0, 0)
    tl.store(lags_ptr + 1, -1)
    tl.store(lags_ptr + 2, -2)
    tl.store(lags_ptr + 3, -3)

    for i in tl.static_range(1, W):
        p = tl.load(parents_ptr + i)
        dp = tl.load(depth_ptr + p)
        mp = tl.load(mask_ptr + p)
        tl.store(depth_ptr + i, dp + 1)
        tl.store(mask_ptr + i, mp | (1 << i))
        tl.store(lags_ptr + i * 4 + 0, i)
        cur = p
        for k in tl.static_range(1, 4):
            tl.store(lags_ptr + i * 4 + k, cur)
            if cur > 0:
                cur = tl.load(parents_ptr + cur)
            else:
                cur = cur - 1


def build_topology_triton(
    parents: torch.Tensor,
    out_depth: torch.Tensor,
    out_mask: torch.Tensor,
    out_lags: torch.Tensor,
) -> None:
    """Fused 1-launch causal tree topology builder (~0.01 ms vs ~0.29 ms eager PyTorch ops)."""
    w = int(parents.shape[0])
    _build_topology_kernel[(1,)](parents, out_depth, out_mask, out_lags, W=w, num_warps=1)


@triton.jit
def _frontier_pop_kernel(
    c_score_ptr,
    c_tok_ptr,
    c_par_ptr,
    c_dep_ptr,
    ids_ptr,
    parents_ptr,
    depths_ptr,
    scores_ptr,
    out_bf_ptr,
    step: tl.constexpr,
    N_CAND: tl.constexpr,
):
    """Pop highest-scoring frontier candidate into tree slot ``step`` and mask it to -1e9."""
    best_i = 0
    best_s = -1.0e30
    for idx in tl.static_range(0, N_CAND):
        sc = tl.load(c_score_ptr + idx)
        if sc > best_s:
            best_s = sc
            best_i = idx
    tl.store(c_score_ptr + best_i, -1.0e9)
    tl.store(ids_ptr + step, tl.load(c_tok_ptr + best_i))
    tl.store(parents_ptr + step, tl.load(c_par_ptr + best_i))
    tl.store(depths_ptr + step, tl.load(c_dep_ptr + best_i))
    tl.store(scores_ptr + step, best_s)
    tl.store(out_bf_ptr + 0, best_i)


@triton.jit
def _frontier_push_kernel(
    vals_ptr,
    toks_ptr,
    depths_ptr,
    scores_ptr,
    c_score_ptr,
    c_tok_ptr,
    c_par_ptr,
    c_dep_ptr,
    step: tl.constexpr,
    K: tl.constexpr,
    MAX_D: tl.constexpr,
):
    """Push K children of tree slot ``step`` into frontier slots ``[step*K .. (step+1)*K)``."""
    d_cur = tl.load(depths_ptr + step)
    s_cur = tl.load(scores_ptr + step)
    base = step * K
    too_deep = d_cur >= MAX_D
    for j in tl.static_range(0, K):
        v = tl.load(vals_ptr + j)
        tid = tl.load(toks_ptr + j)
        sc = tl.where(too_deep, -1.0e9, s_cur + v)
        tl.store(c_score_ptr + base + j, sc)
        tl.store(c_tok_ptr + base + j, tid)
        tl.store(c_par_ptr + base + j, step)
        tl.store(c_dep_ptr + base + j, d_cur + 1)


def frontier_pop_triton(
    c_score: torch.Tensor,
    c_tok: torch.Tensor,
    c_par: torch.Tensor,
    c_dep: torch.Tensor,
    ids: torch.Tensor,
    parents: torch.Tensor,
    depths: torch.Tensor,
    scores: torch.Tensor,
    out_bf: torch.Tensor,
    step: int,
) -> None:
    """Single-kernel frontier pop for CUDA-Graphed best-first beam trees."""
    _frontier_pop_kernel[(1,)](
        c_score, c_tok, c_par, c_dep, ids, parents, depths, scores, out_bf,
        step=int(step), N_CAND=int(c_score.shape[0]), num_warps=1,
    )


def frontier_push_triton(
    vals: torch.Tensor,
    toks: torch.Tensor,
    depths: torch.Tensor,
    scores: torch.Tensor,
    c_score: torch.Tensor,
    c_tok: torch.Tensor,
    c_par: torch.Tensor,
    c_dep: torch.Tensor,
    step: int,
    max_d: int,
) -> None:
    """Single-kernel frontier push for CUDA-Graphed best-first beam trees."""
    _frontier_push_kernel[(1,)](
        vals, toks, depths, scores, c_score, c_tok, c_par, c_dep,
        step=int(step), K=int(vals.shape[0]), MAX_D=int(max_d), num_warps=1,
    )


@triton.jit
def _vocab_topk_lse_stage1_kernel(
    lg_ptr,
    blk_m_ptr,
    blk_s_ptr,
    blk_v_ptr,
    blk_i_ptr,
    V,
    inv_temp,
    BLOCK: tl.constexpr,
    K_USE: tl.constexpr,
):
    """Stage 1: parallel full-vocab reduction computing exact block (max, sum_exp) and top-K."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    x = tl.load(lg_ptr + offs, mask=mask, other=-1.0e30).to(tl.float32) * inv_temp
    m = tl.max(x, axis=0)
    s = tl.sum(tl.where(mask, tl.exp(x - m), 0.0), axis=0)
    tl.store(blk_m_ptr + pid, m)
    tl.store(blk_s_ptr + pid, s)

    x_cur = x
    local_offs = tl.arange(0, BLOCK)
    for j in tl.static_range(0, K_USE):
        bp = tl.argmax(x_cur, axis=0)
        bv = tl.max(x_cur, axis=0)
        tl.store(blk_v_ptr + pid * K_USE + j, bv)
        tl.store(blk_i_ptr + pid * K_USE + j, pid * BLOCK + bp)
        x_cur = tl.where(local_offs == bp, -1.0e30, x_cur)


@triton.jit
def _vocab_topk_lse_stage2_push_kernel(
    blk_m_ptr,
    blk_s_ptr,
    blk_v_ptr,
    blk_i_ptr,
    depths_ptr,
    scores_ptr,
    c_score_ptr,
    c_tok_ptr,
    c_par_ptr,
    c_dep_ptr,
    N_BLKS: tl.constexpr,
    N_BLKS_PAD: tl.constexpr,
    N_CAND_S1: tl.constexpr,
    N_CAND_PAD: tl.constexpr,
    step: tl.constexpr,
    K_USE: tl.constexpr,
    MAX_D: tl.constexpr,
):
    """Stage 2: exact global full-vocab LSE + global top-K + direct frontier push."""
    b_offs = tl.arange(0, N_BLKS_PAD)
    b_mask = b_offs < N_BLKS
    bm = tl.load(blk_m_ptr + b_offs, mask=b_mask, other=-1.0e30)
    bs = tl.load(blk_s_ptr + b_offs, mask=b_mask, other=0.0)
    gm = tl.max(bm, axis=0)
    lse = gm + tl.log(tl.sum(tl.where(b_mask, bs * tl.exp(bm - gm), 0.0), axis=0))

    c_offs = tl.arange(0, N_CAND_PAD)
    c_mask = c_offs < N_CAND_S1
    cv = tl.load(blk_v_ptr + c_offs, mask=c_mask, other=-1.0e30)
    ci = tl.load(blk_i_ptr + c_offs, mask=c_mask, other=0)

    d_cur = tl.load(depths_ptr + step)
    s_cur = tl.load(scores_ptr + step)
    too_deep = d_cur >= MAX_D
    base = step * K_USE

    v_cur = cv
    for j in tl.static_range(0, K_USE):
        bp = tl.argmax(v_cur, axis=0)
        bv = tl.max(v_cur, axis=0)
        btok = tl.sum(tl.where(c_offs == bp, ci, 0), axis=0)
        sc = tl.where(too_deep, -1.0e9, s_cur + (bv - lse))
        tl.store(c_score_ptr + base + j, sc)
        tl.store(c_tok_ptr + base + j, btok)
        tl.store(c_par_ptr + base + j, step)
        tl.store(c_dep_ptr + base + j, d_cur + 1)
        v_cur = tl.where(c_offs == bp, -1.0e30, v_cur)


def vocab_topk_lse_push_triton(
    lg: torch.Tensor,
    depths: torch.Tensor,
    scores: torch.Tensor,
    c_score: torch.Tensor,
    c_tok: torch.Tensor,
    c_par: torch.Tensor,
    c_dep: torch.Tensor,
    blk_m: torch.Tensor,
    blk_s: torch.Tensor,
    blk_v: torch.Tensor,
    blk_i: torch.Tensor,
    step: int,
    k_use: int,
    max_d: int,
    inv_temp: float = 1.0,
) -> None:
    """Fast exact full-vocab log_softmax + top-K + frontier push (~15 us vs ~70 us torch.topk(16))."""
    v_sz = int(lg.numel())
    block = 1024
    n_blks = (v_sz + block - 1) // block
    n_blks_pad = 1 << (n_blks - 1).bit_length()
    n_cand_s1 = n_blks * int(k_use)
    n_cand_pad = 1 << (n_cand_s1 - 1).bit_length()
    _vocab_topk_lse_stage1_kernel[(n_blks,)](
        lg, blk_m, blk_s, blk_v, blk_i,
        v_sz, float(inv_temp),
        BLOCK=block, K_USE=int(k_use), num_warps=4,
    )
    _vocab_topk_lse_stage2_push_kernel[(1,)](
        blk_m, blk_s, blk_v, blk_i,
        depths, scores, c_score, c_tok, c_par, c_dep,
        N_BLKS=n_blks, N_BLKS_PAD=n_blks_pad,
        N_CAND_S1=n_cand_s1, N_CAND_PAD=n_cand_pad,
        step=int(step), K_USE=int(k_use), MAX_D=int(max_d), num_warps=4,
    )


@triton.jit
def _dflash2_beam_tree_kernel(
    anchor_ptr,
    cand_v_ptr,
    cand_i_ptr,
    succ_scaled_ptr,
    pred_w_ptr,
    ids_ptr,
    parents_ptr,
    depths_ptr,
    scores_ptr,
    td_ptr,
    tm_ptr,
    tl_ptr,
    c_score_ptr,
    c_tok_ptr,
    c_par_ptr,
    c_dep_ptr,
    inv_temp,
    softcap,
    W: tl.constexpr,
    K_USE: tl.constexpr,
    MAX_D: tl.constexpr,
    K_TOP: tl.constexpr,
    R_DIM: tl.constexpr,
    N_CAND: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
):
    """Single-kernel DFlash-2 best-first beam tree + exact causal topology builder (~20 us)."""
    offs_k = tl.arange(0, K_TOP)
    offs_r = tl.arange(0, R_DIM)

    for idx in tl.static_range(0, N_CAND):
        tl.store(c_score_ptr + idx, -1.0e9)

    anc = tl.load(anchor_ptr + 0)
    tl.store(ids_ptr + 0, anc)
    tl.store(parents_ptr + 0, -1)
    tl.store(depths_ptr + 0, 0)
    tl.store(scores_ptr + 0, 0.0)

    for step in tl.static_range(0, W):
        if step == 0:
            cur_tok = anc
            cur_d = 0
            cur_s = 0.0
        else:
            best_i = 0
            best_s = -1.0e30
            for idx in tl.static_range(0, N_CAND):
                sc_i = tl.load(c_score_ptr + idx)
                if sc_i > best_s:
                    best_s = sc_i
                    best_i = idx
            tl.store(c_score_ptr + best_i, -1.0e9)
            cur_tok = tl.load(c_tok_ptr + best_i)
            cur_par = tl.load(c_par_ptr + best_i)
            cur_d = tl.load(c_dep_ptr + best_i)
            cur_s = best_s
            tl.store(ids_ptr + step, cur_tok)
            tl.store(parents_ptr + step, cur_par)
            tl.store(depths_ptr + step, cur_d)
            tl.store(scores_ptr + step, cur_s)

        if step < W - 1:
            slot = tl.minimum(cur_d, MAX_D - 1)
            pred_v = tl.load(pred_w_ptr + cur_tok * R_DIM + offs_r).to(tl.float32)
            succ_m = tl.load(succ_scaled_ptr + (slot * K_TOP + offs_k[:, None]) * R_DIM + offs_r[None, :])
            cv = tl.load(cand_v_ptr + slot * K_TOP + offs_k)
            ci = tl.load(cand_i_ptr + slot * K_TOP + offs_k)
            raw_sc = cv + tl.sum(succ_m * pred_v[None, :], axis=1)
            if USE_SOFTCAP:
                raw_sc = softcap * libdevice.tanh(raw_sc / softcap)
            sc = raw_sc * inv_temp
            mx = tl.max(sc, axis=0)
            lse = mx + tl.log(tl.sum(tl.exp(sc - mx), axis=0))
            lp_cur = sc - lse
            too_deep = cur_d >= MAX_D
            base = step * K_USE
            for j in tl.static_range(0, K_USE):
                bp = tl.argmax(lp_cur, axis=0)
                blp = tl.max(lp_cur, axis=0)
                btok = tl.sum(tl.where(offs_k == bp, ci, 0), axis=0)
                sc_push = tl.where(too_deep, -1.0e9, cur_s + blp)
                tl.store(c_score_ptr + base + j, sc_push)
                tl.store(c_tok_ptr + base + j, btok)
                tl.store(c_par_ptr + base + j, step)
                tl.store(c_dep_ptr + base + j, cur_d + 1)
                lp_cur = tl.where(offs_k == bp, -1.0e30, lp_cur)

    tl.store(td_ptr + 0, 0)
    tl.store(tm_ptr + 0, 1)
    tl.store(tl_ptr + 0, 0)
    tl.store(tl_ptr + 1, -1)
    tl.store(tl_ptr + 2, -2)
    tl.store(tl_ptr + 3, -3)
    for i in tl.static_range(1, W):
        p = tl.load(parents_ptr + i)
        dp = tl.load(td_ptr + p)
        mp = tl.load(tm_ptr + p)
        tl.store(td_ptr + i, dp + 1)
        tl.store(tm_ptr + i, mp | (1 << i))
        tl.store(tl_ptr + i * 4 + 0, i)
        cur = p
        for k in tl.static_range(1, 4):
            tl.store(tl_ptr + i * 4 + k, cur)
            if cur > 0:
                cur = tl.load(parents_ptr + cur)
            else:
                cur = cur - 1


def dflash2_beam_tree_triton(
    anchor_t: torch.Tensor,
    cand_v: torch.Tensor,
    cand_i: torch.Tensor,
    succ_scaled: torch.Tensor,
    pred_w: torch.Tensor,
    out_ids: torch.Tensor,
    out_parents: torch.Tensor,
    out_depths: torch.Tensor,
    out_scores: torch.Tensor,
    out_td: torch.Tensor,
    out_tm: torch.Tensor,
    out_tl: torch.Tensor,
    c_score: torch.Tensor,
    c_tok: torch.Tensor,
    c_par: torch.Tensor,
    c_dep: torch.Tensor,
    k_use: int,
    inv_temp: float = 1.0,
    softcap: float = 0.0,
) -> None:
    """Single-kernel DFlash-2 beam tree + topology builder (replaces ~75 PyTorch ops)."""
    w = int(out_ids.shape[0])
    max_d, k_top = int(cand_v.shape[0]), int(cand_v.shape[1])
    r_dim = int(succ_scaled.shape[2])
    n_cand = (w - 1) * int(k_use)
    use_sc = float(softcap) > 0.0
    _dflash2_beam_tree_kernel[(1,)](
        anchor_t, cand_v, cand_i, succ_scaled, pred_w,
        out_ids, out_parents, out_depths, out_scores,
        out_td, out_tm, out_tl,
        c_score, c_tok, c_par, c_dep,
        float(inv_temp), float(softcap if use_sc else 1.0),
        W=w, K_USE=int(k_use), MAX_D=max_d, K_TOP=k_top, R_DIM=r_dim, N_CAND=n_cand,
        USE_SOFTCAP=use_sc,
        num_warps=4,
    )


@triton.jit
def _compact_tree_path_kernel(
    KCache,
    VCache,
    KSHist,
    VSHist,
    ASHist,
    MSHist,
    Tap0,
    Tap1,
    Tap2,
    Tap3,
    DFTap,
    BasePosPtr,
    PathIdxPtr,
    PathLenPtr,
    V: tl.constexpr,
    S_CACHE: tl.constexpr,
    S_HIST: tl.constexpr,
    KVD: tl.constexpr,
    H: tl.constexpr,
    DFH: tl.constexpr,
    HAS_TAPS: tl.constexpr,
    HAS_DF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """In-place alias-safe compaction for accepted tree path u_0 < u_1 < ... < u_{m-1} (KV, Hist, and taps)."""
    pid0 = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1).to(tl.int64)
    cols = cb * BLOCK + tl.arange(0, BLOCK)
    bp = tl.load(BasePosPtr).to(tl.int64)
    m = tl.load(PathLenPtr).to(tl.int32)

    if pid0 < V:
        v = pid0
        kv_mask = cols < KVD
        h_mask = cols < H
        kc_base = v * S_CACHE * KVD
        kh_base = v * S_HIST * KVD
        hm_base = v * S_HIST * H
        for r in range(m):
            u = tl.load(PathIdxPtr + r).to(tl.int64)
            if cb * BLOCK < KVD:
                kv = tl.load(KCache + kc_base + (bp + u) * KVD + cols, kv_mask)
                vv = tl.load(VCache + kc_base + (bp + u) * KVD + cols, kv_mask)
                tl.store(KCache + kc_base + (bp + r) * KVD + cols, kv, kv_mask)
                tl.store(VCache + kc_base + (bp + r) * KVD + cols, vv, kv_mask)
                ks = tl.load(KSHist + kh_base + (4 + bp + u) * KVD + cols, kv_mask)
                vs = tl.load(VSHist + kh_base + (4 + bp + u) * KVD + cols, kv_mask)
                tl.store(KSHist + kh_base + (4 + bp + r) * KVD + cols, ks, kv_mask)
                tl.store(VSHist + kh_base + (4 + bp + r) * KVD + cols, vs, kv_mask)
            if cb * BLOCK < H:
                ax = tl.load(ASHist + hm_base + (4 + bp + u) * H + cols, h_mask)
                mx = tl.load(MSHist + hm_base + (4 + bp + u) * H + cols, h_mask)
                tl.store(ASHist + hm_base + (4 + bp + r) * H + cols, ax, h_mask)
                tl.store(MSHist + hm_base + (4 + bp + r) * H + cols, mx, h_mask)
        return

    if HAS_TAPS:
        tp_id = pid0 - V
        if tp_id < 4 and cb * BLOCK < H:
            h_mask = cols < H
            TPtr = Tap0 if tp_id == 0 else (Tap1 if tp_id == 1 else (Tap2 if tp_id == 2 else Tap3))
            for r in range(m):
                u = tl.load(PathIdxPtr + r).to(tl.int64)
                tv = tl.load(TPtr + u * H + cols, h_mask)
                tl.store(TPtr + r * H + cols, tv, h_mask)
        elif HAS_DF and tp_id == 4 and cb * BLOCK < DFH:
            df_mask = cols < DFH
            for r in range(m):
                u = tl.load(PathIdxPtr + r).to(tl.int64)
                dv = tl.load(DFTap + u * DFH + cols, df_mask)
                tl.store(DFTap + r * DFH + cols, dv, df_mask)


def compact_tree_kv_hist_triton(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    ks_hist: torch.Tensor,
    vs_hist: torch.Tensor,
    as_hist: torch.Tensor,
    ms_hist: torch.Tensor,
    base_pos_t: torch.Tensor,
    path_idx_buf: torch.Tensor,
    path_len_buf: torch.Tensor,
    tap0: torch.Tensor | None = None,
    tap1: torch.Tensor | None = None,
    tap2: torch.Tensor | None = None,
    tap3: torch.Tensor | None = None,
    df_tap: torch.Tensor | None = None,
) -> None:
    V, S_c, n_kv, hd = k_cache.shape
    S_h = int(as_hist.shape[1])
    KVD = int(n_kv * hd)
    H = int(as_hist.shape[2])
    has_taps = tap0 is not None and tap1 is not None and tap2 is not None and tap3 is not None
    has_df = has_taps and (df_tap is not None)
    DFH = int(df_tap.shape[-1]) if has_df else 1
    rows = V + (5 if has_df else (4 if has_taps else 0))
    BLOCK = 256
    _compact_tree_path_kernel[(rows, triton.cdiv(max(KVD, H, DFH), BLOCK))](
        k_cache, v_cache, ks_hist, vs_hist, as_hist, ms_hist,
        tap0 if has_taps else as_hist,
        tap1 if has_taps else as_hist,
        tap2 if has_taps else as_hist,
        tap3 if has_taps else as_hist,
        df_tap if has_df else as_hist,
        base_pos_t, path_idx_buf, path_len_buf,
        V=V, S_CACHE=S_c, S_HIST=S_h, KVD=KVD, H=H, DFH=DFH,
        HAS_TAPS=has_taps, HAS_DF=has_df, BLOCK=BLOCK,
        num_warps=4, enable_fp_fusion=False,
    )
