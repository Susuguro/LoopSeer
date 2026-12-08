from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .batched import _mtp_block_attn_batched_kernel
from .tree import CandidateTree


@triton.jit
def _batched_add_softcap_topk_s1_kernel(
    bl_ptr,
    bias_ptr,
    blk_m_ptr,
    blk_s_ptr,
    blk_v_ptr,
    blk_i_ptr,
    stride_bl,
    stride_bias,
    V,
    N_BLKS,
    cap,
    inv_cap,
    inv_temp,
    BLOCK: tl.constexpr,
    K_USE: tl.constexpr,
):
    """Stage 1: fused BF16 add + softcap + inv_temp + block (max, sum_exp, top-K) across [M, N_BLKS]."""
    m_idx = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    a = tl.load(bl_ptr + m_idx * stride_bl + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + m_idx * stride_bias + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(mask, cap * libdevice.tanh((a + b) * inv_cap) * inv_temp, -1.0e30)
    mx = tl.max(x, axis=0)
    sm = tl.sum(tl.where(mask, tl.exp(x - mx), 0.0), axis=0)
    b_off = m_idx * N_BLKS + pid
    tl.store(blk_m_ptr + b_off, mx)
    tl.store(blk_s_ptr + b_off, sm)

    x_cur = x
    local_offs = tl.arange(0, BLOCK)
    v_base = b_off * K_USE
    for j in tl.static_range(0, K_USE):
        bp = tl.argmax(x_cur, axis=0)
        bv = tl.max(x_cur, axis=0)
        tl.store(blk_v_ptr + v_base + j, bv)
        tl.store(blk_i_ptr + v_base + j, pid * BLOCK + bp)
        x_cur = tl.where(local_offs == bp, -1.0e30, x_cur)


@triton.jit
def _batched_add_softcap_topk_s2_kernel(
    blk_m_ptr,
    blk_s_ptr,
    blk_v_ptr,
    blk_i_ptr,
    par_sc_ptr,
    out_sc_ptr,
    out_tk_ptr,
    N_BLKS: tl.constexpr,
    N_BLKS_PAD: tl.constexpr,
    N_CAND_S1: tl.constexpr,
    N_CAND_PAD: tl.constexpr,
    K_USE: tl.constexpr,
):
    """Stage 2: exact global full-vocab LSE + global top-K per row m in [0..M)."""
    m_idx = tl.program_id(0).to(tl.int64)
    b_offs = tl.arange(0, N_BLKS_PAD)
    b_mask = b_offs < N_BLKS
    bm = tl.load(blk_m_ptr + m_idx * N_BLKS + b_offs, mask=b_mask, other=-1.0e30)
    bs = tl.load(blk_s_ptr + m_idx * N_BLKS + b_offs, mask=b_mask, other=0.0)
    gm = tl.max(bm, axis=0)
    lse = gm + tl.log(tl.sum(tl.where(b_mask, bs * tl.exp(bm - gm), 0.0), axis=0))

    c_offs = tl.arange(0, N_CAND_PAD)
    c_mask = c_offs < N_CAND_S1
    cv = tl.load(blk_v_ptr + m_idx * N_CAND_S1 + c_offs, mask=c_mask, other=-1.0e30)
    ci = tl.load(blk_i_ptr + m_idx * N_CAND_S1 + c_offs, mask=c_mask, other=0)
    p_sc = tl.load(par_sc_ptr + m_idx)

    v_cur = cv
    out_base = m_idx * K_USE
    for j in tl.static_range(0, K_USE):
        bp = tl.argmax(v_cur, axis=0)
        bv = tl.max(v_cur, axis=0)
        btok = tl.sum(tl.where(c_offs == bp, ci, 0), axis=0)
        tl.store(out_sc_ptr + out_base + j, p_sc + (bv - lse))
        tl.store(out_tk_ptr + out_base + j, btok)
        v_cur = tl.where(c_offs == bp, -1.0e30, v_cur)


_WAVE_SCRATCH: dict[tuple, dict[str, torch.Tensor]] = {}


def _get_wave_scratch(dev: torch.device, max_m: int, V: int, k_use: int) -> dict[str, torch.Tensor]:
    key = (dev, max_m, V, k_use)
    if key not in _WAVE_SCRATCH:
        n_blks = (V + 1023) // 1024
        _WAVE_SCRATCH[key] = {
            "bm": torch.empty((max_m, n_blks), dtype=torch.float32, device=dev),
            "bs": torch.empty((max_m, n_blks), dtype=torch.float32, device=dev),
            "bv": torch.empty((max_m, n_blks * k_use), dtype=torch.float32, device=dev),
            "bi": torch.empty((max_m, n_blks * k_use), dtype=torch.long, device=dev),
            "out_sc": torch.empty((max_m, k_use), dtype=torch.float32, device=dev),
            "out_tk": torch.empty((max_m, k_use), dtype=torch.long, device=dev),
        }
    return _WAVE_SCRATCH[key]


@torch.no_grad()
def draft_native_wave_batched_graphed(
    gb_ver,
    B: int,
    fold_w_t: torch.Tensor,
    fold_b: torch.Tensor,
    total_budget: int,
    branch_k: int,
    temperature: float,
    max_req_width: int = 8,
    min_req_width: int = 1,
) -> list[CandidateTree]:
    """CUDA-Graphed Batched Native MTP Base + Fused-Triton Batched Wave-Pruned Frontier Expansion."""
    eng = gb_ver.eng
    mtp, dev = eng.mtp, eng.device
    draft_hs, base_lgs, f_rnns = gb_ver.run_batched_native_mtp_base(B, use_graph=True)

    V = int(eng.unpadded_vocab)
    cap = float(mtp.softcap)
    inv_cap = 1.0 / cap
    inv_temp = 1.0 if temperature <= 0.0 else (1.0 / float(temperature))
    k_use = max(1, int(branch_k))
    max_w = min(int(mtp.block_size), int(max_req_width))
    min_w = max(1, min(int(min_req_width), max_w))
    max_d = max_w - 1
    n_needed = total_budget - B
    zero_r = torch.zeros((mtp.rank,), dtype=torch.bfloat16, device=dev)

    n_blks = (V + 1023) // 1024
    n_blks_pad = triton.next_power_of_2(n_blks)
    n_cand_s1 = n_blks * k_use
    n_cand_pad = triton.next_power_of_2(n_cand_s1)
    ws = _get_wave_scratch(dev, max(32, total_budget), V, k_use)

    toks_l: list[list[int]] = [[int(gb_ver.cur_toks[b])] for b in range(B)]
    pars_l: list[list[int]] = [[-1] for _ in range(B)]
    deps_l: list[list[int]] = [[0] for _ in range(B)]
    scs_l: list[list[float]] = [[0.0] for _ in range(B)]
    rnns_l: list[list[torch.Tensor]] = [[zero_r] for _ in range(B)]
    exp_l: list[list[bool]] = [[False] for _ in range(B)]

    def _expand_batch(nodes: list[tuple[int, int]]) -> None:
        M = len(nodes)
        if M == 0:
            return
        b_t = torch.tensor([b for b, _ in nodes], dtype=torch.long, device=dev)
        slot_t = torch.tensor([deps_l[b][nid] for b, nid in nodes], dtype=torch.long, device=dev)
        tok_t = torch.tensor([toks_l[b][nid] for b, nid in nodes], dtype=torch.long, device=dev)
        rnn_t = torch.stack([rnns_l[b][nid] for b, nid in nodes], dim=0)
        par_sc = torch.tensor([scs_l[b][nid] for b, nid in nodes], dtype=torch.float32, device=dev)

        tok_e = F.embedding(tok_t, mtp.markov_w1).to(torch.bfloat16)
        dh_r = draft_hs[b_t, slot_t + 1]
        bl_r = base_lgs[b_t, slot_t].contiguous()
        fr_r = f_rnns[b_t]
        inp = torch.cat([rnn_t, tok_e, dh_r, fr_r], dim=-1)
        g_r, c_r, o_r = F.linear(inp, mtp.rnn_proj_w, mtp.rnn_proj_b).float().chunk(3, dim=-1)
        g = torch.sigmoid(g_r)
        nxt_s = (g * rnn_t.float() + (1.0 - g) * torch.tanh(c_r)).to(torch.bfloat16)
        bias_lg = torch.addmm(fold_b, torch.tanh(o_r).to(torch.bfloat16), fold_w_t)

        bm = ws["bm"][:M]
        bs = ws["bs"][:M]
        bv = ws["bv"][:M]
        bi = ws["bi"][:M]
        out_sc = ws["out_sc"][:M]
        out_tk = ws["out_tk"][:M]

        _batched_add_softcap_topk_s1_kernel[(M, n_blks)](
            bl_r, bias_lg, bm, bs, bv, bi,
            bl_r.stride(0), bias_lg.stride(0),
            V, n_blks, cap, inv_cap, inv_temp,
            BLOCK=1024, K_USE=k_use, num_warps=4,
        )
        _batched_add_softcap_topk_s2_kernel[(M,)](
            bm, bs, bv, bi, par_sc, out_sc, out_tk,
            N_BLKS=n_blks, N_BLKS_PAD=n_blks_pad,
            N_CAND_S1=n_cand_s1, N_CAND_PAD=n_cand_pad,
            K_USE=k_use, num_warps=4,
        )
        c_sc = out_sc.tolist()
        c_tk = out_tk.tolist()

        for idx, (b, nid) in enumerate(nodes):
            exp_l[b][nid] = True
            p_sc = scs_l[b][nid]
            d_next = deps_l[b][nid] + 1
            ns = nxt_s[idx]
            for sc_v, tk_v in zip(c_sc[idx], c_tk[idx]):
                eff_sc = min(float(sc_v), p_sc)
                toks_l[b].append(int(tk_v))
                pars_l[b].append(nid)
                deps_l[b].append(d_next)
                scs_l[b].append(eff_sc)
                rnns_l[b].append(ns)
                exp_l[b].append(False)

    def _select_active_nonroots() -> list[tuple[int, int]]:
        if n_needed <= 0:
            return []
        per_req_sorted: list[list[tuple[float, int, int, int]]] = []
        for b in range(B):
            items = [(-scs_l[b][nid], deps_l[b][nid], b, nid) for nid in range(1, len(toks_l[b]))]
            items.sort()
            per_req_sorted.append(items[: max_w - 1])

        selected: list[tuple[int, int]] = []
        rem_pool: list[tuple[float, int, int, int]] = []
        floor_k = min_w - 1
        for b in range(B):
            items = per_req_sorted[b]
            if floor_k > 0:
                for _, _, bb, nid in items[:floor_k]:
                    selected.append((bb, nid))
                rem_pool.extend(items[floor_k:])
            else:
                rem_pool.extend(items)
        rem_need = max(0, n_needed - len(selected))
        if rem_need > 0 and rem_pool:
            rem_pool.sort()
            for _, _, bb, nid in rem_pool[:rem_need]:
                selected.append((bb, nid))
        return selected

    if n_needed > 0 and max_d > 0:
        _expand_batch([(b, 0) for b in range(B)])
        for _wave in range(1, max_d):
            active = _select_active_nonroots()
            wave_nodes = [(b, nid) for b, nid in active if (not exp_l[b][nid]) and deps_l[b][nid] < max_d]
            if not wave_nodes:
                break
            _expand_batch(wave_nodes)

    final_sel = _select_active_nonroots()
    sel_by_b: list[set[int]] = [{0} for _ in range(B)]
    for b, nid in final_sel:
        sel_by_b[b].add(nid)

    out_trees: list[CandidateTree] = []
    for b in range(B):
        chosen = sorted(sel_by_b[b], key=lambda nid: (deps_l[b][nid], nid))
        remap: dict[int, int] = {}
        t_ids, t_par, t_dep, t_sc = [], [], [], []
        for old_nid in chosen:
            new_nid = len(t_ids)
            remap[old_nid] = new_nid
            t_ids.append(toks_l[b][old_nid])
            old_p = pars_l[b][old_nid]
            t_par.append(-1 if old_p < 0 else remap[old_p])
            t_dep.append(deps_l[b][old_nid])
            t_sc.append(scs_l[b][old_nid])
        out_trees.append(CandidateTree(t_ids, t_par, t_dep, t_sc))
    return out_trees


class GraphedBatchedDFlash2:
    """Single-checkpoint CUDA-graphed batched DFlash-2 drafter across B concurrent requests."""

    def __init__(
        self,
        adapter,
        base_pos_buf: torch.Tensor,
        max_batch: int = 8,
        req_max_seq: int = 1024,
    ) -> None:
        self.adapter = adapter
        self.dev = adapter.device
        self.dtype = adapter.dtype
        self.max_batch = int(max_batch)
        self.req_max_seq = int(req_max_seq)
        self.base_pos_buf = base_pos_buf

        L = int(adapter.num_layers)
        H = int(adapter.hidden_size)
        n_h = int(adapter.num_heads)
        n_kv = int(adapter.num_kv_heads)
        hd = int(adapter.head_dim)
        two = adapter.dflash2
        assert two is not None, "GraphedBatchedDFlash2 requires a DFlash-2 adapter"
        self.bs = 8
        self.L, self.H, self.n_h, self.n_kv, self.hd = L, H, n_h, n_kv, hd
        self.top_k = int(two.top_k)
        self.rank = int(two.predecessor.shape[1])
        self.inter = int(adapter.layers[0].gate_up.shape[0] // 2)
        self.window_size = int(getattr(adapter, "loopseer_sliding_window", -1))
        self.num_taps = int(getattr(adapter, "loopseer_num_taps", 5))
        self.softcap = float(getattr(adapter, "loopseer_softcap", 0.0))

        Bmax = self.max_batch
        self.k_ctx = torch.zeros((L, Bmax, self.req_max_seq, n_kv, hd), dtype=self.dtype, device=self.dev)
        self.v_ctx = torch.zeros((L, Bmax, self.req_max_seq, n_kv, hd), dtype=self.dtype, device=self.dev)

        self.anchor_buf = torch.zeros((Bmax,), dtype=torch.long, device=self.dev)
        self._arange8 = torch.arange(self.bs, dtype=torch.long, device=self.dev)
        self._slots_by_b: dict[int, torch.Tensor] = {}
        self._attn_out = torch.empty((Bmax, self.bs, n_h * hd), dtype=self.dtype, device=self.dev)
        self._act_buf = torch.empty((Bmax * self.bs, self.inter), dtype=self.dtype, device=self.dev)

        self.cand_v = torch.empty((Bmax, self.bs - 1, self.top_k), dtype=torch.float32, device=self.dev)
        self.cand_i = torch.empty((Bmax, self.bs - 1, self.top_k), dtype=torch.long, device=self.dev)
        self.cand_p = torch.empty((Bmax, self.bs - 1, self.rank), dtype=torch.float32, device=self.dev)
        self.outside_lse = torch.empty((Bmax, self.bs - 1), dtype=torch.float32, device=self.dev)
        self.topk_mass = torch.empty((Bmax, self.bs - 1), dtype=torch.float32, device=self.dev)

        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}

    @torch.no_grad()
    def prefill_req(self, b: int, prefix_feat: torch.Tensor, cur_len: int) -> None:
        """Project one request's target-layer prefix features into its isolated [L, S, H_KV, D] cache."""
        pos = torch.arange(cur_len, dtype=torch.long, device=self.dev)
        ks, vs = self.adapter._project_context_forward(prefix_feat, pos)
        self.k_ctx[:, b, :cur_len].copy_(ks)
        self.v_ctx[:, b, :cur_len].copy_(vs)

    @torch.no_grad()
    def commit_batch(self, new_feats: torch.Tensor, b_t: torch.Tensor, p_t: torch.Tensor) -> None:
        """Project ALL newly committed tokens across all B requests in ONE batched projection call."""
        if new_feats.shape[0] == 0:
            return
        ks, vs = self.adapter._project_context_forward(new_feats, p_t)
        self.k_ctx[:, b_t, p_t] = ks
        self.v_ctx[:, b_t, p_t] = vs

    def _forward_static(self, B: int) -> None:
        ad = self.adapter
        two = ad.dflash2
        bs, H, n_h, n_kv, hd = self.bs, self.H, self.n_h, self.n_kv, self.hd
        q_sz, kv_sz = ad.q_size, ad.kv_size

        bp = self.base_pos_buf[:B]
        blk_pos = (bp.unsqueeze(1) + self._arange8.unsqueeze(0)).reshape(B * bs)
        h = ad.mask_embedding.view(1, 1, H).expand(B, bs, H).clone()
        h[:, 0, :].copy_(ad.embed(self.anchor_buf[:B]).to(self.dtype))
        hidden = h.reshape(B * bs, H)
        slots = self._slots_by_b[B]

        group = n_h // n_kv
        rows_p = max(16, triton.next_power_of_2(bs * group))
        a_out = self._attn_out[:B]
        act = self._act_buf[: B * bs]

        for i, layer in enumerate(ad.layers):
            if i == 0:
                normalized = ad._rms(hidden, layer.input_norm)
            normalized, kernels = two.prepare(i, 0, normalized, slots)
            q, key, value = F.linear(normalized, layer.qkv).split((q_sz, kv_sz, kv_sz), dim=-1)
            q = ad._rms(q.view(-1, n_h, hd), layer.q_norm)
            key = ad._rms(key.view(-1, n_kv, hd), layer.k_norm)
            value = value.contiguous().view(-1, n_kv, hd)
            if ad.native:
                ad._ops.rotary_embedding(
                    blk_pos, q.view(-1, q_sz), key.view(-1, kv_sz), hd, ad.rope_cache, True
                )
            else:
                q, key = ad._rotate(q, blk_pos), ad._rotate(key, blk_pos)

            q_b = q.view(B, bs, n_h, hd)
            kd_b = key.view(B, bs, n_kv, hd)
            vd_b = value.view(B, bs, n_kv, hd)
            kc_l = self.k_ctx[i]
            vc_l = self.v_ctx[i]
            _mtp_block_attn_batched_kernel[(B, n_kv)](
                q_b, kc_l, vc_l, kd_b, vd_b, bp, a_out,
                hd ** -0.5,
                SQB=q_b.stride(0), SQ0=q_b.stride(1), SQ1=q_b.stride(2),
                SKCB=kc_l.stride(0), SKC0=kc_l.stride(1), SKC1=kc_l.stride(2),
                SKDB=kd_b.stride(0), SKD0=kd_b.stride(1), SKD1=kd_b.stride(2),
                SOB=a_out.stride(0),
                BS=bs, HEADS_K=n_kv, GROUP=group, ROWS=rows_p, D=hd,
                WINDOW=self.window_size, BLOCK_N=64, num_warps=4, num_stages=2, enable_fp_fusion=False,
            )
            update = F.linear(a_out.reshape(B * bs, q_sz), layer.o_proj)
            hidden, normalized = ad._finish_residual(i, 0, update, kernels, slots, hidden, layer.post_norm)

            normalized, kernels = two.prepare(i, 1, normalized, slots)
            gate_up = F.linear(normalized, layer.gate_up)
            if ad.native:
                torch.ops._C.silu_and_mul(act, gate_up)
            else:
                g_u, u_u = gate_up.chunk(2, dim=-1)
                act.copy_(F.silu(g_u) * u_u)
            update = F.linear(act, layer.down)
            nxt_norm = ad.norm if (i + 1 == self.L) else ad.layers[i + 1].input_norm
            hidden, normalized = ad._finish_residual(i, 1, update, kernels, slots, hidden, nxt_norm)

        flat = normalized.view(B, bs, H)[:, 1:, :].reshape(B * (bs - 1), H)
        logits = ad.readout(flat)
        v, ids, proj = two.candidates(logits, flat)
        full_lse = torch.logsumexp(logits.float(), dim=-1)
        topk_lse = torch.logsumexp(v.float(), dim=-1)
        mass = torch.exp((topk_lse - full_lse).clamp(max=0.0))
        out_lse = full_lse + torch.log((1.0 - mass).clamp(min=1e-30))
        self.cand_v[:B].copy_(v.view(B, bs - 1, self.top_k))
        self.cand_i[:B].copy_(ids.view(B, bs - 1, self.top_k))
        self.cand_p[:B].copy_(proj.view(B, bs - 1, self.rank))
        self.outside_lse[:B].copy_(out_lse.view(B, bs - 1))
        self.topk_mass[:B].copy_(mass.view(B, bs - 1))

    @torch.no_grad()
    def run_batch(
        self,
        cur_toks: list[int],
        B: int,
        use_graph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ONE CUDA-graphed batched DFlash-2 forward across all B requests (~1.5 ms for B=8)."""
        if B not in self._slots_by_b:
            self._slots_by_b[B] = torch.arange(self.bs, dtype=torch.long, device=self.dev).repeat(B)
        self.anchor_buf[:B].copy_(torch.tensor(cur_toks[:B], dtype=torch.long))
        if use_graph:
            if B not in self._graphs:
                saved_bp = self.base_pos_buf[:B].clone()
                self.base_pos_buf[:B].clamp_(min=1)
                s = torch.cuda.Stream(device=self.dev)
                s.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self._forward_static(B)
                torch.cuda.current_stream(self.dev).wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._forward_static(B)
                torch.cuda.synchronize()
                self.base_pos_buf[:B].copy_(saved_bp)
                self._graphs[B] = g
            self._graphs[B].replay()
        else:
            self._forward_static(B)
        return self.cand_v[:B], self.cand_i[:B], self.cand_p[:B]


@torch.no_grad()
def draft_dflash2_batch_graphed(
    gb_df: GraphedBatchedDFlash2,
    gb_ver,
    B: int,
    total_budget: int,
    is_global: bool = True,
    branch_k: int = 3,
    min_req_width: int = 1,
    temperature: float = 0.0,
    scratch: dict | None = None,
) -> list[CandidateTree]:
    """Run one CUDA-Graphed batched DFlash-2 forward across B requests and allocate the forest budget T.

    Constructs per-request candidate trees over the trained top-16 support via Triton and applies
    global survival-score forest allocation with optional fairness floor m when is_global is enabled.
    """
    from .forest import allocate_global_topk_forest
    from .kernels import dflash2_beam_tree_triton

    cand_v_b, cand_i_b, cand_p_b = gb_df.run_batch(gb_ver.cur_toks, B, use_graph=True)
    two, dev = gb_df.adapter.dflash2, cand_v_b.device
    inv_temp = 1.0 if temperature <= 0.0 else (1.0 / float(temperature))
    k_use = max(1, int(branch_k))
    width = 8 if is_global else max(1, total_budget // B)
    cache = {} if scratch is None else scratch
    key = ("df_gb", width, k_use)
    if key not in cache:
        n_cand = max(1, (width - 1) * k_use)
        cache[key] = {
            "anc": torch.empty((1,), dtype=torch.long, device=dev),
            "ids": torch.empty((width,), dtype=torch.long, device=dev),
            "par": torch.empty((width,), dtype=torch.int32, device=dev),
            "dep": torch.empty((width,), dtype=torch.int32, device=dev),
            "sc": torch.empty((width,), dtype=torch.float32, device=dev),
            "td": torch.empty((width,), dtype=torch.int32, device=dev),
            "tm": torch.empty((width,), dtype=torch.int32, device=dev),
            "tl": torch.empty((width, 4), dtype=torch.int32, device=dev),
            "cs": torch.empty((n_cand,), dtype=torch.float32, device=dev),
            "ct": torch.empty((n_cand,), dtype=torch.long, device=dev),
            "cp": torch.empty((n_cand,), dtype=torch.int32, device=dev),
            "cd": torch.empty((n_cand,), dtype=torch.int32, device=dev),
        }
    sb = cache[key]
    trees: list[CandidateTree] = []
    for b in range(B):
        sb["anc"].fill_(int(gb_ver.cur_toks[b]))
        cv, ci, cp = cand_v_b[b], cand_i_b[b], cand_p_b[b]
        succ_scaled = (F.embedding(ci, two.successor).float() * cp.unsqueeze(1)).contiguous()
        dflash2_beam_tree_triton(
            sb["anc"], cv.contiguous(), ci.contiguous(), succ_scaled, two.predecessor,
            sb["ids"], sb["par"], sb["dep"], sb["sc"], sb["td"], sb["tm"], sb["tl"],
            sb["cs"], sb["ct"], sb["cp"], sb["cd"], k_use=k_use, inv_temp=inv_temp,
            softcap=float(getattr(gb_df, "softcap", 0.0)),
        )
        trees.append(CandidateTree(sb["ids"].tolist(), sb["par"].tolist(), sb["dep"].tolist(), sb["sc"].tolist()))
    if is_global:
        return allocate_global_topk_forest(trees, total_budget=total_budget, min_req_width=min_req_width).subtrees
    return trees

