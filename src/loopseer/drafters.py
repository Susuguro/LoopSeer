from __future__ import annotations

import heapq
import json
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from .kernels import (
    dflash2_beam_tree_triton,
    frontier_pop_triton,
    frontier_push_triton,
    mtp_attn_sm90_triton,
    rms_norm_bf16_triton,
    vocab_topk_lse_push_triton,
)
from .model_utils import resolve_model_dir
from .tree import CandidateTree, build_topology_tensors_gpu
from .verifier import PassSyncTreeVerifier, prefill_prompt


class NativeMTPDrafter:
    """Zero-external-weight CUDA-Graphed native MTP drafter with in-graph best-first tree expansion.

    Runs the built-in multi-token prediction transformer once per step, expands a width-W prefix-closed
    draft tree via folded Markov logits, and derives exact causal attention masks and ShortConv lags on GPU.
    """

    def __init__(self, eng, widths: tuple[int, ...] = (8,), branch_k: int = 3) -> None:
        if eng.mtp is None:
            raise ValueError("Engine must be initialized with load_mtp=True")
        self.eng = eng
        self.mtp = eng.mtp
        self.dev = eng.device
        self.branch_k = int(branch_k)
        self._fold_w_t = self._ensure_folded_markov().T.contiguous()
        self._fold_b = eng._mtp_fold_b

        self._commit_graphs: dict[int, dict] = {}
        self._draft_graphs: dict[tuple[int, int, float], dict] = {}
        self._base_graph: dict | None = None
        self._capture_base_graph()
        for w in widths:
            self._capture_commit_graphs(int(w))

    def _ensure_folded_markov(self) -> torch.Tensor:
        if getattr(self.eng, "_mtp_fold_w", None) is None:
            self.eng.compile_graphs()
        return self.eng._mtp_fold_w

    def _run_mtp_transformer(
        self,
        anchor_t: torch.Tensor,
        cur_len_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mtp, eng, bs = self.mtp, self.eng, self.mtp.block_size
        blk_pos = cur_len_t + eng.mtp_tap_arange[:bs]
        h = mtp.mask_embed.unsqueeze(0).expand(bs, mtp.H).clone()
        emb0 = F.embedding(anchor_t, mtp.embed_w)
        h[0:1].copy_(rms_norm_bf16_triton(emb0, eng.embed_norm_w, eng.eps))

        for l_idx, lw in enumerate(mtp.layers_w):
            res = h
            h_in = rms_norm_bf16_triton(h, lw["in_norm"], mtp.eps)
            q = mtp._apply_rope(
                rms_norm_bf16_triton(F.linear(h_in, lw["q_proj"]).view(bs, mtp.n_heads, mtp.head_dim), lw["q_norm"], mtp.eps),
                blk_pos,
            )
            kd = mtp._apply_rope(
                rms_norm_bf16_triton(F.linear(h_in, lw["k_proj"]).view(bs, mtp.n_kv, mtp.head_dim), lw["k_norm"], mtp.eps),
                blk_pos,
            )
            vd = F.linear(h_in, lw["v_proj"]).view(bs, mtp.n_kv, mtp.head_dim)
            attn_out = mtp_attn_sm90_triton(
                q, eng.mtp_k_ctx[l_idx], eng.mtp_v_ctx[l_idx], kd, vd, cur_len_t, l_idx in mtp.local_layers, mtp.win
            )
            h = res + F.linear(attn_out, lw["o_proj"])
            h_m = rms_norm_bf16_triton(h, lw["post_norm"], mtp.eps)
            h = h + F.linear(F.silu(F.linear(h_m, lw["gate"])) * F.linear(h_m, lw["up"]), lw["down"])

        draft_h = rms_norm_bf16_triton(h, mtp.norm_w, mtp.eps)
        base_lg = F.linear(draft_h[1:], mtp.unembed_w)
        last_tap = eng.mtp_ctx_taps.index_select(0, cur_len_t - 1).squeeze(0)
        f_rnn = rms_norm_bf16_triton(
            torch.einsum("hc,h->c", last_tap.float(), mtp.fuse_alpha[-1]).to(torch.bfloat16).unsqueeze(0),
            mtp.dflare_norm_w,
            mtp.eps,
        ).squeeze(0)
        return draft_h, base_lg, f_rnn

    def _capture_base_graph(self) -> None:
        anchor_t = torch.ones((1,), dtype=torch.long, device=self.dev)
        cur_len_t = torch.tensor([16], dtype=torch.long, device=self.dev)
        draft_h = torch.empty((self.mtp.block_size, self.mtp.H), dtype=torch.bfloat16, device=self.dev)
        base_lg = torch.empty((self.mtp.block_size - 1, self.eng.unpadded_vocab), dtype=torch.bfloat16, device=self.dev)
        f_rnn = torch.empty((self.mtp.H,), dtype=torch.bfloat16, device=self.dev)

        def _body() -> None:
            dh, bl, fr = self._run_mtp_transformer(anchor_t, cur_len_t)
            draft_h.copy_(dh)
            base_lg.copy_(bl)
            f_rnn.copy_(fr)

        for _ in range(3):
            _body()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _body()
        self._base_graph = {"g": g, "anchor": anchor_t, "cur_len": cur_len_t, "draft_h": draft_h, "base_lg": base_lg, "f_rnn": f_rnn}

    def _capture_commit_graphs(self, max_w: int) -> None:
        eng, mtp, dev = self.eng, self.mtp, self.dev
        pos_t = torch.zeros((1,), dtype=torch.long, device=dev)

        for n in range(1, max_w + 1):
            if n in self._commit_graphs:
                continue

            def _body(n_tok: int = n) -> None:
                pos = pos_t[0] + eng.mtp_tap_arange[:n_tok]
                taps = torch.stack(
                    [eng.mid_tap_a0[:n_tok], eng.mid_tap_a1[:n_tok], eng.mid_tap_a2[:n_tok], eng.mid_tap_a3[:n_tok]],
                    dim=1,
                )
                eng.mtp_ctx_taps.index_copy_(0, pos, taps)
                for l_idx, lw in enumerate(mtp.layers_w):
                    mixed = torch.einsum("thc,h->tc", taps.float(), mtp.fuse_alpha[l_idx]).to(torch.bfloat16)
                    cn = rms_norm_bf16_triton(mixed, lw["dflare_w"], mtp.eps)
                    kc = F.linear(cn, lw["k_proj_ctx"]).view(n_tok, mtp.n_kv, mtp.head_dim)
                    kc = mtp._apply_rope(rms_norm_bf16_triton(kc, lw["k_norm_ctx"], mtp.eps), pos)
                    vc = F.linear(cn, lw["v_proj_ctx"]).view(n_tok, mtp.n_kv, mtp.head_dim)
                    eng.mtp_k_ctx[l_idx].index_copy_(0, pos, kc)
                    eng.mtp_v_ctx[l_idx].index_copy_(0, pos, vc)

            pos_t.fill_(8)
            for _ in range(2):
                _body()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _body()
            self._commit_graphs[n] = {"g": g, "pos_t": pos_t}
        self._commit_keepalive = (pos_t,)

    def _capture_draft_tree_graph(self, verifier: PassSyncTreeVerifier, width: int, branch_k: int, temperature: float = 0.0) -> dict:
        mtp, dev = self.mtp, self.dev
        vslot = verifier.graphs[width]
        max_d = mtp.block_size - 1
        k_use = max(1, int(branch_k))
        n_cand = (width - 1) * k_use
        cap = float(mtp.softcap)
        inv_temp = 1.0 if temperature <= 0.0 else (1.0 / float(temperature))

        anchor_t = torch.ones((1,), dtype=torch.long, device=dev)
        cur_len_t = torch.tensor([16], dtype=torch.long, device=dev)
        parents = torch.empty((width,), dtype=torch.int32, device=dev)
        depths = torch.empty((width,), dtype=torch.int32, device=dev)
        scores = torch.empty((width,), dtype=torch.float32, device=dev)
        rnn_s = torch.empty((width, mtp.rank), dtype=torch.bfloat16, device=dev)

        c_score = torch.empty((n_cand,), dtype=torch.float32, device=dev)
        c_par = torch.empty((n_cand,), dtype=torch.int32, device=dev)
        c_tok = torch.empty((n_cand,), dtype=torch.long, device=dev)
        c_dep = torch.empty((n_cand,), dtype=torch.int32, device=dev)
        c_rnn = torch.empty((n_cand, mtp.rank), dtype=torch.bfloat16, device=dev)
        bf_buf = torch.empty((1,), dtype=torch.long, device=dev)
        lin_parents = torch.arange(-1, width - 1, dtype=torch.int32, device=dev)
        zero_rnn = torch.zeros((1, mtp.rank), dtype=torch.bfloat16, device=dev)

        n_blks = (int(self.eng.unpadded_vocab) + 1023) // 1024
        blk_m = torch.empty((n_blks,), dtype=torch.float32, device=dev)
        blk_s = torch.empty((n_blks,), dtype=torch.float32, device=dev)
        blk_v = torch.empty((n_blks * k_use,), dtype=torch.float32, device=dev)
        blk_i = torch.empty((n_blks * k_use,), dtype=torch.long, device=dev)

        def _markov_logits(tok_1, prev_s, dh_row, base_row, f_rnn):
            tok_e = F.embedding(tok_1, mtp.markov_w1).to(torch.bfloat16).squeeze(0)
            inp = torch.cat([prev_s, tok_e, dh_row, f_rnn], dim=-1)
            g_r, c_r, o_r = F.linear(inp, mtp.rnn_proj_w, mtp.rnn_proj_b).float().chunk(3, dim=-1)
            g = torch.sigmoid(g_r)
            next_s = (g * prev_s.float() + (1.0 - g) * torch.tanh(c_r)).to(torch.bfloat16)
            latent = torch.tanh(o_r).to(torch.bfloat16)
            bias_lg = torch.addmm(self._fold_b, latent.unsqueeze(0), self._fold_w_t).squeeze(0)
            lg = cap * torch.tanh((base_row.float() + bias_lg.float()) / cap)
            return lg, next_s

        def _body() -> None:
            draft_h, base_lg, f_rnn = self._run_mtp_transformer(anchor_t, cur_len_t)
            vslot["ids"][0:1].copy_(anchor_t)
            parents[0:1].fill_(-1)
            depths[0:1].fill_(0)
            scores[0:1].fill_(0.0)
            rnn_s[0:1].copy_(zero_rnn)

            if k_use == 1:
                cur_s = zero_rnn.squeeze(0)
                for step in range(1, width):
                    lg, cur_s = _markov_logits(vslot["ids"][step - 1 : step], cur_s, draft_h[step], base_lg[step - 1], f_rnn)
                    vslot["ids"][step : step + 1].copy_(lg.argmax().unsqueeze(0))
                parents.copy_(lin_parents)
            else:
                c_score.fill_(-1e9)
                for step in range(width):
                    if step > 0:
                        frontier_pop_triton(c_score, c_tok, c_par, c_dep, vslot["ids"], parents, depths, scores, bf_buf, step)
                        rnn_s[step : step + 1].copy_(c_rnn.index_select(0, bf_buf))
                    if step < width - 1:
                        slot_idx = depths[step : step + 1].clamp(max=max_d - 1).to(torch.long)
                        dh_r = draft_h.index_select(0, slot_idx + 1).squeeze(0)
                        bl_r = base_lg.index_select(0, slot_idx).squeeze(0)
                        lg, nxt_s = _markov_logits(vslot["ids"][step : step + 1], rnn_s[step], dh_r, bl_r, f_rnn)
                        vocab_topk_lse_push_triton(
                            lg, depths, scores, c_score, c_tok, c_par, c_dep,
                            blk_m, blk_s, blk_v, blk_i, step, k_use, max_d, inv_temp=inv_temp,
                        )
                        c_rnn[step * k_use : (step + 1) * k_use].copy_(nxt_s.unsqueeze(0).expand(k_use, -1))
            build_topology_tensors_gpu(parents, vslot["td"], vslot["tm"], vslot["tl"])

        for _ in range(3):
            _body()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _body()
        return {
            "g": g,
            "anchor": anchor_t,
            "cur_len": cur_len_t,
            "parents": parents,
            "ids": vslot["ids"],
            "_keepalive": (depths, scores, rnn_s, c_score, c_par, c_tok, c_dep, c_rnn, bf_buf, lin_parents, zero_rnn, blk_m, blk_s, blk_v, blk_i),
        }

    @torch.no_grad()
    def reset_for_prompt(self, prompt_ids: torch.Tensor) -> tuple[int, int]:
        first_tok, cur_len, native_taps, _ = prefill_prompt(
            self.eng, prompt_ids, collect_native_taps=True, collect_dflash_taps=False
        )
        assert native_taps is not None
        self.eng.append_mtp_ctx_taps(native_taps, 0)
        return first_tok, cur_len

    @torch.no_grad()
    def draft_into_verifier(
        self,
        anchor_token: int,
        cur_len: int,
        verifier: PassSyncTreeVerifier,
        width: int = 8,
        branch_k: int | None = None,
        temperature: float = 0.0,
    ) -> tuple[list[int], list[int]]:
        k_use = self.branch_k if branch_k is None else int(branch_k)
        key = (int(width), k_use, round(float(temperature), 4))
        slot = self._draft_graphs.get(key)
        if slot is None:
            slot = self._capture_draft_tree_graph(verifier, int(width), k_use, temperature=float(temperature))
            self._draft_graphs[key] = slot
        slot["anchor"].fill_(int(anchor_token))
        slot["cur_len"].fill_(int(cur_len))
        slot["g"].replay()
        return slot["ids"].tolist(), slot["parents"].tolist()

    @torch.no_grad()
    def commit_step(self, n_adv: int, cur_len: int) -> None:
        slot = self._commit_graphs[int(n_adv)]
        slot["pos_t"].fill_(int(cur_len))
        slot["g"].replay()

    @torch.no_grad()
    def build_candidate_tree(
        self,
        anchor_token: int,
        cur_len: int,
        width: int = 8,
        branch_k: int = 3,
        temperature: float = 0.0,
    ) -> CandidateTree:
        bg = self._base_graph
        assert bg is not None
        bg["anchor"].fill_(int(anchor_token))
        bg["cur_len"].fill_(int(cur_len))
        bg["g"].replay()
        draft_h, base_lg, f_rnn = bg["draft_h"], bg["base_lg"], bg["f_rnn"]
        mtp, dev, cap = self.mtp, self.dev, float(self.mtp.softcap)
        inv_temp = 1.0 if temperature <= 0.0 else (1.0 / float(temperature))

        toks, parents, depths, scores = [int(anchor_token)], [-1], [0], [0.0]
        rnn_states = [torch.zeros((mtp.rank,), dtype=torch.bfloat16, device=dev)]
        heap: list[tuple[float, int, int, torch.Tensor, int]] = []

        def _expand(nid: int) -> None:
            slot = depths[nid]
            if slot >= mtp.block_size - 1:
                return
            tok_e = F.embedding(torch.tensor(toks[nid], dtype=torch.long, device=dev), mtp.markov_w1).to(torch.bfloat16)
            inp = torch.cat([rnn_states[nid], tok_e, draft_h[slot + 1], f_rnn], dim=-1)
            g_r, c_r, o_r = F.linear(inp, mtp.rnn_proj_w, mtp.rnn_proj_b).float().chunk(3, dim=-1)
            g = torch.sigmoid(g_r)
            next_s = (g * rnn_states[nid].float() + (1.0 - g) * torch.tanh(c_r)).to(torch.bfloat16)
            bias_lg = torch.addmm(self._fold_b, torch.tanh(o_r).to(torch.bfloat16).unsqueeze(0), self._fold_w_t).squeeze(0)
            lprobs = F.log_softmax((cap * torch.tanh((base_lg[slot].float() + bias_lg.float()) / cap)) * inv_temp, dim=-1)
            vals, idxs = lprobs.topk(max(1, int(branch_k)))
            for v, tid in zip(vals.tolist(), idxs.tolist()):
                heapq.heappush(heap, (-(scores[nid] + float(v)), nid, int(tid), next_s, slot + 1))

        _expand(0)
        while len(toks) < width and heap:
            neg_sc, par, tid, next_s, d = heapq.heappop(heap)
            nid = len(toks)
            toks.append(tid)
            parents.append(par)
            depths.append(d)
            scores.append(-neg_sc)
            rnn_states.append(next_s)
            if len(toks) < width:
                _expand(nid)
        return CandidateTree(token_ids=toks, parents=parents, depths=depths, draft_scores=scores)


def _patch_dflash2_candidate_capture(adapter) -> None:
    if getattr(adapter, "_loopseer_patched", False):
        return
    if getattr(adapter, "dflash2", None) is None:
        raise ValueError("Only DFlash-2 checkpoints are supported by DFlash2Drafter")
    orig_slots = adapter._dflash2_slots

    def _patched_dflash2_slots(self, hidden, heads, scores=False):
        if scores or hidden.shape[0] != 1 or hidden.shape[1] != 7:
            return orig_slots(hidden, heads, scores=scores)
        two = self.dflash2
        flat = hidden.reshape(7, -1)
        v, ids, proj = two.candidates(self.readout(flat), flat)
        if not hasattr(self, "_ls_cand_v"):
            self._ls_cand_v = torch.empty_like(v)
            self._ls_cand_i = torch.empty_like(ids)
            self._ls_cand_p = torch.empty_like(proj)
            self._ls_toks7 = torch.empty((7,), dtype=torch.long, device=v.device)
        self._ls_cand_v.copy_(v)
        self._ls_cand_i.copy_(ids)
        self._ls_cand_p.copy_(proj)
        prev = heads.reshape(1)
        toks_l = []
        for slot in range(7):
            ctx = F.embedding(prev, two.predecessor).float() * proj[slot : slot + 1]
            s_ids = ids[slot]
            sc = v[slot] + (F.embedding(s_ids, two.successor).float() * ctx).sum(-1)
            prev = s_ids.index_select(0, sc.argmax().unsqueeze(0))
            toks_l.append(prev.squeeze(0))
        toks_stk = torch.stack(toks_l)
        self._ls_toks7.copy_(toks_stk)
        return toks_stk.unsqueeze(0), ids.unsqueeze(0), None

    adapter._dflash2_slots = types.MethodType(_patched_dflash2_slots, adapter)
    adapter._loopseer_patched = True
    if (1, 0) in adapter._grid_graphs:
        adapter._grid_graphs[(1, 0)] = adapter._capture_fast(1, 0, adapter._grid_block, need_logits=True)


def load_dflash2_adapter(eng, drafter_id_or_path: str | Path, *, use_cuda_graph: bool = True):
    """Load an external DFlash-2 drafter sharing target embeddings and unembedding head.

    Supports both:
      - 5-tap ``loop-context`` exports (e.g., ``minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter``),
      - 4-tap standard SGLang DFlash-2 exports (e.g., ``incoai/Inkling-2-Mini-DFlash2``), automatically
        handling ``rope_parameters.rope_theta``, ``sliding_window``, ``mask_token_id``, and
        ``after_correction`` candidate-selector softcapping.

    Requires the optional SqueezeAILab/2DSD vLLM extension providing ``ContextDFlashAdapter``.
    """
    try:
        from safetensors import safe_open
        from vllm.v1.spec_decode.looped_dflash_context import ContextDFlashAdapter, drafting_grid
    except ImportError as exc:
        raise ImportError(
            "External DFlash-2 requires the optional SqueezeAILab/2DSD vLLM environment "
            "(providing vllm.v1.spec_decode.looped_dflash_context). "
            "Use --drafter native for zero-external-weight LoopSeer, or see README.md for DFlash-2 setup."
        ) from exc

    drafter_dir = resolve_model_dir(drafter_id_or_path)
    raw_cfg = json.loads((drafter_dir / "config.json").read_text(encoding="utf-8"))
    unembed_w, embed_w, embed_norm_w, eps = eng.unembed_w, eng.embed_w, eng.embed_norm_w, eng.eps

    def _embed_fn(token_ids: torch.Tensor) -> torch.Tensor:
        x = F.embedding(token_ids, embed_w)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * embed_norm_w

    def _raw_logits_fn(hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden.to(unembed_w.dtype), unembed_w)

    df_cfg = raw_cfg.get("dflash_config", {})
    target_ids = list(df_cfg.get("target_layer_ids", []))
    num_taps = len(target_ids) if target_ids else 5
    sliding_window = int(raw_cfg.get("sliding_window") or -1)
    softcap = float(df_cfg.get("final_logit_softcapping") or 0.0)
    softcap_mode = str(df_cfg.get("selector_softcap_mode", ""))

    if "loopedtf_drafter" in raw_cfg:
        adapter = ContextDFlashAdapter.from_export(
            str(drafter_dir),
            embed=_embed_fn,
            lm_head=_raw_logits_fn,
            max_len=eng.max_seq,
            device=eng.device,
            dtype=torch.bfloat16,
            use_cuda_graph=bool(use_cuda_graph),
            fast_grid=bool(use_cuda_graph),
        )
        softcap = 0.0
    else:
        # Standard SGLang DFlash-2 export (e.g., incoai/Inkling-2-Mini-DFlash2)
        if sliding_window > 0 and eng.max_seq > sliding_window:
            raise ValueError(
                f"ContextDFlashAdapter fast-grid path requires max_seq ({eng.max_seq}) <= "
                f"drafter sliding_window ({sliding_window}); lower max_seq or use sliding-window runner."
            )
        rope_theta = float(
            raw_cfg.get("rope_parameters", {}).get("rope_theta", raw_cfg.get("rope_theta", 10000.0))
        )
        block_size = int(df_cfg.get("block_size", 8))
        mask_token_id = int(df_cfg["mask_token_id"])
        compat_cfg = dict(raw_cfg)
        compat_cfg["rope_theta"] = rope_theta
        compat_cfg["block_size"] = block_size
        compat_cfg["use_sliding_window"] = False
        compat_cfg["layer_types"] = ["full_attention"] * int(raw_cfg["num_hidden_layers"])
        compat_cfg["loopedtf_drafter"] = {
            "input_format": "loop-context",
            "dflash2": {
                "conv_kernel_size": int(df_cfg["conv_kernel_size"]),
                "conv_group_size": int(df_cfg["conv_group_size"]),
                "selector_rank": int(df_cfg["selector_rank"]),
                "selector_top_k": int(df_cfg["selector_top_k"]),
                "block_rows": block_size,
                "selector_softcap": softcap_mode or "after_correction",
            },
        }
        with safe_open(drafter_dir / "model.safetensors", framework="pt") as handle:
            weights = {k: handle.get_tensor(k) for k in tuple(handle.keys()) if k != "lm_head.weight"}
        mask_embedding = _embed_fn(torch.tensor([mask_token_id], dtype=torch.long, device=eng.device))[0]
        adapter = ContextDFlashAdapter(
            compat_cfg,
            weights,
            mask_embedding,
            embed=_embed_fn,
            lm_head=_raw_logits_fn,
            max_len=eng.max_seq,
            device=eng.device,
            dtype=torch.bfloat16,
            use_cuda_graph=bool(use_cuda_graph),
            fast_grid=bool(use_cuda_graph),
        )

    adapter.loopseer_num_taps = num_taps
    adapter.loopseer_softcap = softcap if softcap_mode == "after_correction" else 0.0
    adapter.loopseer_sliding_window = sliding_window

    if use_cuda_graph:
        adapter.prewarm_grid(8, *drafting_grid(eng.num_passes, 8, full_depth_only=True))
        _patch_dflash2_candidate_capture(adapter)
    return adapter


class DFlash2Drafter:
    """External block-diffusion DFlash-2 drafter with stage-aligned features and graphed tree selection.

    Supports both 5-tap (minseo25) and 4-tap (incoai/Inkling-2-Mini-DFlash2) DFlash-2 checkpoints.
    Executes one constant-time DFlash-2 forward per step over stage-aligned target features and builds
    width-W prefix-closed draft trees over its trained top-16 candidate support inside a CUDA Graph.
    """

    def __init__(self, eng, dflash_adapter, branch_k: int = 3) -> None:
        self.eng = eng
        self.adapter = dflash_adapter
        self.two = dflash_adapter.dflash2
        if self.two is None:
            raise ValueError("DFlash2Drafter requires a DFlash-2 adapter")
        self.num_taps = int(getattr(dflash_adapter, "loopseer_num_taps", 5))
        self.uses_native_taps = self.num_taps == 4
        self.softcap = float(getattr(dflash_adapter, "loopseer_softcap", 0.0))
        if (not self.uses_native_taps) and (not eng.enable_dflash_taps):
            raise ValueError("5-tap DFlash-2 requires engine initialized with enable_dflash_taps=True")
        self.dev = eng.device
        self.branch_k = int(branch_k)
        self._pending_feat: torch.Tensor | None = None
        self._feat_start: int = 0
        self._post_graphs: dict[tuple[int, int, float], dict] = {}

    @torch.no_grad()
    def reset_for_prompt(self, prompt_ids: torch.Tensor) -> tuple[int, int]:
        self.adapter.reset()
        if self.uses_native_taps:
            first_tok, cur_len, native_taps, _ = prefill_prompt(
                self.eng, prompt_ids, collect_native_taps=True, collect_dflash_taps=False
            )
            assert native_taps is not None
            for k in range(3):
                if self.eng.anchors[k] >= self.eng.n_visits:
                    native_taps[:, k, :].copy_(native_taps[:, 3, :])
            pf = native_taps.reshape(int(native_taps.shape[0]), 4 * self.eng.H).contiguous()
        else:
            first_tok, cur_len, _, dflash_taps = prefill_prompt(
                self.eng, prompt_ids, collect_native_taps=False, collect_dflash_taps=True
            )
            assert dflash_taps is not None
            pf = dflash_taps.reshape(int(dflash_taps.shape[0]), 5 * self.eng.H).contiguous()
        self.adapter._extend_prefix(pf, cur_len, 0)
        self._pending_feat = pf[:0]
        self._feat_start = cur_len
        return first_tok, cur_len

    def _run_dflash_base(self, anchor_token: int, cur_len: int) -> None:
        self.adapter.draft_context_many(
            [
                {
                    "prefix_features": self._pending_feat,
                    "prefix_len": int(cur_len),
                    "prefix_feature_start": int(self._feat_start),
                    "span_features": None,
                    "head": int(anchor_token),
                    "k": 8,
                }
            ]
        )

    def _capture_post_tree_graph(self, verifier: PassSyncTreeVerifier, width: int, branch_k: int, temperature: float = 0.0) -> dict:
        dev, two = self.dev, self.two
        vslot = verifier.graphs[width]
        cand_v = self.adapter._ls_cand_v
        cand_i = self.adapter._ls_cand_i
        cand_p = self.adapter._ls_cand_p
        k_use = max(1, int(branch_k))
        n_cand = (width - 1) * k_use
        inv_temp = 1.0 if temperature <= 0.0 else (1.0 / float(temperature))

        anchor_t = torch.ones((1,), dtype=torch.long, device=dev)
        parents = torch.empty((width,), dtype=torch.int32, device=dev)
        depths = torch.empty((width,), dtype=torch.int32, device=dev)
        scores = torch.empty((width,), dtype=torch.float32, device=dev)
        c_score = torch.empty((n_cand,), dtype=torch.float32, device=dev)
        c_par = torch.empty((n_cand,), dtype=torch.int32, device=dev)
        c_tok = torch.empty((n_cand,), dtype=torch.long, device=dev)
        c_dep = torch.empty((n_cand,), dtype=torch.int32, device=dev)
        lin_parents = torch.arange(-1, width - 1, dtype=torch.int32, device=dev)

        def _body() -> None:
            if k_use == 1:
                vslot["ids"][0:1].copy_(anchor_t)
                vslot["ids"][1:width].copy_(self.adapter._ls_toks7[: width - 1])
                parents.copy_(lin_parents)
                build_topology_tensors_gpu(parents, vslot["td"], vslot["tm"], vslot["tl"])
            else:
                succ_scaled = (F.embedding(cand_i, two.successor).float() * cand_p.float().unsqueeze(1)).contiguous()
                dflash2_beam_tree_triton(
                    anchor_t, cand_v.float().contiguous(), cand_i.contiguous(), succ_scaled, two.predecessor,
                    vslot["ids"], parents, depths, scores,
                    vslot["td"], vslot["tm"], vslot["tl"],
                    c_score, c_tok, c_par, c_dep,
                    k_use=k_use, inv_temp=inv_temp, softcap=self.softcap,
                )

        for _ in range(3):
            _body()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _body()
        return {
            "g": g,
            "anchor": anchor_t,
            "parents": parents,
            "ids": vslot["ids"],
            "_keepalive": (depths, scores, c_score, c_par, c_tok, c_dep, lin_parents),
        }

    @torch.no_grad()
    def draft_into_verifier(
        self,
        anchor_token: int,
        cur_len: int,
        verifier: PassSyncTreeVerifier,
        width: int = 8,
        branch_k: int | None = None,
        temperature: float = 0.0,
    ) -> tuple[list[int], list[int]]:
        self._run_dflash_base(anchor_token, cur_len)
        k_use = self.branch_k if branch_k is None else int(branch_k)
        key = (int(width), k_use, round(float(temperature), 4))
        slot = self._post_graphs.get(key)
        if slot is None:
            slot = self._capture_post_tree_graph(verifier, int(width), k_use, temperature=float(temperature))
            self._post_graphs[key] = slot
        slot["anchor"].fill_(int(anchor_token))
        slot["g"].replay()
        return slot["ids"].tolist(), slot["parents"].tolist()

    @torch.no_grad()
    def commit_step(self, n_adv: int, cur_len: int) -> None:
        if self.uses_native_taps:
            eng = self.eng
            bufs = [eng.mid_tap_a0, eng.mid_tap_a1, eng.mid_tap_a2, eng.mid_tap_a3]
            parts = [(eng.mid_tap_a3 if eng.anchors[k] >= eng.n_visits else bufs[k])[:n_adv] for k in range(4)]
            self._pending_feat = torch.cat(parts, dim=-1).contiguous().clone()
        else:
            assert self.eng._dflash_tap_buf is not None
            self._pending_feat = self.eng._dflash_tap_buf[:n_adv].reshape(n_adv, 5 * self.eng.H).contiguous().clone()
        self._feat_start = int(cur_len)
