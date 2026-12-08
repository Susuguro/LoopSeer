from __future__ import annotations

import torch

from .kernels.tree_ops import compact_tree_kv_hist_triton
from .model_utils import _rms_norm_bf16, block_attn_res
from .tree import CandidateTree, build_topology_tensors


class PassSyncTreeVerifier:
    """Pass-synchronized CUDA-Graphed tree verifier with path-only causal ShortConv and in-place compaction.

    Verifies all W candidate tokens synchronously across the prelude, R core passes, and coda inside a
    single static CUDA Graph, preventing cross-pass MoE expert mixing and flat-buffer ShortConv corruption.
    """

    def __init__(self, eng, widths: tuple[int, ...] = (8,)) -> None:
        self.eng = eng
        self.dev = eng.device
        self.max_w = max(widths)

        self._compact_base = torch.empty((1,), dtype=torch.long, device=self.dev)
        self._compact_len = torch.empty((1,), dtype=torch.int32, device=self.dev)
        self._compact_path = torch.empty((self.max_w,), dtype=torch.int32, device=self.dev)

        self.graphs: dict[int, dict] = {}
        for w in widths:
            self.graphs[int(w)] = self._capture_width(int(w))

    def _capture_width(self, w: int) -> dict:
        eng, dev = self.eng, self.dev
        ids = torch.zeros((w,), dtype=torch.long, device=dev)
        td = torch.arange(w, dtype=torch.int32, device=dev)
        tm = torch.tensor([(1 << (i + 1)) - 1 for i in range(w)], dtype=torch.int32, device=dev)
        tl = torch.tensor([[i, i - 1, i - 2, i - 3] for i in range(w)], dtype=torch.int32, device=dev)
        bp = torch.zeros((1,), dtype=torch.long, device=dev)
        top1 = torch.empty((w,), dtype=torch.long, device=dev)
        marg = torch.empty((w,), dtype=torch.float32, device=dev)

        def _body() -> None:
            eng._run_prelude_and_pass0_le8(ids, bp, tree_depth=td, tree_mask=tm, tree_lags=tl)
            nb, part = eng._prelude_n_blocks, eng._prelude_part_buf[:w]
            for p in range(1, eng.num_passes):
                nb, part, _ = eng._run_core_pass_le8(
                    p,
                    w,
                    bp,
                    compute_gate_h=False,
                    save_next_bank=(p + 1 < eng.num_passes),
                    tree_depth=td,
                    tree_mask=tm,
                    tree_lags=tl,
                )
            eng._run_coda_and_head_full_le8(
                nb,
                part,
                bp,
                w,
                out_top1=top1,
                out_margin=marg,
                tree_depth=td,
                tree_mask=tm,
                tree_lags=tl,
            )

        eng.reset_kv_cache()
        bp.fill_(16)
        for _ in range(3):
            _body()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _body()
        eng.reset_kv_cache()
        tl_linear = tl.clone()
        return {"g": g, "ids": ids, "td": td, "tm": tm, "tl": tl, "tl_linear": tl_linear, "bp": bp, "top1": top1, "marg": marg}

    @torch.no_grad()
    def verify_gpu_buffers(self, w: int, cur_len: int, force_linear_lags: bool = False) -> torch.Tensor:
        slot = self.graphs[w]
        if force_linear_lags:
            slot["tl"].copy_(slot["tl_linear"])
        slot["bp"].fill_(cur_len)
        slot["g"].replay()
        return slot["top1"]

    @torch.no_grad()
    def verify_tree(self, tree: CandidateTree, cur_len: int, force_linear_lags: bool = False) -> list[int]:
        w = tree.width
        slot = self.graphs[w]
        td, tm, tl = build_topology_tensors(tree.parents, self.dev)
        slot["ids"].copy_(torch.tensor(tree.token_ids, dtype=torch.long, device=self.dev))
        slot["td"].copy_(td)
        slot["tm"].copy_(tm)
        slot["tl"].copy_(slot["tl_linear"] if force_linear_lags else tl)
        slot["bp"].fill_(cur_len)
        slot["g"].replay()
        return slot["top1"].tolist()

    @torch.no_grad()
    def compact_accepted_state(
        self,
        path_idx: list[int],
        cur_len: int,
        compact_native_taps: bool = False,
        compact_dflash_taps: bool = False,
    ) -> None:
        """Compact KV caches, ShortConv histories, and drafter feature taps in place along an accepted branch."""
        adv = len(path_idx)
        if path_idx == list(range(adv)):
            return
        eng = self.eng
        self._compact_base.fill_(cur_len)
        self._compact_len.fill_(adv)
        self._compact_path[:adv].copy_(torch.tensor(path_idx, dtype=torch.int32, device=self.dev))
        compact_tree_kv_hist_triton(
            eng.k_cache,
            eng.v_cache,
            eng.ks_hist,
            eng.vs_hist,
            eng.as_hist,
            eng.ms_hist,
            self._compact_base,
            self._compact_path[:adv],
            self._compact_len,
        )
        p_long = self._compact_path[:adv].to(torch.long)
        if compact_native_taps:
            for buf in (eng.mid_tap_a0, eng.mid_tap_a1, eng.mid_tap_a2, eng.mid_tap_a3):
                buf[:adv].copy_(buf.index_select(0, p_long))
        if compact_dflash_taps and eng._dflash_tap_buf is not None:
            eng._dflash_tap_buf[:adv].copy_(eng._dflash_tap_buf.index_select(0, p_long))


@torch.no_grad()
def prefill_prompt(
    eng,
    prompt_ids: torch.Tensor,
    collect_native_taps: bool = True,
    collect_dflash_taps: bool = False,
) -> tuple[int, int, torch.Tensor | None, torch.Tensor | None]:
    """Prefill a prompt through the target Looped MoE and collect stage-aligned features for the active drafter."""
    dev = eng.device
    eng.reset_kv_cache()
    ids = prompt_ids.view(-1).to(dev)
    t_len = int(ids.numel())
    emb = torch.nn.functional.embedding(ids, eng.embed_w)

    run_fn = eng._run_layer_fast_prefill if eng.use_sm90_fast_path else eng._run_layer_static
    bp = torch.zeros((1,), dtype=torch.long, device=dev)
    partial = _rms_norm_bf16(emb, eng.embed_norm_w, eng.eps)
    blocks: list[torch.Tensor] = []

    a0, a1, a2, a3 = eng.anchors
    df_visits = eng._dflash_visits
    taps_n = [partial] * 4
    taps_d: list[torch.Tensor | None] = [None] * 5

    def _cap(v_num: int, tensor: torch.Tensor) -> None:
        if collect_native_taps:
            for k, anc in enumerate((a0, a1, a2, a3)):
                if v_num == anc:
                    taps_n[k] = tensor
        if collect_dflash_taps:
            for k, dv in enumerate(df_visits):
                if v_num == dv:
                    taps_d[k] = tensor

    for l_idx in range(eng.core_start):
        _cap(l_idx, partial)
        blocks, partial = run_fn(eng.layers[l_idx], 0, blocks, partial, None, bp, t_len)

    prelude_h, prelude_blocks = partial, list(blocks)
    msg_bank = None
    for p_idx in range(eng.num_passes):
        if p_idx > 0:
            msg_bank = (*blocks[len(prelude_blocks) + 1 :], partial)
            partial, blocks = prelude_h, list(prelude_blocks)
        first_v = eng.core_start + p_idx * eng.core_len
        for off, l_idx in enumerate(range(eng.core_start, eng.core_end)):
            _cap(first_v + off, partial)
            blocks, partial = run_fn(eng.layers[l_idx], p_idx, blocks, partial, msg_bank, bp, t_len)

    coda_first = eng.core_start + eng.num_passes * eng.core_len
    for off, l_idx in enumerate(range(eng.core_end, eng.n_layers)):
        _cap(coda_first + off, partial)
        blocks, partial = run_fn(eng.layers[l_idx], 0, blocks, partial, None, bp, t_len)

    final_h = _rms_norm_bf16(
        block_attn_res([*blocks, partial], eng.output_query, eng.scale_res, eng.eps)[0],
        eng.final_norm_w,
        eng.eps,
    )
    if collect_native_taps and a3 >= eng.n_visits:
        taps_n[3] = final_h
    eng.seq_len_t.fill_(t_len)

    last_lg = torch.nn.functional.linear(final_h[-1:], eng.unembed_w)
    first_tok = int(last_lg.argmax(dim=-1).item())
    native_taps = torch.stack(taps_n, dim=1) if collect_native_taps else None
    dflash_taps = torch.stack([t if t is not None else final_h for t in taps_d], dim=1) if collect_dflash_taps else None
    return first_tok, t_len, native_taps, dflash_taps
