#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer

from loopseer import (
    CandidateTree,
    GraphedBatchedDFlash2,
    GraphedBatchedMoEVerifier,
    Inkling2GraphedEngine,
    draft_dflash2_batch_graphed,
    draft_native_wave_batched_graphed,
    load_dflash2_adapter,
    render_chat_prompt,
    resolve_model_dir,
)
from loopseer.tree import exact_tree_accept

torch.set_num_threads(1)

SAMPLE_BATCH_PROMPTS = [
    "Find the closed form of sum_{k=1}^{n} k^2 and prove it by mathematical induction.",
    "Write a Python function implementing merge sort with type annotations and a quick test.",
    "What is the remainder when 3^100 is divided by 7? Show every step clearly.",
    "Implement a Python trie class with insert, search, and starts_with methods.",
    "A bag has 4 red and 6 blue balls. Two are drawn without replacement. Find the probability both are red.",
    "Write a short paragraph explaining how KV caching reduces redundant computation during LLM decoding.",
    "Solve x^2 - 7x + 12 = 0 and verify both roots by substitution.",
    "Write a Python binary search function returning the leftmost insertion index.",
]


def load_batch_prompts(path: Path | None, batch_size: int) -> list[str]:
    if path is None:
        base = list(SAMPLE_BATCH_PROMPTS)
    else:
        base = [
            str(json.loads(line).get("prompt") or json.loads(line).get("text"))
            for line in path.read_text("utf-8").splitlines()
            if line.strip()
        ]
    out: list[str] = []
    while len(out) < batch_size:
        out.extend(base)
    return out[:batch_size]


@torch.no_grad()
def run_batched_policy(
    gb_ver: GraphedBatchedMoEVerifier,
    prompt_ids: list[list[int]],
    policy: str,
    total_budget: int,
    steps: int,
    drafter_type: str,
    floor_m: int = 1,
    branch_k: int = 3,
    gb_df: GraphedBatchedDFlash2 | None = None,
) -> dict:
    B = len(prompt_ids)
    eng = gb_ver.eng
    dev = eng.device
    is_native = drafter_type == "native"
    is_ar = policy == "ar"
    uses_4tap_df = (not is_native) and (gb_df is not None) and (int(getattr(gb_df, "num_taps", 5)) == 4)
    T = B if is_ar else int(total_budget)

    gb_ver.prefill_batch(
        prompt_ids,
        with_native_mtp=(is_native and not is_ar),
        with_dflash_taps=((not is_native) and (not uses_4tap_df) and (not is_ar)),
        with_native_taps=(uses_4tap_df and not is_ar),
    )
    if (not is_ar) and (not is_native) and gb_df is not None:
        for b in range(B):
            feat = gb_ver.native_prefix_feat[b] if uses_4tap_df else gb_ver.dflash_prefix_feat[b]
            assert feat is not None
            gb_df.prefill_req(b, feat, gb_ver.cur_lens[b])

    fold_w_t = eng._mtp_fold_w.T.contiguous() if is_native else None
    fold_b = eng._mtp_fold_b if is_native else None
    df_scratch: dict = {}

    def _one_step() -> int:
        if is_ar:
            subtrees = [CandidateTree([gb_ver.cur_toks[b]], [-1], [0], [0.0]) for b in range(B)]
        elif is_native:
            is_glob = policy in ("global_linear", "global_forest")
            k_use = 1 if policy in ("uniform_linear", "global_linear") else branch_k
            w_cap = 8 if is_glob else max(1, T // B)
            m_use = floor_m if is_glob else max(1, T // B)
            subtrees = draft_native_wave_batched_graphed(
                gb_ver, B, fold_w_t, fold_b,
                total_budget=T, branch_k=k_use, temperature=0.0,
                max_req_width=w_cap, min_req_width=m_use,
            )
        else:
            assert gb_df is not None
            is_glob = policy in ("global_linear", "global_forest")
            k_use = 1 if policy in ("uniform_linear", "global_linear") else branch_k
            subtrees = draft_dflash2_batch_graphed(
                gb_df, gb_ver, B, total_budget=T,
                is_global=is_glob, branch_k=k_use, min_req_width=floor_m,
                temperature=0.0, scratch=df_scratch,
            )

        raw_lg, offs, widths, _ = gb_ver.verify_forest_batch(subtrees, measure_experts=False, use_graph=True)
        paths, bonuses = [], []
        df_gidx, df_bidx, df_pidx = [], [], []
        committed = 0
        for b in range(B):
            o0, wb = offs[b], widths[b]
            top1_b = raw_lg[o0 : o0 + wb].argmax(dim=-1).tolist()
            p, acc, bon = exact_tree_accept(subtrees[b], top1_b)
            if (not is_ar) and (not is_native):
                cl0 = gb_ver.cur_lens[b]
                for j, pi in enumerate(p):
                    df_gidx.append(o0 + pi)
                    df_bidx.append(b)
                    df_pidx.append(cl0 + j)
            paths.append(p)
            bonuses.append(bon)
            committed += 1 + acc

        gb_ver.commit_batch_fast(
            offs, paths, bonuses,
            with_native_mtp=(is_native and not is_ar),
            with_dflash_taps=False,
        )
        if (not is_ar) and (not is_native) and gb_df is not None and df_gidx:
            g_t = torch.tensor(df_gidx, dtype=torch.long, device=dev)
            b_t = torch.tensor(df_bidx, dtype=torch.long, device=dev)
            p_t = torch.tensor(df_pidx, dtype=torch.long, device=dev)
            if uses_4tap_df:
                bufs = [eng.mid_tap_a0, eng.mid_tap_a1, eng.mid_tap_a2, eng.mid_tap_a3]
                new_feats = torch.cat(
                    [(eng.mid_tap_a3 if eng.anchors[k] >= eng.n_visits else bufs[k]).index_select(0, g_t) for k in range(4)],
                    dim=-1,
                ).contiguous()
            else:
                assert eng._dflash_tap_buf is not None
                new_feats = eng._dflash_tap_buf.index_select(0, g_t)
            gb_df.commit_batch(new_feats, b_t, p_t)
        return committed

    # Warm up graph capture and off-spine compaction Triton JIT before timing
    for _ in range(3):
        _one_step()
    if not is_ar:
        gb_ver._compact_base.fill_(max(0, gb_ver.cur_lens[0] - 2))
        gb_ver._compact_len.fill_(2)
        gb_ver._compact_path[:2].copy_(torch.tensor([0, 2], dtype=torch.int32, device=dev))
        from loopseer.kernels.tree_ops import compact_tree_kv_hist_triton
        compact_tree_kv_hist_triton(
            gb_ver.k_cache[0], gb_ver.v_cache[0],
            gb_ver.ks_hist[0], gb_ver.vs_hist[0],
            gb_ver.as_hist[0], gb_ver.ms_hist[0],
            gb_ver._compact_base, gb_ver._compact_path[:2], gb_ver._compact_len,
        )
        # Restore prefill state cleanly for the timed measurement
        gb_ver.prefill_batch(
            prompt_ids,
            with_native_mtp=(is_native and not is_ar),
            with_dflash_taps=((not is_native) and (not uses_4tap_df) and (not is_ar)),
            with_native_taps=(uses_4tap_df and not is_ar),
        )
        if (not is_native) and gb_df is not None:
            for b in range(B):
                feat = gb_ver.native_prefix_feat[b] if uses_4tap_df else gb_ver.dflash_prefix_feat[b]
                assert feat is not None
                gb_df.prefill_req(b, feat, gb_ver.cur_lens[b])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tot_committed = 0
    for _ in range(steps):
        tot_committed += _one_step()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "policy": policy,
        "B": B,
        "T": T,
        "tok_step": round(tot_committed / max(1, steps), 2),
        "tok_s": round(tot_committed / max(1e-6, wall_ms / 1000.0), 1),
        "step_ms": round(wall_ms / max(1, steps), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark CUDA-Graphed batched serving across LoopSeer allocation policies.")
    ap.add_argument("--model", type=str, default="thinkingmachines/TML-d24-varloop-research")
    ap.add_argument("--loops", type=int, default=None, help="Override loop count R (default: use model config).")
    ap.add_argument("--drafter", choices=("native", "dflash2"), default="native")
    ap.add_argument("--dflash2-model", type=str, default="minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--floor", type=int, default=1, help="Per-request fairness floor m (e.g., 1 or 2).")
    ap.add_argument("--branch-k", type=int, default=3)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--prompts-jsonl", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    repo_dir = resolve_model_dir(args.model)
    tok = AutoTokenizer.from_pretrained(str(repo_dir), trust_remote_code=False)
    raw = load_batch_prompts(args.prompts_jsonl, args.batch_size)
    prompt_ids = [render_chat_prompt(tok, p, effort=0.2) for p in raw]

    is_native = args.drafter == "native"
    eng = Inkling2GraphedEngine(
        repo_dir, dev, num_passes_override=args.loops, max_seq=1024,
        load_mtp=is_native, use_sm90_fast_path=True, max_verify_w=max(32, args.budget),
        enable_dflash_taps=(not is_native),
    ).eval()
    eng.compile_graphs()

    gb_ver = GraphedBatchedMoEVerifier(
        eng, max_batch=args.batch_size, req_max_seq=1024, w_max=8, with_native_mtp=is_native
    )
    gb_df = None
    if not is_native:
        adapter = load_dflash2_adapter(eng, args.dflash2_model, use_cuda_graph=False)
        gb_df = GraphedBatchedDFlash2(adapter, gb_ver.base_pos_buf, max_batch=args.batch_size, req_max_seq=1024)

    policies = ("ar", "uniform_linear", "uniform_tree", "global_linear", "global_forest")
    results = []
    for pol in policies:
        r = run_batched_policy(
            gb_ver, prompt_ids, pol, args.budget, args.steps, args.drafter,
            floor_m=args.floor, branch_k=args.branch_k, gb_df=gb_df,
        )
        results.append(r)

    ar_tps = results[0]["tok_s"]
    ul_tps = results[1]["tok_s"]
    for r in results:
        r["speedup_vs_ar"] = round(r["tok_s"] / max(1e-6, ar_tps), 2)
        r["gain_vs_ul_pct"] = round(100.0 * (r["tok_s"] / max(1e-6, ul_tps) - 1.0), 2)

    out_obj = {
        "model": args.model,
        "loops": eng.num_passes,
        "drafter": args.drafter,
        "batch_size": args.batch_size,
        "budget": args.budget,
        "floor": args.floor,
        "results": results,
    }
    print(json.dumps(out_obj, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_obj, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
