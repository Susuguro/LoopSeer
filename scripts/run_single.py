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
    DEFAULT_EOS_IDS,
    DFlash2Drafter,
    Inkling2GraphedEngine,
    NativeMTPDrafter,
    PassSyncTreeVerifier,
    decode_single_request,
    load_dflash2_adapter,
    render_chat_prompt,
    resolve_model_dir,
)

torch.set_num_threads(1)

BUILTIN_PROMPTS = [
    "Find the exact closed-form value of sum_{k=1}^{n} 1/(k(k+1)(k+2)) using partial fractions and compute its limit as n approaches infinity.",
    "Find the remainder when 7^2026 + 3^2026 is divided by 100. Show each modular arithmetic step clearly.",
    "Write a clean Python implementation of an O(1) LRU Cache using a doubly linked list and a dictionary, including get, put, and a short test.",
    "Write a Python function dijkstra(graph, start, goal) using heapq that returns (distance, path) for non-negative edge weights.",
    "A fair six-sided die is rolled repeatedly until all six faces have appeared. Derive the expected number of rolls step by step.",
    "Explain why Mixture-of-Experts speculative decoding becomes memory-bandwidth bound when verification tree width grows too large.",
    "Write a Python function to find the longest increasing subsequence in O(n log n) time and reconstruct one valid subsequence.",
    "Solve the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 2 and a_1 = 5, and verify your closed form for n = 2, 3, 4.",
]


def load_prompts(path: Path | None, limit: int | None) -> list[str]:
    if path is None:
        prompts = list(BUILTIN_PROMPTS)
    else:
        prompts = []
        for line in path.read_text("utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompts.append(str(row.get("prompt") or row.get("question") or row.get("text")))
    return prompts[:limit] if limit is not None else prompts


@torch.no_grad()
def run_ar(eng: Inkling2GraphedEngine, prompt_ids_list: list[list[int]], max_new_tokens: int, temperature: float) -> tuple[float, list[list[int]]]:
    dev = eng.device
    eng.enable_dflash_taps = False
    _ = eng.decode_greedy_ar(
        torch.tensor(prompt_ids_list[0], dtype=torch.long, device=dev),
        max_new_tokens=32,
        eos_ids=set(DEFAULT_EOS_IDS),
        temperature=temperature,
    )
    torch.cuda.synchronize()
    tot_tok, tot_ms = 0, 0.0
    seqs: list[list[int]] = []
    for idx, pids in enumerate(prompt_ids_list):
        pt = torch.tensor(pids, dtype=torch.long, device=dev)
        res = eng.decode_greedy_ar(pt, max_new_tokens=max_new_tokens, eos_ids=set(DEFAULT_EOS_IDS), temperature=temperature, seed=100 + idx)
        seqs.append(list(res["tokens"]))
        tot_tok += max(0, len(res["tokens"]) - 1)
        tot_ms += float(res["decode_ms"])
    return tot_tok / max(1e-6, tot_ms / 1000.0), seqs


@torch.no_grad()
def run_spec(
    verifier: PassSyncTreeVerifier,
    drafter,
    prompt_ids_list: list[list[int]],
    width: int,
    branch_k: int,
    max_new_tokens: int,
    is_native: bool,
    temperature: float,
) -> tuple[float, float, list[list[int]]]:
    _ = decode_single_request(
        verifier, drafter, prompt_ids_list[0],
        width=width, branch_k=branch_k, max_new_tokens=32,
        compact_native_taps=is_native, compact_dflash_taps=(not is_native),
        temperature=temperature, seed=42,
    )
    tot_tok, tot_steps, tot_acc, tot_ms = 0, 0, 0, 0.0
    seqs: list[list[int]] = []
    for idx, pids in enumerate(prompt_ids_list):
        res = decode_single_request(
            verifier, drafter, pids,
            width=width, branch_k=branch_k, max_new_tokens=max_new_tokens,
            compact_native_taps=is_native, compact_dflash_taps=(not is_native),
            temperature=temperature, seed=100 + idx,
        )
        seqs.append(list(res.tokens))
        tot_tok += max(0, len(res.tokens) - 1)
        tot_steps += res.num_steps
        tot_acc += res.total_accepted_draft
        tot_ms += res.wall_ms
    tps = tot_tok / max(1e-6, tot_ms / 1000.0)
    tok_step = (tot_acc + tot_steps) / max(1, tot_steps)
    return tps, tok_step, seqs


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark single-request Autoregressive (AR) vs. Aligned Linear vs. LoopSeer.")
    ap.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--loops", type=int, default=None, help="Override loop count R (for TML-d24-varloop-research).")
    ap.add_argument("--drafter", choices=("native", "dflash2"), default="native")
    ap.add_argument("--dflash2-model", type=str, default="minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--branch-k", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--effort", type=float, default=0.2)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--prompts-jsonl", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    repo_dir = resolve_model_dir(args.model)
    tok = AutoTokenizer.from_pretrained(str(repo_dir), trust_remote_code=False)
    raw_prompts = load_prompts(args.prompts_jsonl, args.limit)
    prompt_ids_list = [render_chat_prompt(tok, p, effort=args.effort) for p in raw_prompts]

    eng_ar = Inkling2GraphedEngine(
        repo_dir, dev, num_passes_override=args.loops, max_seq=2048,
        load_mtp=False, use_sm90_fast_path=True, max_verify_w=16, enable_dflash_taps=False,
    ).eval()
    eng_ar.compile_graphs()
    ar_tps, ar_seqs = run_ar(eng_ar, prompt_ids_list, args.max_new_tokens, args.temperature)
    num_passes = eng_ar.num_passes
    del eng_ar
    torch.cuda.empty_cache()

    is_native = args.drafter == "native"
    eng = Inkling2GraphedEngine(
        repo_dir, dev, num_passes_override=args.loops, max_seq=2048,
        load_mtp=is_native, use_sm90_fast_path=True, max_verify_w=max(16, args.width),
        enable_dflash_taps=(not is_native),
    ).eval()
    eng.compile_graphs()

    verifier = PassSyncTreeVerifier(eng, widths=(args.width,))
    if is_native:
        drafter = NativeMTPDrafter(eng, widths=(args.width,), branch_k=args.branch_k)
    else:
        adapter = load_dflash2_adapter(eng, args.dflash2_model)
        drafter = DFlash2Drafter(eng, adapter, branch_k=args.branch_k)

    compact_native = bool(getattr(drafter, "uses_native_taps", is_native))
    lin_tps, lin_step, _ = run_spec(verifier, drafter, prompt_ids_list, args.width, 1, args.max_new_tokens, compact_native, args.temperature)
    ls_tps, ls_step, ls_seqs = run_spec(verifier, drafter, prompt_ids_list, args.width, args.branch_k, args.max_new_tokens, compact_native, args.temperature)

    exact = sum(a == b for a, b in zip(ar_seqs, ls_seqs))
    summary = {
        "model": args.model,
        "loops": num_passes,
        "drafter": args.drafter,
        "dflash2_model": None if is_native else args.dflash2_model,
        "width": args.width,
        "branch_k": args.branch_k,
        "num_prompts": len(prompt_ids_list),
        "ar_tok_s": round(ar_tps, 2),
        "aligned_linear_tok_s": round(lin_tps, 2),
        "aligned_linear_tok_step": round(lin_step, 3),
        "loopseer_tok_s": round(ls_tps, 2),
        "loopseer_tok_step": round(ls_step, 3),
        "speedup_vs_ar": round(ls_tps / max(1e-6, ar_tps), 2),
        "gain_vs_linear_pct": round(100.0 * (ls_tps / max(1e-6, lin_tps) - 1.0), 2),
        "exact_full_seq_matches": exact if args.temperature == 0.0 else None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print(json.dumps(summary, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
