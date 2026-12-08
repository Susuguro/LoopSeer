#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer

from loopseer import (
    DFlash2Drafter,
    Inkling2GraphedEngine,
    NativeMTPDrafter,
    PassSyncTreeVerifier,
    audit_exactness,
    load_dflash2_adapter,
    render_chat_prompt,
    resolve_model_dir,
)

torch.set_num_threads(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Path-Only vs. Flat-Buffer ShortConv causal equivalence against sequential AR.")
    ap.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--loops", type=int, default=None)
    ap.add_argument("--drafter", choices=("native", "dflash2"), default="native")
    ap.add_argument("--dflash2-model", type=str, default="minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument(
        "--prompt",
        type=str,
        default="Find the exact closed-form value of sum_{k=1}^{n} 1/(k(k+1)(k+2)) using partial fractions.",
    )
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    repo_dir = resolve_model_dir(args.model)
    tok = AutoTokenizer.from_pretrained(str(repo_dir), trust_remote_code=False)
    prompt_ids = render_chat_prompt(tok, args.prompt, effort=0.2)

    is_native = args.drafter == "native"
    eng = Inkling2GraphedEngine(
        repo_dir, dev, num_passes_override=args.loops, max_seq=2048,
        load_mtp=is_native, use_sm90_fast_path=True, max_verify_w=16,
        enable_dflash_taps=(not is_native),
    ).eval()
    eng.compile_graphs()

    verifier = PassSyncTreeVerifier(eng, widths=(8,))
    if is_native:
        drafter = NativeMTPDrafter(eng, widths=(8,), branch_k=3)
    else:
        adapter = load_dflash2_adapter(eng, args.dflash2_model)
        drafter = DFlash2Drafter(eng, adapter, branch_k=3)

    compact_native = bool(getattr(drafter, "uses_native_taps", is_native))
    path_only = audit_exactness(
        verifier, drafter, prompt_ids,
        width=8, branch_k=3, n_steps=args.steps,
        compact_native_taps=compact_native, compact_dflash_taps=(not compact_native),
        force_linear_lags=False,
    )
    flat_buf = audit_exactness(
        verifier, drafter, prompt_ids,
        width=8, branch_k=3, n_steps=args.steps,
        compact_native_taps=compact_native, compact_dflash_taps=(not compact_native),
        force_linear_lags=True,
    )
    print(json.dumps({"path_only_shortconv": path_only, "flat_buffer_shortconv": flat_buf}, indent=2))


if __name__ == "__main__":
    main()
