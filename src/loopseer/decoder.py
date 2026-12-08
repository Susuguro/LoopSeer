from __future__ import annotations

import time

import torch

from .tree import (
    DecodeResult,
    exact_tree_accept_from_parents,
    exact_tree_accept_stochastic_from_parents,
)
from .verifier import PassSyncTreeVerifier

DEFAULT_EOS_IDS = frozenset({200006})


@torch.no_grad()
def decode_single_request(
    verifier: PassSyncTreeVerifier,
    drafter,
    prompt_ids: list[int],
    width: int = 8,
    branch_k: int = 3,
    max_new_tokens: int = 512,
    eos_ids: frozenset[int] | set[int] = DEFAULT_EOS_IDS,
    compact_native_taps: bool = True,
    compact_dflash_taps: bool = False,
    force_linear_lags: bool = False,
    temperature: float = 0.0,
    seed: int = 0,
) -> DecodeResult:
    """Run lossless CUDA-Graphed single-request LoopSeer speculative decoding (greedy or stochastic).

    Alternates graphed draft-tree expansion, pass-synchronized target verification with path-only
    ShortConv windows, exact acceptance, and in-place KV/ShortConv/feature compaction.
    """
    eng = verifier.eng
    pt = torch.tensor(prompt_ids, dtype=torch.long, device=eng.device)
    gen = None
    if temperature > 0.0:
        gen = torch.Generator(device=eng.device)
        gen.manual_seed(int(seed))

    torch.cuda.synchronize()
    cur_tok, cur_len = drafter.reset_for_prompt(pt)
    torch.cuda.synchronize()
    t_wall0 = time.perf_counter()

    seq = [cur_tok]
    n_steps = 0
    tot_acc = 0
    t_draft = 0.0
    t_verify = 0.0
    t_commit = 0.0

    while len(seq) < max_new_tokens and cur_tok not in eos_ids and cur_len + width + 2 < eng.max_seq:
        t0 = time.perf_counter()
        tok_ids, parents = drafter.draft_into_verifier(
            cur_tok,
            cur_len,
            verifier,
            width=width,
            branch_k=branch_k,
            temperature=temperature,
        )
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        top1_t = verifier.verify_gpu_buffers(width, cur_len, force_linear_lags=force_linear_lags)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        if temperature <= 0.0:
            path, acc, bonus = exact_tree_accept_from_parents(tok_ids, parents, top1_t.tolist())
        else:
            path, acc, bonus = exact_tree_accept_stochastic_from_parents(
                tok_ids,
                parents,
                eng._raw_logits_bf16[:width],
                eng.softcap,
                temperature,
                generator=gen,
            )

        adv = len(path)
        verifier.compact_accepted_state(
            path,
            cur_len,
            compact_native_taps=compact_native_taps,
            compact_dflash_taps=compact_dflash_taps,
        )
        drafter.commit_step(adv, cur_len)
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        hit_eos = False
        for slot in path[1:]:
            t_acc = int(tok_ids[slot])
            seq.append(t_acc)
            if t_acc in eos_ids or len(seq) >= max_new_tokens:
                hit_eos = True
                break
        if not hit_eos and len(seq) < max_new_tokens:
            seq.append(int(bonus))
            if int(bonus) in eos_ids:
                hit_eos = True
        cur_tok = int(bonus)
        cur_len += adv
        n_steps += 1
        tot_acc += acc
        t_draft += (t1 - t0) * 1000.0
        t_verify += (t2 - t1) * 1000.0
        t_commit += (t3 - t2) * 1000.0
        if hit_eos:
            break

    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    return DecodeResult(
        tokens=seq[:max_new_tokens],
        num_steps=n_steps,
        total_accepted_draft=tot_acc,
        draft_ms=t_draft,
        verify_ms=t_verify,
        commit_ms=t_commit,
        wall_ms=wall_ms,
    )


@torch.no_grad()
def audit_exactness(
    verifier: PassSyncTreeVerifier,
    drafter,
    prompt_ids: list[int],
    width: int = 8,
    branch_k: int = 3,
    n_steps: int = 20,
    compact_native_taps: bool = True,
    compact_dflash_taps: bool = False,
    force_linear_lags: bool = False,
) -> dict:
    """Compare tree-verified decoding against sequential W=1 autoregressive decoding on the same prefix.

    Checks exact token agreement and maximum softcapped logit discrepancy across verified tree branches,
    enabling direct reproduction of the path-only vs. flat-buffer ShortConv causal ablation.
    """
    eng, dev = verifier.eng, verifier.eng.device
    pt = torch.tensor(prompt_ids, dtype=torch.long, device=dev)
    cur_tok, cur_len = drafter.reset_for_prompt(pt)
    tree_tokens = [cur_tok]
    step_checks = 0
    exact_matches = 0
    max_logit_diff = 0.0
    first_path_toks: list[int] = []
    first_tree_logits: torch.Tensor | None = None
    first_tree_top1: list[int] = []

    for _ in range(n_steps):
        if cur_len + width + 2 >= eng.max_seq or cur_tok in DEFAULT_EOS_IDS:
            break
        tok_ids, parents = drafter.draft_into_verifier(cur_tok, cur_len, verifier, width=width, branch_k=branch_k)
        top1 = verifier.verify_gpu_buffers(width, cur_len, force_linear_lags=force_linear_lags).tolist()
        path, _, bonus = exact_tree_accept_from_parents(tok_ids, parents, top1)
        adv = len(path)
        tree_logits = eng._raw_logits_bf16[path].float().clone()

        verifier.compact_accepted_state(
            path,
            cur_len,
            compact_native_taps=compact_native_taps,
            compact_dflash_taps=compact_dflash_taps,
        )
        drafter.commit_step(adv, cur_len)
        for s in path[1:]:
            tree_tokens.append(int(tok_ids[s]))
        tree_tokens.append(int(bonus))
        cur_tok = int(bonus)
        cur_len += adv
        step_checks += adv
        if step_checks == adv:
            first_path_toks = [int(tok_ids[s]) for s in path]
            first_tree_logits = tree_logits
            first_tree_top1 = [int(top1[s]) for s in path]

    eng.reset_kv_cache()
    _, p_len = eng.prefill(pt, update_drafter=False)
    bp = torch.empty((1,), dtype=torch.long, device=dev)
    ar_toks = list(tree_tokens[:1])
    for step_i, tok_in in enumerate(tree_tokens[:-1]):
        bp.fill_(p_len + step_i)
        ids_1 = torch.tensor([tok_in], dtype=torch.long, device=dev)
        eng._run_prelude_and_pass0_le8(ids_1, bp)
        nb, part = eng._prelude_n_blocks, eng._prelude_part_buf[:1]
        for p in range(1, eng.num_passes):
            nb, part, _ = eng._run_core_pass_le8(p, 1, bp, save_next_bank=(p + 1 < eng.num_passes))
        eng._run_coda_and_head_full_le8(nb, part, bp, 1)
        lg_1 = eng._raw_logits_bf16[0].float()
        pred_1 = int(lg_1.argmax().item())
        ar_toks.append(pred_1)
        if first_tree_logits is not None and step_i < len(first_path_toks):
            cap = float(eng.softcap)
            lg1_c = cap * torch.tanh(lg_1 / cap)
            tr_c = cap * torch.tanh(first_tree_logits[step_i] / cap)
            diff = float((lg1_c - tr_c).abs().max().item())
            max_logit_diff = max(max_logit_diff, diff)
            if pred_1 == first_tree_top1[step_i]:
                exact_matches += 1

    tok_match = sum(a == b for a, b in zip(tree_tokens, ar_toks))
    return {
        "total_tokens_checked": len(tree_tokens),
        "token_exact_matches": tok_match,
        "token_match_rate": round(tok_match / max(1, len(tree_tokens)), 4),
        "first_step_branch_len": len(first_path_toks),
        "first_step_top1_matches": exact_matches,
        "first_step_max_abs_logit_diff": round(max_logit_diff, 5),
    }
