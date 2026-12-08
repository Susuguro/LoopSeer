from __future__ import annotations

from dataclasses import dataclass

from .tree import CandidateTree, reindex_subtree


@dataclass
class ForestAllocation:
    kept_indices: list[list[int]]
    subtrees: list[CandidateTree]
    widths: list[int]

    @property
    def total_tokens(self) -> int:
        return sum(self.widths)

    @property
    def width_spread(self) -> int:
        return (max(self.widths) - min(self.widths)) if self.widths else 0


def allocate_global_topk_forest(
    candidate_trees: list[CandidateTree],
    total_budget: int,
    min_req_width: int = 1,
) -> ForestAllocation:
    """Allocate a fixed verification budget T globally across B candidate trees by survival score.

    Retains all B roots, satisfies the per-request fairness floor m <= |S_b| <= W_max, and selects
    remaining non-root nodes by cumulative draft survival score with shallow-depth tie-breaking
    to guarantee prefix-closed subtrees for exact causal verification.
    """
    b_sz = len(candidate_trees)
    if b_sz < 1:
        raise ValueError("candidate_trees must be non-empty")
    if total_budget < b_sz:
        raise ValueError(f"total_budget ({total_budget}) must be >= batch size ({b_sz})")
    min_w = max(1, int(min_req_width))
    if min_w * b_sz > total_budget:
        min_w = max(1, total_budget // b_sz)

    per_req_pools: list[list[tuple[float, int, int, int]]] = [[] for _ in range(b_sz)]
    for b_idx, tr in enumerate(candidate_trees):
        eff = [0.0] * tr.width
        for nid in range(1, tr.width):
            p = tr.parents[nid]
            raw_s = float(tr.draft_scores[nid])
            if raw_s > eff[p] + 1e-3:
                raise RuntimeError(
                    f"Non-monotonic draft score for b={b_idx}, node={nid}, parent={p}: "
                    f"child={raw_s} vs parent={eff[p]}"
                )
            eff[nid] = min(eff[p], raw_s)
            per_req_pools[b_idx].append((-eff[nid], int(tr.depths[nid]), b_idx, nid))
        per_req_pools[b_idx].sort()

    kept_sets: list[set[int]] = [{0} for _ in range(b_sz)]
    rem_budget = total_budget - b_sz
    pool: list[tuple[float, int, int, int]] = []
    for b_idx in range(b_sz):
        take_floor = min(min_w - 1, len(per_req_pools[b_idx]), rem_budget)
        for item in per_req_pools[b_idx][:take_floor]:
            kept_sets[b_idx].add(item[3])
        rem_budget -= take_floor
        pool.extend(per_req_pools[b_idx][take_floor:])

    pool.sort()
    for _, _, b_idx, nid in pool[:rem_budget]:
        kept_sets[b_idx].add(nid)

    kept_lists: list[list[int]] = []
    subtrees: list[CandidateTree] = []
    for b_idx, tr in enumerate(candidate_trees):
        ks = kept_sets[b_idx]
        for nid in list(ks):
            p = tr.parents[nid]
            if p >= 0 and p not in ks:
                raise RuntimeError(f"Prefix-closure violated for b={b_idx}, node={nid}, parent={p}")
        ordered = sorted(ks)
        kept_lists.append(ordered)
        subtrees.append(reindex_subtree(tr, ordered))

    widths = [len(kl) for kl in kept_lists]
    return ForestAllocation(kept_indices=kept_lists, subtrees=subtrees, widths=widths)
