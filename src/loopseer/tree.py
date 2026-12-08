from __future__ import annotations

from dataclasses import dataclass

import torch

from .kernels.tree_ops import build_topology_triton


@dataclass
class CandidateTree:
    token_ids: list[int]
    parents: list[int]
    depths: list[int]
    draft_scores: list[float]

    @property
    def width(self) -> int:
        return len(self.token_ids)

    def children_map(self) -> list[list[int]]:
        kids: list[list[int]] = [[] for _ in range(self.width)]
        for i in range(1, self.width):
            kids[self.parents[i]].append(i)
        return kids

    def validate(self) -> None:
        w = self.width
        if w < 1 or self.parents[0] != -1 or self.depths[0] != 0:
            raise ValueError(f"Malformed CandidateTree root: width={w}, parents[0]={self.parents[0]}")
        for i in range(1, w):
            p = self.parents[i]
            if not (0 <= p < i):
                raise ValueError(f"Non-topological parent pointer parents[{i}]={p}")
            if self.depths[i] != self.depths[p] + 1:
                raise ValueError(f"Inconsistent depth at node {i}: {self.depths[i]} != {self.depths[p] + 1}")


@dataclass
class DecodeResult:
    tokens: list[int]
    num_steps: int
    total_accepted_draft: int
    draft_ms: float
    verify_ms: float
    commit_ms: float
    wall_ms: float

    @property
    def mean_tokens_per_step(self) -> float:
        return (self.total_accepted_draft + self.num_steps) / max(1, self.num_steps)

    @property
    def throughput_tok_s(self) -> float:
        return max(0, len(self.tokens) - 1) / max(1e-6, self.wall_ms / 1000.0)


def build_topology_tensors(
    parents: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct path-only attention masks, logical depths, and width-4 ShortConv lags for a prefix-closed tree.

    Supports any prefix-closed candidate tree with width W <= 31. Negative lag entries index
    committed prefix tokens prior to the current base position without sibling cross-contamination.
    """
    w = len(parents)
    if w < 1 or w > 31 or parents[0] != -1:
        raise ValueError(f"Invalid tree parents (W={w}, root={parents[0] if w else None})")

    depths = [0] * w
    masks = [0] * w
    lags = [[0, 0, 0, 0] for _ in range(w)]
    masks[0] = 1
    lags[0] = [0, -1, -2, -3]
    for i in range(1, w):
        p = parents[i]
        if not (0 <= p < i):
            raise ValueError(f"Invalid topological parent parents[{i}]={p}")
        depths[i] = depths[p] + 1
        masks[i] = masks[p] | (1 << i)
        lags[i][0] = i
        cur = p
        for k in range(1, 4):
            lags[i][k] = cur
            cur = parents[cur] if cur > 0 else (cur - 1)

    return (
        torch.tensor(depths, dtype=torch.int32, device=device),
        torch.tensor(masks, dtype=torch.int32, device=device),
        torch.tensor(lags, dtype=torch.int32, device=device),
    )


def build_topology_tensors_gpu(
    parents: torch.Tensor,
    out_depth: torch.Tensor,
    out_mask: torch.Tensor,
    out_lags: torch.Tensor,
) -> None:
    """Build path-only causal masks, logical depths, and ShortConv lags directly on GPU inside a CUDA Graph."""
    if parents.is_cuda:
        build_topology_triton(parents, out_depth, out_mask, out_lags)
        return

    w = int(parents.shape[0])
    dev = parents.device
    one = torch.ones((1,), dtype=torch.int32, device=dev)
    zero = torch.zeros((1,), dtype=torch.int32, device=dev)
    out_depth[0:1].copy_(zero)
    out_mask[0:1].copy_(one)
    out_lags[0, 0:1].fill_(0)
    out_lags[0, 1:2].fill_(-1)
    out_lags[0, 2:3].fill_(-2)
    out_lags[0, 3:4].fill_(-3)

    for i in range(1, w):
        p_idx = parents[i : i + 1].to(torch.long)
        out_depth[i : i + 1].copy_(out_depth.index_select(0, p_idx) + 1)
        bit = torch.bitwise_left_shift(one, i)
        out_mask[i : i + 1].copy_(torch.bitwise_or(out_mask.index_select(0, p_idx), bit))
        out_lags[i, 0:1].fill_(i)
        cur = parents[i : i + 1]
        for k in range(1, 4):
            out_lags[i : i + 1, k].copy_(cur)
            safe_idx = cur.clamp(min=0).to(torch.long)
            par_of_cur = parents.index_select(0, safe_idx)
            cur = torch.where(cur > 0, par_of_cur, cur - 1)


def exact_tree_accept(
    tree: CandidateTree,
    target_top1: list[int],
) -> tuple[list[int], int, int]:
    """Perform exact greedy acceptance along a prefix-closed candidate tree, returning (path, accepted, bonus)."""
    kids = tree.children_map()
    path = [0]
    cur = 0
    while True:
        pred = int(target_top1[cur])
        matched = next((ch for ch in kids[cur] if int(tree.token_ids[ch]) == pred), -1)
        if matched < 0:
            return path, len(path) - 1, pred
        path.append(matched)
        cur = matched


def exact_tree_accept_from_parents(
    token_ids: list[int],
    parents: list[int],
    target_top1: list[int],
) -> tuple[list[int], int, int]:
    """Perform exact greedy tree acceptance directly from parent indices without allocating a wrapper."""
    w = len(token_ids)
    kids: list[list[int]] = [[] for _ in range(w)]
    for i in range(1, w):
        kids[parents[i]].append(i)
    path = [0]
    cur = 0
    while True:
        pred = int(target_top1[cur])
        matched = next((ch for ch in kids[cur] if int(token_ids[ch]) == pred), -1)
        if matched < 0:
            return path, len(path) - 1, pred
        path.append(matched)
        cur = matched


@torch.no_grad()
def exact_tree_accept_stochastic_from_parents(
    token_ids: list[int],
    parents: list[int],
    raw_logits_w: torch.Tensor,
    softcap: float,
    temperature: float,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int, int]:
    """Perform exact target-draw stochastic acceptance (TVD = 0) over a prefix-determined candidate tree.

    Draws one token directly from the target distribution at each visited node and follows any matching
    child branch, preserving the exact autoregressive distribution without full-vocabulary resampling.
    """
    w = len(token_ids)
    kids: list[list[int]] = [[] for _ in range(w)]
    for i in range(1, w):
        kids[parents[i]].append(i)
    cap = float(softcap)
    inv_t = 1.0 / float(temperature)
    path = [0]
    cur = 0
    while True:
        lg = (cap * torch.tanh(raw_logits_w[cur].float() / cap)) * inv_t
        probs = torch.softmax(lg, dim=-1)
        pred = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
        matched = next((ch for ch in kids[cur] if int(token_ids[ch]) == pred), -1)
        if matched < 0:
            return path, len(path) - 1, pred
        path.append(matched)
        cur = matched


def reindex_subtree(tree: CandidateTree, kept_nodes: list[int]) -> CandidateTree:
    old_to_new = {old: new for new, old in enumerate(kept_nodes)}
    toks = [tree.token_ids[old] for old in kept_nodes]
    pars = [-1 if i == 0 else old_to_new[tree.parents[old]] for i, old in enumerate(kept_nodes)]
    deps = [tree.depths[old] for old in kept_nodes]
    scs = [tree.draft_scores[old] for old in kept_nodes]
    return CandidateTree(token_ids=toks, parents=pars, depths=deps, draft_scores=scs)
