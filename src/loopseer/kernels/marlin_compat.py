from __future__ import annotations

import inspect as _inspect
import torch
import triton
import vllm._custom_ops as vllm_ops
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import _repack_marlin_experts

_REPACK_EXPERTS_HAS_PERM = "perm" in _inspect.signature(_repack_marlin_experts).parameters
_GPTQ_REPACK_HAS_PERM = "perm" in _inspect.signature(vllm_ops.gptq_marlin_repack).parameters
_MARLIN_GEMM_HAS_G_IDX = "g_idx" in _inspect.signature(vllm_ops.moe_wna16_marlin_gemm).parameters
_ALIGN_HAS_SCATTER_IDX = "scatter_idx" in _inspect.signature(vllm_ops.moe_align_block_size).parameters


def _compat_moe_align_block_size(
    ids_v: torch.Tensor, num_experts: int, bs: int, s_ids: torch.Tensor, e_ids: torch.Tensor, num_pad: torch.Tensor
) -> None:
    if _ALIGN_HAS_SCATTER_IDX:
        vllm_ops.moe_align_block_size(ids_v, num_experts, bs, s_ids, e_ids, num_pad, None, None)
    else:
        vllm_ops.moe_align_block_size(ids_v, num_experts, bs, s_ids, e_ids, num_pad, None)


def _compat_repack_marlin_experts(
    weight: torch.Tensor, size_n: int, size_k: int, is_a_8bit: bool
) -> torch.Tensor:
    if _REPACK_EXPERTS_HAS_PERM:
        perm = torch.empty(0, dtype=torch.int, device=weight.device)
        return _repack_marlin_experts(weight, size_n, size_k, perm, is_a_8bit)
    return _repack_marlin_experts(weight, size_n, size_k, is_a_8bit)


def _compat_gptq_marlin_repack(
    qweight: torch.Tensor, size_k: int, size_n: int, num_bits: int
) -> torch.Tensor:
    if _GPTQ_REPACK_HAS_PERM:
        perm = torch.empty(0, dtype=torch.int, device=qweight.device)
        return vllm_ops.gptq_marlin_repack(qweight, perm, size_k, size_n, num_bits)
    return vllm_ops.gptq_marlin_repack(qweight, size_k, size_n, num_bits)


def _compat_moe_wna16_marlin_gemm(
    a: torch.Tensor,
    c: torch.Tensor,
    b_qw: torch.Tensor,
    b_sc: torch.Tensor,
    g_sc: torch.Tensor | None,
    workspace: torch.Tensor,
    s_ids: torch.Tensor,
    e_ids: torch.Tensor,
    num_pad: torch.Tensor,
    topk_w: torch.Tensor,
    bs: int,
    tk: int,
    qtype,
    size_m: int,
    size_n: int,
    size_k: int,
):
    if _MARLIN_GEMM_HAS_G_IDX:
        return vllm_ops.moe_wna16_marlin_gemm(
            a, c, b_qw, None, b_sc, None, g_sc, None, None, None,
            workspace, s_ids, e_ids, num_pad, topk_w, bs, tk, False, qtype,
            size_m, size_n, size_k, True, False, True, False,
        )
    return vllm_ops.moe_wna16_marlin_gemm(
        a, c, b_qw, None, b_sc, None, g_sc, None,
        workspace, s_ids, e_ids, num_pad, topk_w, bs, tk, False, qtype,
        size_m, size_n, size_k, False, True, False,
    )


def _choose_moe_block_size(m: int, top_k: int, num_experts: int) -> int:
    for bs in (8, 16, 32, 48, 64):
        if m * top_k / num_experts / bs < 0.9:
            return bs
    return 64


def _moe_align_block_size_det(
    topk_ids: torch.Tensor, num_experts: int, block_size: int, max_pad: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic zero-CPU-sync GPU block alignment avoiding atomicAdd row permutation."""
    dev = topk_ids.device
    flat = topk_ids.reshape(-1).to(torch.int64)
    numel = int(flat.numel())
    e_idx = torch.arange(num_experts, device=dev, dtype=torch.int64).unsqueeze(1)
    mask = flat.unsqueeze(0) == e_idx
    cnts = mask.sum(dim=1)
    pad_cnts = ((cnts + block_size - 1) // block_size) * block_size
    cum_pad = torch.cumsum(pad_cnts, dim=0)
    starts = cum_pad - pad_cnts
    num_pad = cum_pad[-1:].to(torch.int32).contiguous()
    ranks = mask.to(torch.int64).cumsum(dim=1) - 1
    item_idx = torch.arange(numel, device=dev, dtype=torch.int64)
    slot_for_item = starts[flat] + ranks[flat, item_idx]
    s_ids = torch.full((max_pad,), numel, dtype=torch.int32, device=dev)
    s_ids.scatter_(0, slot_for_item, item_idx.to(torch.int32))
    n_blks = triton.cdiv(max_pad, block_size)
    blk_pos = torch.arange(n_blks, device=dev, dtype=torch.int64) * block_size
    e_ids = torch.searchsorted(cum_pad, blk_pos, right=True).clamp(max=num_experts - 1).to(torch.int32).contiguous()
    return s_ids, e_ids, num_pad
