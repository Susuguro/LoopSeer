from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from .alignment import stage_aligned_dflash_visits, stage_aligned_mtp_visits, stage_aligned_visits
from .batched import GraphedBatchedMoEVerifier
from .batched_drafters import GraphedBatchedDFlash2, draft_dflash2_batch_graphed, draft_native_wave_batched_graphed
from .decoder import DEFAULT_EOS_IDS, audit_exactness, decode_single_request
from .drafters import DFlash2Drafter, NativeMTPDrafter, load_dflash2_adapter
from .engine import Inkling2GraphedEngine
from .forest import ForestAllocation, allocate_global_topk_forest
from .model_utils import render_chat_prompt, resolve_model_dir
from .tree import CandidateTree, DecodeResult
from .verifier import PassSyncTreeVerifier


class LoopSeerEngine:
    """High-level inference interface for lossless training-free LoopSeer acceleration on Looped MoE models.

    Loads Inkling 2 Mini or TML-varloop checkpoints with stage-aligned feature extraction, compiles
    CUDA-Graphed verification and drafting paths, and exposes lossless LoopSeer and autoregressive (AR) decoding.
    """

    def __init__(
        self,
        model: str | Path = "thinkingmachines/Inkling-2-Mini",
        loops: int | None = None,
        drafter: str = "native",
        dflash2_model: str | Path | None = None,
        width: int = 8,
        branch_k: int = 3,
        max_seq: int = 2048,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.device = torch.device(device)
        self.repo_dir = resolve_model_dir(model)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.repo_dir), trust_remote_code=False)
        self.drafter_type = str(drafter)
        self.width = int(width)
        self.branch_k = int(branch_k)
        is_native = self.drafter_type == "native"

        self.engine = Inkling2GraphedEngine(
            self.repo_dir,
            self.device,
            num_passes_override=loops,
            max_seq=max_seq,
            load_mtp=is_native,
            use_sm90_fast_path=True,
            max_verify_w=max(16, self.width),
            enable_dflash_taps=(not is_native),
        ).eval()
        self.engine.compile_graphs()

        self.verifier = PassSyncTreeVerifier(self.engine, widths=(self.width,))
        self.dflash_adapter = None
        if is_native:
            self.drafter = NativeMTPDrafter(self.engine, widths=(self.width,), branch_k=self.branch_k)
        elif self.drafter_type == "dflash2":
            if dflash2_model is None:
                dflash2_model = "minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter"
            self.dflash_adapter = load_dflash2_adapter(self.engine, dflash2_model)
            self.drafter = DFlash2Drafter(self.engine, self.dflash_adapter, branch_k=self.branch_k)
        else:
            raise ValueError(f"Unsupported drafter: {self.drafter_type!r} (expected 'native' or 'dflash2')")

    def encode_prompt(self, prompt: str, effort: float = 0.2) -> list[int]:
        return render_chat_prompt(self.tokenizer, prompt, effort=effort)

    def generate(
        self,
        prompt: str | list[int],
        max_new_tokens: int = 512,
        effort: float = 0.2,
        temperature: float = 0.0,
        branch_k: int | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        prompt_ids = self.encode_prompt(prompt, effort=effort) if isinstance(prompt, str) else list(prompt)
        is_native = self.drafter_type == "native"
        compact_native = bool(getattr(self.drafter, "uses_native_taps", is_native))
        res = decode_single_request(
            self.verifier,
            self.drafter,
            prompt_ids,
            width=self.width,
            branch_k=self.branch_k if branch_k is None else int(branch_k),
            max_new_tokens=max_new_tokens,
            eos_ids=DEFAULT_EOS_IDS,
            compact_native_taps=compact_native,
            compact_dflash_taps=(not compact_native),
            temperature=temperature,
            seed=seed,
        )
        return {
            "text": self.tokenizer.decode(res.tokens, skip_special_tokens=True),
            "tokens": res.tokens,
            "result": res,
            "tok_s": round(res.throughput_tok_s, 2),
            "tok_per_step": round(res.mean_tokens_per_step, 3),
            "wall_ms": round(res.wall_ms, 2),
        }


__all__ = [
    "CandidateTree",
    "DEFAULT_EOS_IDS",
    "DFlash2Drafter",
    "DecodeResult",
    "ForestAllocation",
    "GraphedBatchedDFlash2",
    "GraphedBatchedMoEVerifier",
    "Inkling2GraphedEngine",
    "LoopSeerEngine",
    "NativeMTPDrafter",
    "PassSyncTreeVerifier",
    "allocate_global_topk_forest",
    "audit_exactness",
    "decode_single_request",
    "draft_dflash2_batch_graphed",
    "draft_native_wave_batched_graphed",
    "load_dflash2_adapter",
    "render_chat_prompt",
    "resolve_model_dir",
    "stage_aligned_dflash_visits",
    "stage_aligned_mtp_visits",
    "stage_aligned_visits",
]
