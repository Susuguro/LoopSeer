# LoopSeer

[![arXiv](https://img.shields.io/badge/arXiv-2612.10513-b31b1b.svg)](https://arxiv.org/abs/2612.10513)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official inference implementation for **[LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.10513)**.

[![LoopSeer vs. Autoregressive (AR) — 3.71x faster](assets/loopseer_vs_ar_1k.gif)](assets/loopseer_vs_ar_1k.mp4)

> **Real-Time NVIDIA H200 Demo (`Inkling-2-Mini`, $R{=}3$, `incoai` DFlash-2, `MATH-500`)**: **3.71× faster** than Autoregressive (AR) decoding (`583.6` vs. `157.5 tok/s`, `1.33s` vs. `4.94s`, `5.77 tok/step`, **`779 / 779` token-for-token identical outputs**). Click the preview above or open the [HD MP4 video](assets/loopseer_vs_ar_1k.mp4) directly.

Looped Mixture-of-Experts (Looped MoE) models scale test-time reasoning by iterating a shared sparse core, but decoding stays memory-bandwidth bound because each pass loads all experts activated across candidate tokens.

**LoopSeer** is a **training-free, lossless** speculative decoding framework. It requires **zero extra weights** with a model's built-in MTP head and also accelerates off-the-shelf external DFlash-2 drafters without retraining, via three components:

1. **Cross-Depth Stage Alignment**: maps drafter feature-extraction visits to matching prelude, core, and coda stages across arbitrary loop counts $R$ without retraining.
2. **Budgeted Global Forest Allocation**: locks a hardware-matched verification budget $T$ and allocates prefix-closed draft tree slots globally across concurrent requests by survival score (with optional fairness floor $m$).
3. **Pass-Synchronized Path-Only Verification**: verifies all passes synchronously inside static CUDA Graphs using path-only causal ShortConv windows along each node's root-to-node chain, preventing sibling corruption in flat buffers.

![LoopSeer Overview](assets/loopseer_arch.png)

## Headline Results (NVIDIA H200, CUDA-Graphed)

### Paper Benchmark Suite (200-Prompt Stratified Suite)

| Model | Loops ($R$) | Drafter | External Weights | AR (tok/s) | LoopSeer $W{=}8$ (tok/s) | Speedup |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `Inkling-2-Mini` | 3 | Native MTP | **0M (0 GB)** | 150.5 | **315.0** | **2.09×** |
| `TML-varloop` | 2 | Native MTP | **0M (0 GB)** | 212.8 | **378.0** | **1.78×** |
| `TML-varloop` | 3 | Native MTP | **0M (0 GB)** | 150.4 | **291.0** | **1.93×** |
| `TML-varloop` | 4 | Native MTP | **0M (0 GB)** | 115.9 | **235.7** | **2.03×** |
| `TML-varloop` | 5 | Native MTP | **0M (0 GB)** | 94.6 | **199.2** | **2.11×** |
| `TML-varloop` | 2 | DFlash-2 (`minseo25`) | 555.8M | 212.8 | **429.2** | **2.02×** |
| `TML-varloop` | 3 | DFlash-2 (`minseo25`) | 555.8M | 150.4 | **332.3** | **2.21×** |
| `TML-varloop` | 4 | DFlash-2 (`minseo25`) | 555.8M | 115.9 | **268.2** | **2.31×** |
| `TML-varloop` | 5 | DFlash-2 (`minseo25`) | 555.8M | 94.6 | **224.4** | **2.37×** |

### Off-the-Shelf `incoai/Inkling-2-Mini-DFlash2` Acceleration & Zero-Shot Transfer

LoopSeer auto-detects standard 4-tap DFlash-2 checkpoints such as [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (trained for fixed-depth `Inkling-2-Mini` at $R{=}3$):

- **Native $R{=}3$ acceleration**: speeds up aligned linear drafting from `413.0` to **`433.4 tok/s`** (`+4.9%`, **2.78×** vs. AR) on `Inkling-2-Mini`.
- **Zero-shot cross-depth transfer**: because `TML-varloop` shares the 24-layer backbone, Cross-Depth Stage Alignment transfers this $R{=}3$ drafter to variable depths $R \in \{2,3,4,5\}$ without retraining, avoiding the alignment collapse of frozen $R{=}3$ taps.

| Model | Loops ($R$) | AR (tok/s) | Frozen $R{=}3$ (tok/s) | Aligned Linear (tok/s) | LoopSeer $W{=}8$ (tok/s) | Speedup vs. AR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Inkling-2-Mini` | 3 | 155.7 | — | 413.0 (2.65×) | **433.4** | **2.78×** (+4.9% vs. Linear) |
| `TML-varloop` | 2 | 217.8 | 246.6 (1.13×) | 477.0 (2.19×) | **508.5** | **2.33×** (+6.6% vs. Linear) |
| `TML-varloop` | 3 | 153.1 | — | 351.1 (2.29×) | **370.6** | **2.42×** (+5.6% vs. Linear) |
| `TML-varloop` | 4 | 118.7 | 205.5 (1.73×) | 282.6 (2.38×) | **315.9** | **2.66×** (+11.8% vs. Linear) |
| `TML-varloop` | 5 | 96.5 | 169.9 (1.76×) | 244.0 (2.53×) | **262.7** | **2.72×** (+7.7% vs. Linear) |

- **Long-horizon generation** (4,096 tokens, `Inkling-2-Mini`, $R{=}3$, reasoning effort 0.9): `LoopSeer + incoai/Inkling-2-Mini-DFlash2` reaches **490.3 tok/s** (**3.12×** vs. AR, `+7.3%` vs. Linear) at `5.21 tok/step`.
- **Batched serving** ($B \in \{2,4,8\}$, static and dynamic concurrency, CUDA-Graphed): **1.47× to 2.22×** speedup over batched AR up to **1,837 tok/s** (and up to **1,538 tok/s** on `Inkling-2-Mini` $R{=}3$ with `incoai` DFlash-2), remaining strictly lossless ($\text{TVD} = 0$).

## Installation

### Hardware & Base Requirements
- Linux (`x86_64`), Python 3.11+ (tested on Python 3.12, PyTorch 2.11, CUDA 13.0, Triton 3.6)
- NVIDIA Hopper GPU (tested on NVIDIA H200 SXM) with NVFP4/MXFP8 Marlin kernel support from `vllm`

### 1. Core Setup (Training-Free Native MTP, Zero External Weights)

Both [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) ($R{=}3$) and [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) (variable $R$) run out of the box with their built-in MTP head:

```bash
git clone https://github.com/Susuguro/LoopSeer.git
cd LoopSeer
pip install -r requirements.txt
pip install -e .
```

### 2. Optional Setup for External DFlash-2 Drafters

To use external DFlash-2 drafters, install the `SqueezeAILab/2DSD` vLLM environment (which provides `vllm.v1.spec_decode.looped_dflash_context`), then install `LoopSeer` into it:

```bash
git clone https://github.com/SqueezeAILab/2DSD.git
cd 2DSD && uv sync --locked --no-editable && source .venv/bin/activate
cd ../LoopSeer && pip install --no-deps -e .
```

**Auto-Detected DFlash-2 Checkpoints**:
- [`minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter`](https://huggingface.co/minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter): 5-tap `loop-context` drafter for `TML-d24-varloop-research`.
- [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2): 4-tap DFlash-2 drafter (auto-configures `rope_theta`, `mask_token_id`, logit softcapping, and zero-shot cross-depth alignment on `TML-d24-varloop-research`).

## Quick Start

```python
from loopseer import LoopSeerEngine

engine = LoopSeerEngine(
    model="thinkingmachines/Inkling-2-Mini",
    drafter="native",  # training-free, zero external weights
    width=8,
    branch_k=3,
)

out = engine.generate(
    "Find the closed-form value of sum_{k=1}^{n} 1/(k(k+1)(k+2)) using partial fractions.",
    max_new_tokens=512,
)
print(out["text"])
print(f"Throughput: {out['tok_s']} tok/s | Accepted/step: {out['tok_per_step']}")
```

- **Variable loop depth**: pass `model="thinkingmachines/TML-d24-varloop-research"` and `loops=5`.
- **External DFlash-2 drafter**: pass `drafter="dflash2"` and `dflash2_model="incoai/Inkling-2-Mini-DFlash2"` (or `"minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter"`).

## Reproducing Inference Acceleration

All scripts accept Hugging Face repo IDs or local directories via `--model`, and optional JSONL prompt files via `--prompts-jsonl` (one `{"prompt": "..."}` object per line).

### Single-Request Speedup (AR vs. Aligned Linear vs. LoopSeer)

```bash
# Inkling-2-Mini (R=3), Native MTP (zero external weights)
python scripts/run_single.py \
    --model thinkingmachines/Inkling-2-Mini \
    --drafter native --width 8 --branch-k 3

# Inkling-2-Mini (R=3), incoai DFlash-2 (auto-detected 4-tap)
python scripts/run_single.py \
    --model thinkingmachines/Inkling-2-Mini \
    --drafter dflash2 --dflash2-model incoai/Inkling-2-Mini-DFlash2 \
    --width 8 --branch-k 3

# TML-varloop (R=5), Native MTP (cross-depth stage alignment, zero external weights)
python scripts/run_single.py \
    --model thinkingmachines/TML-d24-varloop-research \
    --loops 5 --drafter native --width 8 --branch-k 3

# TML-varloop (R=4), External DFlash-2 (supports both minseo25 and incoai)
python scripts/run_single.py \
    --model thinkingmachines/TML-d24-varloop-research \
    --loops 4 --drafter dflash2 \
    --dflash2-model minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter \
    --width 8 --branch-k 3
```

### Multi-Request Batched Serving (Global Forest vs. Uniform/Linear Policies)

```bash
# B=8, T=24 with Native MTP on TML-varloop (R=5)
python scripts/run_batch.py \
    --model thinkingmachines/TML-d24-varloop-research \
    --loops 5 --drafter native --batch-size 8 --budget 24 --floor 1

# B=8, T=24 with fairness floor m=2 and external DFlash-2 on TML-varloop (R=4)
python scripts/run_batch.py \
    --model thinkingmachines/TML-d24-varloop-research \
    --loops 4 --drafter dflash2 --batch-size 8 --budget 24 --floor 2

# B=8, T=24 with incoai DFlash-2 on Inkling-2-Mini (R=3)
python scripts/run_batch.py \
    --model thinkingmachines/Inkling-2-Mini \
    --drafter dflash2 --dflash2-model incoai/Inkling-2-Mini-DFlash2 \
    --batch-size 8 --budget 24 --floor 1
```

## Citation

```bibtex
@article{xiao2026loopseer,
  title={LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models},
  author={Muhan Xiao and Shijian Li},
  journal={arXiv preprint arXiv:2612.10513},
  year={2026},
  url={https://arxiv.org/abs/2612.10513}
}
```

## License

This project is released under the [MIT License](LICENSE).
