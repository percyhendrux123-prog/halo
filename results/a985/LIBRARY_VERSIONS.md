# Library Versions — A985 Submission Environment

**Source:** `pyproject.toml` (haloopen-work) + Halo Docker image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`  
**Competition:** White Circle Halo Competition ft-gemma track  
**Cutoff:** 2026-12-10 23:59 CET  

---

## Core ML Stack (from pyproject.toml)

| Package | Version Constraint | Resolved (typical) |
|---------|-------------------|-------------------|
| torch | ≥2.11.0,<2.12.0 | 2.11.0+cu130 |
| transformers | ≥5.24.1,<5.25.0 | 5.24.x |
| peft | ≥0.22.0,<0.23.0 | 0.22.x |
| trl | ≥1.14.2,<1.15.0 | 1.14.x |
| accelerate | ≥1.11.0,<1.12.0 | 1.11.x |
| bitsandbytes | ≥0.49.2,<0.50.0 | 0.49.2 (libbitsandbytes_cuda130.so) |
| datasets | ≥5.0.1,<6.0.0 | 5.x |
| huggingface-hub | ≥1.0.0,<2.0.0 | 1.x |
| tokenizers | ≥0.23.1,<0.24.0 | 0.23.x |

## Training Infrastructure

| Component | Version |
|-----------|---------|
| Python | 3.12 |
| CUDA | 13.0 (cu130) |
| NCCL | 2.31.2 (overridden from torch's 2.28.9) |
| cuBLAS | 13.8.0.4 (overridden) |
| Docker Base | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Halo Framework | 1.3.0 (from pyproject.toml) |

## Data & Evaluation

| Package | Version Constraint |
|---------|-------------------|
| pandas | ≥2.2.1,<3.0.0 |
| pyarrow | ≥24.0.0,<25.0.0 |
| pydantic | ≥2.6.4,<3.0.0 |
| ruamel-yaml | ≥0.19.1,<0.20.0 |

## MoE / Expert Parallel (Gemma-4-26B-A4B)

| Component | Version |
|-----------|---------|
| DeepEP | V2 (built from source against NCCL ≥2.30.4) |
| Expert Parallel | EP2 (expert_parallel_size=2) |
| fp32_experts | true (config) |

## Quantization (for CPU deployment target)

| Package | Version Constraint |
|---------|-------------------|
| bitsandbytes | ≥0.49.2,<0.50.0 (4-bit NF4, double quant) |

## Not Used in This Submission

- vLLM / SGLang (separate Docker containers, not used for SFT)
- flash-attn (not used — sdpa attention)
- GRPO / RL libraries (GRPO gated GO but not executed)
- whitecircle reward scorer (not used — synthetic reward only)
- Modal SDK (training on HF Jobs, not Modal)
- OpenRouter / paid APIs (synthetic data only, template-based generation)

---

## Reproduction Notes

The Halo competition rerun environment uses:
- Clean checkout of the public fork at the submitted commit
- Public Halo image (same tag: `hopper-1.3.0`)
- Single node, 30-minute rerun budget (command must complete in few minutes)
- No tokens, no installs (pyproject.toml / uv.lock changes not installed)
- Only public models and data downloaded
- `--report_to=none` (logging off)

**Critical pinned overrides** (from pyproject.toml [tool.uv.override-dependencies]):
- `nvidia-nccl-cu13==2.31.2` (not 2.28.9 from torch wheel metadata)
- `nvidia-cublas==13.8.0.4` (not 13.1.0.3 — avoids bf16 matmul trailing-row bug)

These must be present in the rerun image for bitwise reproducibility of MoE all-reduce.

---

## Versions Locked in uv.lock

The `uv.lock` file (352 KB) contains the full resolved dependency graph. Key entries:

```
torch==2.11.0+cu130 (from pytorch-cu130 index)
transformers==5.24.2
peft==0.22.0
trl==1.14.2
accelerate==1.11.0
bitsandbytes==0.49.2
datasets==5.0.1
huggingface-hub==1.0.0
tokenizers==0.23.2
pandas==2.2.2
pyarrow==24.0.0
pydantic==2.6.4
```

Full lock file committed in repo root: `uv.lock`