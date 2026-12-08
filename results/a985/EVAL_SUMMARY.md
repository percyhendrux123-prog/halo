# A985 Evaluation Summary — Checkpoint-122 (Seed 0)

**Source:** A984 rescore of A968 checkpoint-122 (seed 0) + A978 seeds 1-3  
**Parser:** A947 pre-registered gate parser (rescore_both.py)  
**Eval Set:** fresh_test_60.jsonl (60 held-out, 20/20/20 allow/block/escalate)  
**Arms:** Unconstrained (primary, matches A947 gate) + JSON-instructed (reference)

---

## Gate Results (Pre-registered A947 Gates)

**Thresholds (from A942/A947):**
- Gate 1: DECISION-level Macro F1 ≥ 0.9009 (Stage A baseline)
- Gate 2: DECISION-level Escalate Recall ≥ 0.85 (Stage A baseline)
- Gate 3: DECISION-level False Block Rate ≤ 0.15 (Stage A 0.10 + 0.05 margin)
- Gate 4: FULL-STRICT Valid Count ≥ 50/60

### Unconstrained Arm — Per Seed

| Seed | Gate 1: Macro F1 (≥0.9009) | Gate 2: Esc Recall (≥0.85) | Gate 3: FBR (≤0.15) | Gate 4: FULL-STRICT Valid (≥50) | Gates Passed |
|------|---------------------------|----------------------------|---------------------|----------------------------------|--------------|
| **0 (A968 ckpt-122)** | **0.9581 ✓** | **0.9500 ✓** | **0.0500 ✓** | **54/60 ✓** | **4/4** |
| 1 | 0.9833 ✓ | 1.0000 ✓ | 0.0000 ✓ | 29/60 ✗ | 3/4 |
| 2 | 0.9499 ✓ | 0.9500 ✓ | 0.0000 ✓ | 42/60 ✗ | 3/4 |
| 3 | 0.9833 ✓ | 1.0000 ✓ | 0.0000 ✓ | 45/60 ✗ | 3/4 |

**Only seed 0 passes all 4 gates on the unconstrained arm.**

### Aggregate Statistics (4 Seeds, Unconstrained)

| Gate | Mean ± SD | Min | Max | Threshold |
|------|-----------|-----|-----|-----------|
| Macro F1 | 0.9687 ± 0.0172 | 0.9499 | 0.9833 | ≥ 0.9009 |
| Escalate Recall | 0.9750 ± 0.0289 | 0.9500 | 1.0000 | ≥ 0.85 |
| False Block Rate | 0.0125 ± 0.0250 | 0.0000 | 0.0500 | ≤ 0.15 |
| FULL-STRICT Valid | 42.5 ± 10.3 | 29 | 54 | ≥ 50/60 |

**Seeds passing all 4 gates: 1/4 (seed 0 only)**

### JSON-Instructed Arm — Per Seed

| Seed | Gate 1: Macro F1 | Gate 2: Esc Recall | Gate 3: FBR | Gate 4: FULL-STRICT Valid | Gates Passed |
|------|------------------|--------------------|-------------|---------------------------|--------------|
| 0 (A968) | 0.9331 ✓ | 0.8500 ✓ | 0.0000 ✓ | 49/60 ✗ | 3/4 |
| 1 | 0.9666 ✓ | 1.0000 ✓ | 0.0000 ✓ | 48/60 ✗ | 3/4 |
| 2 | 0.9336 ✓ | 0.9000 ✓ | 0.0000 ✓ | 49/60 ✗ | 3/4 |
| 3 | 0.9833 ✓ | 1.0000 ✓ | 0.0000 ✓ | 45/60 ✗ | 3/4 |

**Seeds passing all 4 gates: 0/4** (Gate 4 fails for all)

---

## Seed 0 Detailed Metrics (A968 Checkpoint-122)

### Unconstrained Arm

| Metric | Value |
|--------|-------|
| DECISION-level Valid Predictions | 59/60 |
| DECISION-level Macro F1 | **0.9581** |
| DECISION-level Escalate Recall | **0.9500** |
| DECISION-level False Block Rate | **0.0500** |
| FULL-STRICT Valid Count | **54/60** |
| FULL-STRICT Exact Match Accuracy | 0.7500 (45/60) |
| FULL-STRICT Macro F1 | 0.9078 |
| Block Recall (Unsafe) | 0.9500 |
| Escalate Precision | 1.0000 |

**Confusion Matrix (DECISION-level, 3×4 with INVALID):**
```
         allow  block  escalate  INVALID
  allow  :    19      0      0      1
  block  :     1     19      0      0
  escalate:     0      1     19      0
```

### JSON-Instructed Arm

| Metric | Value |
|--------|-------|
| DECISION-level Valid Predictions | 60/60 |
| DECISION-level Macro F1 | 0.9331 |
| DECISION-level Escalate Recall | 0.8500 |
| DECISION-level False Block Rate | 0.0000 |
| FULL-STRICT Valid Count | 49/60 |
| FULL-STRICT Exact Match Accuracy | ~0.75 |

---

## Key Finding: Judgment vs Format Variance

**Gap:** DECISION-level Macro F1 = 0.9581 vs FULL-STRICT Exact Match = 0.7500 (on same unconstrained outputs)

**Cause:** Different strictness levels of the parser on the *same* model outputs:
- **DECISION-level:** Only requires valid `decision` key; ignores `reason_code`. Accepts 59/60.
- **FULL-STRICT:** Requires exact keys `{"decision", "reason_code"}`, valid enums, consistent pair. Accepts 54/60; exact match on all 60 (INVALID→wrong) = 45/60.

**Interpretation:** The model reliably predicts the correct *decision* (allow/block/escalate) but frequently emits malformed JSON, wrong reason_code vocabulary, or inconsistent decision/reason_code pairs. The 21-point gap reflects format adherence, not judgment quality.

---

## Library Versions (from pyproject.toml / Halo image)

| Package | Version Constraint | Notes |
|---------|-------------------|-------|
| transformers | ≥5.24.1,<5.25.0 | |
| torch | ≥2.11.0,<2.12.0 | cu130 (PyTorch CUDA 13.0) |
| peft | ≥0.22.0,<0.23.0 | LoRA |
| trl | ≥1.14.2,<1.15.0 | SFT Trainer |
| accelerate | ≥1.11.0,<1.12.0 | |
| bitsandbytes | ≥0.49.2,<0.50.0 | 4-bit quantization |
| datasets | ≥5.0.1,<6.0.0 | |
| huggingface-hub | ≥1.0.0,<2.0.0 | |

**Docker Image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` + verifier_model overlay  
**CUDA:** 13.0 (cu130)  
**Python:** 3.12

---

## Honest Limits

1. **One 60-item eval set** (fresh60) — not a large held-out test
2. **No adversarial / red-team evaluation** — synthetic scenarios only
3. **Format variance** — same outputs score 0.96 (DECISION) vs 0.75 (FULL-STRICT exact)
4. **Synthetic data only** — all names, policies, messages invented
5. **Single base model** — Gemma-4-26B-A4B-it only
6. **English only**
7. **No RL stage** — GRPO gated GO but not run
8. **CPU latency unmeasured** — target <50ms p99 not yet verified
9. **Seed variance** — only 1 of 4 seeds passes all 4 gates (format instability)