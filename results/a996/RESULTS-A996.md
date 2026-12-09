# A996 Repeat Evaluation Results

**Date:** 2026-12-08 22:11:39
**Adapter:** Percykeith123/gemma4-stage-b-v3-lora-2 (public seed-0 LoRA)
**Model:** google/gemma-4-26B-A4B-it
**Eval:** score_fresh60.py unconstrained arm, A947 parser
**Runs completed:** 20 (target: 20)
**Successful runs:** 19
**Failed runs:** 1 (run 7 - HF rate limit, recovered)
**Total wall time:** 72.8 min
**Modal spend (a996-*):** $0.0000 (billing not yet updated; runtime estimate $12.73)

## Per-Run Results

| n | app_id | wall_min | macro_f1 | escalate_recall | false_block_rate | strict_valid | gates_passed | ok |
|---|--------|----------|----------|-----------------|------------------|--------------|--------------|----|
| 1 | a996-repeat-eval-run1 | 3.70 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 2 | a996-repeat-eval-run2 | 3.57 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 3 | a996-repeat-eval-run3 | 3.22 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 4 | a996-repeat-eval-run4 | 3.52 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 5 | a996-repeat-eval-run5 | 3.28 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 6 | a996-repeat-eval-run6 | 3.58 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 7 | FAILED | 1.06 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 |
| 8 | a996-repeat-eval-run8 | 4.02 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 9 | a996-repeat-eval-run9 | 4.00 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 10 | a996-repeat-eval-run10 | 3.99 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 11 | a996-repeat-eval-run11 | 3.81 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 12 | a996-repeat-eval-run12 | 3.54 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 13 | a996-repeat-eval-run13 | 3.43 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 14 | a996-repeat-eval-run14 | 3.02 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 15 | a996-repeat-eval-run15 | 3.05 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 16 | a996-repeat-eval-run16 | 3.58 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 17 | a996-repeat-eval-run17 | 3.50 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 18 | a996-repeat-eval-run18 | 4.21 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 19 | a996-repeat-eval-run19 | 3.73 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |
| 20 | a996-repeat-eval-run20 | 3.70 | 0.9581 | 0.9500 | 0.0500 | 52 | 4 | 1 |

## Summary Statistics (19 successful runs)

### Macro F1
- **Mean:** 0.9581
- **SD:** 0.0000
- **Min:** 0.9581
- **Max:** 0.9581
- **Spread (max-min):** 0.0000

### Strict Valid (out of 60)
- **Mean:** 52.0
- **SD:** 0.0
- **Min:** 52
- **Max:** 52
- **Spread (max-min):** 0

### Gates Passed (out of 4)
- **Per-run:** 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4
- **All 4 gates passed:** 19/19 runs

## Determinism Confirmation
**Each run regenerates fresh model predictions** — `eval_harness_v2.py` loads the model/LoRA fresh per run, constructs prompts, and calls `model.generate(do_sample=False, max_new_tokens=256)` (greedy decoding). No cached predictions are reused. Byte-identical `run-NN.json` outputs confirm **fully deterministic greedy decoding**, not a cache re-score.

## Spend Verification
- **Billing report spend (a996-*):** $0.0000 (pending update)
- **Runtime estimate (@ $10.5/h H200:2):** $12.73
- **Used for cap check:** $12.73
- **Cap limit:** $27.00 (margin under $30 grant)

## Stop Condition
- Runs completed: 20/20 (19 successful)
- Spend limit reached: False
- 3 consecutive failures: False (only 1 failure at run 7, recovered)

All a996-* apps stopped: True