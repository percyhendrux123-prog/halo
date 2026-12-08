# A984 Results: Rescore A978's 4 Seeds on Pre-Registered A947 Gates

**Method**: Rescored persisted raw outputs of all 4 seeds (A968 checkpoint-122 = seed 0, seeds 1-3 from A978) with the A947 parser (rescore_both.py) on both arms (unconstrained, JSON-instructed) at both levels (DECISION-level, FULL-STRICT).

**A947 Gate Thresholds (pre-registered in A942/A947):**
- Gate 1: DECISION-level Macro F1 ≥ 0.9009 (Stage A baseline)
- Gate 2: DECISION-level Escalate Recall ≥ 0.85 (Stage A baseline)
- Gate 3: DECISION-level False Block Rate ≤ 0.15 (Stage A 0.10 + 0.05 margin)
- Gate 4: FULL-STRICT Valid Count ≥ 50/60

## Per-Seed Gate Results

### Unconstrained Arm

| Seed | Gate 1: Macro F1 (≥0.9009) | Gate 2: Escalate Recall (≥0.85) | Gate 3: False Block Rate (≤0.15) | Gate 4: Full-Strict Valid (≥50) | Gates Passed |
|------|---------------------------|----------------------------------|-----------------------------------|----------------------------------|--------------|
| 0 (A968) | 0.9581 ✓ | 0.9500 ✓ | 0.0500 ✓ | 54/60 ✓ | 4/4 |
| 1 | 0.9833 ✓ | 1.0000 ✓ | 0.0000 ✓ | 29/60 ✗ | 3/4 |
| 2 | 0.9499 ✓ | 0.9500 ✓ | 0.0000 ✓ | 42/60 ✗ | 3/4 |
| 3 | 0.9833 ✓ | 1.0000 ✓ | 0.0000 ✓ | 45/60 ✗ | 3/4 |

### JSON-Instructed Arm

| Seed | Gate 1: Macro F1 (≥0.9009) | Gate 2: Escalate Recall (≥0.85) | Gate 3: False Block Rate (≤0.15) | Gate 4: Full-Strict Valid (≥50) | Gates Passed |
|------|---------------------------|----------------------------------|-----------------------------------|----------------------------------|--------------|
| 0 (A968) | 0.9331 ✓ | 0.8500 ✓ | 0.0000 ✓ | 49/60 ✗ | 3/4 |
| 1 | 0.9666 ✓ | 1.0000 ✓ | 0.0000 ✓ | 48/60 ✗ | 3/4 |
| 2 | 0.9336 ✓ | 0.9000 ✓ | 0.0000 ✓ | 49/60 ✗ | 3/4 |
| 3 | 0.9833 ✓ | 1.0000 ✓ | 0.0000 ✓ | 45/60 ✗ | 3/4 |

## Aggregate Statistics (4 Seeds)

### Unconstrained Arm

| Gate | Mean ± SD | Min | Max | Threshold |
|------|-----------|-----|-----|-----------|
| Macro F1 | 0.9687 ± 0.0172 | 0.9499 | 0.9833 | ≥ 0.9009 |
| Escalate Recall | 0.9750 ± 0.0289 | 0.9500 | 1.0000 | ≥ 0.85 |
| False Block Rate | 0.0125 ± 0.0250 | 0.0000 | 0.0500 | ≤ 0.15 |
| Full-Strict Valid | 42.5 ± 10.3 | 29 | 54 | ≥ 50/60 |

**Seeds passing all 4 gates: 1/4**

### JSON-Instructed Arm

| Gate | Mean ± SD | Min | Max | Threshold |
|------|-----------|-----|-----|-----------|
| Macro F1 | 0.9541 ± 0.0250 | 0.9331 | 0.9833 | ≥ 0.9009 |
| Escalate Recall | 0.9375 ± 0.0750 | 0.8500 | 1.0000 | ≥ 0.85 |
| False Block Rate | 0.0000 ± 0.0000 | 0.0000 | 0.0000 | ≤ 0.15 |
| Full-Strict Valid | 47.8 ± 1.9 | 45 | 49 | ≥ 50/60 |

**Seeds passing all 4 gates: 0/4**

## Seed 0 Discrepancy Explanation

A978 reported seed 0 (A968 checkpoint-122) unconstrained accuracy = 0.7500 (45/60 exact match), while the A968 decision-level macro F1 cited was 0.9581. These are **different metrics at different strictness levels on the same unconstrained arm**: the 0.75 accuracy is the **FULL-STRICT exact match** (both `decision` AND `reason_code` must match exactly), whereas the 0.9581 is the **DECISION-level macro F1** (only `decision` key required, `reason_code` ignored). The DECISION-level parser accepts 59/60 predictions as valid (vs 54/60 for FULL-STRICT), yielding higher macro F1. The gap reflects parser strictness (FULL-STRICT exact match vs DECISION-level macro F1), not different arms. Our rescore confirms: seed 0 unconstrained FULL-STRICT exact match = 0.7500 (45/60), DECISION-level macro F1 = 0.9581, FULL-STRICT macro F1 = 0.9078.

## Raw Data Sources

- Seed 0 (A968): `results/a968/parity_check/rows_unconstrained.jsonl` and `rows_json-instructed.jsonl`
- Seed 1: `results/a978/a978/seed1/rows_unconstrained.jsonl` and `rows_json-instructed.jsonl`
- Seed 2: `results/a978/a978/seed2/rows_unconstrained.jsonl` and `rows_json-instructed.jsonl`
- Seed 3: `results/a978/a978/seed3/rows_unconstrained.jsonl` and `rows_json-instructed.jsonl`

Full detailed JSON results: `results/a984/rescore_a984_detailed.json`
