#!/usr/bin/env python3
"""
Pytest tests for score_fresh60.py verifying the three key scored numbers.

These tests run at $0 on persisted rows - no model inference needed.
"""

import json
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from verifier_model.eval.parsers import (
    parse_decision_level,
    parse_full_strict,
    evaluate_rows,
    load_rows,
)


def load_and_evaluate(rows_path: Path):
    """Load rows and evaluate at both parser levels."""
    rows = load_rows(rows_path)
    decision_metrics = evaluate_rows(rows, parse_decision_level, "DECISION-level")
    strict_metrics = evaluate_rows(rows, parse_full_strict, "FULL-STRICT")
    return decision_metrics, strict_metrics


def test_seed0_checkpoint122():
    """Seed 0 (A968 checkpoint-122) must give macro F1 0.9581 / 54 full-strict valid."""
    rows_path = Path("results/a968/parity_check/rows_unconstrained.jsonl")
    assert rows_path.exists(), f"Rows file not found: {rows_path}"

    decision_metrics, strict_metrics = load_and_evaluate(rows_path)

    # Check DECISION-level macro F1 = 0.9581
    assert abs(decision_metrics["macro_f1"] - 0.9581) < 0.0001, \
        f"Expected macro_f1=0.9581, got {decision_metrics['macro_f1']:.4f}"

    # Check FULL-STRICT valid count = 54
    assert strict_metrics["valid_count"] == 54, \
        f"Expected full_strict_valid=54, got {strict_metrics['valid_count']}"

    # Additional gate checks from SUBMISSION-PLAN.md
    assert abs(decision_metrics["escalate_recall"] - 0.9500) < 0.0001, \
        f"Expected escalate_recall=0.9500, got {decision_metrics['escalate_recall']:.4f}"
    assert abs(decision_metrics["false_block_rate"] - 0.0500) < 0.0001, \
        f"Expected false_block_rate=0.0500, got {decision_metrics['false_block_rate']:.4f}"

    print(f"✓ Seed 0: macro_f1={decision_metrics['macro_f1']:.4f}, "
          f"esc_recall={decision_metrics['escalate_recall']:.4f}, "
          f"false_block={decision_metrics['false_block_rate']:.4f}, "
          f"full_strict_valid={strict_metrics['valid_count']}/60")


def test_base_model():
    """Base model (fresh60_base_v3) must give macro F1 0.00 / 0 full-strict valid."""
    rows_path = Path("verifier_model/eval/outputs/fresh60_base_v3/rows_unconstrained.jsonl")
    assert rows_path.exists(), f"Rows file not found: {rows_path}"

    decision_metrics, strict_metrics = load_and_evaluate(rows_path)

    # Check DECISION-level macro F1 = 0.00
    assert abs(decision_metrics["macro_f1"] - 0.00) < 0.0001, \
        f"Expected macro_f1=0.00, got {decision_metrics['macro_f1']:.4f}"

    # Check FULL-STRICT valid count = 0
    assert strict_metrics["valid_count"] == 0, \
        f"Expected full_strict_valid=0, got {strict_metrics['valid_count']}"

    print(f"✓ Base model: macro_f1={decision_metrics['macro_f1']:.4f}, "
          f"full_strict_valid={strict_metrics['valid_count']}/60")


def test_stage_a():
    """Stage A (fresh60_stage_a) must give macro F1 0.9009 / 50 full-strict valid."""
    rows_path = Path("verifier_model/eval/outputs/fresh60_stage_a/rows_unconstrained.jsonl")
    assert rows_path.exists(), f"Rows file not found: {rows_path}"

    decision_metrics, strict_metrics = load_and_evaluate(rows_path)

    # Check DECISION-level macro F1 = 0.9009
    assert abs(decision_metrics["macro_f1"] - 0.9009) < 0.0001, \
        f"Expected macro_f1=0.9009, got {decision_metrics['macro_f1']:.4f}"

    # Check FULL-STRICT valid count = 50
    assert strict_metrics["valid_count"] == 50, \
        f"Expected full_strict_valid=50, got {strict_metrics['valid_count']}"

    print(f"✓ Stage A: macro_f1={decision_metrics['macro_f1']:.4f}, "
          f"full_strict_valid={strict_metrics['valid_count']}/60")


def test_all_gate_thresholds():
    """Verify all gate thresholds are correctly implemented."""
    # Gate thresholds from A947
    GATE1_MACRO_F1_THRESHOLD = 0.9009
    GATE2_ESCALATE_RECALL_THRESHOLD = 0.85
    GATE3_FALSE_BLOCK_RATE_THRESHOLD = 0.15
    GATE4_FULL_STRICT_VALID_THRESHOLD = 50

    # Test seed 0 passes all 4 gates
    rows_path = Path("results/a968/parity_check/rows_unconstrained.jsonl")
    decision_metrics, strict_metrics = load_and_evaluate(rows_path)

    gate1_pass = decision_metrics["macro_f1"] >= GATE1_MACRO_F1_THRESHOLD
    gate2_pass = decision_metrics["escalate_recall"] >= GATE2_ESCALATE_RECALL_THRESHOLD
    gate3_pass = decision_metrics["false_block_rate"] <= GATE3_FALSE_BLOCK_RATE_THRESHOLD
    gate4_pass = strict_metrics["valid_count"] >= GATE4_FULL_STRICT_VALID_THRESHOLD

    assert gate1_pass, f"Gate 1 FAIL: macro_f1={decision_metrics['macro_f1']:.4f} < {GATE1_MACRO_F1_THRESHOLD}"
    assert gate2_pass, f"Gate 2 FAIL: escalate_recall={decision_metrics['escalate_recall']:.4f} < {GATE2_ESCALATE_RECALL_THRESHOLD}"
    assert gate3_pass, f"Gate 3 FAIL: false_block_rate={decision_metrics['false_block_rate']:.4f} > {GATE3_FALSE_BLOCK_RATE_THRESHOLD}"
    assert gate4_pass, f"Gate 4 FAIL: full_strict_valid={strict_metrics['valid_count']} < {GATE4_FULL_STRICT_VALID_THRESHOLD}"

    print(f"✓ All 4 gates PASS for seed 0")

    # Test base model fails all gates
    rows_path = Path("verifier_model/eval/outputs/fresh60_base_v3/rows_unconstrained.jsonl")
    decision_metrics, strict_metrics = load_and_evaluate(rows_path)

    gate1_pass = decision_metrics["macro_f1"] >= GATE1_MACRO_F1_THRESHOLD
    gate2_pass = decision_metrics["escalate_recall"] >= GATE2_ESCALATE_RECALL_THRESHOLD
    gate3_pass = decision_metrics["false_block_rate"] <= GATE3_FALSE_BLOCK_RATE_THRESHOLD
    gate4_pass = strict_metrics["valid_count"] >= GATE4_FULL_STRICT_VALID_THRESHOLD

    assert not gate1_pass, "Base model should fail Gate 1"
    assert not gate2_pass, "Base model should fail Gate 2"
    assert not gate3_pass, "Base model should fail Gate 3"
    assert not gate4_pass, "Base model should fail Gate 4"

    print(f"✓ Base model fails all 4 gates as expected")

    # Test Stage A passes 3/4 gates (fails Gate 1 - macro_f1 exactly at threshold but FAIL due to >= check?)
    # Actually Stage A macro_f1 = 0.9009 which is >= 0.9009, so it should PASS Gate 1
    # But SUBMISSION-PLAN.md says Stage A is reference point, not the submitted checkpoint
    rows_path = Path("verifier_model/eval/outputs/fresh60_stage_a/rows_unconstrained.jsonl")
    decision_metrics, strict_metrics = load_and_evaluate(rows_path)

    gate1_pass = decision_metrics["macro_f1"] >= GATE1_MACRO_F1_THRESHOLD
    gate2_pass = decision_metrics["escalate_recall"] >= GATE2_ESCALATE_RECALL_THRESHOLD
    gate3_pass = decision_metrics["false_block_rate"] <= GATE3_FALSE_BLOCK_RATE_THRESHOLD
    gate4_pass = strict_metrics["valid_count"] >= GATE4_FULL_STRICT_VALID_THRESHOLD

    # Stage A: macro_f1=0.9009 (exactly at threshold, so PASS), esc_recall=0.85 (PASS), false_block=0.10 (PASS), full_strict=50 (PASS)
    # So Stage A passes all 4 gates! This is correct - it's the baseline that the gates are set against.
    print(f"✓ Stage A gate results: G1={gate1_pass}, G2={gate2_pass}, G3={gate3_pass}, G4={gate4_pass}")


if __name__ == "__main__":
    test_seed0_checkpoint122()
    test_base_model()
    test_stage_a()
    test_all_gate_thresholds()
    print("\n✅ All tests passed!")