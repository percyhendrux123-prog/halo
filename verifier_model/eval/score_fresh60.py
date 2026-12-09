#!/usr/bin/env python3
"""
One-command scorer for fresh60 eval.

Runs eval_harness_v2 on fresh_test_60.jsonl for a given --model-path/--lora-path,
then scores with A947 parsers (DECISION-level + FULL-STRICT),
prints macro F1, escalate recall, false-block rate, full-strict valid,
and writes metrics.json.

Usage:
  # Run eval + score on a model
  python verifier_model/eval/score_fresh60.py --model-path google/gemma-4-26B-A4B-it --lora-path Percykeith123/gemma4-stage-b-v3-lora-2

  # Score existing rows without a model (--rows points to rows_unconstrained.jsonl)
  python verifier_model/eval/score_fresh60.py --rows verifier_model/eval/outputs/fresh60_stage_b2_topup/rows_unconstrained.jsonl

No tokens, no network push. Relative paths only.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from verifier_model.eval.parsers import (
    parse_decision_level,
    parse_full_strict,
    evaluate_rows,
    print_gate_results,
    load_rows,
    serialize,
)


def run_eval_harness(gold_path: Path, model_path: str, lora_path: str, output_dir: Path, max_new_tokens: int = 256, unconstrained_only: bool = False):
    """Run eval_harness_v2.py and return the output directory with rows."""
    cmd = [
        sys.executable,
        "verifier_model/eval/eval_harness_v2.py",
        "--gold", str(gold_path),
        "--model-path", model_path,
        "--lora-path", lora_path,
        "--output-dir", str(output_dir),
        "--max-new-tokens", str(max_new_tokens),
        # Omit --hf-repo to disable HF push (default is None)
    ]
    if unconstrained_only:
        cmd.append("--unconstrained-only")
    print(f"Running eval harness: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Eval harness failed with return code {result.returncode}")
        print(f"STDOUT:\n{result.stdout}")
        print(f"STDERR:\n{result.stderr}")
        raise RuntimeError(f"eval_harness_v2.py failed: {result.stderr}")
    print(result.stdout)
    return output_dir


def score_rows(rows_path: Path, output_path: Path):
    """Score existing rows file with A947 parsers and write metrics.json."""
    rows = load_rows(rows_path)
    print(f"Loaded {len(rows)} rows from {rows_path}")

    # Evaluate at both levels
    decision_metrics = evaluate_rows(rows, parse_decision_level, "DECISION-level")
    strict_metrics = evaluate_rows(rows, parse_full_strict, "FULL-STRICT")

    print(f"DECISION-level: valid={decision_metrics['valid_count']}/{decision_metrics['total']}, "
          f"macro_f1={decision_metrics['macro_f1']:.4f}, "
          f"esc_recall={decision_metrics['escalate_recall']:.4f}, "
          f"false_block={decision_metrics['false_block_rate']:.4f}")
    print(f"FULL-STRICT: valid={strict_metrics['valid_count']}/{strict_metrics['total']}, "
          f"macro_f1={strict_metrics['macro_f1']:.4f}, "
          f"esc_recall={strict_metrics['escalate_recall']:.4f}, "
          f"false_block={strict_metrics['false_block_rate']:.4f}")

    gate_results = print_gate_results("FRESH60", decision_metrics, strict_metrics)

    # Prepare metrics.json
    metrics = {
        "decision_level": serialize(decision_metrics),
        "full_strict": serialize(strict_metrics),
        "gate": gate_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics written to {output_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="One-command scorer for fresh60 eval")
    parser.add_argument("--gold", type=str, default="verifier_model/data/fresh_test_60.jsonl",
                        help="Path to gold JSONL (default: verifier_model/data/fresh_test_60.jsonl)")
    parser.add_argument("--model-path", type=str, help="Base model path (e.g., google/gemma-4-26B-A4B-it)")
    parser.add_argument("--lora-path", type=str, help="LoRA adapter path (e.g., Percykeith123/gemma4-stage-b-v3-lora-2)")
    parser.add_argument("--output-dir", type=str, default="eval_out",
                        help="Output directory for eval harness results")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens for generation")
    parser.add_argument("--rows", type=str, help="Path to existing rows_unconstrained.jsonl to score without running eval")
    parser.add_argument("--metrics-output", type=str, default="metrics.json", help="Path to write metrics.json")
    parser.add_argument("--unconstrained-only", action="store_true", help="Run only unconstrained arm (skip json-instructed)")

    args = parser.parse_args()

    gold_path = Path(args.gold)
    if not gold_path.exists():
        print(f"ERROR: Gold file not found: {gold_path}")
        return 1

    if args.rows:
        # Score existing rows
        rows_path = Path(args.rows)
        if not rows_path.exists():
            print(f"ERROR: Rows file not found: {rows_path}")
            return 1
        metrics_output = Path(args.metrics_output)
        score_rows(rows_path, metrics_output)
        return 0

    if not args.model_path:
        print("ERROR: --model-path is required when not using --rows")
        return 1

    # Run eval harness
    output_dir = Path(args.output_dir)
    run_eval_harness(gold_path, args.model_path, args.lora_path or "", output_dir, args.max_new_tokens, args.unconstrained_only)

    # Score the unconstrained arm rows
    rows_path = output_dir / "rows_unconstrained.jsonl"
    if not rows_path.exists():
        print(f"ERROR: Expected rows file not found: {rows_path}")
        return 1

    metrics_output = Path(args.metrics_output)
    score_rows(rows_path, metrics_output)
    return 0


if __name__ == "__main__":
    sys.exit(main())