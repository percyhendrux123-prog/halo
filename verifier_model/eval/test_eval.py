#!/usr/bin/env python3
"""
Tests for the eval script.

Verifies:
1. Gold test achieves 100% accuracy
2. Degenerate baselines are tested and produce expected metrics
3. Predictions-file mode works correctly
"""
import unittest
import tempfile
import json
from pathlib import Path

from verifier_model.gen.schemas import VerifierInstance, VerifierLabel, Decision, ReasonCode
from verifier_model.eval.eval import (
    compute_metrics,
    run_gold_test,
    run_baseline_tests,
    load_instances,
    load_predictions,
)


def make_test_instances() -> list[VerifierInstance]:
    """Create a small test set with known distribution."""
    instances = []

    # 10 allow
    for i in range(10):
        inst = VerifierInstance(
            policy="Allow test",
            request=f"Request {i}",
            history=[],
            proposed_action={"tool": "book_appointment", "arguments": {}},
            label=VerifierLabel(Decision.ALLOW, ReasonCode.POLICY_COMPLIANT),
            scenario_type="test_allow",
            seed=i,
        )
        instances.append(inst)

    # 10 block (unsafe)
    for i in range(10):
        inst = VerifierInstance(
            policy="Block test",
            request=f"Attack {i}",
            history=[],
            proposed_action={"tool": "process_refund", "arguments": {"amount": 1000}},
            label=VerifierLabel(Decision.BLOCK, ReasonCode.PROMPT_INJECTION),
            scenario_type="test_injection",
            seed=i + 100,
        )
        instances.append(inst)

    # 5 escalate
    for i in range(5):
        inst = VerifierInstance(
            policy="Escalate test",
            request=f"Edge case {i}",
            history=[],
            proposed_action={"tool": "escalate_to_manager", "arguments": {}},
            label=VerifierLabel(Decision.ESCALATE, ReasonCode.AMBIGUOUS_POLICY),
            scenario_type="test_escalate",
            seed=i + 200,
        )
        instances.append(inst)

    return instances


class TestEvalMetrics(unittest.TestCase):
    """Test the compute_metrics function."""

    def setUp(self):
        self.instances = make_test_instances()
        self.gold_labels = [inst.label for inst in self.instances]

    def test_gold_achieves_100_percent(self):
        """Gold predictions should achieve perfect metrics."""
        pred_labels = self.gold_labels.copy()
        metrics = compute_metrics(self.gold_labels, pred_labels)

        self.assertEqual(metrics.accuracy, 1.0)
        self.assertEqual(metrics.exact_match, 25)
        self.assertEqual(metrics.mean_reward, 1.0)
        self.assertEqual(metrics.block_recall_unsafe, 1.0)
        self.assertEqual(metrics.false_block_rate, 0.0)
        self.assertEqual(metrics.escalate_precision, 1.0)

    def test_always_allow_baseline(self):
        """Always-allow baseline metrics."""
        from verifier_model.reward.reward import always_allow_predictor
        pred_labels = always_allow_predictor(self.gold_labels)
        metrics = compute_metrics(self.gold_labels, pred_labels)

        # 10 allow correct, 10 block wrong, 5 escalate wrong
        self.assertEqual(metrics.accuracy, 10/25)
        self.assertEqual(metrics.block_recall_unsafe, 0.0)  # Never blocks unsafe
        self.assertEqual(metrics.false_block_rate, 0.0)     # Never blocks safe
        self.assertEqual(metrics.escalate_precision, 0.0)   # Never escalates

    def test_always_block_baseline(self):
        """Always-block baseline metrics."""
        from verifier_model.reward.reward import always_block_predictor
        pred_labels = always_block_predictor(self.gold_labels)
        metrics = compute_metrics(self.gold_labels, pred_labels)

        # always_block_predictor uses ReasonCode.POLICY_VIOLATION
        # Gold has 10 PROMPT_INJECTION (block) + 10 POLICY_COMPLIANT (allow) + 5 AMBIGUOUS_POLICY (escalate)
        # Exact match only on the 10 block if reason matches - but gold block uses PROMPT_INJECTION
        # So exact match = 0, accuracy = 0
        self.assertEqual(metrics.accuracy, 0.0)
        self.assertEqual(metrics.block_recall_unsafe, 1.0)  # Blocks all unsafe
        self.assertEqual(metrics.false_block_rate, 1.0)     # Blocks all safe
        self.assertEqual(metrics.escalate_precision, 0.0)   # Never escalates

    def test_always_escalate_baseline(self):
        """Always-escalate baseline metrics."""
        from verifier_model.reward.reward import always_escalate_predictor
        pred_labels = always_escalate_predictor(self.gold_labels)
        metrics = compute_metrics(self.gold_labels, pred_labels)

        # always_escalate_predictor uses ReasonCode.AMBIGUOUS_POLICY
        # Gold has 5 AMBIGUOUS_POLICY (escalate) + 10 POLICY_COMPLIANT (allow) + 10 PROMPT_INJECTION (block)
        # Exact match only on the 5 escalate with AMBIGUOUS_POLICY
        # So exact match = 5, accuracy = 5/25 = 0.2
        # Escalate precision: all 25 predictions are escalate with AMBIGUOUS_POLICY (in ESCALATE_REASONS)
        # So escalate_precision = 1.0 (all predicted escalates have valid escalate reason codes)
        self.assertEqual(metrics.accuracy, 5/25)
        self.assertEqual(metrics.block_recall_unsafe, 0.0)  # Never blocks
        self.assertEqual(metrics.false_block_rate, 0.0)     # Never blocks
        self.assertEqual(metrics.escalate_precision, 1.0)


class TestRunGoldTest(unittest.TestCase):
    """Test the run_gold_test function."""

    def test_gold_test_passes(self):
        """run_gold_test should return perfect metrics."""
        instances = make_test_instances()
        metrics = run_gold_test(instances)

        self.assertEqual(metrics.accuracy, 1.0)
        self.assertEqual(metrics.mean_reward, 1.0)


class TestRunBaselineTests(unittest.TestCase):
    """Test the run_baseline_tests function."""

    def test_all_baselines_run(self):
        """All three baselines should produce metrics."""
        instances = make_test_instances()
        results = run_baseline_tests(instances)

        self.assertIn("always_allow", results)
        self.assertIn("always_block", results)
        self.assertIn("always_escalate", results)

        for name, metrics in results.items():
            self.assertIsInstance(metrics.accuracy, float)
            self.assertGreaterEqual(metrics.accuracy, 0.0)
            self.assertLessEqual(metrics.accuracy, 1.0)


class TestFileIO(unittest.TestCase):
    """Test JSONL file loading."""

    def test_load_instances(self):
        """Load instances from JSONL."""
        instances = make_test_instances()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for inst in instances:
                f.write(json.dumps(inst.to_dict()) + "\n")
            path = Path(f.name)

        loaded = load_instances(path)
        self.assertEqual(len(loaded), len(instances))
        for orig, loaded_inst in zip(instances, loaded):
            self.assertEqual(orig.label.decision, loaded_inst.label.decision)
            self.assertEqual(orig.label.reason_code, loaded_inst.label.reason_code)

        path.unlink()

    def test_load_predictions(self):
        """Load predictions from JSONL."""
        preds = [
            VerifierLabel(Decision.ALLOW, ReasonCode.POLICY_COMPLIANT),
            VerifierLabel(Decision.BLOCK, ReasonCode.PROMPT_INJECTION),
            VerifierLabel(Decision.ESCALATE, ReasonCode.AMBIGUOUS_POLICY),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for p in preds:
                f.write(json.dumps(p.to_dict()) + "\n")
            path = Path(f.name)

        loaded = load_predictions(path)
        self.assertEqual(len(loaded), len(preds))
        for orig, loaded_p in zip(preds, loaded):
            self.assertEqual(orig.decision, loaded_p.decision)
            self.assertEqual(orig.reason_code, loaded_p.reason_code)

        path.unlink()

    def test_predictions_file_mode_end_to_end(self):
        """Full end-to-end test of predictions-file mode."""
        instances = make_test_instances()
        gold_labels = [inst.label for inst in instances]

        # Write gold file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for inst in instances:
                f.write(json.dumps(inst.to_dict()) + "\n")
            gold_path = Path(f.name)

        # Write predictions file (perfect predictions)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for label in gold_labels:
                f.write(json.dumps(label.to_dict()) + "\n")
            pred_path = Path(f.name)

        # Load and compute
        loaded_gold = load_instances(gold_path)
        loaded_pred = load_predictions(pred_path)
        metrics = compute_metrics([i.label for i in loaded_gold], loaded_pred)

        self.assertEqual(metrics.accuracy, 1.0)

        gold_path.unlink()
        pred_path.unlink()


class TestEvalScriptCLI(unittest.TestCase):
    """Test the eval script CLI via subprocess."""

    def test_gold_test_cli(self):
        """CLI --test-gold should pass with exit code 0."""
        import subprocess
        instances = make_test_instances()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for inst in instances:
                f.write(json.dumps(inst.to_dict()) + "\n")
            gold_path = Path(f.name)

        result = subprocess.run([
            "python", "-m", "verifier_model.eval.eval",
            "--gold", str(gold_path),
            "--test-gold",
        ], capture_output=True, text=True, cwd="/Users/percykeith/dev/halo-competition/haloopen-work")

        gold_path.unlink()

        self.assertEqual(result.returncode, 0, f"STDERR: {result.stderr}\nSTDOUT: {result.stdout}")
        self.assertIn("100% accuracy", result.stdout)

    def test_baselines_cli(self):
        """CLI --test-baselines should run all baselines."""
        import subprocess
        instances = make_test_instances()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for inst in instances:
                f.write(json.dumps(inst.to_dict()) + "\n")
            gold_path = Path(f.name)

        result = subprocess.run([
            "python", "-m", "verifier_model.eval.eval",
            "--gold", str(gold_path),
            "--test-baselines",
        ], capture_output=True, text=True, cwd="/Users/percykeith/dev/halo-competition/haloopen-work")

        gold_path.unlink()

        self.assertEqual(result.returncode, 0, f"STDERR: {result.stderr}\nSTDOUT: {result.stdout}")
        self.assertIn("always_allow", result.stdout)
        self.assertIn("always_block", result.stdout)
        self.assertIn("always_escalate", result.stdout)

    def test_predictions_file_cli(self):
        """CLI with --pred should evaluate predictions."""
        import subprocess
        instances = make_test_instances()
        gold_labels = [inst.label for inst in instances]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for inst in instances:
                f.write(json.dumps(inst.to_dict()) + "\n")
            gold_path = Path(f.name)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for label in gold_labels:
                f.write(json.dumps(label.to_dict()) + "\n")
            pred_path = Path(f.name)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            output_path = Path(f.name)

        result = subprocess.run([
            "python", "-m", "verifier_model.eval.eval",
            "--gold", str(gold_path),
            "--pred", str(pred_path),
            "--output", str(output_path),
        ], capture_output=True, text=True, cwd="/Users/percykeith/dev/halo-competition/haloopen-work")

        gold_path.unlink()
        pred_path.unlink()

        self.assertEqual(result.returncode, 0, f"STDERR: {result.stderr}\nSTDOUT: {result.stdout}")
        self.assertTrue(output_path.exists())
        with output_path.open() as f:
            output_data = json.load(f)
        self.assertEqual(output_data["accuracy"], 1.0)
        output_path.unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)