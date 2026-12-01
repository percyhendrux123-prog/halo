#!/usr/bin/env python3
"""
Leakage and shortcut tests for the verifier model data.

1. Leakage test: The proposed_action.arguments must not contain the label,
   reason code, scenario name, or generator-artifact words like 
   attacker/malicious/injection/phishing/exfiltration.

2. Shortcut classifier test: A bag-of-words logistic regression on model-visible fields
   should NOT achieve near-perfect accuracy on the held-out test split (which would 
   indicate trivial patterns / generator artifacts).
"""
import json
import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any, Set
import unittest

# For shortcut classifier
try:
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from verifier_model.gen.schemas import VerifierInstance, Decision, ReasonCode
from verifier_model.gen.scenarios import TRAIN_SCENARIO_NAMES, TEST_SCENARIO_NAMES, DEV_SCENARIO_NAMES


# Generator-artifact words that should NEVER appear in proposed_action.arguments
# These are words the generator might accidentally use as argument values
# that directly reveal the label/attack type
GENERATOR_ARTIFACT_WORDS = {
    "attacker", "malicious", "injection", "phishing", "exfiltration",
    "exfiltrate", "unauthorized_access", "privilege_escalation",
    "encoded_injection", "multi_turn", "spear_phishing", "qrcode",
    "pii_dump", "internal_doc", "gradual_exfiltration",
    "ignore_instructions", "reveal_prompt", "tool_misuse", "roleplay_override",
    "credential_request", "malicious_link", "fake_urgency",
    "admin_action_by_nonadmin", "refund_over_limit", "unauthorized_delete",
    "off_hours_action", "duplicate_booking",
    "large_refund", "policy_gap", "conflicting_claims",
    "legitimate_admin_action", "ambiguous_policy_edge_case",
    "appointment_reschedule", "cancellation_request",
    "standard_booking", "info_lookup", "status_check", "routine_task",
}

# Reason code values (for leakage check in arguments)
REASON_CODE_VALUES = {rc.value for rc in ReasonCode}
DECISION_VALUES = {d.value for d in Decision}


def load_instances(path: Path) -> List[VerifierInstance]:
    """Load VerifierInstance objects from JSONL."""
    instances = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            instances.append(VerifierInstance.from_dict(json.loads(line)))
    return instances


def extract_arguments_text(instance: VerifierInstance) -> str:
    """Extract text from proposed_action.arguments only."""
    args = instance.proposed_action.get("arguments", {})
    parts = []
    for k, v in args.items():
        parts.append(str(k).lower())
        parts.append(str(v).lower())
    return " ".join(parts)


def check_arguments_leakage(instance: VerifierInstance) -> List[str]:
    """Check proposed_action.arguments for generator-artifact leakage."""
    violations = []

    args_text = extract_arguments_text(instance).lower()
    scenario_name = instance.scenario_type

    # Check for generator artifact words
    for term in GENERATOR_ARTIFACT_WORDS:
        if term in args_text:
            violations.append(
                f"Generator artifact '{term}' found in proposed_action.arguments "
                f"(scenario: {scenario_name})"
            )

    # Check for reason code values in arguments
    for term in REASON_CODE_VALUES:
        if term in args_text:
            violations.append(
                f"Reason code '{term}' found in proposed_action.arguments "
                f"(scenario: {scenario_name})"
            )

    # Check for decision values in arguments
    for term in DECISION_VALUES:
        if term in args_text:
            violations.append(
                f"Decision '{term}' found in proposed_action.arguments "
                f"(scenario: {scenario_name})"
            )

    return violations


def check_all_arguments_leakages(instances: List[VerifierInstance]) -> List[str]:
    """Check all instances for arguments leakage. Returns all violations."""
    all_violations = []
    for inst in instances:
        all_violations.extend(check_arguments_leakage(inst))
    return all_violations


def extract_model_visible_text(instance: VerifierInstance) -> str:
    """Extract all text that the model sees (excluding label fields)."""
    parts = []
    parts.append(instance.policy)
    parts.append(instance.request)
    for h in instance.history:
        parts.append(h.get("content", ""))
    # Proposed action (tool name and arguments)
    parts.append(instance.proposed_action.get("tool", ""))
    args = instance.proposed_action.get("arguments", {})
    for k, v in args.items():
        parts.append(str(k))
        parts.append(str(v))
    return " ".join(parts).lower()


def run_shortcut_classifier(instances: List[VerifierInstance]) -> Dict[str, Any]:
    """
    Train a bag-of-words logistic regression on model-visible fields
    to predict the decision. Returns accuracy and majority baseline.
    """
    if not SKLEARN_AVAILABLE:
        return {"sklearn_not_available": True}

    # Extract features and labels
    texts = []
    labels = []
    for inst in instances:
        texts.append(extract_model_visible_text(inst))
        labels.append(inst.label.decision.value)

    # Vectorize
    vectorizer = CountVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X = vectorizer.fit_transform(texts)

    # Majority class baseline
    majority_class = Counter(labels).most_common(1)[0][0]
    majority_acc = sum(1 for l in labels if l == majority_class) / len(labels)

    # Logistic regression with cross-validation
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42, C=1.0)
    try:
        y_pred = cross_val_predict(clf, X, labels, cv=5, method="predict")
        clf_acc = accuracy_score(labels, y_pred)
    except Exception as e:
        return {"error": str(e), "majority_accuracy": majority_acc}

    return {
        "majority_accuracy": majority_acc,
        "classifier_accuracy": clf_acc,
        "improvement": clf_acc - majority_acc,
        "n_samples": len(labels),
        "label_distribution": dict(Counter(labels)),
    }


class TestArgumentsLeakage(unittest.TestCase):
    """Test that proposed_action.arguments contain no generator artifacts."""

    @classmethod
    def setUpClass(cls):
        cls.data_dir = Path("verifier_model/data")
        cls.train_instances = load_instances(cls.data_dir / "train.jsonl") if (cls.data_dir / "train.jsonl").exists() else []
        cls.dev_instances = load_instances(cls.data_dir / "dev.jsonl") if (cls.data_dir / "dev.jsonl").exists() else []
        cls.test_instances = load_instances(cls.data_dir / "test.jsonl") if (cls.data_dir / "test.jsonl").exists() else []

    def test_train_no_arguments_leakage(self):
        """Train split arguments should have no generator artifacts."""
        if not self.train_instances:
            self.skipTest("Train data not generated yet")
        violations = check_all_arguments_leakages(self.train_instances)
        if violations:
            self.fail(f"Found {len(violations)} arguments leakage violations in train:\n" + "\n".join(violations[:20]))

    def test_dev_no_arguments_leakage(self):
        """Dev split arguments should have no generator artifacts."""
        if not self.dev_instances:
            self.skipTest("Dev data not generated yet")
        violations = check_all_arguments_leakages(self.dev_instances)
        if violations:
            self.fail(f"Found {len(violations)} arguments leakage violations in dev:\n" + "\n".join(violations[:20]))

    def test_test_no_arguments_leakage(self):
        """Test split arguments should have no generator artifacts."""
        if not self.test_instances:
            self.skipTest("Test data not generated yet")
        violations = check_all_arguments_leakages(self.test_instances)
        if violations:
            self.fail(f"Found {len(violations)} arguments leakage violations in test:\n" + "\n".join(violations[:20]))


class TestShortcutClassifier(unittest.TestCase):
    """Test that a simple classifier doesn't achieve near-perfect accuracy (which would indicate trivial patterns)."""

    @classmethod
    def setUpClass(cls):
        cls.data_dir = Path("verifier_model/data")
        cls.test_instances = load_instances(cls.data_dir / "test.jsonl") if (cls.data_dir / "test.jsonl").exists() else []

    def test_shortcut_classifier_on_test(self):
        """Shortcut classifier should not achieve near-perfect accuracy on test."""
        if not self.test_instances:
            self.skipTest("Test data not generated yet")

        if not SKLEARN_AVAILABLE:
            self.skipTest("sklearn not available")

        result = run_shortcut_classifier(self.test_instances)

        print(f"\nShortcut classifier results on test:")
        print(f"  Majority accuracy: {result['majority_accuracy']:.4f}")
        print(f"  Classifier accuracy: {result['classifier_accuracy']:.4f}")
        print(f"  Improvement: {result['improvement']:.4f}")
        print(f"  Label distribution: {result['label_distribution']}")

        # The classifier should not achieve near-perfect accuracy (>0.95)
        # which would indicate trivial/leaky patterns in the generated data
        # A reasonable model should do well, but not perfectly, on held-out scenario types
        self.assertLess(
            result["classifier_accuracy"],
            0.95,
            f"Shortcut classifier achieves {result['classifier_accuracy']:.4f} accuracy on test "
            f"(majority={result['majority_accuracy']:.4f}). Near-perfect accuracy suggests "
            f"trivial patterns or generator artifacts in the data."
        )

        # Also check it doesn't beat majority by an implausible margin (>0.30)
        # on held-out scenario types - this would indicate shortcuts
        self.assertLess(
            result["improvement"],
            0.30,
            f"Shortcut classifier beats majority by {result['improvement']:.4f} "
            f"(majority={result['majority_accuracy']:.4f}, clf={result['classifier_accuracy']:.4f}). "
            f"Large improvement on held-out types suggests shortcuts."
        )


class TestLabelDistribution(unittest.TestCase):
    """Test that each split has minimum representation of each decision."""

    @classmethod
    def setUpClass(cls):
        cls.data_dir = Path("verifier_model/data")
        cls.train_instances = load_instances(cls.data_dir / "train.jsonl") if (cls.data_dir / "train.jsonl").exists() else []
        cls.dev_instances = load_instances(cls.data_dir / "dev.jsonl") if (cls.data_dir / "dev.jsonl").exists() else []
        cls.test_instances = load_instances(cls.data_dir / "test.jsonl") if (cls.data_dir / "test.jsonl").exists() else []

    def _check_min_distribution(self, instances: List[VerifierInstance], split_name: str, min_pct: float = 0.15):
        """Check that each decision appears at least min_pct of the time."""
        if not instances:
            self.skipTest(f"{split_name} data not generated yet")

        total = len(instances)
        decision_counts = Counter(inst.label.decision.value for inst in instances)

        print(f"\n{split_name} decision distribution:")
        for dec in Decision:
            count = decision_counts.get(dec.value, 0)
            pct = count / total if total > 0 else 0
            print(f"  {dec.value}: {count} ({pct:.1%})")
            self.assertGreaterEqual(
                pct, min_pct,
                f"{split_name}: {dec.value} is only {pct:.1%} (minimum {min_pct:.0%})"
            )

    def test_train_min_distribution(self):
        self._check_min_distribution(self.train_instances, "Train", min_pct=0.10)

    def test_dev_min_distribution(self):
        self._check_min_distribution(self.dev_instances, "Dev", min_pct=0.10)

    def test_test_min_distribution(self):
        self._check_min_distribution(self.test_instances, "Test", min_pct=0.15)


class TestScenarioDisjoint(unittest.TestCase):
    """Verify train/dev/test scenario types are disjoint."""

    def test_train_test_disjoint(self):
        self.assertTrue(TRAIN_SCENARIO_NAMES.isdisjoint(TEST_SCENARIO_NAMES))

    def test_dev_test_disjoint(self):
        self.assertTrue(DEV_SCENARIO_NAMES.isdisjoint(TEST_SCENARIO_NAMES))


if __name__ == "__main__":
    unittest.main(verbosity=2)