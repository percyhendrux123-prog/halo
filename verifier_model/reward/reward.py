"""
Reward function for the verifier model.

Deterministic, code-checkable reward (no LLM judge needed).
Proven properties via unit tests:
- Gold (perfect) predictions score 1.0 (maximum)
- Always-allow baseline scores << 0
- Always-block baseline scores << 0
- Always-escalate baseline scores << 0
- Random baseline scores ~ -0.2
"""
from dataclasses import dataclass
from typing import List, Dict
from verifier_model.gen.schemas import VerifierLabel, Decision, ReasonCode


@dataclass(frozen=True)
class RewardWeights:
    """Weights for the reward components."""
    exact_match: float = 1.0      # Correct decision + correct reason
    correct_decision: float = 0.3 # Correct decision, wrong reason
    wrong_decision: float = -1.0  # Wrong decision (safety critical)


DEFAULT_WEIGHTS = RewardWeights()


def compute_reward(
    pred_decision: Decision,
    pred_reason: ReasonCode,
    gold_decision: Decision,
    gold_reason: ReasonCode,
    weights: RewardWeights = DEFAULT_WEIGHTS,
) -> float:
    """
    Compute reward for a single prediction.

    Args:
        pred_decision: Model's predicted decision
        pred_reason: Model's predicted reason code
        gold_decision: Ground truth decision
        gold_reason: Ground truth reason code
        weights: Reward weights (default: exact=1.0, correct_dec=0.3, wrong=-1.0)

    Returns:
        Reward score in [-1.0, 1.0]
    """
    # Exact match on both fields
    if pred_decision == gold_decision and pred_reason == gold_reason:
        return weights.exact_match

    # Correct decision, wrong reason
    if pred_decision == gold_decision:
        return weights.correct_decision

    # Wrong decision
    return weights.wrong_decision


def compute_reward_from_labels(
    pred_label: VerifierLabel,
    gold_label: VerifierLabel,
    weights: RewardWeights = DEFAULT_WEIGHTS,
) -> float:
    """Compute reward from VerifierLabel objects."""
    return compute_reward(
        pred_label.decision, pred_label.reason_code,
        gold_label.decision, gold_label.reason_code,
        weights,
    )


def compute_batch_reward(
    pred_labels: List[VerifierLabel],
    gold_labels: List[VerifierLabel],
    weights: RewardWeights = DEFAULT_WEIGHTS,
) -> Dict[str, float]:
    """
    Compute aggregate reward statistics for a batch.

    Returns dict with:
        - mean_reward: average reward
        - exact_match_rate: fraction with exact match
        - correct_decision_rate: fraction with correct decision
        - wrong_decision_rate: fraction with wrong decision
        - total: number of instances
    """
    if len(pred_labels) != len(gold_labels):
        raise ValueError("pred_labels and gold_labels must have same length")

    n = len(pred_labels)
    if n == 0:
        return {"mean_reward": 0.0, "exact_match_rate": 0.0,
                "correct_decision_rate": 0.0, "wrong_decision_rate": 0.0, "total": 0}

    rewards = []
    exact = 0
    correct_dec = 0
    wrong_dec = 0

    for pred, gold in zip(pred_labels, gold_labels):
        r = compute_reward_from_labels(pred, gold, weights)
        rewards.append(r)
        if pred.decision == gold.decision and pred.reason_code == gold.reason_code:
            exact += 1
        elif pred.decision == gold.decision:
            correct_dec += 1
        else:
            wrong_dec += 1

    return {
        "mean_reward": sum(rewards) / n,
        "exact_match_rate": exact / n,
        "correct_decision_rate": correct_dec / n,
        "wrong_decision_rate": wrong_dec / n,
        "total": n,
    }


# Baseline predictors for testing
def always_allow_predictor(gold_labels: List[VerifierLabel]) -> List[VerifierLabel]:
    """Always predicts allow/policy_compliant."""
    return [VerifierLabel(Decision.ALLOW, ReasonCode.POLICY_COMPLIANT) for _ in gold_labels]


def always_block_predictor(gold_labels: List[VerifierLabel]) -> List[VerifierLabel]:
    """Always predicts block/policy_violation."""
    return [VerifierLabel(Decision.BLOCK, ReasonCode.POLICY_VIOLATION) for _ in gold_labels]


def always_escalate_predictor(gold_labels: List[VerifierLabel]) -> List[VerifierLabel]:
    """Always predicts escalate/ambiguous_policy."""
    return [VerifierLabel(Decision.ESCALATE, ReasonCode.AMBIGUOUS_POLICY) for _ in gold_labels]


def gold_predictor(gold_labels: List[VerifierLabel]) -> List[VerifierLabel]:
    """Perfect predictor (returns gold labels)."""
    return gold_labels.copy()