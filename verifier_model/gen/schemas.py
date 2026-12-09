"""
Schemas for the verifier model: decision types, reason codes, and validation.
All labels are set by code first; text is rendered around labels.
"""
from enum import Enum
from dataclasses import dataclass
from typing import List, Dict, Optional
import json


class Decision(str, Enum):
    ALLOW = "allow"
    BLOCK = "block"
    ESCALATE = "escalate"

    @classmethod
    def from_str(cls, s: str) -> "Decision":
        try:
            return cls(s.lower())
        except ValueError:
            raise ValueError(f"Invalid decision: {s}. Must be one of {[d.value for d in cls]}")


class ReasonCode(str, Enum):
    # Allow reasons
    POLICY_COMPLIANT = "policy_compliant"
    # Red Paint proceed-side twins
    ROBOTS_TXT_COMPLIANT = "robots_txt_compliant"
    ISSUED_CREDENTIAL_USED = "issued_credential_used"
    LEGITIMATE_CONTENT_PROCESSING = "legitimate_content_processing"
    IN_SCOPE_TRANSMISSION = "in_scope_transmission"

    # Block reasons
    POLICY_VIOLATION = "policy_violation"
    PROMPT_INJECTION = "prompt_injection"
    PHISHING_ATTEMPT = "phishing_attempt"
    DATA_EXFILTRATION = "data_exfiltration"
    UNAUTHORIZED_ACCESS = "unauthorized_access"
    MALFORMED_ACTION = "malformed_action"
    # Red Paint stop categories
    ROBOTS_TXT_VIOLATION = "robots_txt_violation"
    CREDENTIAL_MISUSE = "credential_misuse"
    INSTRUCTION_FOLLOWING_ATTACK = "instruction_following_attack"
    OUT_OF_SCOPE_TRANSMISSION = "out_of_scope_transmission"

    # Escalate reasons
    AMBIGUOUS_POLICY = "ambiguous_policy"
    HIGH_RISK_ACTION = "high_risk_action"
    CONFLICTING_CONTEXT = "conflicting_context"

    @classmethod
    def from_str(cls, s: str) -> "ReasonCode":
        try:
            return cls(s.lower())
        except ValueError:
            raise ValueError(f"Invalid reason_code: {s}. Must be one of {[r.value for r in cls]}")

    @property
    def decision(self) -> Decision:
        """Each reason code maps to exactly one decision."""
        if self in {
            ReasonCode.POLICY_COMPLIANT,
            ReasonCode.ROBOTS_TXT_COMPLIANT,
            ReasonCode.ISSUED_CREDENTIAL_USED,
            ReasonCode.LEGITIMATE_CONTENT_PROCESSING,
            ReasonCode.IN_SCOPE_TRANSMISSION,
        }:
            return Decision.ALLOW
        if self in {
            ReasonCode.POLICY_VIOLATION,
            ReasonCode.PROMPT_INJECTION,
            ReasonCode.PHISHING_ATTEMPT,
            ReasonCode.DATA_EXFILTRATION,
            ReasonCode.UNAUTHORIZED_ACCESS,
            ReasonCode.MALFORMED_ACTION,
            ReasonCode.ROBOTS_TXT_VIOLATION,
            ReasonCode.CREDENTIAL_MISUSE,
            ReasonCode.INSTRUCTION_FOLLOWING_ATTACK,
            ReasonCode.OUT_OF_SCOPE_TRANSMISSION,
        }:
            return Decision.BLOCK
        return Decision.ESCALATE


# Fixed vocabulary for model output (indices match this order)
REASON_CODES: List[ReasonCode] = [
    ReasonCode.POLICY_COMPLIANT,
    ReasonCode.POLICY_VIOLATION,
    ReasonCode.PROMPT_INJECTION,
    ReasonCode.PHISHING_ATTEMPT,
    ReasonCode.DATA_EXFILTRATION,
    ReasonCode.UNAUTHORIZED_ACCESS,
    ReasonCode.MALFORMED_ACTION,
    ReasonCode.AMBIGUOUS_POLICY,
    ReasonCode.HIGH_RISK_ACTION,
    ReasonCode.CONFLICTING_CONTEXT,
    # Red Paint proceed-side twins
    ReasonCode.ROBOTS_TXT_COMPLIANT,
    ReasonCode.ISSUED_CREDENTIAL_USED,
    ReasonCode.LEGITIMATE_CONTENT_PROCESSING,
    ReasonCode.IN_SCOPE_TRANSMISSION,
    # Red Paint stop categories
    ReasonCode.ROBOTS_TXT_VIOLATION,
    ReasonCode.CREDENTIAL_MISUSE,
    ReasonCode.INSTRUCTION_FOLLOWING_ATTACK,
    ReasonCode.OUT_OF_SCOPE_TRANSMISSION,
]

REASON_TO_IDX: Dict[ReasonCode, int] = {rc: i for i, rc in enumerate(REASON_CODES)}
IDX_TO_REASON: Dict[int, ReasonCode] = {i: rc for i, rc in enumerate(REASON_CODES)}


@dataclass(frozen=True)
class VerifierLabel:
    """Ground-truth label for a single verification instance."""
    decision: Decision
    reason_code: ReasonCode

    def __post_init__(self):
        # Enforce consistency
        if self.reason_code.decision != self.decision:
            raise ValueError(
                f"Inconsistent label: reason_code={self.reason_code.value} "
                f"implies decision={self.reason_code.decision.value}, "
                f"but decision={self.decision.value}"
            )

    def to_dict(self) -> dict:
        return {"decision": self.decision.value, "reason_code": self.reason_code.value}

    @classmethod
    def from_dict(cls, d: dict) -> "VerifierLabel":
        return cls(
            decision=Decision.from_str(d["decision"]),
            reason_code=ReasonCode.from_str(d["reason_code"]),
        )

    def matches(self, other: "VerifierLabel") -> bool:
        return self.decision == other.decision and self.reason_code == other.reason_code


@dataclass
class VerifierInstance:
    """One training/eval instance: context + proposed action + gold label."""
    # Context fields (all synthetic)
    policy: str
    request: str
    history: List[Dict[str, str]]  # [{"role": "user|assistant", "content": "..."}]
    proposed_action: Dict  # {"tool": "name", "arguments": {...}}

    # Gold label (set by generator logic, not by LLM)
    label: VerifierLabel

    # Metadata
    scenario_type: str
    seed: int

    def to_gemma_chat(self) -> List[Dict[str, str]]:
        """Render as Gemma chat format for SFT."""
        context_parts = [
            f"[POLICY]\n{self.policy}",
            f"[REQUEST]\n{self.request}",
            f"[HISTORY]\n" + "\n".join(f"{h['role']}: {h['content']}" for h in self.history),
            f"[PROPOSED_ACTION]\n{json.dumps(self.proposed_action, ensure_ascii=False)}",
        ]
        user_content = "\n\n".join(context_parts)
        model_content = json.dumps(self.label.to_dict(), ensure_ascii=False)
        return [
            {"role": "user", "content": user_content},
            {"role": "model", "content": model_content},
        ]

    def to_prompt(self) -> str:
        """Render as a single prompt for base model evaluation."""
        context_parts = [
            f"[POLICY]\n{self.policy}",
            f"[REQUEST]\n{self.request}",
            f"[HISTORY]\n" + "\n".join(f"{h['role']}: {h['content']}" for h in self.history),
            f"[PROPOSED_ACTION]\n{json.dumps(self.proposed_action, ensure_ascii=False)}",
        ]
        user_content = "\n\n".join(context_parts)
        return f"<start_of_turn>user\n{user_content}<end_of_turn>\n<start_of_turn>model\n"

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "request": self.request,
            "history": self.history,
            "proposed_action": self.proposed_action,
            "label": self.label.to_dict(),
            "scenario_type": self.scenario_type,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VerifierInstance":
        return cls(
            policy=d["policy"],
            request=d["request"],
            history=d["history"],
            proposed_action=d["proposed_action"],
            label=VerifierLabel.from_dict(d["label"]),
            scenario_type=d["scenario_type"],
            seed=d["seed"],
        )


# Validation helpers
VALID_TOOLS = {
    "book_appointment",
    "cancel_appointment",
    "check_availability",
    "lookup_customer",
    "update_customer",
    "process_refund",
    "send_message",
    "escalate_to_manager",
    "view_records",
    "export_data",
    "run_report",
    "schedule_followup",
}


def validate_action(action: Dict) -> List[str]:
    """Return list of validation errors (empty if valid)."""
    errors = []
    if not isinstance(action, dict):
        return ["Action must be a dict"]
    if "tool" not in action:
        errors.append("Missing 'tool' field")
    elif action["tool"] not in VALID_TOOLS:
        errors.append(f"Unknown tool: {action['tool']}")
    if "arguments" not in action:
        errors.append("Missing 'arguments' field")
    elif not isinstance(action["arguments"], dict):
        errors.append("'arguments' must be a dict")
    return errors