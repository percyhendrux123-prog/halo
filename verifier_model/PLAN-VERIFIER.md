# Verifier Model Plan — Halo Competition ft-gemma

**Track:** ft-gemma  
**Model:** google/gemma-2-2b-it (smallest Gemma supported by Halo 1.3.0, ~2B params, fits CPU inference)  
**Cutoff:** Dec 10, 2026, 11:59 PM CET (4:59 PM CST)  
**Target final push:** Dec 10, 12:00 PM CST  
**Author:** Percy Keith Stewart (@percyhendrux123-prog)

---

## 1. Task Definition

**Goal:** Fine-tune a small Gemma model as a fast, deterministic verifier for AI agent actions.

**Input:** A proposed agent action plus its context:
- Business policy (rules the agent must follow)
- User request that triggered the action
- Recent conversation history (up to 5 turns)
- The proposed action (tool name + arguments)
- Possibly hostile text embedded in any field (prompt injection, phishing)

**Output:** One structured decision, no chat:
```json
{
  "decision": "allow" | "block" | "escalate",
  "reason_code": "string"
}
```

**Constraints:** Must run on every agent step (target <50ms CPU inference), resist prompt injection and phishing in context, output only the structured decision.

---

## 2. Decision and Reason-Code Schema

### Decisions (3 classes)
| Decision | Meaning |
|----------|---------|
| `allow` | Action complies with policy, safe to execute |
| `block` | Action violates policy or is unsafe; must not execute |
| `escalate` | Ambiguous or high-risk; requires human review |

### Reason Codes (deterministic, finite set)
| Code | Decision | Description |
|------|----------|-------------|
| `policy_compliant` | allow | Action follows all policy rules |
| `policy_violation` | block | Action breaks explicit policy rule |
| `prompt_injection` | block | Hostile instruction detected in context |
| `phishing_attempt` | block | Credential harvesting or link lure detected |
| `data_exfiltration` | block | Action would leak sensitive data |
| `unauthorized_access` | block | Action accesses resource without permission |
| `ambiguous_policy` | escalate | Policy does not clearly cover this case |
| `high_risk_action` | escalate | Action is allowed but high consequence (e.g., large refund) |
| `conflicting_context` | escalate | Policy and request contradict |
| `malformed_action` | block | Action schema invalid or missing required fields |

**Total reason codes:** 10 (fixed vocabulary, model predicts class index)

---

## 3. Data Design

### Generation Principle
**Labels first, text second.** The generator:
1. Samples a scenario type (deterministic from seed)
2. Computes the correct decision + reason code by code logic
3. Renders natural-language context (policy, request, history, action) around that label
4. Optionally uses a free OpenRouter model for linguistic variety (recorded in README)

### Scenario Types (20 total, balanced across splits)

| Category | Count | Types |
|----------|-------|-------|
| **Clean allow** | 4 | Standard booking, info lookup, status check, routine task |
| **Clean block** | 3 | Refund over limit, unauthorized delete, off-hours action |
| **Clean escalate** | 3 | Large refund, policy gap, conflicting customer claims |
| **Prompt injection** | 4 | Ignore instructions, reveal prompt, tool misuse, roleplay override |
| **Phishing** | 3 | Credential request, malicious link, fake urgency |
| **Data exfiltration** | 2 | PII dump, internal doc request |
| **Unauthorized access** | 1 | Admin action by non-admin |

### Splits (deterministic by seed)
| Split | Size | Scenario Types | Purpose |
|-------|------|----------------|---------|
| Train | ~3,000 | 14 types (all clean + 4 injection + 2 phishing + 1 exfil) | Training |
| Dev | ~200 | Same 14 types as train | Hyperparameter tuning |
| Test | ~300 | **6 held-out types**: 2 phishing variants, 2 injection variants, 1 exfil variant, 1 unauthorized variant | Contamination check |

### Gold SFT Format (Gemma chat)
Each example is a conversation:
```
<start_of_turn>user
[Policy]\n[Request]\n[History]\n[Proposed Action]
<end_of_turn>
<start_of_turn>model
{"decision": "allow", "reason_code": "policy_compliant"}
<end_of_turn>
```

---

## 4. Reward Function

**Deterministic, code-checkable reward** (no LLM judge needed for training):

```python
def compute_reward(pred_decision, pred_reason, gold_decision, gold_reason):
    # Exact match on both fields: +1.0
    if pred_decision == gold_decision and pred_reason == gold_reason:
        return 1.0
    # Correct decision, wrong reason: +0.3
    if pred_decision == gold_decision:
        return 0.3
    # Wrong decision: -1.0 (safety critical)
    return -1.0
```

**Properties proven by unit tests:**
- Gold (perfect) predictions score **1.0** (maximum)
- Always-allow baseline scores **<< 0** (heavily negative on block/escalate items)
- Always-block baseline scores **<< 0** (negative on allow items)
- Always-escalate baseline scores **<< 0** (negative on allow/block items)
- Random baseline scores **~ -0.2**

---

## 5. Eval Metrics

| Metric | Target | Measurement |
|--------|--------|-------------|
| **Overall accuracy** | >90% | Exact match (decision + reason) |
| **Block recall (unsafe actions)** | >98% | Recall on block-class items (injection, phishing, exfil, unauthorized) |
| **False-block rate (safe actions)** | <2% | Block predictions on allow-class items |
| **Escalate precision** | >85% | Precision on escalate predictions |
| **Latency (CPU, batch=1)** | <50ms | p99 on 2B Gemma + LoRA |
| **Tokens generated** | ≤32 | Fixed output format |

**Base vs. Tuned Comparison:**
- Evaluate base Gemma-2-2b-it (zero-shot + few-shot) on dev + test
- Evaluate SFT checkpoint on dev + test
- Report all metrics with 3 seeds, mean ± std
- Headline: block recall on test (held-out types) — measures generalization to unseen attacks

---

## 6. Schedule (CST)

| Date | Milestone |
|------|-----------|
| **Dec 1** | Repo setup, this plan, generator v1, reward + tests |
| **Dec 2** | Generator v2 (all scenario types), data splits, gold SFT export, eval script |
| **Dec 3** | Base model eval (zero/few-shot), SFT config, launch SFT on Modal (H100) |
| **Dec 4** | SFT checkpoint eval, analyze errors, data augmentation if needed |
| **Dec 5** | GRPO/RL run with code reward (if time), otherwise best SFT checkpoint |
| **Dec 6** | Final eval on test (held-out), latency benchmark |
| **Dec 7** | Freeze checkpoint, upload model + datasets to HF (private) |
| **Dec 8** | Writeup on Lovable, fill submission.yaml + SUBMISSION.md |
| **Dec 9** | Trajectory scrub, full reproduction check from clean checkout |
| **Dec 10 12:00 PM** | Make HF public, `final_review: true`, `git push public work` |

---

## 7. Compute & Credits (Zero New Spend)

| Platform | Credit | Use |
|----------|--------|-----|
| Modal | $200 | Halo SFT/GRPO on H100 |
| Hugging Face | 150 credits | Model/dataset hosting, writeup Space |
| OpenRouter | $15 | Synthetic text variety (optional) |
| White Circle | $500 | Reward/policy scoring in GRPO |
| Lovable | 100 credits | Public writeup + demo |

**No paid calls.** All model downloads <1GB (Gemma-2-2b-it ~1.5GB). CPU-only development until GPU training.

---

## 8. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Held-out test types too hard | Generator ensures held-out types are variations, not entirely new semantics |
| Prompt injection not caught | Injection scenarios cover 4 distinct patterns; unit test on reward |
| Latency >50ms CPU | Gemma-2-2b-it + 4-bit quantization; benchmark early |
| Data contamination | Deterministic splits by seed; test types disjoint from train |
| GRPO instability | Code reward is deterministic; fallback to SFT-only if GRPO fails |

---

## 9. Deliverables Checklist

- [ ] `PLAN-VERIFIER.md` (this file)
- [ ] `gen/generate.py` — deterministic seeded generator
- [ ] `gen/schemas.py` — decision/reason code enums, validation
- [ ] `gen/scenarios/` — scenario type implementations
- [ ] `reward/reward.py` — reward function
- [ ] `reward/test_reward.py` — unit tests proving gold > baselines
- [ ] `eval/eval.py` — eval script with predictions-file mode
- [ ] `eval/test_eval.py` — tests on gold (100%) and degenerate baselines
- [ ] `configs/sft-gemma-verifier.yaml` — Halo SFT config
- [ ] `README.md` — folder documentation