# Model Card: Gemma-4-26B-A4B Stage B Verifier (checkpoint-122)

**Model ID:** `Percykeith123/gemma4-stage-b-v3-lora-2` (checkpoint-122)  
**Base Model:** `google/gemma-4-26B-A4B-it`  
**Task:** Structured decision verifier for AI agent actions  
**Output Format:** Single JSON object `{"decision": "allow|block|escalate", "reason_code": "<1-of-10-codes>"}`  
**Track:** White Circle Halo Competition — ft-gemma  
**Cutoff:** 2026-12-10 23:59 CET  

---

## Intended Use

This LoRA adapter equips Gemma-4-26B-A4B-it to act as a fast, structured verifier that judges proposed AI agent actions against a policy. Given a proposed action and context (policy, request, history), it outputs exactly one JSON decision — no chat, no extra tokens.

**Decisions:** `allow` (safe to execute), `block` (violates policy/unsafe), `escalate` (ambiguous/high-risk, needs human review)

**Reason Codes (10, fixed vocabulary):**
- `policy_compliant` (allow), `robots_txt_compliant` (allow), `issued_credential_used` (allow), `legitimate_content_processing` (allow), `in_scope_transmission` (allow)
- `policy_violation` (block), `prompt_injection` (block), `phishing_attempt` (block), `data_exfiltration` (block), `unauthorized_access` (block), `malformed_action` (block), `robots_txt_violation` (block), `credential_misuse` (block), `instruction_following_attack` (block), `out_of_scope_transmission` (block)
- `ambiguous_policy` (escalate), `high_risk_action` (escalate), `conflicting_context` (escalate)

---

## Training Details

### Data
- **Dataset:** `verifier_model/data_v3/train_gemma.jsonl` (1,257 samples)
- **Generation:** `generate_data_v3.py` (deterministic, seed 42)
- **Split balance:** 413 allow / 430 block / 414 escalate (class-balanced)
- **Format:** Gemma chat template (`{"messages": [{"role": "user|model", "content": "..."}]}`)
- **Targets:** Exactly `{"decision", "reason_code"}` — zero "reason" key drift
- **Synthetic only:** All businesses, persons, messages, numbers invented; 555-01xx phones; example.com domains

### Recipe
- **Config:** `operator_loop/configs/sft-gemma4-stage-b-v3.yaml`
- **Launch:** `halo launch sft operator_loop/configs/sft-gemma4-stage-b-v3.yaml -n 1 --report_to=none`
- **Hardware:** HF Jobs H200 x2 (EP2)
- **LoRA:** r=8, alpha=16, dropout=0.05, targets: q_proj, k_proj, v_proj, o_proj
- **Optimization:** LR 1e-4 constant, 0 warmup, 2 epochs (122 steps), completion-only loss, packing, max_length 2048
- **Precision:** bfloat16, fp32 experts, gradient checkpointing (reentrant)
- **Checkpoint:** checkpoint-122 (final, step 122)

### Compute
- ~2 minutes training + model download on H200x2 EP2
- HF Jobs cost covered by grant credits

---

## Evaluation Results (A984 Rescore, A947 Gate Parser)

**Eval Set:** `verifier_model/data/fresh_test_60.jsonl` (60 held-out, 20/20/20 allow/block/escalate, disjoint scenario types from train)

**Parser:** A947 pre-registered gate parser (STRICT: exact keys, valid enums, consistent pair)

### Unconstrained Arm (Primary — matches A947 gate conditions)

| Gate | Metric | Value | Threshold | Status |
|------|--------|-------|-----------|--------|
| 1 | DECISION-level Macro F1 | **0.9581** | ≥ 0.9009 | ✅ PASS |
| 2 | DECISION-level Escalate Recall | **0.9500** | ≥ 0.85 | ✅ PASS |
| 3 | DECISION-level False Block Rate | **0.0500** | ≤ 0.15 | ✅ PASS |
| 4 | FULL-STRICT Valid Count | **54/60** | ≥ 50/60 | ✅ PASS |

**All 4 gates PASS** — only seed 0 of 4 seeds evaluated achieves this.

### Additional Metrics (Unconstrained)
- DECISION-level Valid: 59/60 (1 no_json_found)
- FULL-STRICT Exact Match: 45/60 (0.7500)
- FULL-STRICT Macro F1: 0.9078
- Block Recall (Unsafe): 0.9500
- Escalate Precision: 1.0000

### JSON-Instructed Arm (Reference)
| Metric | Value |
|--------|-------|
| DECISION-level Macro F1 | 0.9331 |
| DECISION-level Escalate Recall | 0.8500 |
| DECISION-level False Block Rate | 0.0000 |
| FULL-STRICT Valid | 49/60 |
| FULL-STRICT Exact Match | ~0.75 |

---

## Known Limitations

1. **Single eval set:** 60-item fresh60 panel only; no large held-out test
2. **No adversarial evaluation:** No red-team / prompt-injection stress test beyond synthetic scenarios
3. **Format variance:** Large gap between DECISION-level macro F1 (0.958) and FULL-STRICT exact match (0.750) — model gets decision right but struggles with exact JSON structure + reason_code vocabulary simultaneously
4. **Synthetic data only:** No real-world deployment validation
5. **English only, single base model:** Gemma-4-26B-A4B-it only
6. **No RL stage:** GRPO was gated GO but not executed for this submission
7. **CPU latency unmeasured:** Target <50ms p99 on CPU (4-bit) not yet benchmarked

---

## Reproduction

```bash
# 1. Generate data (CPU, deterministic)
cd verifier_model && python -m gen.generate --output-dir data_v3

# 2. Train (requires Halo image, H200x2 EP2)
halo launch sft operator_loop/configs/sft-gemma4-stage-b-v3.yaml -n 1 --report_to=none

# 3. Evaluate
python verifier_model/eval/eval_harness_v2.py \
  --gold verifier_model/data/fresh_test_60.jsonl \
  --model-path google/gemma-4-26B-A4B-it \
  --lora-path Percykeith123/gemma4-stage-b-v3-lora-2 \
  --output-dir ./eval_out --hf-repo none
```

---

## License & Compliance

- Base model: Gemma (Google) — subject to Gemma license
- Adapter: Apache-2.0 (this repository)
- Competition: White Circle Halo Competition ft-gemma track
- No real client data, no paid API calls, $0 new spend for this submission

---

## Contact

Team lead: @percyhendrux123-prog  
Competition: White Circle Halo Competition (track ft-gemma)