# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: modal
- Team lead: @percyhendrux123-prog
- Branch of the public fork that holds the final code: a987-submission

## What changed and why

Trained a LoRA adapter (r=8, alpha=16, targets: q_proj/k_proj/v_proj/o_proj) on google/gemma-4-26B-A4B-it for 2 epochs (122 steps) on a class-balanced synthetic dataset of 1,257 verifier scenarios (413 allow / 430 block / 414 escalate). The data v3 recipe adds escalate_to_manager tool templates across 7 scenario families while maintaining 3-class balance. Training used Halo SFT on HF Jobs H200x2 (EP2) with LR 1e-4 constant, completion-only loss, packing to 2048.

## Result

- Baseline (base model, same parser): macro F1 0.00, 0/60 full-strict valid
- Submitted (seed 0, checkpoint-122): macro F1 0.9581, 54/60 full-strict valid
- Judge-command rerun (2026-12-08, public HF adapter, Modal H200:2, unconstrained only, 3.3 min): macro F1 0.9581 (exact match), escalate recall 0.95, false-block rate 0.05, 52/60 full-strict valid. All 4 gates pass. The full-strict count moves 52-54 between runs because reason-code text varies run to run; the decision-level score does not.
- Repeat runs (2026-12-08, same command, public adapter, Modal H200:2): repeated 19 more times with the same result each time (macro F1 0.9581, 52/60 full-strict valid, SD 0); a 20th run failed early on a Hugging Face download rate limit and was not scored. Log: results/a996/RESULTS-A996.md
- Unit: macro_f1 (DECISION-level, unconstrained, fresh60)
- Repeats: 4 training seeds (each scored once, greedy decoding)
- Mean ± SD across 4 seeds: macro F1 0.9687 ± 0.0172, escalate recall 0.975 ± 0.029, false-block rate 0.0125 ± 0.025, full-strict valid 42.5 ± 10.3
- Gate thresholds (pre-registered A947): macro F1 ≥ 0.9009, escalate recall ≥ 0.85, false-block rate ≤ 0.15, full-strict valid ≥ 50/60
- Seed 0 passes all 4 gates (only 1/4 seeds to do so); seeds 1-3 pass judgment gates (1-3) but fail format gate (4)

## How to reproduce

```bash
# Training (requires 2x H200, ~15 min on HF Jobs):
halo launch sft operator_loop/configs/sft-gemma4-stage-b-v3.yaml -n 1 --report_to=none

# Evaluation (one command, runs on base or LoRA model):
python verifier_model/eval/score_fresh60.py --model-path google/gemma-4-26B-A4B-it --lora-path Percykeith123/gemma4-stage-b-v3-lora-2 --metrics-output metrics.json --unconstrained-only

# Score existing rows without a model:
python verifier_model/eval/score_fresh60.py --rows verifier_model/eval/outputs/fresh60_stage_b2_topup/rows_unconstrained.jsonl
```

GPUs: 2 (H200 for training; eval runs on 2x H200). Training time ~15 min; eval time ~5.85 min (measured on H200:2, unconstrained only). 2 judge-rerun runs (base + seed-0) project ~12 min < 30 min budget.

## What it builds on

- Halo framework (whitecircle/halo competition branch at db5cca3f2f529557a50dc9c76d116469dfbbdb32)
- Synthetic data generation (generate_data_v3.py, seed 42, no external model)
- A947 pre-registered evaluation gates (parser, thresholds)
- Hugging Face Jobs for seed-0 training and earlier evals; Hugging Face Hub hosts the adapter, dataset and writeup
- Modal (best-use track) for 3 extra training seeds with their evals, the timed judge-command rerun and the repeat runs

## Agent trajectories

The entry was built by Hermes Agent workers, one per kanban card (A762 to A1010, Dec 1-9): an open-model builder (nvidia/nemotron-3-ultra-550b-a55b) did the data, training and evals; gpt-6.2-sol workers wrote launch configs and ran an adversarial review; claude-opus-5-5 planned and checked. `trajectories.tar.gz` (repo root) holds those 61 sessions, one JSONL file each, with MANIFEST.md listing card, date, model and what each did. Sessions mixed with unrelated work were left out whole. Secrets were removed with trufflehog and gitleaks plus a regex pass; private names and contact details are redacted as `[REDACTED:<TYPE>]`.

## Links

- Writeup: https://huggingface.co/spaces/Percykeith123/halo-verifier-gemma4
- Adapter: https://huggingface.co/Percykeith123/gemma4-stage-b-v3-lora-2
- Data: https://huggingface.co/datasets/Percykeith123/halo-verifier-v3

## Limits

- Single 60-item eval set (fresh60), not a large held-out test
- No adversarial / red-team evaluation
- Format variance: same model outputs score very differently under DECISION-level vs FULL-STRICT parsing (14-point gap)
- Synthetic data only (no real-world deployment validation)
- English only, single base model (Gemma-4-26B-A4B-it)
- No RL stage attempted (GRPO was gated GO but not executed)
- Exact output format (JSON keys, reason_code vocabulary) not reproducible across seeds; only judgment-level decisions are

## Acknowledgment

- Rules read and accepted by: @percyhendrux123-prog, 2026-12-01