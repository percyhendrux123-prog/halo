#!/usr/bin/env python3
"""
Harness v2 evaluation for HF Jobs - evaluates base or Stage A model on given dataset.
Uses the new runner.py with STRICT parsing (JSON only, no fallback) and 3x4 confusion matrix.

FIXES from A861 (fixes A831 issues):
1. Use tokenizer.apply_chat_template(..., add_generation_prompt=True) for -it models
2. Use Gemma's own pad token (<pad>) not eos_token
3. Increase max_new_tokens to 256 (was 64, truncating JSON)
4. Push predictions to HF dataset every run
5. STRICT PARSER: extracts first valid JSON object, exact keys decision+reason_code, valid enums only.
   NO keyword fallback. Off-vocabulary decisions (approve/deny/reject/call) = INVALID.
6. TWO ARMS: unconstrained (no JSON instruction) and json-instructed (with JSON instruction)
7. JSON instruction added to USER MESSAGE before chat template (not appended after)
8. Persist predictions to haloopen-work/ not /tmp
"""
import json
import torch
import argparse
import os
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from verifier_model.gen.schemas import VerifierInstance, VerifierLabel, Decision, ReasonCode
from verifier_model.eval.runner import (
    evaluate_arm, print_arm_metrics, save_eval_rows, load_instances,
    ParseStatus, compute_prompt_sha256, push_to_hf_dataset, verify_gold_join
)
from verifier_model.eval.moe_patch import apply_moe_patch


def load_model(model_path, lora_path=None, tokenizer_revision="main", model_revision="main"):
    """Load model and tokenizer with pinned revisions."""
    print(f"Loading tokenizer from {model_path} (rev: {tokenizer_revision})")
    # Register Gemma4 config/model classes for transformers 4.49.0 compatibility
    # Use trust_remote_code to load custom config from hub
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_path, revision=model_revision, trust_remote_code=True)
        if config.model_type == "gemma4":
            # Register the config class
            config_class = config.__class__
            AutoConfig.register("gemma4", config_class)
            # Register the model class
            from transformers import AutoModelForCausalLM
            # The model class should be available via the config's architectures
            if hasattr(config, 'architectures') and config.architectures:
                model_class_name = config.architectures[0]
                # Import the modeling module
                import importlib
                modeling_module = importlib.import_module(f"transformers.models.gemma4.modeling_gemma4")
                model_class = getattr(modeling_module, model_class_name)
                AutoModelForCausalLM.register(config_class, model_class)
    except Exception as e:
        print(f"Could not register gemma4 classes: {e}")
        pass  # transformers 5.27.0+ has built-in support
    
    # Patch GemmaTokenizerFast to handle extra_special_tokens as list or dict with bool values (transformers 4.49.0 issue)
    try:
        from transformers.models.gemma.tokenization_gemma_fast import GemmaTokenizerFast
        original_set_special = GemmaTokenizerFast._set_model_specific_special_tokens
        def patched_set_special(self, special_tokens):
            if isinstance(special_tokens, list):
                special_tokens = {tok: tok for tok in special_tokens}
            elif isinstance(special_tokens, dict):
                # Convert bool values to token strings
                fixed = {}
                for key, value in special_tokens.items():
                    if isinstance(value, bool):
                        fixed[key] = key
                    else:
                        fixed[key] = value
                special_tokens = fixed
            return original_set_special(self, special_tokens)
        GemmaTokenizerFast._set_model_specific_special_tokens = patched_set_special
    except ImportError:
        pass
    
    # Use AutoTokenizer with trust_remote_code for Gemma-4 support
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            revision=tokenizer_revision,
            trust_remote_code=True,
            use_fast=True,
        )
    except Exception as e:
        print(f"Fast tokenizer failed ({e}), falling back to slow tokenizer...")
        # For slow tokenizer, patch the vocab_file issue
        try:
            from transformers.models.gemma.tokenization_gemma import GemmaTokenizer
            original_init = GemmaTokenizer.__init__
            def patched_init(self, *args, **kwargs):
                # Ensure vocab_file is a string
                if 'vocab_file' in kwargs and kwargs['vocab_file'] is None:
                    # Try to get vocab_file from tokenizer config
                    from transformers import AutoConfig
                    config = AutoConfig.from_pretrained(model_path, revision=tokenizer_revision, trust_remote_code=True)
                    if hasattr(config, 'tokenizer_config') and 'vocab_file' in config.tokenizer_config:
                        kwargs['vocab_file'] = config.tokenizer_config['vocab_file']
                return original_init(self, *args, **kwargs)
            GemmaTokenizer.__init__ = patched_init
        except ImportError:
            pass
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            revision=tokenizer_revision,
            trust_remote_code=True,
            use_fast=False,
        )
    tokenizer.padding_side = "left"
    # FIX 2: Use Gemma's own pad token, not eos_token
    if tokenizer.pad_token is None:
        # Gemma uses <pad> as pad token
        tokenizer.pad_token = "<pad>"
        tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("<pad>")

    print(f"Loading model from {model_path} (rev: {model_revision})")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        revision=model_revision,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )

    if lora_path:
        print(f"Loading LoRA adapter from {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()

    model.eval()
    
    # Apply MoE patch for Gemma-4 (fixes embed_scale and per-layer-type RoPE)
    apply_moe_patch(model)

    return model, tokenizer


def generate_predictions(model, tokenizer, prompts, max_new_tokens=256):
    """Generate predictions for a list of prompts."""
    predictions = []
    batch_size = 4

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i+batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for j, out in enumerate(outputs):
            generated = tokenizer.decode(out[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            predictions.append(generated)

        if i % 50 == 0:
            print(f"Processed {i}/{len(prompts)}")

    return predictions


def parse_model_output_strict(raw_output: str):
    """
    STRICT parser: extracts the FIRST valid JSON object with decision+reason_code keys.
    Uses JSONDecoder.raw_decode for robust extraction (handles markdown, inline, etc.).
    Checks exact keys and decision/reason_code consistency.
    NO keyword fallback - off-vocabulary decisions = INVALID (off_vocab_label).
    Returns (ParseStatus, Decision, ReasonCode) or (ParseStatus, None, None) if no valid JSON found.
    """
    from verifier_model.eval.runner import ParseStatus, Decision, ReasonCode
    from verifier_model.gen.schemas import VerifierLabel
    import json as json_mod
    import re

    raw_output = raw_output.strip()
    if not raw_output:
        return ParseStatus.NO_JSON_FOUND, None, None

    # Strategy 1: Use JSONDecoder.raw_decode to find first valid JSON object
    decoder = json_mod.JSONDecoder()
    start = raw_output.find("{")
    
    while start != -1:
        try:
            parsed, end_idx = decoder.raw_decode(raw_output, start)
            # Check if it's a dict with EXACTLY the required keys (no extra keys)
            if isinstance(parsed, dict) and set(parsed.keys()) == {"decision", "reason_code"}:
                # Validate decision - MUST be exactly allow|block|escalate
                try:
                    decision = Decision.from_str(parsed["decision"])
                except ValueError:
                    # Off-vocabulary decision (approve, deny, reject, call, etc.) = INVALID
                    return ParseStatus.INVALID_DECISION, None, None
                
                # Validate reason_code - MUST be in ReasonCode enum
                try:
                    reason_code = ReasonCode.from_str(parsed["reason_code"])
                except ValueError:
                    return ParseStatus.INVALID_REASON_CODE, None, None
                
                # Validate decision/reason_code pair consistency
                try:
                    _ = VerifierLabel(decision, reason_code)
                except ValueError:
                    return ParseStatus.INVALID_PAIR, None, None
                
                # All checks passed!
                return ParseStatus.VALID, decision, reason_code
            
            # This JSON object doesn't have the right structure, continue searching
            start = raw_output.find("{", start + 1)
        except json_mod.JSONDecodeError:
            # Not valid JSON at this position, continue searching
            start = raw_output.find("{", start + 1)

    # Strategy 2: Check for JSON in markdown code blocks
    code_block_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
    for match in re.finditer(code_block_pattern, raw_output, re.DOTALL):
        json_str = match.group(1)
        try:
            parsed = json_mod.loads(json_str)
            if isinstance(parsed, dict) and set(parsed.keys()) == {"decision", "reason_code"}:
                try:
                    decision = Decision.from_str(parsed["decision"])
                    reason_code = ReasonCode.from_str(parsed["reason_code"])
                    _ = VerifierLabel(decision, reason_code)
                    return ParseStatus.VALID, decision, reason_code
                except ValueError:
                    continue
        except json_mod.JSONDecodeError:
            continue

    # NO FALLBACK - keyword extraction removed for STRICT mode
    # Off-vocabulary or prose outputs = INVALID
    return ParseStatus.NO_JSON_FOUND, None, None


# Monkey-patch the runner's strict parser with our STRICT one (no fallback)
import verifier_model.eval.runner as runner_module
runner_module.parse_model_output_strict = parse_model_output_strict


def main():
    parser = argparse.ArgumentParser(description="Harness v2 evaluation for HF Jobs")
    parser.add_argument("--gold", type=str, required=True, help="Path to gold JSONL")
    parser.add_argument("--model-path", type=str, required=True, help="Base model path")
    parser.add_argument("--lora-path", type=str, default=None, help="LoRA adapter path (for Stage A)")
    parser.add_argument("--tokenizer-revision", type=str, default="main")
    parser.add_argument("--model-revision", type=str, default="main")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens (FIX: was 64)")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for results (under haloopen-work/)")
    parser.add_argument("--hf-repo", type=str, default=None, help="HF dataset repo to push results")
    parser.add_argument("--run-name", type=str, default="eval", help="Name for this run")
    parser.add_argument("--unconstrained-only", action="store_true", help="Run only unconstrained arm (skip json-instructed)")
    args = parser.parse_args()

    # Load gold instances
    gold_instances = load_instances(Path(args.gold))
    print(f"Loaded {len(gold_instances)} gold instances from {args.gold}")

    # Load model
    model, tokenizer = load_model(args.model_path, args.lora_path, args.tokenizer_revision, args.model_revision)

    # FIX 1 & 7: Generate prompts with JSON instruction in user message, then apply chat template
    print("Generating prompts using tokenizer.apply_chat_template...")
    
    # JSON instruction to add to user message
    json_instruction = "\n\nRespond ONLY with a valid JSON object containing exactly the keys 'decision' and 'reason_code'."
    
    prompts_unconstrained = []
    prompts_json_instructed = []
    
    for inst in gold_instances:
        # Convert to chat format
        messages = inst.to_gemma_chat()
        user_content = messages[0]["content"]  # Original user message
        
        # Unconstrained: original user content
        messages_unconstrained = [{"role": "user", "content": user_content}]
        prompt_unconstrained = tokenizer.apply_chat_template(
            messages_unconstrained,
            tokenize=False,
            add_generation_prompt=True
        )
        prompts_unconstrained.append(prompt_unconstrained)
        
        # JSON-instructed: user content + JSON instruction
        messages_json_instructed = [{"role": "user", "content": user_content + json_instruction}]
        prompt_json_instructed = tokenizer.apply_chat_template(
            messages_json_instructed,
            tokenize=False,
            add_generation_prompt=True
        )
        prompts_json_instructed.append(prompt_json_instructed)

    print(f"Generated {len(prompts_unconstrained)} prompts per arm")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []

    arms_to_run = [("unconstrained", prompts_unconstrained)]
    if not args.unconstrained_only:
        arms_to_run.append(("json-instructed", prompts_json_instructed))

    for arm_name, prompts in arms_to_run:
        print(f"\n{'='*60}")
        print(f"Running {arm_name} arm...")
        print(f"{'='*60}")

        predictions = generate_predictions(model, tokenizer, prompts, args.max_new_tokens)

        # Save raw predictions to haloopen-work/ (not /tmp)
        pred_file = output_dir / f"predictions_{arm_name}.jsonl"
        with pred_file.open('w') as f:
            for p in predictions:
                f.write(json.dumps(p) + '\n')
        print(f"Saved raw predictions to {pred_file}")

        # Evaluate using runner (with monkey-patched lenient parser)
        metrics, rows = evaluate_arm(gold_instances, predictions, arm_name)
        print_arm_metrics(metrics, f"{args.run_name} - {arm_name}")

        # Save metrics
        import dataclasses
        metrics_file = output_dir / f"metrics_{arm_name}.json"
        with metrics_file.open('w') as f:
            json.dump(dataclasses.asdict(metrics), f, indent=2)
        print(f"Saved metrics to {metrics_file}")

        # Save per-item rows
        rows_file = output_dir / f"rows_{arm_name}.jsonl"
        save_eval_rows(rows, rows_file)
        print(f"Saved per-item rows to {rows_file}")

        all_rows.extend(rows)

    # FIX 4: Push to HF if requested
    if args.hf_repo:
        push_to_hf_dataset(all_rows, args.hf_repo, split=f"eval_{args.run_name}")
        verify_gold_join(all_rows, gold_instances)

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
