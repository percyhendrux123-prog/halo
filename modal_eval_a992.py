#!/usr/bin/env python3
"""
Modal app to run the judged eval command (unconstrained arm only) and time it.
Runs: python verifier_model/eval/score_fresh60.py --model-path google/gemma-4-26B-A4B-it --lora-path <lora> --metrics-output metrics.json --unconstrained-only
"""

import modal
import time
import json
import subprocess
import sys
from pathlib import Path

# Modal app setup
app = modal.App("halo-eval-a992")

# Base image with dependencies + local code - transformers 5.27.0 with torch 2.6.0 (patched for memory_clock_rate)
base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "git-lfs")
    .pip_install(
        "torch==2.6.0",
        "transformers==5.27.0",
        "accelerate==1.3.0",
        "peft==0.22.0",
        "datasets==3.5.0",
        "huggingface_hub==2.4.0",
        "safetensors>=0.8.0",
        "pydantic==2.10.4",
        "pyyaml==6.0.1",
        "sentencepiece==0.2.0",
    )
    .run_commands("git lfs install")
    .add_local_dir(
        "/Users/percykeith/dev/halo-competition/haloopen-work",
        remote_path="/workspace",
        ignore=["**/__pycache__/**", "**/.git/**", "**/*.pyc", "**/.venv*/**", "**/results/**", "**/.pytest_cache/**"]
    )
)

# Volume for HF cache
hf_cache_volume = modal.Volume.from_name("hf-cache", create_if_missing=True)

# Volume for results
results_volume = modal.Volume.from_name("halo-eval-results", create_if_missing=True)


def run_eval_command(model_path: str, lora_path: str, output_name: str, unconstrained_only: bool = True):
    """Run the eval command and return (wall_time_seconds, metrics_dict, success)"""

    cmd = [
        sys.executable,
        "verifier_model/eval/score_fresh60.py",
        "--model-path", model_path,
        "--lora-path", lora_path,
        "--metrics-output", f"/results/{output_name}_metrics.json",
        "--output-dir", f"/results/{output_name}_eval_out",
    ]
    if unconstrained_only:
        cmd.append("--unconstrained-only")

    print(f"Running command: {' '.join(cmd)}")
    print(f"Working directory: /workspace")

    start_time = time.time()
    result = subprocess.run(
        cmd,
        cwd="/workspace",
        capture_output=True,
        text=True,
        timeout=1800,  # 30 min timeout
    )
    wall_time = time.time() - start_time

    print(f"Return code: {result.returncode}")
    print(f"Wall time: {wall_time:.1f} seconds ({wall_time/60:.1f} minutes)")
    print(f"STDOUT:\n{result.stdout}")
    if result.stderr:
        print(f"STDERR:\n{result.stderr}")

    success = result.returncode == 0
    metrics = None

    if success:
        metrics_path = Path(f"/results/{output_name}_metrics.json")
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
            print(f"Metrics loaded: {json.dumps(metrics, indent=2)}")
        else:
            print(f"WARNING: Metrics file not found at {metrics_path}")

    return wall_time, metrics, success, result.stdout, result.stderr


@app.function(
    image=base_image,
    gpu="H200:2",
    volumes={
        "/root/.cache/huggingface": hf_cache_volume,
        "/results": results_volume,
    },
    timeout=3600,  # 1 hour
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_base_model_eval():
    """Run evaluation on base model (no LoRA) - unconstrained only"""
    return run_eval_command(
        model_path="google/gemma-4-26B-A4B-it",
        lora_path="",  # Empty string for no LoRA
        output_name="base_model_unconstrained",
        unconstrained_only=True
    )


@app.function(
    image=base_image,
    gpu="H200:2",
    volumes={
        "/root/.cache/huggingface": hf_cache_volume,
        "/results": results_volume,
    },
    timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_seed0_adapter_eval():
    """Run evaluation on seed-0 LoRA adapter - unconstrained only"""
    return run_eval_command(
        model_path="google/gemma-4-26B-A4B-it",
        lora_path="Percykeith123/gemma4-stage-b-v3-lora-2",
        output_name="seed0_adapter_unconstrained",
        unconstrained_only=True
    )


@app.local_entrypoint()
def main():
    print("=" * 60)
    print("Halo Competition A992 - Seed-0 Score Check (unconstrained only)")
    print("=" * 60)

    # Run base model evaluation
    print("\n>>> Running BASE MODEL evaluation (unconstrained only)...")
    base_time, base_metrics, base_success, base_stdout, base_stderr = run_base_model_eval.remote()

    print(f"\nBase model: {'SUCCESS' if base_success else 'FAILED'}")
    print(f"Wall time: {base_time:.1f}s ({base_time/60:.1f} min)")

    # Run seed-0 adapter evaluation
    print("\n>>> Running SEED-0 ADAPTER evaluation (unconstrained only)...")
    seed0_time, seed0_metrics, seed0_success, seed0_stdout, seed0_stderr = run_seed0_adapter_eval.remote()

    print(f"\nSeed-0 adapter: {'SUCCESS' if seed0_success else 'FAILED'}")
    print(f"Wall time: {seed0_time:.1f}s ({seed0_time/60:.1f} min)")

    # Verify seed-0 score matches expected (0.9581 macro F1, 54/60 full-strict valid)
    print("\n" + "=" * 60)
    print("SCORE VERIFICATION")
    print("=" * 60)

    if seed0_success and seed0_metrics:
        decision_f1 = seed0_metrics.get("decision_level", {}).get("macro_f1", 0)
        strict_valid = seed0_metrics.get("full_strict", {}).get("valid_count", 0)
        strict_total = seed0_metrics.get("full_strict", {}).get("total", 60)

        print(f"Expected: macro_f1=0.9581, full_strict_valid=54/60")
        print(f"Actual:   macro_f1={decision_f1:.4f}, full_strict_valid={strict_valid}/{strict_total}")

        f1_match = abs(decision_f1 - 0.9581) < 0.001
        valid_match = strict_valid == 54

        print(f"F1 match: {f1_match}")
        print(f"Valid count match: {valid_match}")
        print(f"OVERALL MATCH: {f1_match and valid_match}")

        if not (f1_match and valid_match):
            print("FINDING: Score does not match expected values!")
    else:
        print("Seed-0 evaluation failed or no metrics produced")

    # Summary
    print("\n" + "=" * 60)
    print("TIMING SUMMARY")
    print("=" * 60)
    print(f"Base model (unconstrained):     {base_time/60:.2f} min")
    print(f"Seed-0 adapter (unconstrained): {seed0_time/60:.2f} min")
    print(f"Total (2 runs):                 {(base_time + seed0_time)/60:.2f} min")

    return {
        "base_time_sec": base_time,
        "seed0_time_sec": seed0_time,
        "base_success": base_success,
        "seed0_success": seed0_success,
        "base_metrics": base_metrics,
        "seed0_metrics": seed0_metrics,
    }


@app.local_entrypoint()
def seed0():
    """A992b: seed-0 adapter only (unconstrained), prints metrics and wall time."""
    import json
    t, metrics, ok, out, err = run_seed0_adapter_eval.remote()
    print(f"SEED0 {'SUCCESS' if ok else 'FAILED'} wall={t/60:.2f} min")
    print("METRICS", json.dumps(metrics, indent=1) if metrics else None)
    if not ok:
        print("STDERR_TAIL", (err or "")[-3000:])
