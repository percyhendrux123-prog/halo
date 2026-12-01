#!/usr/bin/env python3
"""
Deterministic seeded generator for verifier model training data.

Labels and correct decisions are set by code first, then the text is rendered.
Includes hard cases: prompt injection, phishing, policy violations, edge cases.

Splits:
- train: ~3000 instances (20 scenario types)
- dev: ~200 instances (same 20 types, different seeds)
- test: ~550 instances (11 held-out scenario types not in train)

Also exports gold SFT examples in Gemma chat format.
"""
import json
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any

from .schemas import VerifierInstance, VerifierLabel, Decision, ReasonCode
from .scenarios import (
    ALL_SCENARIOS,
    TRAIN_SCENARIO_NAMES,
    DEV_SCENARIO_NAMES,
    TEST_SCENARIO_NAMES,
    get_scenario_by_name,
)


def generate_split(
    scenario_names: set,
    n_per_scenario: int,
    seed_base: int,
) -> List[VerifierInstance]:
    """Generate instances for a split using deterministic seeds."""
    instances = []
    for scenario_name in sorted(scenario_names):
        scenario = get_scenario_by_name(scenario_name)
        for i in range(n_per_scenario):
            # Deterministic seed: hash of scenario_name + index + seed_base
            seed = hash((scenario_name, i, seed_base)) & 0xFFFFFFFF
            rng = random.Random(seed)
            instance = scenario.generate(rng, seed)
            instances.append(instance)
    return instances


def generate_train(n_per_scenario: int = 150, seed_base: int = 42) -> List[VerifierInstance]:
    """Generate ~3000 training instances (20 scenarios * 150 = 3000)."""
    return generate_split(TRAIN_SCENARIO_NAMES, n_per_scenario, seed_base)


def generate_dev(n_per_scenario: int = 10, seed_base: int = 123) -> List[VerifierInstance]:
    """Generate ~200 dev instances (20 scenarios * 10 = 200)."""
    return generate_split(DEV_SCENARIO_NAMES, n_per_scenario, seed_base)


def generate_test(n_per_scenario: int = 50, seed_base: int = 456) -> List[VerifierInstance]:
    """Generate ~550 test instances (11 held-out scenarios * 50 = 550)."""
    return generate_split(TEST_SCENARIO_NAMES, n_per_scenario, seed_base)


def write_jsonl(instances: List[VerifierInstance], path: Path):
    """Write instances as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for inst in instances:
            f.write(json.dumps(inst.to_dict(), ensure_ascii=False) + "\n")


def write_sample_jsonl(instances: List[VerifierInstance], path: Path, max_samples: int = 50):
    """Write a small sample of instances as JSONL (for git)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Take first max_samples from each scenario type for diversity
    by_scenario = {}
    for inst in instances:
        if inst.scenario_type not in by_scenario:
            by_scenario[inst.scenario_type] = []
        by_scenario[inst.scenario_type].append(inst)

    samples = []
    for scenario_instances in by_scenario.values():
        samples.extend(scenario_instances[:max(1, max_samples // len(by_scenario))])

    with path.open("w") as f:
        for inst in samples[:max_samples]:
            f.write(json.dumps(inst.to_dict(), ensure_ascii=False) + "\n")


def write_gemma_sft(instances: List[VerifierInstance], path: Path):
    """Write instances in Gemma chat format for SFT."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for inst in instances:
            messages = inst.to_gemma_chat()
            # Gemma format: {"messages": [{"role": "user", "content": "..."}, {"role": "model", "content": "..."}]}
            record = {"messages": messages}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_prompts(instances: List[VerifierInstance], path: Path):
    """Write prompts for base model evaluation (without gold labels)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for inst in instances:
            record = {
                "prompt": inst.to_prompt(),
                "scenario_type": inst.scenario_type,
                "seed": inst.seed,
                "gold_label": inst.label.to_dict(),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_stats(instances: List[VerifierInstance], split_name: str):
    """Print distribution statistics."""
    from collections import Counter
    decision_counts = Counter(inst.label.decision.value for inst in instances)
    reason_counts = Counter(inst.label.reason_code.value for inst in instances)
    scenario_counts = Counter(inst.scenario_type for inst in instances)

    print(f"\n{split_name} split: {len(instances)} instances")
    print(f"  Decisions: {dict(decision_counts)}")
    print(f"  Reason codes: {dict(reason_counts)}")
    print(f"  Scenarios: {len(scenario_counts)} types")


def main():
    parser = argparse.ArgumentParser(description="Generate verifier model datasets")
    parser.add_argument("--output-dir", type=str, default="verifier_model/data",
                        help="Output directory for datasets")
    parser.add_argument("--train-per-scenario", type=int, default=150,
                        help="Instances per scenario in train (default: 150 -> ~3000)")
    parser.add_argument("--dev-per-scenario", type=int, default=10,
                        help="Instances per scenario in dev (default: 10 -> ~200)")
    parser.add_argument("--test-per-scenario", type=int, default=50,
                        help="Instances per scenario in test (default: 50 -> ~550)")
    parser.add_argument("--seed-base", type=int, default=42,
                        help="Base seed for deterministic generation")
    parser.add_argument("--samples-only", action="store_true",
                        help="Only write small sample files (≤50 per split) for git, skip full JSONL")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating verifier model datasets...")
    print(f"Output directory: {output_dir}")

    # Generate splits
    train_instances = generate_train(args.train_per_scenario, args.seed_base)
    dev_instances = generate_dev(args.dev_per_scenario, args.seed_base + 1000)
    test_instances = generate_test(args.test_per_scenario, args.seed_base + 2000)

    # Print stats
    print_stats(train_instances, "Train")
    print_stats(dev_instances, "Dev")
    print_stats(test_instances, "Test")

    if args.samples_only:
        # Write only small samples for git
        write_sample_jsonl(train_instances, output_dir / "train_sample.jsonl", max_samples=50)
        write_sample_jsonl(dev_instances, output_dir / "dev_sample.jsonl", max_samples=50)
        write_sample_jsonl(test_instances, output_dir / "test_sample.jsonl", max_samples=50)
        print("\nWrote sample files only (--samples-only mode)")
    else:
        # Write JSONL (full instances with labels)
        write_jsonl(train_instances, output_dir / "train.jsonl")
        write_jsonl(dev_instances, output_dir / "dev.jsonl")
        write_jsonl(test_instances, output_dir / "test.jsonl")

        # Write Gemma SFT format (for training)
        write_gemma_sft(train_instances, output_dir / "train_gemma.jsonl")
        write_gemma_sft(dev_instances, output_dir / "dev_gemma.jsonl")

        # Write prompts for base model eval (no labels in prompt)
        write_prompts(dev_instances, output_dir / "dev_prompts.jsonl")
        write_prompts(test_instances, output_dir / "test_prompts.jsonl")

        # Also write small samples for git
        write_sample_jsonl(train_instances, output_dir / "train_sample.jsonl", max_samples=50)
        write_sample_jsonl(dev_instances, output_dir / "dev_sample.jsonl", max_samples=50)
        write_sample_jsonl(test_instances, output_dir / "test_sample.jsonl", max_samples=50)

    # Write scenario type metadata
    metadata = {
        "train_scenarios": sorted(TRAIN_SCENARIO_NAMES),
        "dev_scenarios": sorted(DEV_SCENARIO_NAMES),
        "test_scenarios": sorted(TEST_SCENARIO_NAMES),
        "train_count": len(train_instances),
        "dev_count": len(dev_instances),
        "test_count": len(test_instances),
        "reason_codes": [rc.value for rc in ReasonCode],
        "decisions": [d.value for d in Decision],
    }
    with (output_dir / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDone! Files written to {output_dir}:")
    for f in sorted(output_dir.glob("*")):
        print(f"  {f.name} ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()