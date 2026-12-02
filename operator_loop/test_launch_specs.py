"""CPU-only regression checks for the A774 launch specs; the hf shim only records argv."""

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parent
LAUNCH = ROOT / "launch" / "hf_jobs_smoke.sh"
GEMMA = "google/gemma-4-26B-A4B-it"
QWEN = "Qwen/Qwen3-4B-Instruct-2507"


class LaunchSpecs(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        hf = Path(scratch.name) / "hf"
        self.hf = hf
        hf.write_text(
            "#!/usr/bin/env python3\nimport json, sys\n"
            'assert "--dry-run" in sys.argv and "--detach" not in sys.argv\n'
            "print(json.dumps(sys.argv[1:]))\n"
        )
        hf.chmod(0o700)
        self.env = {"PATH": f"{scratch.name}:{os.environ['PATH']}", "LC_ALL": "C"}

    def test_launchers_guard_array_expansions_for_bash_3_2(self):
        # Bash 3.2 with nounset treats an empty array as unset.
        guarded = re.compile(r'\$\{(\w+)\[@\]\+"\$\{\1\[@\]\}"\}')
        unguarded = re.compile(r"\$\{\w+\[@\]\}")
        for script in (LAUNCH, ROOT / "launch" / "baseten_smoke.sh"):
            with self.subTest(script=script.name):
                code = guarded.sub("", script.read_text())
                self.assertEqual(sorted(set(unguarded.findall(code))), [], "Unguarded arrays under Bash 3.2 nounset")

    def run_launcher(self, *args, env=None):
        return subprocess.run(
            ["bash", LAUNCH, *args], env=self.env | (env or {}), text=True, capture_output=True, check=False
        )

    def preview(self, role):
        result = self.run_launcher(role)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        args = json.loads(result.stdout)
        self.assertEqual(args[:2], ["jobs", "run"])
        self.assertIn("--dry-run", args)
        self.assertFalse({"--detach", "--expose", "--expose-public", "--secrets"}.intersection(args))
        return args

    def trainer(self, args, ranks, method):
        command = args[args.index("--") + 1 :]
        self.assertEqual(command[:2], ["bash", "-c"])
        subprocess.run(["bash", "-n", "-c", command[2]], check=True)
        self.assertEqual(command[4:6], [method, str(ranks)])
        return YAML(typ="safe").load(command[7])

    def test_sft_uses_two_trainer_gpus_without_vllm(self):
        args = self.preview("gemma-sft")
        self.assertIn("h200x2", args)
        self.assertNotIn("--network-group", args)
        config = self.trainer(args, 2, "sft")
        self.assertEqual(config["model_name_or_path"], GEMMA)
        self.assertEqual(config["expert_parallel_size"], 2)
        self.assertTrue(config["use_peft"])
        self.assertNotIn("peft_config", config)
        self.assertIn("--max_steps=10", args)
        self.assertIn("--save_strategy=no", args)

    def test_gemma_grpo_uses_one_server_and_two_ep2_trainers(self):
        self.check_grpo("gemma", GEMMA, "h200x2", 2)

    def test_qwen_wiring_smoke_uses_one_server_and_one_trainer(self):
        config = self.check_grpo("qwen", QWEN, "h200", 1)
        self.assertEqual(config["max_steps"], 3)
        self.assertEqual(config["save_strategy"], "no")
        self.assertFalse(config["push_to_hub"])

    def check_grpo(self, model, model_id, flavor, ranks):
        server, trainer = (self.preview(f"{model}-{role}") for role in ("server", "trainer"))
        self.assertEqual(server[server.index("--flavor") + 1], "h200")
        self.assertEqual(trainer[trainer.index("--flavor") + 1], flavor)
        self.assertEqual(server[server.index("--network-group") + 1], trainer[trainer.index("--network-group") + 1])
        self.assertEqual(server[server.index("--network-alias") + 1], "vllm")
        self.assertEqual(server[server.index("--") + 1 :][:3], ["vllm", "serve", model_id])
        self.assertEqual(server[server.index("--tensor-parallel-size") + 1], "1")
        self.assertIn('{"backend":"nccl"}', server)
        self.assertIn("NCCL_NET=Socket", server)
        self.assertIn("NCCL_NET=Socket", trainer)
        self.assertIn("${HF_NETWORK_GROUP_PREFIX:?}vllm", trainer[trainer.index("--") + 3])
        config = self.trainer(trainer, ranks, "grpo/online")
        self.assertEqual(config["model_name_or_path"], model_id)
        self.assertEqual(config.get("expert_parallel_size", 1), ranks)
        self.assertTrue(config["use_peft"])
        self.assertEqual(config["vllm_mode"], "server")
        self.assertIn("whitecircle", {term["source"] for term in config["rewards"]})
        batch = config["per_device_train_batch_size"] * ranks * config["gradient_accumulation_steps"]
        self.assertEqual(batch % config["num_generations"], 0)
        return config

    def test_invalid_or_unapproved_submission_does_not_reach_hf(self):
        for args in (("missing",), ("qwen-server", "--typo"), ("qwen-trainer", "--submit")):
            with self.subTest(args=args):
                result = self.run_launcher(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("AssertionError", result.stderr)  # The hf shim rejects any non-preview invocations.
                self.assertEqual(result.stdout, "")

    def test_model_override_refuses_non_hub_ids(self):
        for model in (
            "owner/model\nFIXTURE_VALUE",
            "owner/model.git",
            "owner/model..v2",
            "owner/model--v2",
            "owner/model-",
            "owner/" + "m" * 97,
        ):
            with self.subTest(model=model):
                result = self.run_launcher("gemma-trainer", env={"GEMMA_MODEL": model})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Hub model ID", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_hf_cli_resolves_exact_yaml_without_auth(self):
        self.hf.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "from unittest.mock import patch\n"
            "from huggingface_hub import HfApi\n"
            "from huggingface_hub.cli.hf import main\n"
            "assert '--dry-run' in sys.argv and '--detach' not in sys.argv\n"
            "assert os.environ['HF_HUB_OFFLINE'] == '1'\n"
            "assert not set(os.environ) & {'HF_TOKEN', 'HF_TOKEN_PATH', 'HF_OIDC_RESOURCE', 'WHITECIRCLE_API_KEY'}\n"
            "assert not list(Path(os.environ['HF_HOME']).iterdir())\n"
            "with patch.object(HfApi, 'run_job', side_effect=AssertionError('submission attempted')), "
            "patch('huggingface_hub.cli.jobs._print_job_summary', side_effect=lambda spec, **kw: print(json.dumps(spec))):\n"
            "    main()\n"
        )
        for role, name in (
            ("gemma-sft", "sft-gemma4-operator"),
            ("gemma-trainer", "grpo-gemma4-operator-wc"),
            ("qwen-trainer", "grpo-qwen3-4b-wc-smoke"),
        ):
            with self.subTest(role=role):
                result = self.run_launcher(
                    role,
                    env={
                        "HF_TOKEN": "fixture",
                        "HF_TOKEN_PATH": "/bogus",
                        "HF_OIDC_RESOURCE": "fixture",
                        "WHITECIRCLE_API_KEY": "fixture",
                    },
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                spec = json.loads(result.stdout)
                command = shlex.split(spec["command"])
                self.assertEqual(command[7], (ROOT / "configs" / f"{name}.yaml").read_text().rstrip("\n"))
                self.assertFalse(spec["secrets"])

    def test_baseten_legacy_path_refuses_without_invoking_a_cli(self):
        result = subprocess.run(
            ["bash", ROOT / "launch" / "baseten_smoke.sh"], env=self.env, text=True, capture_output=True, check=False
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not a verified Halo training target", result.stderr)


if __name__ == "__main__":
    unittest.main()
