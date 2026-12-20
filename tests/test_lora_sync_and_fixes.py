# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only unit tests for FSDP-to-vLLM LoRA sync, FileLogger resume, and watchdog guards."""

import json
import re
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_normalize_lora_weight_key():
    """Load FSDPVLLMShardingManager._normalize_lora_weight_key without requiring GPU/vLLM."""
    src = (REPO_ROOT / "verl/workers/sharding_manager/fsdp_vllm.py").read_text(encoding="utf-8")
    start = src.index("    @staticmethod\n    def _normalize_lora_weight_key")
    end = src.index("\n    def _collect_lora_weights")
    snippet = textwrap.dedent(src[start:end])
    ns: dict = {"re": re}
    exec(snippet, ns)
    return ns["_normalize_lora_weight_key"]


def _load_file_logger():
    """Load FileLogger directly from verl/utils/logger/logger.py without heavy training deps."""
    stub_py = types.ModuleType("verl.utils.py_functional")
    stub_py.convert_dict_to_str = lambda d: str(d)
    stub_py.flatten_dict = lambda d: d
    stub_py.is_package_available = lambda name: False
    stub_py.unflatten_dict = lambda d: d

    stub_gen = types.ModuleType("verl.utils.logger.gen_logger")
    stub_gen.AggregateGenerationsLogger = object

    stub_verl = types.ModuleType("verl")
    stub_verl.__path__ = [str(REPO_ROOT / "verl")]
    stub_utils = types.ModuleType("verl.utils")
    stub_utils.__path__ = [str(REPO_ROOT / "verl/utils")]
    stub_pkg = types.ModuleType("verl.utils.logger")
    stub_pkg.__path__ = [str(REPO_ROOT / "verl/utils/logger")]

    src = (REPO_ROOT / "verl/utils/logger/logger.py").read_text(encoding="utf-8")
    ns: dict = {
        "__name__": "verl.utils.logger.logger",
        "__package__": "verl.utils.logger",
    }
    with mock.patch.dict(
        sys.modules,
        {
            "torch": types.ModuleType("torch"),
            "verl": stub_verl,
            "verl.utils": stub_utils,
            "verl.utils.logger": stub_pkg,
            "verl.utils.py_functional": stub_py,
            "verl.utils.logger.gen_logger": stub_gen,
        },
    ):
        exec(compile(src, "logger.py", "exec"), ns)
    return ns["FileLogger"]


class TestLoraSyncAndFixes(unittest.TestCase):
    def test_normalize_lora_weight_key_no_double_prefix_or_adapter_segment(self):
        fn = _load_normalize_lora_weight_key()
        expected = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"
        cases = [
            (
                "_fsdp_wrapped_module.base_model.model.model.language_model.layers.0",
                "self_attn.q_proj.lora_A.weight",
                expected,
            ),
            (
                "base_model.model.model.language_model.layers.0",
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                expected,
            ),
            (
                "_fsdp_wrapped_module.base_model.model._fsdp_wrapped_module.model.language_model.layers.0",
                "_fsdp_wrapped_module.base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                expected,
            ),
            (
                "model.language_model.layers.0",
                "model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                expected,
            ),
            (
                "",
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                expected,
            ),
            (
                "base_model.model.model.language_model.layers.0",
                "self_attn.q_proj.lora_A.weight",
                expected,
            ),
            (
                "_fsdp_wrapped_module.base_model.model.model.language_model.layers.0",
                "self_attn.q_proj.lora_A.default.weight",
                expected,
            ),
            (
                "model.language_model.layers.0",
                "_fsdp_wrapped_module.self_attn.q_proj.lora_A.default.weight",
                expected,
            ),
        ]
        for mod_name, lora_name, exp in cases:
            got = fn(mod_name, lora_name)
            self.assertEqual(got, exp, f"Failed for ({mod_name!r}, {lora_name!r})")
            self.assertEqual(got.count("base_model.model."), 1)
            self.assertEqual(got.count("layers.0"), 1)
            self.assertNotIn("_fsdp_wrapped_module", got)

    def test_file_logger_preserves_logs_on_resume_and_truncates_on_fresh(self):
        FileLogger = _load_file_logger()
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "experiment_log.jsonl"
            gen_file = Path(tmp) / "generations.log"
            tracker_file = Path(tmp) / "checkpoint_tracker.json"
            existing_line = json.dumps({"step": 1, "actor": {"pg_loss": 0.1}}) + "\n"

            log_file.write_text(existing_line, encoding="utf-8")
            gen_file.write_text("old gen\n", encoding="utf-8")
            tracker_file.write_text('{"last_global_step": 1}', encoding="utf-8")
            fl = FileLogger({"trainer": {"save_checkpoint_path": tmp, "find_last_checkpoint": True}})
            fl.log({"actor/pg_loss": 0.2}, step=2)
            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["step"], 1)
            self.assertEqual(json.loads(lines[1])["step"], 2)
            self.assertEqual(gen_file.read_text(encoding="utf-8"), "old gen\n")

            FileLogger({"trainer": {"save_checkpoint_path": tmp, "find_last_checkpoint": False}})
            self.assertEqual(log_file.read_text(encoding="utf-8"), "")
            self.assertEqual(gen_file.read_text(encoding="utf-8"), "")

    def test_static_guards_present_in_source(self):
        rollout_src = (REPO_ROOT / "verl/workers/rollout/vllm_rollout_spmd.py").read_text(encoding="utf-8")
        self.assertIn("lora_int_ids = sorted(self.inference_engine.llm_engine.list_loras())", rollout_src)
        self.assertIn("lora_int_id = lora_int_ids[-1]", rollout_src)
        self.assertIn("self._lora_seen", rollout_src)

        vllm_utils_src = (REPO_ROOT / "verl/utils/vllm_utils.py").read_text(encoding="utf-8")
        self.assertIn('if not getattr(lora, "loras", None):', vllm_utils_src)
        self.assertIn("VLLM_ENABLE_V1_MULTIPROCESSING", vllm_utils_src)
        self.assertIn("VLLMHijack._hijacked", vllm_utils_src)

        main_src = (REPO_ROOT / "verl/trainer/main.py").read_text(encoding="utf-8")
        self.assertIn('"VLLM_ENABLE_V1_MULTIPROCESSING"', main_src)

        trainer_src = (REPO_ROOT / "verl/trainer/ray_trainer.py").read_text(encoding="utf-8")
        self.assertIn("[WATCHDOG] Online validation stayed frozen", trainer_src)
        self.assertIn("kl_abort_threshold", trainer_src)

        fsdp_vllm_src = (REPO_ROOT / "verl/workers/sharding_manager/fsdp_vllm.py").read_text(encoding="utf-8")
        self.assertIn("llm_engine.remove_lora(old_lora_id)", fsdp_vllm_src)
        self.assertIn('lora_path="/simon-stub-path"', fsdp_vllm_src)
        self.assertIn("self._lora_sync_counter += 1", fsdp_vllm_src)


if __name__ == "__main__":
    unittest.main()
