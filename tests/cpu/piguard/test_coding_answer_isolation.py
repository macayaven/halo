import json
import os
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from piguard.architect.concise_replay import collect_concise_general_replay
from piguard.architect.teacher_sft import _harvest_one_general
from piguard.architect.teacher_sft import main as harvest_teacher
from piguard.bench._isolation import IsolationUnavailable
from piguard.cli.eval_general_regression import _eval_humaneval_row, _run_python_test, _run_suite
from piguard.tasks.collect_offline_grpo_v10 import collect_general_replay_half


class CodingAnswerUnavailableTests(unittest.TestCase):
    def test_missing_sandbox_is_not_a_coding_failure_or_pass(self):
        with patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}):
            passed, detail = _run_python_test("assert 2 + 2 == 4\n")
        self.assertFalse(passed)
        self.assertTrue(detail.startswith("execution_unavailable:"), detail)

    def test_coding_suite_with_unavailable_execution_has_no_rate(self):
        row = {"task_id": "add", "entry_point": "add", "prompt": "def add(a, b):\n",
               "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n"}
        cfg = Namespace(base_url="", api_key="", model="test", temperature=0, seed=0, max_tokens=20,
                        request_timeout_s=1, test_timeout_s=2, concurrency=1)
        answer = "```python\ndef add(a, b):\n    return a + b\n```"
        with patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}), patch(
            "piguard.cli.eval_general_regression._chat_completion_text", return_value=(answer, None),
        ):
            result = _run_suite("humaneval", [row], _eval_humaneval_row, cfg, None)
        self.assertIsNone(result["pass_rate"])
        self.assertEqual(result["execution_unavailable"], 1)
        self.assertEqual(result["sample_failures"][0]["error"], "execution_unavailable")


class CodingDataGenerationOutageTests(unittest.TestCase):
    row = {"kind": "mbpp", "id": "add", "prompt": "Add two numbers.", "test_list": ["assert add(2, 3) == 5"]}
    response = {"choices": [{"message": {"content": "```python\ndef add(a, b):\n    return a + b\n```"}}]}
    endpoint = {"base_url": "", "api_key": "", "model": "synthetic-test"}

    def test_replay_preflights_before_requesting_mbpp_completions(self):
        with (
            patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}),
            patch("piguard.tasks.collect_offline_grpo_v10._no_tool_chat_completion") as controller_completion,
            patch("piguard.architect.concise_replay._no_tool_chat_completion") as architect_completion,
        ):
            with self.assertRaises(IsolationUnavailable):
                collect_general_replay_half(replay_rows=[self.row], source_tag="base", **self.endpoint)
            with self.assertRaises(IsolationUnavailable):
                collect_concise_general_replay(replay_rows=[self.row], **self.endpoint)
        controller_completion.assert_not_called()
        architect_completion.assert_not_called()

    def test_teacher_preflights_before_requesting_or_writing_samples(self):
        with TemporaryDirectory() as workdir:
            train = Path(workdir) / "train.jsonl"
            train.write_text(json.dumps({"id": "synthetic-train"}) + "\n")
            replay = Path(workdir) / "mbpp.jsonl"
            replay.write_text(json.dumps(self.row) + "\n")
            output = Path(workdir) / "output.jsonl"
            report = Path(workdir) / "report.json"
            with (
                patch.dict(os.environ, {
                    "PIGUARD_SANDBOX_IMAGE": "", "NEBIUS_BASE_URL": "http://example.invalid",
                    "NEBIUS_API_KEY": "synthetic-test-only",
                }),
                patch("piguard.architect.teacher_sft._post_chat") as teacher_completion,
                self.assertRaises(IsolationUnavailable),
            ):
                harvest_teacher([
                    "--train-tasks", str(train), "--replay-tasks", str(replay),
                    "--output", str(output), "--report", str(report),
                ])
            teacher_completion.assert_not_called()
            self.assertFalse(output.exists())
            self.assertFalse(report.exists())

    def test_controller_replay_does_not_assign_a_zero_reward_on_outage(self):
        with (
            patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}),
            patch("piguard.tasks.collect_offline_grpo_v10.require_coding_sandbox", create=True),
            patch("piguard.tasks.collect_offline_grpo_v10._no_tool_chat_completion", return_value=self.response),
            self.assertRaises(IsolationUnavailable),
        ):
            collect_general_replay_half(
                replay_rows=[self.row], source_tag="base", samples_per_prompt=1, concurrency=1, **self.endpoint,
            )

    def test_architect_concise_replay_does_not_drop_the_group_on_outage(self):
        with (
            patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}),
            patch("piguard.architect.concise_replay.require_coding_sandbox", create=True),
            patch("piguard.architect.concise_replay._no_tool_chat_completion", return_value=self.response),
            patch("piguard.architect.concise_replay.build_synthetic_format_prompts", return_value=[]),
            self.assertRaises(IsolationUnavailable),
        ):
            collect_concise_general_replay(
                replay_rows=[self.row], samples_per_prompt=1, concurrency=1, **self.endpoint,
            )

    def test_architect_teacher_harvest_does_not_filter_an_answer_on_outage(self):
        with (
            patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}),
            patch("piguard.architect.teacher_sft._post_chat", return_value=self.response),
            self.assertRaises(IsolationUnavailable),
        ):
            _harvest_one_general(self.row, seed=42, **self.endpoint)


@unittest.skipUnless(os.environ.get("PIGUARD_SANDBOX_IMAGE"), "requires a configured local sandbox image")
class CodingAnswerRuntimeTests(unittest.TestCase):
    def test_coding_answer_has_isolated_identity_network_storage_and_environment(self):
        source = """import os
import resource
from pathlib import Path

assert os.geteuid() == 65532 and os.getegid() == 65532
assert os.getpid() > 1
assert Path('/proc/1/comm').read_text().strip() == 'timeout'
assert set(os.listdir('/sys/class/net')) == {'lo'}
assert set(os.environ) == {'HOME', 'LANG', 'PATH'}
assert os.statvfs('/').f_flag & os.ST_RDONLY
assert Path('/sys/fs/cgroup/memory.max').read_text().strip() == '134217728'
assert Path('/sys/fs/cgroup/pids.max').read_text().strip() == '16'
assert Path('/sys/fs/cgroup/memory.swap.max').read_text().strip() == '0'
assert Path('/sys/fs/cgroup/cpu.max').read_text().strip() == '100000 100000'
assert 1 <= resource.getrlimit(resource.RLIMIT_CPU)[0] <= 5
status = Path('/proc/self/status').read_text()
assert 'CapEff:\\t0000000000000000' in status
assert 'NoNewPrivs:\\t1' in status
assert 'Seccomp:\\t2' in status
file = Path('/tmp/benign-check')
assert not file.exists()
file.write_text('disposable')
assert file.read_text() == 'disposable'
"""
        with patch.dict(os.environ, {"PIGUARD_SYNTHETIC_PROBE": "synthetic-only"}):
            self.assertEqual(_run_python_test(source), (True, ""))
            self.assertEqual(_run_python_test(source), (True, ""))

    def test_ordinary_assertion_failure_stays_a_coding_failure(self):
        passed, detail = _run_python_test("assert 2 + 2 == 5\n")
        self.assertFalse(passed)
        self.assertNotIn("execution_unavailable", detail)

    def test_large_stdout_hits_the_guest_output_bound(self):
        passed, detail = _run_python_test("print('x' * 70000)\n")
        self.assertFalse(passed)
        self.assertIn("output limit", detail)

    def test_wall_timeout_remains_distinct_from_unavailable(self):
        passed, detail = _run_python_test("import time\ntime.sleep(3)\n", timeout_s=1)
        self.assertFalse(passed)
        self.assertIn("timeout", detail)
