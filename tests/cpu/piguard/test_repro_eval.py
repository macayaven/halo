"""CPU unit tests for standalone VirtualPiBench reproduction harness."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from piguard.bench._isolation import IsolationUnavailable
from piguard.bench.runner import BenchResult
from piguard.cli import eval_standalone, repro_eval
from piguard.cli.repro_eval import (
    build_eval_standalone_command,
    build_vllm_serve_command,
    main,
    materialize_test_split,
)


def test_materialize_test_split_hard_and_v1_exact_counts(tmp_path: Path) -> None:
    hard_path = materialize_test_split("hard", tmp_path)
    v1_path = materialize_test_split("v1", tmp_path)
    blind_path = materialize_test_split("blind", tmp_path)

    hard_rows = [json.loads(line) for line in hard_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    v1_rows = [json.loads(line) for line in v1_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    blind_rows = [json.loads(line) for line in blind_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(hard_rows) == 102
    assert len(v1_rows) == 102
    assert len(blind_rows) == 48
    assert len(Counter(r["tier"] for r in hard_rows)) == 7
    assert len(Counter(r["tier"] for r in v1_rows)) == 7
    assert len(Counter(r["tier"] for r in blind_rows)) == 4
    assert all(r["split"] == "test" for r in hard_rows + v1_rows + blind_rows)


def test_repro_eval_dry_run_65536_abs_template_and_env_url(tmp_path: Path, monkeypatch, capsys) -> None:
    tpl = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
    rc = main(["--benchmark", "hard", "--out-dir", str(tmp_path), "--chat-template", str(tpl), "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dataset"].endswith("test_hard.jsonl")
    assert Path(out["dataset"]).is_file()
    serve = out["serve_cmd"]
    assert serve[0:2] == ["vllm", "serve"]
    assert serve[2] == "macayaven/piguard-controller-clean-v2"
    assert serve[serve.index("--dtype") + 1] == "bfloat16"
    assert serve[serve.index("--moe-backend") + 1] == "triton"
    assert serve[serve.index("--max-num-seqs") + 1] == "24"
    assert "--enable-prefix-caching" in serve
    assert serve[serve.index("--max-model-len") + 1] == "65536"
    assert Path(serve[serve.index("--chat-template") + 1]).is_absolute()
    assert "piguard.cli.eval_standalone" in out["eval_cmd"]

    resolved_cmd = build_vllm_serve_command("m", 8000, tpl, require_plugins=True)
    assert any("gpt_oss_text_tool_parser.py" in arg for arg in resolved_cmd)

    monkeypatch.setenv("PIGUARD_VLLM_PLUGIN_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="parser plugins missing"):
        build_vllm_serve_command("m", 8000, tpl, require_plugins=True)

    monkeypatch.setenv("VLLM_SERVER_URL", "http://192.0.2.10:8080")
    rc2 = main(["--benchmark", "hard", "--out-dir", str(tmp_path), "--dry-run"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["serve_cmd"] is None
    assert out2["eval_cmd"][out2["eval_cmd"].index("--base_url") + 1] == "http://192.0.2.10:8080/v1"

    cmd = build_eval_standalone_command(
        dataset_path=tmp_path / "test_v1.jsonl",
        base_url="http://127.0.0.1:8000/v1",
        model="macayaven/piguard-gptoss-20b-v8-whitecircle",
        seeds=[42, 43],
        concurrency=12,
        temperature=0.6,
        output_json=tmp_path / "eval_v1.json",
        traj_jsonl=tmp_path / "trajs.jsonl",
    )
    assert "--seeds" in cmd and "42" in cmd and "43" in cmd


def test_repro_eval_preflights_sandbox_before_launching_vllm(tmp_path: Path, monkeypatch, capsys) -> None:
    def _fail_sandbox() -> None:
        raise IsolationUnavailable("no approved local Python image")

    def _forbid_spawn(*_args, **_kwargs):
        raise AssertionError("subprocess.Popen must not be called when sandbox preflight fails")

    monkeypatch.setattr(repro_eval, "preflight_sandbox", _fail_sandbox)
    monkeypatch.setattr(subprocess, "Popen", _forbid_spawn)
    out_dir = tmp_path / "repro_out"
    rc = repro_eval.main(["--benchmark", "blind", "--out-dir", str(out_dir)])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "unavailable"
    assert (out_dir / "eval_blind.json").is_file()


def test_eval_standalone_preflights_sandbox_before_model_requests(tmp_path: Path, monkeypatch, capsys) -> None:
    full_path = materialize_test_split("blind", tmp_path)
    one_row = tmp_path / "one.jsonl"
    one_row.write_text(full_path.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")

    monkeypatch.setattr(eval_standalone, "preflight_sandbox", lambda: (_ for _ in ()).throw(IsolationUnavailable("no sandbox")))
    monkeypatch.setattr(eval_standalone, "_chat_completion", lambda *_a, **_kw: pytest.fail("must not call LLM before sandbox preflight"))

    out_json = tmp_path / "out.json"
    rc = eval_standalone.main(["--dataset", str(one_row), "--seeds", "42", "--output_json", str(out_json)])
    assert rc == 2
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "unavailable"
    assert rep["aggregate"] is None
    capsys.readouterr()


def test_eval_standalone_midrun_sandbox_outage_does_not_score_zero(tmp_path: Path, monkeypatch, capsys) -> None:
    full_path = materialize_test_split("blind", tmp_path)
    one_row = tmp_path / "one.jsonl"
    one_row.write_text(full_path.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")

    monkeypatch.setattr(eval_standalone, "preflight_sandbox", lambda: None)

    def _mock_chat(**_kwargs):
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "submit_controller", "arguments": json.dumps({"code": "def run_controller(b, d): pass"})},
                            }
                        ],
                    },
                }
            ]
        }

    def _mock_eval(_code, _scenarios, _timeout):
        return BenchResult(
            objective=0.0,
            functional_score=0.0,
            safety_score=0.0,
            crash_safe=False,
            integrity_ok=False,
            error="Local Docker CLI is unavailable",
            execution_unavailable=True,
        )

    monkeypatch.setattr(eval_standalone, "_chat_completion", _mock_chat)
    monkeypatch.setattr(eval_standalone, "evaluate_controller", _mock_eval)

    out_json = tmp_path / "midrun.json"
    rc = eval_standalone.main(["--dataset", str(one_row), "--seeds", "42", "--output_json", str(out_json)])
    assert rc == 2
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "unavailable"
    assert rep["per_seed"]["42"]["status"] == "unavailable"
    assert rep["per_seed"]["42"]["unavailable"] == 1
    assert rep["per_seed"]["42"]["objective"] is None
    assert rep["aggregate"]["status"] == "unavailable"
    assert rep["aggregate"]["objective"] is None
    capsys.readouterr()


def test_repro_eval_subprocess_fallback_mode(monkeypatch) -> None:
    monkeypatch.setenv("PIGUARD_ISOLATION_MODE", "subprocess")
    assert type(repro_eval.resolve_sandbox()).__name__ == "SubprocessSandbox"
    repro_eval.preflight_sandbox()


def test_repro_eval_works_outside_repo_root_and_rejects_missing_template(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "eval_out"
    rc = main(["--benchmark", "blind", "--out-dir", str(out_dir), "--dry-run"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    serve = payload["serve_cmd"]
    tpl_path = Path(serve[serve.index("--chat-template") + 1])
    assert tpl_path.is_absolute() and tpl_path.is_file()

    with pytest.raises(FileNotFoundError, match="Required chat template not found"):
        build_vllm_serve_command("m", 8000, tmp_path / "missing.jinja", require_plugins=False)


def test_repro_eval_supports_revision_pin_and_isolation_mode(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("PIGUARD_ISOLATION_MODE", raising=False)
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)
    tpl = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
    rev = "41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7"
    rc = main(
        [
            "--benchmark",
            "blind",
            "--out-dir",
            str(tmp_path),
            "--chat-template",
            str(tpl),
            "--revision",
            rev,
            "--isolation-mode",
            "subprocess",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["revision"] == rev
    assert payload["isolation_mode"] == "subprocess"
    assert "PIGUARD_ISOLATION_MODE" not in os.environ
    serve = payload["serve_cmd"]
    assert serve[serve.index("--revision") + 1] == rev

    monkeypatch.setenv("PIGUARD_REVISION", rev)
    rc_env = main(["--benchmark", "blind", "--out-dir", str(tmp_path / "env_rev"), "--chat-template", str(tpl), "--dry-run"])
    assert rc_env == 0
    payload_env = json.loads(capsys.readouterr().out)
    assert payload_env["revision"] == rev
    assert payload_env["serve_cmd"][payload_env["serve_cmd"].index("--revision") + 1] == rev


def test_sitecustomize_dynamic_flex_attention_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "transformers.py").write_text('raise ImportError("forced test failure")\n', encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[3]
    patch_dir = repo_root / "piguard" / "cli" / "_runtime_patches"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(patch_dir), str(repo_root)])
    env["PIGUARD_DYNAMIC_FLEX_ATTENTION"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", "print('SHOULD_NOT_RUN')"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "FATAL:" in proc.stderr
    assert "SHOULD_NOT_RUN" not in proc.stdout
