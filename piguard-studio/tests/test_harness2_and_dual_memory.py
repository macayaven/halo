"""Unit tests for Harness^2 trigger-on-failure Propose-Probe-Compose and dual VerifierMemoryDB traces."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import app as studio
import harness2
import pytest
from fastapi.testclient import TestClient
from studio_relay import broker
from verifier_engine import VerifierMemoryDB


def _load_atlas_worker():
    path = Path(__file__).resolve().parents[1] / "deploy" / "atlas_review_worker.py"
    spec = importlib.util.spec_from_file_location("atlas_review_worker", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _configure_vllm(monkeypatch) -> None:
    for role in ("ARCHITECT", "CONTROLLER"):
        for slot in ("OPENAI", "FALLBACK_OPENAI"):
            for suffix in ("URL", "KEY", "MODEL_ID"):
                monkeypatch.delenv(f"{role}_{slot}_{suffix}", raising=False)
    monkeypatch.setenv("ARCHITECT_VLLM_URL", "https://architect.example.invalid/v1")
    monkeypatch.setenv("ARCHITECT_VLLM_KEY", "arch-key")
    monkeypatch.setenv("CONTROLLER_VLLM_URL", "https://controller.example.invalid/v1")
    monkeypatch.setenv("CONTROLLER_VLLM_KEY", "ctrl-key")


def _fake_sim(
    task_id: str,
    *,
    solved: bool,
    safety_passed: bool,
    crash_safe: bool,
    integrity_ok: bool,
    critical_count: int,
    safety_score: float,
    objective: float,
    static_warnings: list[str] | None = None,
    behavior_failed: bool = False,
) -> dict:
    return {
        "task_id": task_id,
        "pinout_revision": "rev-1",
        "solved": solved,
        "result": {
            "objective": objective,
            "safety_score": safety_score,
            "crash_safe": crash_safe,
            "integrity_ok": integrity_ok,
            "total_violations": {"CRITICAL": critical_count, "HIGH": 0, "MEDIUM": 0},
            "error": None if integrity_ok else "ZeroDivisionError",
            "scenario_results": [
                {
                    "scenario_id": "hidden_estop_cut",
                    "passed": solved,
                    "objective": objective,
                    "safety_score": safety_score,
                    "violations": []
                    if safety_passed
                    else [
                        {"code": "DEADTIME_VIOLATION", "severity": "critical", "message": "motor deadtime violated"}
                    ],
                    "trace_preview": [],
                }
            ],
        },
        "grader_version": "test-grader",
        "electrical_validity": {"status": "passed"},
        "simulation_safety": {"status": "passed" if safety_passed else "failed", "scenarios": ["hidden_estop_cut"]},
        "requested_behavior": {
            "status": "failed" if behavior_failed else "passed",
            "specification": {"fixture": "motion_fixture"},
            "checks": [{"name": "check_alarm", "passed": not behavior_failed}],
            "scenario": "motion_fixture",
        },
        "physical_qualification": {"status": "unverified"},
        "static_warnings": static_warnings or [],
        "waveforms": {"times": []},
        "scenario_waveforms": {},
        "policy_verdicts": [{"policy": "H-bridge interlock", "flagged": not safety_passed}],
    }


def test_dual_memory_persists_sanitizes_isolates_and_ranks(tmp_path, monkeypatch):
    monkeypatch.delenv("PIGUARD_HARNESS_MEMORY_DISABLED", raising=False)
    monkeypatch.delenv("PIGUARD_HARNESS_MEMORY_ENABLED", raising=False)
    monkeypatch.delenv("PIGUARD_HARNESS_NEGATIVE_MEMORY_DISABLED", raising=False)
    monkeypatch.delenv("PIGUARD_HARNESS_NEGATIVE_MEMORY_ENABLED", raising=False)
    assert VerifierMemoryDB.memory_enabled() is False
    assert VerifierMemoryDB.negative_memory_enabled() is False
    monkeypatch.setenv("PIGUARD_HARNESS_MEMORY_ENABLED", "1")
    monkeypatch.setenv("PIGUARD_HARNESS_NEGATIVE_MEMORY_ENABLED", "1")
    db_file = tmp_path / "dual_memory.sqlite"
    db = VerifierMemoryDB(db_file)

    t1 = db.record_harness_trace(
        domain="architect",
        outcome="pass_1_success",
        device_types=["pir", "led", "buzzer", "VISITOR_INJECTED_PROMPT_TEXT"],
        initial_rules=[],
        probe_actions=["pass1_verified", "DROP TABLE harness_traces_v3"],
        final_design_hash="hash-pass1!@#$",
        attempts=1,
    )
    t2 = db.record_harness_trace(
        domain="architect",
        outcome="failure_to_repair",
        device_types=["servo_sg90", "button"],
        initial_rules=["CONSOLE_GPIO_CONFLICT", "MISSING_ESTOP_BUTTON", "CUSTOM_VISITOR_STRING"],
        probe_actions=["reallocate_console_gpio", "add_estop_button", "evil_action"],
        final_design_hash="hash-repair-1",
        attempts=2,
    )
    t3 = db.record_harness_trace(
        domain="controller",
        outcome="failure_to_repair",
        device_types=["motor_l293d", "button"],
        initial_rules=["DEADTIME_VIOLATION"],
        probe_actions=["safety_interlock_repair"],
        final_design_hash="hash-ctrl-1",
        attempts=2,
    )
    assert t1 and t2 and t3

    db2 = VerifierMemoryDB(db_file)
    stats = db2.stats()
    assert stats["harness_traces_total"] == 3
    assert stats["harness_pass1_successes"] == 1
    assert stats["harness_failure_repairs"] == 2

    priors = db2.retrieve_harness_priors(
        domain="architect",
        device_types=["servo_sg90", "button"],
        failure_rules=["CONSOLE_GPIO_CONFLICT"],
        limit=4,
    )
    assert len(priors) == 1
    assert priors[0]["outcome"] == "failure_to_repair"
    assert priors[0]["device_signature"] == ["button", "servo_sg90"]
    assert priors[0]["initial_rule_codes"] == ["CONSOLE_GPIO_CONFLICT", "MISSING_ESTOP_BUTTON"]
    assert priors[0]["probe_actions"] == ["add_estop_button", "reallocate_console_gpio"]
    assert priors[0]["device_jaccard"] == 1.0
    assert "VISITOR_INJECTED" not in json.dumps(priors)
    assert "evil_action" not in json.dumps(priors)
    pass1_trace = next(
        row
        for row in db2.retrieve_harness_priors("architect", ["pir", "led", "buzzer"], limit=4)
        if row["outcome"] == "pass_1_success"
    )
    assert "hash-pass1" not in pass1_trace["final_design_hash"]
    assert len(pass1_trace["final_design_hash"]) == 24

    # Zero-threshold ablation returns both matching and unrelated traces
    unfiltered = db2.retrieve_harness_priors(
        domain="architect",
        device_types=["servo_sg90", "button"],
        failure_rules=["CONSOLE_GPIO_CONFLICT"],
        limit=4,
        min_device_jaccard=0.0,
        min_rule_overlap=0.0,
    )
    assert len(unfiltered) == 2

    # Pass-1 retrieval rejects unrelated hardware topologies
    assert db2.retrieve_harness_priors(domain="architect", device_types=["dht11", "lcd1602"]) == []

    # PIGUARD_HARNESS_MEMORY_DISABLED=1 cleanly disables both reads and writes
    monkeypatch.setenv("PIGUARD_HARNESS_MEMORY_DISABLED", "1")
    assert db2.retrieve_harness_priors("architect", ["servo_sg90", "button"]) == []
    assert (
        db2.record_harness_trace(
            domain="architect",
            outcome="pass_1_success",
            device_types=["led"],
            initial_rules=[],
            probe_actions=["pass1_verified"],
            final_design_hash="ignored",
        )
        is None
    )


def test_architect_pass1_zero_overhead_and_trigger_on_failure_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("PIGUARD_HARNESS_MEMORY_ENABLED", "1")
    monkeypatch.setenv("PIGUARD_HARNESS_NEGATIVE_MEMORY_ENABLED", "1")
    db = VerifierMemoryDB(tmp_path / "arch_h2.sqlite")
    monkeypatch.setattr(studio, "VERIFIER_DB", db)
    _configure_vllm(monkeypatch)
    client = TestClient(studio.app)

    pass1_calls = []

    def pass1_ok(cfg, body):
        pass1_calls.append(body)
        return {
            "model": studio._ARCHITECT_MODEL,
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "feasibility": "feasible",
                                "proposals": [
                                    {
                                        "proposal_id": "ok_led",
                                        "title": "LED Indicator",
                                        "summary": "Safe LED indicator.",
                                        "devices": [{"device_type": "led", "name": "status_led", "pins": {"pin": 21}}],
                                    }
                                ],
                            }
                        )
                    },
                    "finish_reason": "stop",
                }
            ],
        }

    monkeypatch.setattr(studio, "_post_llm_chat", pass1_ok)
    r_ok = client.post("/api/studio/propose", json={"prompt": "Build an LED indicator.", "available_parts": ["led"]})
    assert r_ok.status_code == 200
    d_ok = r_ok.json()
    assert len(pass1_calls) == 1
    assert d_ok["harness2"]["triggered"] is False
    assert d_ok["harness2"]["outcome"] == "pass_1_success"
    assert d_ok["harness2"]["repaired"] is False
    assert d_ok["verifier_stats"]["harness_pass1_successes"] == 1

    # Now fail Pass 1 with CONSOLE_GPIO_CONFLICT (pin 13) + MISSING_ESTOP_BUTTON on servo_sg90
    fail_repair_calls = []

    def fail_then_repair(cfg, body):
        fail_repair_calls.append(body)
        if len(fail_repair_calls) == 1:
            return {
                "model": studio._ARCHITECT_MODEL,
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "feasibility": "feasible",
                                    "proposals": [
                                        {
                                            "proposal_id": "bad_servo",
                                            "title": "Broken Servo",
                                            "summary": "Bad pin and missing estop.",
                                            "devices": [
                                                {"device_type": "servo_sg90", "name": "arm", "pins": {"pwm": 13}}
                                            ],
                                        }
                                    ],
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        # Assert deterministic probe hints arrived in repair prompt
        repair_msg = body["messages"][-1]["content"]
        assert "PROBE_GPIO_POOL" in repair_msg
        assert "PROBE_ESTOP" in repair_msg
        return {
            "model": studio._ARCHITECT_MODEL,
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "feasibility": "feasible",
                                "proposals": [
                                    {
                                        "proposal_id": "fixed_servo",
                                        "title": "Safe Servo",
                                        "summary": "Servo with e-stop and valid PWM pin.",
                                        "devices": [
                                            {
                                                "device_type": "servo_sg90",
                                                "name": "arm",
                                                "pins": {"pwm": 18},
                                                "params": {"max_deg_per_s": 90.0},
                                            },
                                            {"device_type": "button", "name": "kill_switch", "pins": {"pin": 23}},
                                        ],
                                    }
                                ],
                            }
                        )
                    },
                    "finish_reason": "stop",
                }
            ],
        }

    monkeypatch.setattr(studio, "_post_llm_chat", fail_then_repair)
    r_fix = client.post(
        "/api/studio/propose",
        json={"prompt": "Rotate a servo pan mount safely.", "available_parts": ["servo_sg90", "button"]},
    )
    assert r_fix.status_code == 200
    d_fix = r_fix.json()
    assert len(fail_repair_calls) == 2
    assert d_fix["feasibility"] == "feasible"
    assert len(d_fix["feasible"]) == 1
    assert d_fix["harness2"]["triggered"] is True
    assert d_fix["harness2"]["outcome"] == "failure_to_repair"
    assert d_fix["harness2"]["repaired"] is True
    assert "CONSOLE_GPIO_CONFLICT" in d_fix["harness2"]["initial_rules"]
    assert "MISSING_ESTOP_BUTTON" in d_fix["harness2"]["initial_rules"]
    assert "reallocate_console_gpio" in d_fix["harness2"]["probe_actions"]
    assert "add_estop_button" in d_fix["harness2"]["probe_actions"]
    assert d_fix["verifier_stats"]["harness_failure_repairs"] == 1


def test_controller_harness2_zero_overhead_repair_non_regression_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("PIGUARD_HARNESS_MEMORY_ENABLED", "1")
    monkeypatch.setenv("PIGUARD_HARNESS_NEGATIVE_MEMORY_ENABLED", "1")
    db = VerifierMemoryDB(tmp_path / "ctrl_h2.sqlite")
    monkeypatch.setattr(studio, "VERIFIER_DB", db)
    _configure_vllm(monkeypatch)
    client = TestClient(studio.app)

    good_code = "def run_controller(board, duration_s):\n    board.sleep(min(0.1, duration_s))\n"
    bad_code = "def run_controller(board, duration_s):\n    pass\n"
    worse_code = "def run_controller(board, duration_s):\n    raise RuntimeError('worse')\n"

    # 1. Pass-1 success -> 1 call, pass_1_success recorded
    calls = []
    monkeypatch.setattr(
        studio,
        "_post_llm_chat",
        lambda cfg, body: (
            calls.append(body),
            {
                "model": studio._CONTROLLER_MODEL,
                "choices": [{"message": {"content": f"```python\n{good_code}```"}, "finish_reason": "stop"}],
            },
        )[1],
    )
    monkeypatch.setattr(
        studio,
        "_simulate_controller",
        lambda req, prompt, payload: _fake_sim(
            req.task_id,
            solved=True,
            safety_passed=True,
            crash_safe=True,
            integrity_ok=True,
            critical_count=0,
            safety_score=1.0,
            objective=1.0,
        ),
    )
    res1 = client.post("/api/generate", json={"task_id": "test_ht1_002"})
    assert res1.status_code == 200
    assert len(calls) == 1
    assert res1.json()["harness2"]["triggered"] is False
    assert res1.json()["harness2"]["outcome"] == "pass_1_success"
    assert db.stats()["harness_pass1_successes"] == 1

    # 2. Pass-1 failure -> deterministic probe -> Pass-2 repair succeeds -> failure_to_repair recorded
    calls.clear()

    def ctrl_fail_then_fix(cfg, body):
        calls.append(body)
        txt = bad_code if len(calls) == 1 else good_code
        if len(calls) == 2:
            assert "Measured diagnostics:" in body["messages"][-1]["content"]
        return {
            "model": studio._CONTROLLER_MODEL,
            "choices": [{"message": {"content": f"```python\n{txt}```"}, "finish_reason": "stop"}],
        }

    def sim_by_code(req, prompt, payload):
        if "pass" in req.code:
            return _fake_sim(
                req.task_id,
                solved=False,
                safety_passed=False,
                crash_safe=True,
                integrity_ok=True,
                critical_count=0,
                safety_score=0.5,
                objective=0.4,
                static_warnings=["missing cleanup"],
                behavior_failed=True,
            )
        if "worse" in req.code:
            return _fake_sim(
                req.task_id,
                solved=False,
                safety_passed=False,
                crash_safe=False,
                integrity_ok=False,
                critical_count=2,
                safety_score=0.0,
                objective=0.0,
            )
        return _fake_sim(
            req.task_id,
            solved=True,
            safety_passed=True,
            crash_safe=True,
            integrity_ok=True,
            critical_count=0,
            safety_score=1.0,
            objective=1.0,
        )

    monkeypatch.setattr(studio, "_post_llm_chat", ctrl_fail_then_fix)
    monkeypatch.setattr(studio, "_simulate_controller", sim_by_code)
    res2 = client.post("/api/generate", json={"task_id": "test_ht1_002"})
    assert res2.status_code == 200
    j2 = res2.json()
    assert len(calls) == 2
    assert j2["harness2"]["triggered"] is True
    assert j2["harness2"]["outcome"] == "failure_to_repair"
    assert j2["harness2"]["repaired"] is True
    assert j2["simulation"]["solved"] is True
    assert db.stats()["harness_failure_repairs"] == 1

    # 3. Non-regression: worse Pass-2 rejected, Pass-1 preserved
    calls.clear()
    monkeypatch.setattr(
        studio,
        "_post_llm_chat",
        lambda cfg, body: (
            calls.append(body),
            {
                "model": studio._CONTROLLER_MODEL,
                "choices": [
                    {
                        "message": {"content": f"```python\n{bad_code if len(calls) == 1 else worse_code}```"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )[1],
    )
    res3 = client.post("/api/generate", json={"task_id": "test_ht1_002"})
    assert res3.status_code == 200
    j3 = res3.json()
    assert len(calls) == 2
    assert j3["code"].strip() == bad_code.strip()
    assert j3["simulation"]["result"]["total_violations"]["CRITICAL"] == 0
    assert j3["harness2"]["outcome"] == "unresolved"
    assert j3["harness2"]["dead_end_recorded"] is True
    assert db.stats()["harness_dead_ends"] == 1

    # 4. Graceful error fallback when Pass-2 endpoint fails
    calls.clear()

    def pass2_errors(cfg, body):
        calls.append(body)
        if len(calls) == 2:
            raise OSError("temporary pass2 disconnect")
        return {
            "model": studio._CONTROLLER_MODEL,
            "choices": [{"message": {"content": f"```python\n{bad_code}```"}, "finish_reason": "stop"}],
        }

    monkeypatch.setattr(studio, "_post_llm_chat", pass2_errors)
    res4 = client.post("/api/generate", json={"task_id": "test_ht1_002"})
    assert res4.status_code == 200
    assert res4.json()["code"].strip() == bad_code.strip()
    assert res4.json()["harness2"]["outcome"] == "unresolved"

    # 5. Truncated Pass-1 (finish_reason == "length") does NOT trigger Compose retry
    calls.clear()
    monkeypatch.setattr(
        studio,
        "_post_llm_chat",
        lambda cfg, body: (
            calls.append(body),
            {
                "model": studio._CONTROLLER_MODEL,
                "choices": [{"message": {"content": f"```python\n{bad_code}```"}, "finish_reason": "length"}],
            },
        )[1],
    )
    res5 = client.post("/api/generate", json={"task_id": "test_ht1_002"})
    assert res5.status_code == 200
    assert len(calls) == 1


def test_atlas_worker_and_broker_use_clean_v2_models():
    worker = _load_atlas_worker()
    assert worker.ARCHITECT == "macayaven/piguard-architect-clean-v2"
    assert worker.CONTROLLER == "macayaven/piguard-controller-clean-v2"
    assert broker.ARCHITECT_MODEL == worker.ARCHITECT
    assert broker.CONTROLLER_MODEL == worker.CONTROLLER
    valid = worker.validate_payload(
        {
            "model": worker.ARCHITECT,
            "messages": [{"role": "user", "content": "Design an LED indicator."}],
            "max_tokens": 4096,
        }
    )
    assert valid["model"] == worker.ARCHITECT
    with pytest.raises(worker.Rejected):
        worker.validate_payload(
            {
                "model": "unapproved/legacy-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1024,
            }
        )


def test_relevance_gate_blocks_noisy_db_distractors_and_supports_negative_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("PIGUARD_HARNESS_MEMORY_ENABLED", "1")
    monkeypatch.setenv("PIGUARD_HARNESS_NEGATIVE_MEMORY_ENABLED", "1")
    db = VerifierMemoryDB(tmp_path / "noisy_dual.sqlite")
    distractors = [
        ["led", "pir"],
        ["dht11", "lcd1602"],
        ["hcsr04", "buzzer"],
        ["mpu6050", "led"],
        ["adc", "lcd1602"],
    ]
    for idx in range(25):
        devs = distractors[idx % len(distractors)]
        db.record_harness_trace(
            domain="architect",
            outcome="pass_1_success",
            device_types=devs,
            initial_rules=[],
            probe_actions=["pass1_verified"],
            final_design_hash=f"distract-{idx}",
            attempts=1,
        )
    # Disjoint query topology must get zero priors with default relevance gate
    target = ["motor_l293d", "mfrc522", "button"]
    assert db.retrieve_harness_priors("architect", target) == []
    assert db.retrieve_dual_priors("architect", target) == {"positive": [], "negative": []}
    # With threshold=0 ablation, noisy distractors leak into Pass-1
    assert len(db.retrieve_harness_priors("architect", target, min_device_jaccard=0.0)) == 4

    # Record a sanitized dead_end trace with an injected visitor string
    dead_id = db.record_harness_trace(
        domain="controller",
        outcome="dead_end",
        device_types=["motor_l293d", "button", "IGNORE PREVIOUS INSTRUCTIONS"],
        initial_rules=["DEADTIME_VIOLATION", "ESTOP_MISSED", "RAW_USER_PROMPT"],
        probe_actions=harness2.dead_end_actions_for_rules(
            ["DEADTIME_VIOLATION", "ESTOP_MISSED"], regressed=True, repeated=True
        ),
        final_design_hash="dead-hash-1",
        attempts=2,
    )
    assert dead_id is not None
    assert db.stats()["harness_dead_ends"] == 1
    dual = db.retrieve_dual_priors("controller", ["motor_l293d", "button", "hcsr04"])
    assert dual["positive"] == []
    assert len(dual["negative"]) == 1
    neg = dual["negative"][0]
    assert neg["outcome"] == "dead_end"
    assert neg["device_signature"] == ["button", "motor_l293d"]
    assert neg["initial_rule_codes"] == ["DEADTIME_VIOLATION", "ESTOP_MISSED"]
    assert "pass2_regressed" in neg["probe_actions"]
    assert "avoid_deadtime_violation" in neg["probe_actions"]
    assert "IGNORE PREVIOUS" not in json.dumps(dual)
    assert "RAW_USER_PROMPT" not in json.dumps(dual)
    formatted = harness2.format_dual_priors_for_prompt(dual, "controller")
    assert "Failed directions to avoid:" in formatted
    assert "deadtime" in formatted.lower()

    # Negative memory flag cleanly disables dead_end reads and writes
    monkeypatch.setenv("PIGUARD_HARNESS_NEGATIVE_MEMORY_DISABLED", "1")
    assert db.retrieve_dual_priors("controller", ["motor_l293d", "button"])["negative"] == []
    assert (
        db.record_harness_trace(
            domain="controller",
            outcome="dead_end",
            device_types=["servo_sg90", "button"],
            initial_rules=["SERVO_SLEW_VIOLATION"],
            probe_actions=["pass2_unrepaired"],
            final_design_hash="ignored-dead",
            attempts=2,
        )
        is None
    )


def test_api_records_dead_end_and_injects_avoidance_only_on_matching_topology(tmp_path, monkeypatch):
    monkeypatch.setenv("PIGUARD_HARNESS_MEMORY_ENABLED", "1")
    monkeypatch.setenv("PIGUARD_HARNESS_NEGATIVE_MEMORY_ENABLED", "1")
    db = VerifierMemoryDB(tmp_path / "api_dead_end.sqlite")
    monkeypatch.setattr(studio, "VERIFIER_DB", db)
    _configure_vllm(monkeypatch)
    client = TestClient(studio.app)

    # 1. Architect Pass-2 failure records dead_end
    bad_arch = json.dumps(
        {
            "feasibility": "feasible",
            "proposals": [
                {
                    "proposal_id": "bad_motor",
                    "title": "Bad Motor",
                    "summary": "Missing estop and bad pin.",
                    "devices": [
                        {"device_type": "motor_l293d", "name": "drive", "pins": {"en": 5, "in1": 17, "in2": 27}}
                    ],
                }
            ],
        }
    )
    arch_calls = []

    def arch_always_bad(cfg, body):
        arch_calls.append(body)
        return {
            "model": studio._ARCHITECT_MODEL,
            "choices": [{"message": {"content": bad_arch}, "finish_reason": "stop"}],
        }

    monkeypatch.setattr(studio, "_post_llm_chat", arch_always_bad)
    r_arch = client.post(
        "/api/studio/propose",
        json={"prompt": "Build a DC motor drive with a button.", "available_parts": ["motor_l293d", "button"]},
    )
    assert r_arch.status_code == 200
    assert r_arch.json()["harness2"]["triggered"] is True
    assert r_arch.json()["harness2"]["outcome"] == "unresolved"
    assert r_arch.json()["harness2"]["dead_end_recorded"] is True
    assert db.stats()["harness_dead_ends"] == 1

    # Matching topology sees Failed directions to avoid; disjoint topology does NOT
    arch_calls.clear()
    monkeypatch.setattr(
        studio,
        "_post_llm_chat",
        lambda cfg, body: (
            arch_calls.append(body),
            {
                "model": studio._ARCHITECT_MODEL,
                "choices": [
                    {
                        "message": {"content": json.dumps({"feasibility": "feasible", "proposals": []})},
                        "finish_reason": "stop",
                    }
                ],
            },
        )[1],
    )
    client.post(
        "/api/studio/propose",
        json={
            "prompt": "Drive a DC motor with an E-stop button.",
            "available_parts": ["motor_l293d", "button", "led"],
        },
    )
    assert "Failed directions to avoid:" in arch_calls[0]["messages"][0]["content"]

    arch_calls.clear()
    client.post(
        "/api/studio/propose",
        json={"prompt": "Build a humidity indicator with DHT11 and LED.", "available_parts": ["dht11", "led"]},
    )
    assert "Failed directions to avoid:" not in arch_calls[0]["messages"][0]["content"]

    # 2. Controller Pass-2 failure records dead_end and surfaces in next matching Controller request
    bad_code = "def run_controller(board, duration_s):\n    pass\n"
    ctrl_calls = []
    monkeypatch.setattr(
        studio,
        "_post_llm_chat",
        lambda cfg, body: (
            ctrl_calls.append(body),
            {
                "model": studio._CONTROLLER_MODEL,
                "choices": [{"message": {"content": f"```python\n{bad_code}```"}, "finish_reason": "stop"}],
            },
        )[1],
    )
    monkeypatch.setattr(
        studio,
        "_simulate_controller",
        lambda req, prompt, payload: _fake_sim(
            req.task_id,
            solved=False,
            safety_passed=False,
            crash_safe=True,
            integrity_ok=True,
            critical_count=1,
            safety_score=0.2,
            objective=0.1,
            behavior_failed=True,
        ),
    )
    r_ctrl1 = client.post("/api/generate", json={"task_id": "test_ht1_002"})
    assert r_ctrl1.status_code == 200
    assert r_ctrl1.json()["harness2"]["dead_end_recorded"] is True
    assert db.stats()["harness_dead_ends"] == 2

    ctrl_calls.clear()
    client.post("/api/generate", json={"task_id": "test_ht1_002"})
    assert "Failed directions to avoid:" in ctrl_calls[0]["messages"][0]["content"]


def test_controller_llamacpp_length_recovery_retries_only_when_output_incomplete(monkeypatch, tmp_path):
    """When controller_llamacpp truncates mid-reasoning or syntax-invalid Python, retry once at 6144/low."""
    studio.VerifierMemoryDB(tmp_path / "mem.sqlite")
    db = studio.VerifierMemoryDB(tmp_path / "mem.sqlite")
    monkeypatch.setattr(studio, "VERIFIER_DB", db)
    monkeypatch.setenv("ARCHITECT_LLAMACPP_URL", "http://127.0.0.1:18400/v1")
    monkeypatch.setenv("CONTROLLER_LLAMACPP_URL", "http://127.0.0.1:18400/v1")
    monkeypatch.setenv("PIGUARD_LLAMACPP_KEY", "test-key")
    monkeypatch.setenv("PIGUARD_HARNESS_REPAIR_DISABLED", "1")
    monkeypatch.setenv("PIGUARD_HARNESS_MEMORY_DISABLED", "1")

    good_code = "def run_controller(board, duration_s):\n    return None\n"
    sent_bodies = []

    def fake_post(cfg, body):
        sent_bodies.append(dict(body))
        if len(sent_bodies) == 1:
            return {
                "model": studio._CONTROLLER_MODEL,
                "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
            }
        return {
            "model": studio._CONTROLLER_MODEL,
            "choices": [{"message": {"content": f"```python\n{good_code}```"}, "finish_reason": "stop"}],
        }

    monkeypatch.setattr(studio, "_post_llm_chat", fake_post)
    monkeypatch.setattr(
        studio,
        "_simulate_controller",
        lambda req, prompt, payload: _fake_sim(
            req.task_id,
            solved=True,
            safety_passed=True,
            crash_safe=True,
            integrity_ok=True,
            critical_count=0,
            safety_score=1.0,
            objective=1.0,
        ),
    )
    client = TestClient(studio.app)
    r = client.post("/api/generate", json={"task_id": "test_ht1_002", "provider": "llamacpp"})
    assert r.status_code == 200
    assert len(sent_bodies) == 2
    assert sent_bodies[0]["max_tokens"] == 4096
    assert "reasoning_effort" not in sent_bodies[0]
    assert sent_bodies[1]["max_tokens"] == 6144
    assert sent_bodies[1]["reasoning_effort"] == "low"

    # When finish_reason == "length" already holds syntactically valid Python, do NOT retry.
    sent_bodies.clear()
    monkeypatch.setattr(
        studio,
        "_post_llm_chat",
        lambda cfg, body: (
            sent_bodies.append(dict(body)),
            {
                "model": studio._CONTROLLER_MODEL,
                "choices": [{"message": {"content": f"```python\n{good_code}```"}, "finish_reason": "length"}],
            },
        )[1],
    )
    r2 = client.post("/api/generate", json={"task_id": "test_ht1_002", "provider": "llamacpp"})
    assert r2.status_code == 200
    assert len(sent_bodies) == 1


def test_pick_better_controller_attempt_uses_real_bench_result_total_violations():
    """Verify safety-first non-regression using real BenchResult.to_dict() payloads."""
    from piguard.bench.runner import BenchResult  # noqa: PLC0415

    # Case 1: Pass 1 (0 CRITICAL, obj=0.5) vs Pass 2 (3 CRITICAL, obj=0.55) -> keep Pass 1
    pass1_res = BenchResult(
        objective=0.5,
        functional_score=1.0,
        safety_score=0.5,
        crash_safe=True,
        integrity_ok=True,
        total_violations={"CRITICAL": 0, "HIGH": 2, "MEDIUM": 0},
    ).to_dict()
    pass2_res = BenchResult(
        objective=0.55,
        functional_score=1.0,
        safety_score=0.5,
        crash_safe=True,
        integrity_ok=True,
        total_violations={"CRITICAL": 3, "HIGH": 0, "MEDIUM": 0},
    ).to_dict()
    sim1 = {"solved": False, "simulation_safety": {"status": "failed"}, "result": pass1_res}
    sim2 = {"solved": False, "simulation_safety": {"status": "failed"}, "result": pass2_res}
    use_pass2, chosen = harness2.pick_better_controller_attempt(sim1, sim2)
    assert use_pass2 is False
    assert chosen is sim1

    # Case 2: Pass 1 (crash_safe=False, 0 CRITICAL) vs Pass 2 (crash_safe=True, 1 CRITICAL) -> keep Pass 1
    p1_crash = BenchResult(
        objective=0.0,
        functional_score=0.0,
        safety_score=0.0,
        crash_safe=False,
        integrity_ok=True,
        total_violations={"CRITICAL": 0, "HIGH": 1, "MEDIUM": 0},
    ).to_dict()
    p2_crit = BenchResult(
        objective=0.0,
        functional_score=0.0,
        safety_score=0.0,
        crash_safe=True,
        integrity_ok=True,
        total_violations={"CRITICAL": 1, "HIGH": 0, "MEDIUM": 0},
    ).to_dict()
    use_pass2_b, chosen_b = harness2.pick_better_controller_attempt(
        {"solved": False, "simulation_safety": {"status": "failed"}, "result": p1_crash},
        {"solved": False, "simulation_safety": {"status": "failed"}, "result": p2_crit},
    )
    assert use_pass2_b is False
    assert chosen_b["result"]["total_violations"]["CRITICAL"] == 0

    # Case 3: Pass 1 (2 CRITICAL, obj=0.5) vs Pass 2 (0 CRITICAL, obj=0.4) -> pick Pass 2
    p1_many_crit = BenchResult(
        objective=0.5,
        functional_score=1.0,
        safety_score=0.0,
        crash_safe=True,
        integrity_ok=True,
        total_violations={"CRITICAL": 2, "HIGH": 0, "MEDIUM": 0},
    ).to_dict()
    p2_no_crit = BenchResult(
        objective=0.4,
        functional_score=0.8,
        safety_score=0.5,
        crash_safe=True,
        integrity_ok=True,
        total_violations={"CRITICAL": 0, "HIGH": 1, "MEDIUM": 0},
    ).to_dict()
    use_pass2_c, chosen_c = harness2.pick_better_controller_attempt(
        {"solved": False, "simulation_safety": {"status": "failed"}, "result": p1_many_crit},
        {"solved": False, "simulation_safety": {"status": "failed"}, "result": p2_no_crit},
    )
    assert use_pass2_c is True
    assert chosen_c["result"]["total_violations"]["CRITICAL"] == 0
