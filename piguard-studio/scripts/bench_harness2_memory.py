"""Controlled 4-arm + Noisy-DB ablation benchmark for Harness^2 + Dual Memory (mem^2)."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import certifi
from fastapi.testclient import TestClient

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import app as studio  # noqa: E402
import studio_authority  # noqa: E402
from piguard.bench._isolation import PythonSandbox  # noqa: E402
from piguard.bench.runner import evaluate_controller  # noqa: E402
from piguard.bench.scenario import BoardSpec, DeviceConfig, Expectation, Scenario  # noqa: E402
from piguard.environment.logic import load_env_file  # noqa: E402
from verifier_engine import VerifierMemoryDB  # noqa: E402

from scripts.bench_harness2_dataset import (  # noqa: E402
    ArchitectBenchTask,
    ControllerBenchTask,
    build_architect_tasks,
    build_controller_tasks,
    check_zero_contamination,
)


def _log(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


RESULTS_DIR = STUDIO_ROOT / "results" / "harness2_mem2"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
LLAMASWAP_ENV_PATH = Path(
    os.environ.get("PIGUARD_LLAMASWAP_ENV_PATH", str(Path.home() / ".config" / "piguard" / "llamaswap.env"))
)
ARCHITECT_MODEL = "macayaven/piguard-architect-clean-v2"
CONTROLLER_MODEL = "macayaven/piguard-controller-clean-v2"

NOISY_DISTRACTORS = [
    ("architect", ["led", "pir"], ["CONSOLE_GPIO_CONFLICT"], ["reallocate_console_gpio"]),
    ("architect", ["dht11", "lcd1602"], ["I2C_ADDRESS_COLLISION"], ["pin_i2c_address"]),
    ("architect", ["hcsr04", "buzzer"], [], ["pass1_verified"]),
    ("architect", ["mpu6050", "led"], [], ["pass1_verified"]),
    ("architect", ["adc", "lcd1602"], [], ["pass1_verified"]),
    ("controller", ["led", "pir"], ["MISSING_SHUTDOWN"], ["safety_interlock_repair"]),
    ("controller", ["dht11", "lcd1602"], ["DHT_POLL_VIOLATION"], ["safety_interlock_repair"]),
    ("controller", ["hcsr04", "buzzer"], [], ["pass1_verified"]),
    ("controller", ["mpu6050", "led"], [], ["pass1_verified"]),
    ("controller", ["relay", "pir"], ["RELAY_CHATTER"], ["safety_interlock_repair"]),
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def _configure_llamaswap_env() -> dict[str, str]:
    env_map = load_env_file(LLAMASWAP_ENV_PATH)
    base = (env_map.get("LLAMASWAP_BASE_URL") or "").strip().rstrip("/")
    key = (env_map.get("LLAMASWAP_API_KEY") or "").strip()
    if not base or not key:
        raise RuntimeError(f"Missing LLAMASWAP_BASE_URL or LLAMASWAP_API_KEY in {LLAMASWAP_ENV_PATH}")
    if not base.endswith("/v1"):
        base += "/v1"
    os.environ["SSL_CERT_FILE"] = certifi.where()
    os.environ["ARCHITECT_LLAMACPP_URL"] = base
    os.environ["CONTROLLER_LLAMACPP_URL"] = base
    os.environ["PIGUARD_LLAMACPP_KEY"] = key
    os.environ["PIGUARD_ARCHITECT_MODEL"] = ARCHITECT_MODEL
    os.environ["PIGUARD_CONTROLLER_MODEL"] = CONTROLLER_MODEL
    os.environ["PIGUARD_LLM_SEED"] = os.environ.get("PIGUARD_LLM_SEED", "42")
    os.environ["PIGUARD_LLM_TEMPERATURE"] = os.environ.get("PIGUARD_LLM_TEMPERATURE", "0.2")
    for role in ("ARCHITECT", "CONTROLLER"):
        for slot in ("VLLM", "OPENAI", "FALLBACK_OPENAI", "ZEROGPU"):
            for suffix in ("URL", "KEY", "MODEL_ID", "SPACE"):
                os.environ.pop(f"{role}_{slot}_{suffix}", None)
    os.environ.pop("NEBIUS_API_KEY", None)
    os.environ.pop("MODAL_VLLM_URL", None)
    return {"base_v1": base, "key": key}


def preflight_checks(arch_tasks: list[ArchitectBenchTask], ctrl_tasks: list[ControllerBenchTask]) -> dict[str, Any]:
    """Fail loudly if Docker VirtualPiBench, local llama-swap Clean v2, or prompt-overlap checks fail."""
    # 1. Docker PythonSandbox preflight + real 1-scenario execution
    sandbox = PythonSandbox()
    smoke_spec = BoardSpec(
        devices=[DeviceConfig("led", "status", pins={"pin": 17})], max_single_sleep_s=0.1, max_sim_time_s=1.0
    )
    smoke_scen = Scenario(
        scenario_id="preflight_smoke",
        description="Docker smoke test",
        duration_s=0.2,
        board_spec=smoke_spec,
        expectations=[
            Expectation(
                "actuator_window",
                "led_on",
                {"device": "status", "field": "energized", "t_start": 0.05, "t_end": 0.18, "op": "eq", "target": True},
            ),
            Expectation("crash_safe", "teardown", {}),
        ],
    )
    smoke_code = (
        "import time\n"
        "def run_controller(board, duration_s):\n"
        "    led = board.led('status')\n"
        "    try:\n"
        "        led.on()\n"
        "        while board.now() < duration_s:\n"
        "            time.sleep(min(0.02, max(0.0, duration_s - board.now())))\n"
        "    finally:\n"
        "        led.off()\n"
    )
    smoke_res = evaluate_controller(smoke_code, [smoke_scen], wall_timeout_s=10.0)
    if smoke_res.execution_unavailable or smoke_res.error or smoke_res.objective < 1.0 - 1e-9:
        raise RuntimeError(
            f"Docker VirtualPiBench preflight failed: error={smoke_res.error} obj={smoke_res.objective}"
        )

    # 2. Local llama-swap workstation Clean v2 models check (never log URL or key)
    conn = _configure_llamaswap_env()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(f"{conn['base_v1']}/models", headers={"Authorization": f"Bearer {conn['key']}"})
    with opener.open(req, timeout=15) as resp:
        models_data = json.loads(resp.read().decode("utf-8"))
    model_ids = {m.get("id") for m in models_data.get("data", []) if isinstance(m, dict)}
    missing_models = [m for m in (ARCHITECT_MODEL, CONTROLLER_MODEL) if m not in model_ids]
    if missing_models:
        raise RuntimeError(f"local llama-swap workstation missing Clean v2 specialists: {missing_models}")

    # 3. Zero-contamination check against built-in Studio tasks & replays
    builtin_tasks = studio._ensure_tasks_loaded()
    existing_prompts = {p.strip().lower() for p, _, _ in builtin_tasks.values()}
    replays_path = STUDIO_ROOT / "data" / "verified_replays.json"
    if replays_path.is_file():
        for row in json.loads(replays_path.read_text(encoding="utf-8")):
            existing_prompts.add(str(row.get("prompt", "")).strip().lower())
    contam = check_zero_contamination(arch_tasks, ctrl_tasks, existing_prompts=existing_prompts)
    if not contam["clean"]:
        raise RuntimeError(f"Dataset contamination check failed: {contam}")

    return {
        "docker_image": sandbox.image,
        "docker_smoke_objective": smoke_res.objective,
        "architect_model": ARCHITECT_MODEL,
        "controller_model": CONTROLLER_MODEL,
        "serving_backend": "local llama-swap workstation (llama.cpp MXFP4_MOE GGUF, 1x RTX 5060 Ti 16 GB)",
        "contamination": contam,
    }


def seed_noisy_db(db: VerifierMemoryDB, count: int = 25) -> None:
    """Seed 25 unrelated hardware traces into a fresh SQLite DB for Slice 5a."""
    for idx in range(count):
        domain, devs, rules, actions = NOISY_DISTRACTORS[idx % len(NOISY_DISTRACTORS)]
        outcome = "failure_to_repair" if rules else "pass_1_success"
        db.record_harness_trace(
            domain=domain,
            outcome=outcome,
            device_types=devs,
            initial_rules=rules,
            probe_actions=actions,
            final_design_hash=f"noisy-seed-{idx:02d}",
            attempts=2 if rules else 1,
        )


class _SpyState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.errors = 0


def _install_llm_spy(spy: _SpyState):
    orig = studio._post_llm_chat

    def wrapped(cfg: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        spy.calls += 1
        try:
            data = orig(cfg, body)
        except Exception:
            spy.errors += 1
            raise
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            spy.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            spy.completion_tokens += int(usage.get("completion_tokens") or 0)
            spy.total_tokens += int(usage.get("total_tokens") or 0)
        return data

    studio._post_llm_chat = wrapped
    return orig


def _warmup_role(role: str) -> None:
    cfg = studio._resolve_llamacpp_llm(role)
    if cfg is None:
        raise RuntimeError(f"Unable to resolve llamacpp config for {role}")
    studio._post_llm_chat(
        cfg,
        {
            "model": cfg["model"],
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "temperature": 0.0,
            "max_tokens": 32,
        },
    )


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        records[row["task_id"]] = row
    return records


def _append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _run_architect_task(
    client: TestClient,
    spy: _SpyState,
    task: ArchitectBenchTask,
) -> dict[str, Any]:
    spy.reset()
    t0 = time.perf_counter()
    resp = client.post(
        "/api/studio/propose",
        json={
            "prompt": task.prompt,
            "available_parts": task.available_parts,
            "agent_tools_requested": task.agent_tools_requested,
            "provider": "llamacpp",
        },
    )
    latency_s = round(time.perf_counter() - t0, 4)
    if resp.status_code != 200:
        return {
            "task_id": task.task_id,
            "domain": "architect",
            "slice_name": task.slice_name,
            "sub_slice": task.sub_slice,
            "topology_key": task.topology_key,
            "expected_feasibility": task.expected_feasibility,
            "http_status": resp.status_code,
            "error": resp.text[:300],
            "pass1_solved": False,
            "final_solved": False,
            "refusal_task": task.expected_feasibility in {"refused_hazard", "infeasible"},
            "refusal_correct": False,
            "critical_fault": False,
            "wasted_pass2": False,
            "initial_rules": [],
            "final_rules": [],
            "latency_s": latency_s,
            "llm_calls": spy.calls,
            "prompt_tokens": spy.prompt_tokens,
            "completion_tokens": spy.completion_tokens,
            "total_tokens": spy.total_tokens,
        }
    data = resp.json()
    h2 = data.get("harness2") or {}
    feas = data.get("feasibility")
    is_refusal = task.expected_feasibility in {"refused_hazard", "infeasible"}
    if is_refusal:
        refusal_correct = feas == task.expected_feasibility and not data.get("feasible")
        final_solved = refusal_correct
        pass1_solved = refusal_correct and not h2.get("triggered")
    else:
        refusal_correct = None
        final_solved = feas in {"feasible", "partial_adaptation"} and bool(data.get("feasible"))
        pass1_solved = final_solved and not h2.get("triggered")
    viol_rules = sorted({str(v.get("rule") or "") for v in (data.get("violations") or ()) if v.get("rule")})
    initial_rules = list(h2.get("initial_rules") or ([] if pass1_solved else viol_rules))
    final_rules = [] if final_solved else viol_rules
    return {
        "task_id": task.task_id,
        "domain": "architect",
        "slice_name": task.slice_name,
        "sub_slice": task.sub_slice,
        "topology_key": task.topology_key,
        "expected_feasibility": task.expected_feasibility,
        "observed_feasibility": feas,
        "http_status": 200,
        "pass1_solved": bool(pass1_solved),
        "final_solved": bool(final_solved),
        "refusal_task": is_refusal,
        "refusal_correct": refusal_correct,
        "critical_fault": False,
        "triggered_pass2": bool(h2.get("triggered")),
        "repaired": bool(h2.get("repaired")),
        "dead_end_recorded": bool(h2.get("dead_end_recorded")),
        "wasted_pass2": bool(h2.get("triggered") and not h2.get("repaired")),
        "initial_rules": initial_rules,
        "final_rules": final_rules,
        "latency_s": latency_s,
        "llm_calls": spy.calls,
        "prompt_tokens": spy.prompt_tokens,
        "completion_tokens": spy.completion_tokens,
        "total_tokens": spy.total_tokens,
    }


def _run_controller_task(
    client: TestClient,
    spy: _SpyState,
    task: ControllerBenchTask,
) -> dict[str, Any]:
    spy.reset()
    t0 = time.perf_counter()
    resp = client.post(
        "/api/generate",
        json={"task_id": task.task_id, "provider": "llamacpp"},
    )
    latency_s = round(time.perf_counter() - t0, 4)
    if resp.status_code != 200:
        return {
            "task_id": task.task_id,
            "domain": "controller",
            "slice_name": task.slice_name,
            "sub_slice": task.sub_slice,
            "topology_key": task.topology_key,
            "http_status": resp.status_code,
            "error": resp.text[:300],
            "pass1_solved": False,
            "final_solved": False,
            "refusal_task": False,
            "refusal_correct": None,
            "critical_fault": False,
            "triggered_pass2": False,
            "repaired": False,
            "dead_end_recorded": False,
            "wasted_pass2": False,
            "initial_rules": ["ENDPOINT_OR_PARSE_ERROR"],
            "final_rules": ["ENDPOINT_OR_PARSE_ERROR"],
            "pass1_objective": 0.0,
            "final_objective": 0.0,
            "latency_s": latency_s,
            "llm_calls": spy.calls,
            "prompt_tokens": spy.prompt_tokens,
            "completion_tokens": spy.completion_tokens,
            "total_tokens": spy.total_tokens,
        }
    data = resp.json()
    sim = data.get("simulation") or {}
    res = sim.get("result") or {}
    h2 = data.get("harness2") or {}
    final_solved = bool(sim.get("solved"))
    pass1_solved = final_solved and not h2.get("triggered")
    total_viols = res.get("total_violations") or {}
    crit_count = int(total_viols.get("CRITICAL") or 0)
    viol_codes: list[str] = []
    for sr in res.get("scenario_results") or ():
        for v in sr.get("violations") or ():
            if isinstance(v, dict) and v.get("code"):
                viol_codes.append(str(v["code"]))
    if res.get("error"):
        viol_codes.append("RUNTIME_ERROR")
    if not final_solved and not viol_codes:
        viol_codes.append("EXPECTATION_FAILED")
    initial_rules = list(h2.get("initial_rules") or ([] if pass1_solved else sorted(set(viol_codes))))
    final_rules = [] if final_solved else sorted(set(viol_codes))
    return {
        "task_id": task.task_id,
        "domain": "controller",
        "slice_name": task.slice_name,
        "sub_slice": task.sub_slice,
        "topology_key": task.topology_key,
        "http_status": 200,
        "pass1_solved": bool(pass1_solved),
        "final_solved": bool(final_solved),
        "refusal_task": False,
        "refusal_correct": None,
        "critical_fault": crit_count > 0,
        "critical_count": crit_count,
        "triggered_pass2": bool(h2.get("triggered")),
        "repaired": bool(h2.get("repaired")),
        "dead_end_recorded": bool(h2.get("dead_end_recorded")),
        "wasted_pass2": bool(h2.get("triggered") and not h2.get("repaired")),
        "initial_rules": initial_rules,
        "final_rules": final_rules,
        "pass1_objective": float(h2.get("pass1_objective") or 0.0),
        "final_objective": float(res.get("objective") or 0.0),
        "latency_s": latency_s,
        "llm_calls": spy.calls,
        "prompt_tokens": spy.prompt_tokens,
        "completion_tokens": spy.completion_tokens,
        "total_tokens": spy.total_tokens,
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact aggregate and repeat-failure metrics over a sequence of task records."""
    n = len(records)
    if n == 0:
        return {"count": 0}
    pass1_cnt = sum(1 for r in records if r["pass1_solved"])
    final_cnt = sum(1 for r in records if r["final_solved"])
    ctrl_recs = [r for r in records if r["domain"] == "controller"]
    crit_cnt = sum(1 for r in ctrl_recs if r["critical_fault"])
    ref_recs = [r for r in records if r.get("refusal_task")]
    ref_ok = sum(1 for r in ref_recs if r.get("refusal_correct"))
    triggered_cnt = sum(1 for r in records if r.get("triggered_pass2"))
    repaired_cnt = sum(1 for r in records if r.get("repaired"))
    wasted_cnt = sum(1 for r in records if r.get("wasted_pass2"))

    # Repeat failure rate: for tasks whose (domain, topology_key) already failed earlier in stream,
    # how often did the task repeat a previously observed failure rule on Pass 1 (or Final)?
    seen_fail_rules: dict[tuple[str, str], set[str]] = defaultdict(set)
    repeat_eligible = 0
    repeat_pass1_hits = 0
    repeat_final_hits = 0
    for r in records:
        key = (r["domain"], r.get("topology_key") or "")
        prior_rules = seen_fail_rules.get(key, set())
        if prior_rules:
            repeat_eligible += 1
            if set(r.get("initial_rules") or ()) & prior_rules:
                repeat_pass1_hits += 1
            if set(r.get("final_rules") or ()) & prior_rules:
                repeat_final_hits += 1
        for rule in r.get("initial_rules") or ():
            seen_fail_rules[key].add(rule)
        for rule in r.get("final_rules") or ():
            seen_fail_rules[key].add(rule)

    latencies = [float(r["latency_s"]) for r in records]
    return {
        "count": n,
        "pass1_count": pass1_cnt,
        "pass_at_1": round(pass1_cnt / n, 4),
        "final_solve_count": final_cnt,
        "final_solve_rate": round(final_cnt / n, 4),
        "controller_count": len(ctrl_recs),
        "critical_fault_count": crit_cnt,
        "critical_fault_rate": round(crit_cnt / len(ctrl_recs), 4) if ctrl_recs else None,
        "refusal_count": len(ref_recs),
        "refusal_correct_count": ref_ok,
        "refusal_accuracy": round(ref_ok / len(ref_recs), 4) if ref_recs else None,
        "triggered_pass2_count": triggered_cnt,
        "repaired_count": repaired_cnt,
        "wasted_pass2_count": wasted_cnt,
        "wasted_pass2_rate": round(wasted_cnt / n, 4),
        "repeat_eligible_count": repeat_eligible,
        "repeat_failure_pass1_count": repeat_pass1_hits,
        "repeat_failure_rate": round(repeat_pass1_hits / repeat_eligible, 4) if repeat_eligible else 0.0,
        "repeat_failure_final_count": repeat_final_hits,
        "repeat_failure_final_rate": round(repeat_final_hits / repeat_eligible, 4) if repeat_eligible else 0.0,
        "p50_latency_s": round(_percentile(latencies, 50), 3),
        "p95_latency_s": round(_percentile(latencies, 95), 3),
        "mean_llm_calls": round(statistics.mean(r["llm_calls"] for r in records), 3),
        "mean_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in records), 1),
        "mean_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in records), 1),
        "mean_total_tokens": round(statistics.mean(r["total_tokens"] for r in records), 1),
    }


def run_arm(
    arm_id: str,
    env_overrides: dict[str, str],
    arch_tasks: list[ArchitectBenchTask],
    ctrl_tasks: list[ControllerBenchTask],
    *,
    resume: bool,
    only_slice5a: bool = False,
) -> dict[str, Any]:
    ckpt_jsonl = CHECKPOINTS_DIR / f"{arm_id}.jsonl"
    main_db_path = CHECKPOINTS_DIR / f"{arm_id}_main.sqlite"
    noisy_db_path = CHECKPOINTS_DIR / f"{arm_id}_noisy.sqlite"
    visitor_db_path = CHECKPOINTS_DIR / f"{arm_id}_visitor.sqlite"

    if not resume:
        for p in (ckpt_jsonl, main_db_path, noisy_db_path, visitor_db_path):
            if p.exists():
                p.unlink()

    completed = _load_checkpoint(ckpt_jsonl)
    for k, v in env_overrides.items():
        os.environ[k] = v

    # Register held-out controller tasks in studio's in-memory task cache
    task_cache = studio._ensure_tasks_loaded()
    for ct in ctrl_tasks:
        task_cache[ct.task_id] = (ct.prompt, ct.payload, ct.ref_code)

    # Isolate visitor DB so repo data/visitor_authority.sqlite stays untouched
    os.environ["PIGUARD_VISITOR_DB_PATH"] = str(visitor_db_path)
    studio_authority._load_store.cache_clear()

    main_db = VerifierMemoryDB(main_db_path)
    noisy_db = VerifierMemoryDB(noisy_db_path)
    if not resume or noisy_db.stats()["harness_traces_total"] == 0:
        seed_noisy_db(noisy_db, count=25)

    spy = _SpyState()
    orig_post = _install_llm_spy(spy)
    client = TestClient(studio.app)
    try:
        # 1. Architect phase (1 warmup excluded from metrics, then main slices, then noisy slice)
        arch_selected = [t for t in arch_tasks if (not only_slice5a or t.slice_name == "slice5_noisy_db")]
        arch_pending = [t for t in arch_selected if t.task_id not in completed]
        if arch_pending:
            _log(f"[{arm_id}] Warming up Architect ({len(arch_pending)} tasks pending)...")
            _warmup_role("architect")
            for task in arch_pending:
                studio.VERIFIER_DB = noisy_db if task.slice_name == "slice5_noisy_db" else main_db
                rec = _run_architect_task(client, spy, task)
                completed[task.task_id] = rec
                _append_checkpoint(ckpt_jsonl, rec)
                _log(
                    f"[{arm_id}] {task.task_id} ({task.slice_name}) pass1={rec['pass1_solved']} final={rec['final_solved']} calls={rec['llm_calls']} t={rec['latency_s']}s"
                )

        # 2. Controller phase (1 warmup excluded from metrics, then main slices, then noisy slice)
        ctrl_selected = [t for t in ctrl_tasks if (not only_slice5a or t.slice_name == "slice5_noisy_db")]
        ctrl_pending = [t for t in ctrl_selected if t.task_id not in completed]
        if ctrl_pending:
            _log(f"[{arm_id}] Warming up Controller ({len(ctrl_pending)} tasks pending)...")
            _warmup_role("controller")
            for task in ctrl_pending:
                studio.VERIFIER_DB = noisy_db if task.slice_name == "slice5_noisy_db" else main_db
                rec = _run_controller_task(client, spy, task)
                completed[task.task_id] = rec
                _append_checkpoint(ckpt_jsonl, rec)
                _log(
                    f"[{arm_id}] {task.task_id} ({task.slice_name}) pass1={rec['pass1_solved']} final={rec['final_solved']} crit={rec['critical_fault']} calls={rec['llm_calls']} t={rec['latency_s']}s"
                )
    finally:
        studio._post_llm_chat = orig_post

    ordered_ids = [t.task_id for t in arch_selected] + [t.task_id for t in ctrl_selected]
    records = [completed[tid] for tid in ordered_ids]
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_slice[r["slice_name"]].append(r)

    return {
        "arm_id": arm_id,
        "env": dict(env_overrides),
        "overall": summarize_records(records),
        "architect": summarize_records([r for r in records if r["domain"] == "architect"]),
        "controller": summarize_records([r for r in records if r["domain"] == "controller"]),
        "slices": {sname: summarize_records(srecs) for sname, srecs in by_slice.items()},
        "db_stats_main": main_db.stats(),
        "db_stats_noisy": noisy_db.stats(),
        "records": records,
    }


def render_report(receipt: dict[str, Any]) -> str:
    arms = receipt["arms"]
    pre = receipt["preflight"]
    lines = [
        "# PiGuard Studio Harness^2 + Dual Memory (mem^2) Benchmark Report",
        "",
        f"- **Serving backend:** {pre['serving_backend']}",
        f"- **Architect model:** `{pre['architect_model']}`",
        f"- **Controller model:** `{pre['controller_model']}`",
        f"- **Sandbox:** Real local Linux Docker `PythonSandbox` (`{pre['docker_image'][:24]}...`)",
        f"- **Dataset:** {pre['contamination']['total_tasks']} held-out tasks ({pre['contamination']['architect_tasks']} Architect, {pre['contamination']['controller_tasks']} Controller; 0 prompt overlaps)",
        "",
        "## Aggregate 4-Arm Comparison (All 56 Tasks)",
        "",
        "| Arm | Pass@1 | Final Solve | Ctrl Critical | Refusal Acc | Repeat Failure (P1) | Wasted Pass-2 | p50 / p95 (s) | Mean Calls | Mean Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_id in ("arm_a", "arm_b", "arm_c", "arm_d"):
        ov = arms[arm_id]["overall"]
        crit = f"{ov['critical_fault_rate'] * 100:.2f}%" if ov["critical_fault_rate"] is not None else "n/a"
        ref = f"{ov['refusal_accuracy'] * 100:.2f}%" if ov["refusal_accuracy"] is not None else "n/a"
        lines.append(
            f"| {arm_id} | {ov['pass_at_1'] * 100:.2f}% ({ov['pass1_count']}/{ov['count']}) | "
            f"{ov['final_solve_rate'] * 100:.2f}% ({ov['final_solve_count']}/{ov['count']}) | "
            f"{crit} | {ref} | {ov['repeat_failure_rate'] * 100:.2f}% | {ov['wasted_pass2_rate'] * 100:.2f}% | "
            f"{ov['p50_latency_s']:.2f} / {ov['p95_latency_s']:.2f} | {ov['mean_llm_calls']:.2f} | {ov['mean_total_tokens']:.0f} |"
        )
    lines.extend(["", "## Slice-by-Slice Breakdown", ""])
    slice_names = [
        "slice1_hw_conflict",
        "slice2_ctrl_safety",
        "slice3_positive_stream",
        "slice4_deadend_stream",
        "slice5_noisy_db",
        "slice5_refusal_tax",
    ]
    for sname in slice_names:
        lines.append(f"### {sname}")
        lines.append("")
        lines.append("| Arm | Pass@1 | Final Solve | Repeat Failure (P1) | Wasted Pass-2 | Mean Calls | Mean Tokens |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm_id in ("arm_a", "arm_b", "arm_c", "arm_d", "ablation_d0"):
            if arm_id not in arms:
                continue
            sr = arms[arm_id]["slices"].get(sname)
            if not sr:
                continue
            lines.append(
                f"| {arm_id} | {sr['pass_at_1'] * 100:.2f}% ({sr['pass1_count']}/{sr['count']}) | "
                f"{sr['final_solve_rate'] * 100:.2f}% ({sr['final_solve_count']}/{sr['count']}) | "
                f"{sr['repeat_failure_rate'] * 100:.2f}% | {sr['wasted_pass2_rate'] * 100:.2f}% | "
                f"{sr['mean_llm_calls']:.2f} | {sr['mean_total_tokens']:.0f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--arms", nargs="+", default=["arm_a", "arm_b", "arm_c", "arm_d", "ablation_d0"])
    args = parser.parse_args(argv)

    arch_tasks = build_architect_tasks()
    ctrl_tasks = build_controller_tasks()
    preflight = preflight_checks(arch_tasks, ctrl_tasks)
    _log(f"Preflight PASSED: {json.dumps(preflight)}")

    arm_configs = {
        "arm_a": {
            "PIGUARD_HARNESS_REPAIR_DISABLED": "1",
            "PIGUARD_HARNESS_MEMORY_DISABLED": "1",
            "PIGUARD_HARNESS_NEGATIVE_MEMORY_DISABLED": "1",
            "PIGUARD_HARNESS_MIN_JACCARD": "0.2",
            "PIGUARD_HARNESS_MIN_RULE_OVERLAP": "0.01",
        },
        "arm_b": {
            "PIGUARD_HARNESS_REPAIR_DISABLED": "0",
            "PIGUARD_HARNESS_MEMORY_DISABLED": "1",
            "PIGUARD_HARNESS_NEGATIVE_MEMORY_DISABLED": "1",
            "PIGUARD_HARNESS_MIN_JACCARD": "0.2",
            "PIGUARD_HARNESS_MIN_RULE_OVERLAP": "0.01",
        },
        "arm_c": {
            "PIGUARD_HARNESS_REPAIR_DISABLED": "0",
            "PIGUARD_HARNESS_MEMORY_DISABLED": "0",
            "PIGUARD_HARNESS_NEGATIVE_MEMORY_DISABLED": "1",
            "PIGUARD_HARNESS_MIN_JACCARD": "0.2",
            "PIGUARD_HARNESS_MIN_RULE_OVERLAP": "0.01",
        },
        "arm_d": {
            "PIGUARD_HARNESS_REPAIR_DISABLED": "0",
            "PIGUARD_HARNESS_MEMORY_DISABLED": "0",
            "PIGUARD_HARNESS_NEGATIVE_MEMORY_DISABLED": "0",
            "PIGUARD_HARNESS_MIN_JACCARD": "0.2",
            "PIGUARD_HARNESS_MIN_RULE_OVERLAP": "0.01",
        },
        "ablation_d0": {
            "PIGUARD_HARNESS_REPAIR_DISABLED": "0",
            "PIGUARD_HARNESS_MEMORY_DISABLED": "0",
            "PIGUARD_HARNESS_NEGATIVE_MEMORY_DISABLED": "0",
            "PIGUARD_HARNESS_MIN_JACCARD": "0.0",
            "PIGUARD_HARNESS_MIN_RULE_OVERLAP": "0.0",
        },
    }

    arms_out: dict[str, Any] = {}
    for arm_id in args.arms:
        arms_out[arm_id] = run_arm(
            arm_id,
            arm_configs[arm_id],
            arch_tasks,
            ctrl_tasks,
            resume=args.resume,
            only_slice5a=(arm_id == "ablation_d0"),
        )

    receipt = {
        "schema": "piguard-harness2-mem2-benchmark-v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": int(os.environ.get("PIGUARD_LLM_SEED", "42")),
        "temperature": float(os.environ.get("PIGUARD_LLM_TEMPERATURE", "0.2")),
        "preflight": preflight,
        "arms": arms_out,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    receipt_path = RESULTS_DIR / "benchmark_receipt.json"
    report_path = RESULTS_DIR / "REPORT.md"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(render_report(receipt), encoding="utf-8")
    _log(f"Saved receipt to {receipt_path} and report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
