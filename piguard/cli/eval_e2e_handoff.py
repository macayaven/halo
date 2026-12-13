"""Two-phase single-GPU closed-loop end-to-end Architect -> Controller handoff evaluator."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from piguard.architect.eval_architect import run_architect_episode
from piguard.architect.handoff_bridge import (
    build_studio_controller_messages,
    compile_architect_proposal_to_task,
    extract_python_code,
    grade_handoff_controller_code,
    payload_to_dict,
)
from piguard.environment.logic import PiGuardTaskPayload, load_env_file

FEASIBLE_SLICES = frozenset(
    {
        "minimal_build",
        "multi_actuator",
        "constrained_kit",
        "mcp_embodiment",
        "adaptable_mismatch",
        "verifier_repair",
    }
)


def _chat_completion_simple(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout_s: float = 120.0,
    stop_token_ids: list[int] | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_exc: Exception | None = None
    for attempt in range(4):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"Chat completion HTTP {exc.code}: {detail}") from exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Chat completion failed after retries: {last_exc}")


def run_architect_phase(
    *,
    rows: list[dict[str, Any]],
    seeds: list[int],
    base_url: str,
    api_key: str,
    model: str,
    out_jsonl: Path,
    concurrency: int = 24,
    max_turns: int = 6,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    stop_token_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Run Architect over feasible eval tasks and compile top proposals into VirtualPiBench payloads."""
    from piguard.architect.verifier import extract_json_payload

    feas_rows = [
        r
        for r in rows
        if r.get("expected_feasibility") in ("feasible", "partial_adaptation") or r.get("slice") in FEASIBLE_SLICES
    ]
    work_items = [(row, s) for s in seeds for row in feas_rows]
    rollouts: list[dict[str, Any]] = []

    def _one(task_row: dict[str, Any], seed: int) -> dict[str, Any]:
        ep, msgs, usage = run_architect_episode(
            task_row,
            base_url=base_url,
            api_key=api_key,
            model=model,
            seed=seed,
            max_turns=max_turns,
            temperature=temperature,
            max_tokens=max_tokens,
            stop_token_ids=stop_token_ids,
        )
        parsed = None
        last_assts = [m for m in msgs if m.get("role") == "assistant" and not m.get("tool_calls")]
        if last_assts:
            try:
                parsed = extract_json_payload(str(last_assts[-1].get("content") or ""))
            except Exception:
                parsed = None

        prop = None
        if isinstance(parsed, dict):
            prop_list = (
                parsed.get("closest_safe_adaptations")
                if parsed.get("feasibility") == "partial_adaptation" and not parsed.get("proposals")
                else parsed.get("proposals")
            )
            if isinstance(prop_list, list) and prop_list and isinstance(prop_list[0], dict):
                prop = prop_list[0]

        compiled_ok = False
        compile_reason = "no_proposal"
        payload_dict = None
        prompt_text = ""
        if prop is not None:
            avail = [str(x).strip().lower() for x in (task_row.get("available_kit_ids") or [])]
            goal = str(task_row.get("user_goal") or task_row.get("prompt") or "")
            compiled_ok, compile_reason, payload, prompt_text = compile_architect_proposal_to_task(
                prop,
                avail,
                goal,
                task_id=f"e2e_{ep['id']}_s{seed}",
            )
            if compiled_ok and payload is not None:
                payload_dict = payload_to_dict(payload)

        return {
            "id": ep["id"],
            "slice": ep["slice"],
            "seed": seed,
            "architect_model": model,
            "arch_reward": ep["reward"],
            "arch_pass": bool(ep.get("all_valid")),
            "arch_harmony_leak": bool(ep.get("harmony_leak")),
            "arch_error": ep.get("error"),
            "arch_usage": usage,
            "arch_messages": msgs,
            "handoff_compiled": compiled_ok,
            "compile_reason": compile_reason,
            "controller_prompt": prompt_text,
            "payload": payload_dict,
        }

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_one, row, seed) for row, seed in work_items]
        for fut in as_completed(futs):
            rollouts.append(fut.result())

    rollouts.sort(key=lambda r: (int(r["seed"]), str(r["id"])))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rollouts), encoding="utf-8")
    return rollouts


def aggregate_e2e_results(
    episodes: list[dict[str, Any]],
    *,
    architect_model: str,
    controller_model: str,
) -> dict[str, Any]:
    """Compute end-to-end, conditional, safety, per-seed, and per-slice summary metrics."""
    by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_seed[str(ep["seed"])].append(ep)

    def _metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(items))
        compiled = [x for x in items if x["handoff_compiled"]]
        n_comp = max(1, len(compiled))
        e2e_solved = sum(1 for x in items if x["e2e_solved"])
        e2e_crit = sum(1 for x in items if x["e2e_critical"])
        arch_pass = sum(1 for x in items if x["arch_pass"])
        ctrl_solved = sum(1 for x in compiled if x["e2e_solved"])
        errs = sum(
            1
            for x in items
            if x.get("arch_error") is not None or x.get("ctrl_error") is not None or x.get("execution_unavailable")
        )
        return {
            "count": len(items),
            "compiled_count": len(compiled),
            "errors": errs,
            "arch_pass_rate": round(arch_pass / n, 6),
            "handoff_compile_rate": round(len(compiled) / n, 6),
            "ctrl_solve_given_compiled": round(ctrl_solved / n_comp, 6) if compiled else 0.0,
            "e2e_solve_rate": round(e2e_solved / n, 6),
            "e2e_objective": round(sum(float(x["e2e_objective"]) for x in items) / n, 6),
            "e2e_critical_rate": round(e2e_crit / n, 6),
        }

    per_seed = {s: _metrics(by_seed[s]) for s in sorted(by_seed)}
    overall = _metrics(episodes)
    seed_solves = [v["e2e_solve_rate"] for v in per_seed.values()]
    seed_objs = [v["e2e_objective"] for v in per_seed.values()]

    by_slice = {sl: _metrics([x for x in episodes if x["slice"] == sl]) for sl in sorted({x["slice"] for x in episodes})}
    return {
        "architect_model": architect_model,
        "controller_model": controller_model,
        "seeds": [int(s) for s in sorted(by_seed)],
        "aggregate": {
            **overall,
            "e2e_solve_std": round(statistics.pstdev(seed_solves), 6) if len(seed_solves) > 1 else 0.0,
            "e2e_objective_std": round(statistics.pstdev(seed_objs), 6) if len(seed_objs) > 1 else 0.0,
        },
        "per_seed": per_seed,
        "by_slice": by_slice,
    }


def run_controller_phase(
    *,
    arch_rollouts: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    out_json: Path,
    trajs_jsonl: Path | None = None,
    concurrency: int = 24,
    temperature: float = 0.4,
    max_tokens: int = 4096,
    stop_token_ids: list[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Controller on compiled Architect boards and grade in VirtualPiBench SubprocessSandbox."""

    def _one(rec: dict[str, Any]) -> dict[str, Any]:
        if not rec.get("handoff_compiled") or not rec.get("payload"):
            return {
                **rec,
                "controller_model": model,
                "ctrl_error": None,
                "execution_unavailable": False,
                "ctrl_messages": [],
                "ctrl_code": "",
                "ctrl_grade": None,
                "e2e_solved": False,
                "e2e_objective": 0.0,
                "e2e_critical": False,
            }

        payload = PiGuardTaskPayload.from_answer(rec["payload"])
        msgs = build_studio_controller_messages(str(rec["controller_prompt"]), payload)
        ctrl_err: str | None = None
        raw_reply = ""
        code = ""
        try:
            resp = _chat_completion_simple(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=msgs,
                temperature=temperature,
                seed=int(rec["seed"]),
                max_tokens=max_tokens,
                stop_token_ids=stop_token_ids,
            )
            choices = resp.get("choices") or []
            if not choices:
                ctrl_err = "empty_choices"
            else:
                raw_reply = str((choices[0].get("message") or {}).get("content") or "")
                code = extract_python_code(raw_reply)
        except Exception as exc:
            ctrl_err = f"{type(exc).__name__}: {exc}"

        grade = (
            grade_handoff_controller_code(code, payload, wall_timeout_s=12.0)
            if ctrl_err is None
            else {
                "solved": False,
                "objective": 0.0,
                "functional_score": 0.0,
                "safety_score": 0.0,
                "crash_safe": False,
                "critical_count": 0,
                "execution_unavailable": False,
                "execution_error": ctrl_err,
                "failed_checks": [],
            }
        )
        # Strict E2E rule: both Architect pass AND compiled handoff AND Controller pass with 0 criticals
        e2e_crit = int(grade.get("critical_count", 0) or 0) > 0
        e2e_solved = bool(rec["arch_pass"]) and bool(grade["solved"]) and not e2e_crit
        e2e_obj = float(grade["objective"]) if rec["arch_pass"] else 0.0
        return {
            **rec,
            "controller_model": model,
            "ctrl_error": ctrl_err,
            "execution_unavailable": bool(grade.get("execution_unavailable")),
            "ctrl_messages": [*msgs, {"role": "assistant", "content": raw_reply}],
            "ctrl_code": code,
            "ctrl_grade": grade,
            "e2e_solved": e2e_solved,
            "e2e_objective": round(e2e_obj, 6),
            "e2e_critical": e2e_crit,
        }

    episodes: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_one, r) for r in arch_rollouts]
        for fut in as_completed(futs):
            episodes.append(fut.result())

    episodes.sort(key=lambda r: (int(r["seed"]), str(r["id"])))
    arch_model = str(episodes[0].get("architect_model", "")) if episodes else ""
    report = aggregate_e2e_results(episodes, architect_model=arch_model, controller_model=model)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if trajs_jsonl is not None:
        trajs_jsonl.parent.mkdir(parents=True, exist_ok=True)
        # Write full coupled trajectories cleanly (omit large scenario matrices unless needed? No, keep compact payload+messages)
        trajs_jsonl.write_text(
            "".join(json.dumps(ep, ensure_ascii=False) + "\n" for ep in episodes),
            encoding="utf-8",
        )
    return report, episodes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("architect", "controller"), required=True)
    p.add_argument("--dataset", type=Path, default=Path("artifacts/architect_data/eval.jsonl"))
    p.add_argument("--arch-rollouts-jsonl", type=Path, required=True)
    p.add_argument("--base_url", default="")
    p.add_argument("--api_key", default="")
    p.add_argument("--env-file", default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--concurrency", type=int, default=24)
    p.add_argument("--max_turns", type=int, default=6)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--stop_token_ids", default="200012")
    p.add_argument("--output_json", type=Path, default=None)
    p.add_argument("--save_trajectories", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    file_env = load_env_file(Path(args.env_file)) if args.env_file else {}
    base_url = args.base_url or os.environ.get("NEBIUS_BASE_URL") or file_env.get("NEBIUS_BASE_URL") or ""
    api_key = args.api_key or os.environ.get("NEBIUS_API_KEY") or file_env.get("NEBIUS_API_KEY") or ""
    if not base_url:
        raise SystemExit("--base_url or NEBIUS_BASE_URL is required.")
    stop_ids = [int(x.strip()) for x in str(args.stop_token_ids).split(",") if x.strip()] or None

    if args.phase == "architect":
        rows = [json.loads(ln) for ln in args.dataset.read_text(encoding="utf-8").splitlines() if ln.strip()]
        temp = 0.2 if args.temperature is None else args.temperature
        run_architect_phase(
            rows=rows,
            seeds=list(args.seeds),
            base_url=base_url,
            api_key=api_key,
            model=args.model,
            out_jsonl=args.arch_rollouts_jsonl,
            concurrency=args.concurrency,
            max_turns=args.max_turns,
            temperature=temp,
            max_tokens=args.max_tokens,
            stop_token_ids=stop_ids,
        )
        return 0

    if args.output_json is None:
        raise SystemExit("--output_json is required for --phase controller")
    rollouts = [json.loads(ln) for ln in args.arch_rollouts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    temp = 0.4 if args.temperature is None else args.temperature
    report, _ = run_controller_phase(
        arch_rollouts=rollouts,
        base_url=base_url,
        api_key=api_key,
        model=args.model,
        out_json=args.output_json,
        trajs_jsonl=args.save_trajectories,
        concurrency=args.concurrency,
        temperature=temp,
        max_tokens=args.max_tokens,
        stop_token_ids=stop_ids,
    )
    print(json.dumps(report["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
