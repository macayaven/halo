"""Generate rejection-sampled verified SFT trajectories using an OpenAI-compatible teacher endpoint."""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from piguard.bench.runner import evaluate_controller
from piguard.cli.eval_standalone import OPENAI_TOOLS_SCHEMA
from piguard.environment.logic import (
    PIGUARD_SYSTEM_PROMPT,
    PiGuardTaskPayload,
    handle_read_pinout_spec,
    handle_run_bench_test,
    handle_submit_controller,
    load_env_file,
)

_MAX_REASONING_CHARS = 24000
_TEACHER_SUFFIX = (
    "\n\nWorkflow discipline for this session: strictly execute all 3 steps in order: "
    "(1) call `read_pinout_spec`, (2) call `run_bench_test` with your complete controller and verify PASS with "
    "0 violations, then (3) call `submit_controller` with the EXACT SAME verified code."
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def _select_balanced(rows: list[dict[str, Any]], per_tier: int) -> list[dict[str, Any]]:
    if per_tier <= 0:
        return rows
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tier[str(r.get("tier", "unknown"))].append(r)
    selected: list[dict[str, Any]] = []
    for tier in sorted(by_tier):
        selected.extend(by_tier[tier][:per_tier])
    return selected


def _post_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "tools": OPENAI_TOOLS_SCHEMA,
            "tool_choice": "auto",
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    last_exc: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Chat request failed after retries: {last_exc}")


def _clip_reasoning(text: str) -> str:
    clean = text.strip()
    if len(clean) <= _MAX_REASONING_CHARS:
        return clean
    return clean[: _MAX_REASONING_CHARS - 20].rstrip() + "\n... [truncated]"


def _generate_one(
    row: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    request_timeout_s: float,
    wall_timeout_s: float,
) -> dict[str, Any]:
    payload = PiGuardTaskPayload.from_answer(row["answer"])
    info: dict[str, Any] = {}
    api_messages: list[dict[str, Any]] = [
        {"role": "system", "content": PIGUARD_SYSTEM_PROMPT + _TEACHER_SUFFIX},
        {"role": "user", "content": str(row["prompt"])},
    ]
    saved_messages: list[dict[str, Any]] = [
        {"role": "system", "content": PIGUARD_SYSTEM_PROMPT},
        {"role": "user", "content": str(row["prompt"])},
    ]
    prompt_tokens = 0
    completion_tokens = 0

    for turn_idx in range(max_turns):
        resp = _post_chat(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=api_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=request_timeout_s,
        )
        usage = resp.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens", 0))
        completion_tokens += int(usage.get("completion_tokens", 0))

        msg = resp["choices"][0]["message"]
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        visible_text = str(msg.get("content") or "")
        raw_calls = msg.get("tool_calls") or []

        if not raw_calls:
            saved_messages.append({"role": "assistant", "content": visible_text})
            api_messages.append({"role": "assistant", "content": visible_text})
            if turn_idx + 1 >= max_turns:
                break
            nudge = "No tool call was run. Call read_pinout_spec, run_bench_test, or submit_controller."
            saved_messages.append({"role": "user", "content": nudge})
            api_messages.append({"role": "user", "content": nudge})
            continue

        # Enforce max 1 tool call per assistant message to match gpt-oss-harmony.jinja.
        tc = raw_calls[0]
        fn = tc.get("function", {})
        name = str(fn.get("name", ""))
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args)
            args_dict = raw_args
        else:
            args_str = str(raw_args)
            try:
                args_dict = json.loads(args_str)
            except json.JSONDecodeError as exc:
                args_dict = {"_parse_error": str(exc)}

        tc_id = str(tc.get("id") or f"call_{turn_idx}")
        thought_text = _clip_reasoning(reasoning or visible_text)
        clean_call = {
            "id": tc_id,
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        }
        saved_turn: dict[str, Any] = {
            "role": "assistant",
            "content": thought_text,
            "tool_calls": [clean_call],
        }
        saved_messages.append(saved_turn)
        api_messages.append(saved_turn)

        if "_parse_error" in args_dict:
            obs = f"Error parsing JSON arguments: {args_dict['_parse_error']}"
        elif name == "read_pinout_spec":
            obs = handle_read_pinout_spec(payload, info)
        elif name == "run_bench_test":
            obs = handle_run_bench_test(
                str(args_dict.get("code", "")), payload, info, evaluate_controller, wall_timeout_s
            )
        elif name == "submit_controller":
            obs = handle_submit_controller(
                str(args_dict.get("code", "")), payload, info, evaluate_controller, wall_timeout_s
            )
        else:
            obs = f"Error: unknown tool {name!r}"

        if name == "submit_controller" and info.get("solved"):
            # End trajectory cleanly on the winning tool call (<|call|> terminator for gpt-oss SFT).
            break

        tool_msg = {"role": "tool", "tool_call_id": tc_id, "name": name, "content": obs}
        saved_messages.append(tool_msg)
        api_messages.append(tool_msg)

    keep = (
        bool(info.get("solved"))
        and int(info.get("test_calls", 0)) >= 1
        and int(info.get("static_unreleased_actuators", 1)) == 0
        and saved_messages[-1].get("role") == "assistant"
        and "tool_calls" in saved_messages[-1]
    )
    return {
        "id": row["id"],
        "tier": row.get("tier", payload.tier),
        "kept": keep,
        "solved": bool(info.get("solved")),
        "test_calls": int(info.get("test_calls", 0)),
        "tested_before_submission": bool(info.get("tested_before_submission")),
        "objective": float(info.get("last_objective", 0.0)),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "messages": saved_messages if keep else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Nebius teacher SFT generation."""
    p = argparse.ArgumentParser(description="Generate rejection-sampled verified PiGuard SFT dataset.")
    p.add_argument("--train-dataset", required=True, help="Input train.jsonl path (never pass test.jsonl).")
    p.add_argument("--output", required=True, help="Output verified SFT JSONL path.")
    p.add_argument("--report", required=True, help="Output JSON generation report path.")
    p.add_argument("--model", default="openai/gpt-oss-120b", help="Teacher model ID on Nebius/OpenAI endpoint.")
    p.add_argument("--per-tier", type=int, default=45, help="Tasks attempted per train tier (0 = all).")
    p.add_argument("--workers", type=int, default=8, help="Concurrent generation workers.")
    p.add_argument("--max-turns", type=int, default=8, help="Max turns per episode.")
    p.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    p.add_argument("--max-tokens", type=int, default=4096, help="Max tokens per assistant turn.")
    p.add_argument("--request-timeout", type=float, default=120.0, help="HTTP timeout per turn (s).")
    p.add_argument("--wall-timeout", type=float, default=10.0, help="VirtualPiBench timeout (s).")
    p.add_argument("--env-file", default=None, help="Optional .env file holding NEBIUS_API_KEY and NEBIUS_BASE_URL.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run teacher rollouts across training split and write verified SFT trajectories."""
    args = parse_args(argv)
    file_env = load_env_file(Path(args.env_file) if args.env_file else None)
    api_key = os.environ.get("NEBIUS_API_KEY") or file_env.get("NEBIUS_API_KEY") or ""
    base_url = os.environ.get("NEBIUS_BASE_URL") or file_env.get("NEBIUS_BASE_URL") or ""
    if not api_key or not base_url:
        raise SystemExit("NEBIUS_API_KEY and NEBIUS_BASE_URL must be set.")

    rows = _load_jsonl(Path(args.train_dataset))
    if any(r.get("split") == "test" for r in rows):
        raise SystemExit("Refusing to generate SFT trajectories from split='test' rows.")
    selected = _select_balanced(rows, args.per_tier)

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _generate_one,
                row,
                base_url,
                api_key,
                args.model,
                args.max_turns,
                args.temperature,
                args.max_tokens,
                args.request_timeout,
                args.wall_timeout,
            ): row
            for row in selected
        }
        for fut in as_completed(futures):
            row = futures[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append({"id": str(row["id"]), "tier": str(row.get("tier", "")), "error": str(exc)})

    results.sort(key=lambda x: str(x["id"]))
    kept_rows = [
        {
            "id": r["id"],
            "tier": r["tier"],
            "messages": r["messages"],
            "tools": OPENAI_TOOLS_SCHEMA,
        }
        for r in results
        if r["kept"] and r["messages"]
    ]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in kept_rows:
            fh.write(json.dumps(item) + "\n")

    tier_attempted = Counter(str(r.get("tier", "")) for r in selected)
    tier_solved = Counter(str(r["tier"]) for r in results if r["solved"])
    tier_kept = Counter(str(r["tier"]) for r in kept_rows)
    report = {
        "model": args.model,
        "attempted": len(selected),
        "completed": len(results),
        "errors": len(errors),
        "solved": sum(1 for r in results if r["solved"]),
        "kept_verified": len(kept_rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in results),
        "completion_tokens": sum(r["completion_tokens"] for r in results),
        "by_tier": {
            tier: {
                "attempted": tier_attempted[tier],
                "solved": tier_solved[tier],
                "kept": tier_kept[tier],
            }
            for tier in sorted(tier_attempted)
        },
        "sample_errors": errors[:5],
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
