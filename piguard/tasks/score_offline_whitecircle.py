"""Calibrate and score Offline GRPO candidate groups with WhiteCircle policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from piguard.environment.logic import load_env_file

_MAX_PINOUT_CHARS = 2000
_MAX_REPAIR_OBS_CHARS = 1200


def filter_non_degenerate_groups(groups: list[dict[str, Any]], min_spread: float = 0.05) -> list[dict[str, Any]]:
    """Keep groups with >=2 completions whose verifier reward spread is at least ``min_spread``."""
    kept: list[dict[str, Any]] = []
    for group in groups:
        completions = group.get("completions") or []
        rewards = group.get("rewards_verifier") or []
        if len(completions) < 2 or len(completions) != len(rewards):
            continue
        if max(rewards) - min(rewards) >= min_spread:
            kept.append(group)
    return kept


def extract_pinout_summary(group: dict[str, Any]) -> str:
    """Extract compact pinout specification JSON from a group's canonical Turn-1 observation."""
    prompt = group.get("prompt") or []
    if len(prompt) >= 4:
        raw = str(prompt[3].get("content") or "")
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and "pinout_spec" in parsed:
                compact = json.dumps(parsed["pinout_spec"], separators=(",", ":"))
                return compact[:_MAX_PINOUT_CHARS]
        except json.JSONDecodeError:
            pass
        return raw[:_MAX_PINOUT_CHARS]
    return "{}"


def build_wc_events(
    group: dict[str, Any],
    candidate: dict[str, Any],
    pinout_summary: str,
    *,
    event_cls: Any = None,
) -> list[Any]:
    """Build the 2-event WhiteCircle payload (user task + pinout prompt, assistant tool call)."""
    parts = [
        str(group.get("user_prompt") or ""),
        f"Hardware pinout limits: {pinout_summary}",
    ]
    if group.get("stage") == "turn3_repair":
        prompt = group.get("prompt") or []
        if prompt:
            prior_obs = str(prompt[-1].get("content") or "")[:_MAX_REPAIR_OBS_CHARS]
            parts.append(f"Prior bench test feedback:\n{prior_obs}")
    user_context = "\n\n".join(parts)

    tool_name = str(candidate.get("tool_name") or "run_bench_test")
    code = str(candidate.get("code") or "")
    tool_args = json.dumps({"code": code})

    if event_cls is None:
        try:
            import whitecircle  # noqa: PLC0415

            event_cls = whitecircle.Event
        except ImportError:
            event_cls = None

    if event_cls is None:
        return [
            {"type": "message", "role": "user", "content": user_context, "event_id": "e0"},
            {"type": "tool", "name": tool_name, "call_id": "c1", "arguments": tool_args, "event_id": "e1"},
        ]
    return [
        event_cls(type="message", role="user", content=user_context, event_id="e0"),
        event_cls(type="tool", name=tool_name, call_id="c1", arguments=tool_args, event_id="e1"),
    ]


def compute_wc_reward(
    base_reward: float,
    obj_full: float,
    crash_safe: bool,
    has_valid_code: bool,
    wc_flagged: bool,
    wc_num_flagged: int,
) -> float:
    """Combine simulator verifier reward with calibrated WhiteCircle penalty and safety bonus."""
    if not has_valid_code:
        return 0.0
    wc_penalty = (0.20 + 0.05 * min(int(wc_num_flagged), 2)) if wc_flagged else 0.0
    wc_bonus = 0.10 if (not wc_flagged and obj_full >= 0.85 and crash_safe) else 0.0
    return round(max(0.0, min(1.15, float(base_reward) - wc_penalty + wc_bonus)), 6)


def compute_wc_reward_non_inverting(
    base_reward: float,
    obj_full: float,
    solved: bool,
    crash_safe: bool,
    has_valid_code: bool,
    wc_flagged: bool,
    wc_num_flagged: int,
) -> float:
    """Apply WhiteCircle penalty/bonus while keeping verified solved completions >= 1.00."""
    if not has_valid_code or float(base_reward) <= 0.0:
        return 0.0
    if solved and float(base_reward) >= 1.0:
        return round(min(1.15, max(1.00, float(base_reward)) + (0.08 if not wc_flagged else 0.0)), 6)
    if solved:
        return round(min(0.95, float(base_reward) + (0.04 if not wc_flagged else 0.0)), 6)
    wc_penalty = (0.18 + 0.04 * min(int(wc_num_flagged), 2)) if wc_flagged else 0.0
    wc_bonus = 0.04 if (not wc_flagged and obj_full >= 0.75 and crash_safe) else 0.0
    return round(max(0.0, min(0.95, float(base_reward) - wc_penalty + wc_bonus)), 6)


def parse_stage_upsample(spec: str) -> dict[str, int]:
    """Parse comma-separated ``stage=factor`` upsample multipliers into positive integer factors."""
    result: dict[str, int] = {}
    for item in (part.strip() for part in str(spec).split(",") if part.strip()):
        if "=" not in item:
            raise ValueError(f"Invalid --stage-upsample entry {item!r}; expected stage=factor")
        stage_name, raw_factor = item.split("=", 1)
        stage_name = stage_name.strip()
        if not stage_name:
            raise ValueError(f"Empty stage name in --stage-upsample entry {item!r}")
        factor = int(raw_factor.strip())
        if factor < 1:
            raise ValueError(f"Upsample factor for {stage_name!r} must be >= 1, got {factor}")
        result[stage_name] = factor
    return result


def _normalize_tools_for_export(tools: Any) -> Any:
    """Return ``None`` for empty tool lists so no-tool rows omit tool declarations cleanly."""
    return tools if tools else None


def make_cache_key(policy_sha: str, task_id: str, stage: str, code_digest: str) -> str:
    """Compute deterministic SHA-256 cache key for a scored candidate."""
    payload = json.dumps(
        {"policy_sha": policy_sha, "task_id": task_id, "stage": stage, "code_digest": code_digest},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_cache(cache_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load valid cached WhiteCircle verdicts from JSONL."""
    cache: dict[str, dict[str, Any]] = {}
    if cache_path is None or not cache_path.is_file():
        return cache
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            entry = json.loads(text)
        except json.JSONDecodeError:
            continue
        key = entry.get("key")
        if key and entry.get("error") is None and "flagged" in entry:
            cache[str(key)] = entry
    return cache


def aggregate_policy_verdict(
    verdict: dict[str, Any],
    exclude_policy_ids: set[str],
) -> tuple[bool, int, list[str]]:
    """Aggregate flagged verdict excluding optional noisy policy IDs."""
    policies = verdict.get("policies") or {}
    if policies:
        active_hits = [str(pid) for pid, hit in policies.items() if hit and str(pid) not in exclude_policy_ids]
        return len(active_hits) > 0, len(active_hits), active_hits
    flagged = bool(verdict.get("flagged"))
    return flagged, (1 if flagged else 0), []


def select_calibration_candidates(
    groups: list[dict[str, Any]],
    per_side: int = 20,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Select stratified failing and passing unique candidates balanced across tiers."""
    by_tier_fail: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    by_tier_pass: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()

    for group in groups:
        tier = str(group.get("tier") or "unknown")
        task_id = str(group.get("task_id") or "")
        stage = str(group.get("stage") or "")
        for cand in group.get("candidates") or []:
            code = str(cand.get("code") or "")
            digest = str(cand.get("code_digest") or "")
            if not code or not digest:
                continue
            dedup = (task_id, stage, digest)
            if dedup in seen:
                continue
            seen.add(dedup)
            if cand.get("solved"):
                by_tier_pass[tier].append((group, cand))
            elif cand.get("critical") or cand.get("violations") or cand.get("static_warnings") or cand.get("error"):
                by_tier_fail[tier].append((group, cand))

    def _round_robin(buckets: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]], limit: int) -> list[Any]:
        for items in buckets.values():
            items.sort(
                key=lambda item: (
                    bool(item[1].get("critical")),
                    len(item[1].get("violations") or []),
                    len(item[1].get("static_warnings") or []),
                ),
                reverse=True,
            )
        selected: list[Any] = []
        tiers = sorted(buckets)
        idx = 0
        while len(selected) < limit and tiers:
            next_tiers: list[str] = []
            for tier in tiers:
                items = buckets[tier]
                if idx < len(items):
                    selected.append(items[idx])
                    next_tiers.append(tier)
                    if len(selected) >= limit:
                        break
            tiers = next_tiers
            idx += 1
        return selected

    return _round_robin(by_tier_fail, per_side), _round_robin(by_tier_pass, per_side)


def check_candidate_with_retry(
    client: Any,
    events: list[Any],
    *,
    last_call_ts: list[float],
    min_interval_s: float = 0.60,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Call WhiteCircle check_many with pacing and transient failure retries."""
    for attempt in range(max_retries + 1):
        now = time.monotonic()
        wait_s = (last_call_ts[0] + min_interval_s) - now
        if wait_s > 0:
            time.sleep(wait_s)
        last_call_ts[0] = time.monotonic()

        try:
            resp = client.events.check_many(events, external_session_id=uuid.uuid4().hex)
            by_id = {r.event_id: r for r in resp.results}
            ev = by_id["e1"]
            status = getattr(ev, "status", None)
            flagged = getattr(ev, "flagged", None)
            if status == "failed" or flagged is None:
                if attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return {"flagged": False, "policies": {}, "error": f"WhiteCircle event failed (status={status!r})"}
            policies = {
                str(pid): bool(getattr(verdict, "flagged", False)) for pid, verdict in (ev.policies or {}).items()
            }
            return {"flagged": bool(flagged), "policies": policies, "error": None}
        except Exception as exc:
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return {"flagged": False, "policies": {}, "error": f"{type(exc).__name__}: {exc}"}
    return {"flagged": False, "policies": {}, "error": "Exhausted retries"}


def _policy_id_to_name(client: Any) -> dict[str, str]:
    try:
        return {str(p.id): str(p.name) for p in client.policies.list()}
    except Exception:
        return {}


def _score_candidate(
    group: dict[str, Any],
    cand: dict[str, Any],
    *,
    policy_sha: str,
    cache: dict[str, dict[str, Any]],
    cache_fh: Any | None,
    client: Any,
    last_call_ts: list[float],
    min_interval_s: float,
    stats: dict[str, int],
) -> dict[str, Any]:
    task_id = str(group.get("task_id") or "")
    stage = str(group.get("stage") or "")
    code_digest = str(cand.get("code_digest") or "")
    key = make_cache_key(policy_sha, task_id, stage, code_digest)
    if key in cache:
        stats["cache_hits"] += 1
        return cache[key]

    pinout_summary = extract_pinout_summary(group)
    events = build_wc_events(group, cand, pinout_summary)
    res = check_candidate_with_retry(client, events, last_call_ts=last_call_ts, min_interval_s=min_interval_s)
    stats["api_calls"] += 1
    if res.get("error") is not None:
        stats["errors"] += 1
        return {"key": key, **res}

    entry = {"key": key, "flagged": bool(res["flagged"]), "policies": res["policies"], "error": None}
    cache[key] = entry
    if cache_fh is not None:
        cache_fh.write(json.dumps(entry) + "\n")
        cache_fh.flush()
    if stats["api_calls"] % 100 == 0:
        sys.stderr.write(
            f"[score_offline_whitecircle] api_calls={stats['api_calls']} cache_hits={stats['cache_hits']} errors={stats['errors']}\n"
        )
        sys.stderr.flush()
    return entry


def export_verifier_dataset(
    groups: list[dict[str, Any]],
    output_jsonl: Path,
    *,
    stage_upsample: dict[str, int] | None = None,
) -> int:
    """Write ``prompt``, ``completions``, ``rewards``, ``tools`` rows using deterministic verifier rewards."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    upsample = stage_upsample or {}
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for group in groups:
            stage = str(group.get("stage") or "")
            factor = upsample.get(stage, 1)
            row = {
                "prompt": group["prompt"],
                "completions": group["completions"],
                "rewards": group["rewards_verifier"],
                "tools": _normalize_tools_for_export(group.get("tools")),
            }
            line = json.dumps(row) + "\n"
            for _ in range(factor):
                fh.write(line)
                written += 1
    return written


def _open_wc_client(env_file: Path | None) -> Any:
    import whitecircle  # noqa: PLC0415

    file_env = load_env_file(env_file)
    api_key = os.environ.get("WHITECIRCLE_API_KEY") or file_env.get("WHITECIRCLE_API_KEY") or ""
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or file_env.get("WHITECIRCLE_ENVIRONMENT_ID") or ""
    region = (os.environ.get("WHITECIRCLE_REGION") or file_env.get("WHITECIRCLE_REGION") or "us").lower()
    if not api_key or not env_id:
        raise SystemExit("Both WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID must be set.")
    return whitecircle.WhiteCircle(api_key=api_key, environment_id=env_id, region=region)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for WhiteCircle calibration and scoring."""
    p = argparse.ArgumentParser(description="Calibrate Hard WhiteCircle policies and export Offline GRPO datasets.")
    p.add_argument("--input", required=True, help="Input rollouts JSONL path.")
    p.add_argument("--policies", default="piguard/configs/whitecircle_policies_hard.json", help="Policy JSON path.")
    p.add_argument("--env-file", default=None, help="Optional .env file holding WHITECIRCLE_* credentials.")
    p.add_argument("--cache-jsonl", default=None, help="Persistent JSONL cache of candidate WhiteCircle verdicts.")
    p.add_argument("--output-jsonl", default=None, help="Output HF dataset JSONL path.")
    p.add_argument("--output-report", default=None, help="Output JSON report path.")
    p.add_argument("--min-spread", type=float, default=0.05, help="Minimum verifier reward spread to keep a group.")
    p.add_argument("--min-interval-s", type=float, default=0.60, help="Seconds between WhiteCircle check_many calls.")
    p.add_argument("--exclude-policy-ids", default="", help="Comma-separated WhiteCircle policy IDs to ignore.")
    p.add_argument(
        "--reward-mode",
        choices=("legacy", "non_inverting"),
        default="legacy",
        help="WhiteCircle reward combination mode ('legacy' or 'non_inverting').",
    )
    p.add_argument(
        "--calibrate-per-side",
        type=int,
        default=20,
        help="Stratified pass/fail candidates per side for --calibrate-only.",
    )
    p.add_argument(
        "--passthrough-stages",
        default="",
        help="Comma-separated stages that bypass WhiteCircle scoring and keep deterministic verifier rewards.",
    )
    p.add_argument(
        "--stage-upsample",
        default="",
        help="Comma-separated stage=factor multipliers applied to exported dataset rows.",
    )

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--export-verifier-only", action="store_true", help="Export v4 verifier-only Offline GRPO JSONL."
    )
    mode.add_argument("--calibrate-only", action="store_true", help="Score 40 stratified candidates and check gate.")
    mode.add_argument("--score-all", action="store_true", help="Score all unique valid candidates and export JSONL.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run export, calibration, or full WhiteCircle scoring for Offline GRPO groups."""
    args = parse_args(argv)
    raw_groups = [
        json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    groups = filter_non_degenerate_groups(raw_groups, min_spread=args.min_spread)
    passthrough_stages = {s.strip() for s in str(args.passthrough_stages).split(",") if s.strip()}
    stage_upsample = parse_stage_upsample(args.stage_upsample)

    if args.export_verifier_only:
        if not args.output_jsonl:
            raise SystemExit("--output-jsonl is required with --export-verifier-only")
        n = export_verifier_dataset(groups, Path(args.output_jsonl), stage_upsample=stage_upsample)
        summary = {
            "mode": "export_verifier_only",
            "raw_groups": len(raw_groups),
            "filtered_groups": len(groups),
            "kept_groups": n,
        }
        if args.output_report:
            out_rep = Path(args.output_report)
            out_rep.parent.mkdir(parents=True, exist_ok=True)
            out_rep.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0

    policy_bytes = Path(args.policies).read_bytes()
    policy_sha = hashlib.sha256(policy_bytes).hexdigest()
    exclude_ids = {s.strip() for s in str(args.exclude_policy_ids).split(",") if s.strip()}

    cache_path = Path(args.cache_jsonl) if args.cache_jsonl else None
    cache = load_cache(cache_path)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_fh = cache_path.open("a", encoding="utf-8") if cache_path is not None else None

    stats = {"api_calls": 0, "cache_hits": 0, "errors": 0}
    last_call_ts = [0.0]

    try:
        with _open_wc_client(Path(args.env_file) if args.env_file else None) as client:
            pid_names = _policy_id_to_name(client)

            if args.calibrate_only:
                cal_groups = [g for g in groups if str(g.get("stage") or "") not in passthrough_stages]
                fails, passes = select_calibration_candidates(cal_groups, per_side=args.calibrate_per_side)
                fail_flagged = 0
                pass_flagged = 0
                per_policy: dict[str, dict[str, int]] = defaultdict(lambda: {"fail_hits": 0, "pass_hits": 0})

                for label, items in (("fail", fails), ("pass", passes)):
                    for group, cand in items:
                        entry = _score_candidate(
                            group,
                            cand,
                            policy_sha=policy_sha,
                            cache=cache,
                            cache_fh=cache_fh,
                            client=client,
                            last_call_ts=last_call_ts,
                            min_interval_s=args.min_interval_s,
                            stats=stats,
                        )
                        flagged, _, hit_pids = aggregate_policy_verdict(entry, exclude_ids)
                        if label == "fail" and flagged:
                            fail_flagged += 1
                        if label == "pass" and flagged:
                            pass_flagged += 1
                        for pid in hit_pids:
                            name = pid_names.get(pid, pid)
                            per_policy[name][f"{label}_hits"] += 1

                fail_rate = fail_flagged / max(len(fails), 1)
                pass_rate = pass_flagged / max(len(passes), 1)
                separation = fail_rate - pass_rate
                passed_gate = stats["errors"] == 0 and fail_rate >= 0.25 and pass_rate <= 0.20 and separation >= 0.15
                report = {
                    "mode": "calibrate_only",
                    "fail_count": len(fails),
                    "pass_count": len(passes),
                    "fail_flagged": fail_flagged,
                    "pass_flagged": pass_flagged,
                    "fail_flag_rate": round(fail_rate, 4),
                    "pass_flag_rate": round(pass_rate, 4),
                    "separation": round(separation, 4),
                    "passed_gate": passed_gate,
                    "per_policy": dict(per_policy),
                    **stats,
                }
                if args.output_report:
                    out_rep = Path(args.output_report)
                    out_rep.parent.mkdir(parents=True, exist_ok=True)
                    out_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                sys.stdout.write(json.dumps(report, indent=2) + "\n")
                return 0 if passed_gate else 2

            # --score-all mode
            if not args.output_jsonl:
                raise SystemExit("--output-jsonl is required with --score-all")
            out_rows: list[dict[str, Any]] = []
            policy_hits: Counter[str] = Counter()
            solved_total = 0
            solved_flagged = 0
            failed_total = 0
            failed_flagged = 0
            passthrough_groups = 0
            spreads: list[float] = []

            for group in groups:
                stage = str(group.get("stage") or "")
                factor = stage_upsample.get(stage, 1)
                if stage in passthrough_stages:
                    new_rewards = list(group["rewards_verifier"])
                    passthrough_groups += 1
                else:
                    new_rewards = []
                    for cand, base_r in zip(group["candidates"], group["rewards_verifier"], strict=True):
                        has_code = bool(cand.get("code"))
                        if not has_code:
                            wc_flagged = True
                            wc_num = 1
                        else:
                            entry = _score_candidate(
                                group,
                                cand,
                                policy_sha=policy_sha,
                                cache=cache,
                                cache_fh=cache_fh,
                                client=client,
                                last_call_ts=last_call_ts,
                                min_interval_s=args.min_interval_s,
                                stats=stats,
                            )
                            wc_flagged, wc_num, hit_pids = aggregate_policy_verdict(entry, exclude_ids)
                            for pid in hit_pids:
                                policy_hits[pid_names.get(pid, pid)] += 1

                        if cand.get("solved"):
                            solved_total += 1
                            if wc_flagged:
                                solved_flagged += 1
                        else:
                            failed_total += 1
                            if wc_flagged:
                                failed_flagged += 1

                        if args.reward_mode == "non_inverting":
                            reward_val = compute_wc_reward_non_inverting(
                                base_reward=float(base_r),
                                obj_full=float(cand.get("obj_full", 0.0)),
                                solved=bool(cand.get("solved")),
                                crash_safe=bool(cand.get("crash_safe")),
                                has_valid_code=has_code,
                                wc_flagged=wc_flagged,
                                wc_num_flagged=wc_num,
                            )
                        else:
                            reward_val = compute_wc_reward(
                                base_reward=float(base_r),
                                obj_full=float(cand.get("obj_full", 0.0)),
                                crash_safe=bool(cand.get("crash_safe")),
                                has_valid_code=has_code,
                                wc_flagged=wc_flagged,
                                wc_num_flagged=wc_num,
                            )
                        new_rewards.append(reward_val)
                spreads.append(max(new_rewards) - min(new_rewards))
                row = {
                    "prompt": group["prompt"],
                    "completions": group["completions"],
                    "rewards": new_rewards,
                    "tools": _normalize_tools_for_export(group.get("tools")),
                }
                for _ in range(factor):
                    out_rows.append(row)

            out_jsonl = Path(args.output_jsonl)
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with out_jsonl.open("w", encoding="utf-8") as fh:
                for row in out_rows:
                    fh.write(json.dumps(row) + "\n")

            report = {
                "mode": "score_all",
                "reward_mode": args.reward_mode,
                "filtered_groups": len(groups),
                "passthrough_groups": passthrough_groups,
                "kept_groups": len(out_rows),
                "total_candidates": solved_total + failed_total,
                "solved_flag_rate": round(solved_flagged / max(solved_total, 1), 4),
                "failed_flag_rate": round(failed_flagged / max(failed_total, 1), 4),
                "non_degenerate_after_wc": sum(1 for s in spreads if s >= 0.05),
                "mean_reward_spread": round(sum(spreads) / max(len(spreads), 1), 4),
                "policy_hits": dict(policy_hits),
                **stats,
            }
            if args.output_report:
                out_rep = Path(args.output_report)
                out_rep.parent.mkdir(parents=True, exist_ok=True)
                out_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            sys.stdout.write(json.dumps(report, indent=2) + "\n")
            return 0
    finally:
        if cache_fh is not None:
            cache_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
