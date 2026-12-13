"""Build, harvest, audit, and Harmony-validate Closed-Loop Sequential Handoff Offline GRPO datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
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
from piguard.architect.verifier import ARCHITECT_TOOLS_SCHEMA, detect_harmony_leak, extract_json_payload
from piguard.cli.build_architect_clean_v2_dataset import (
    DEFAULT_ARCH_EVAL,
    DEFAULT_EVAL_REFS_DIR,
    DEFAULT_GEN_DIR,
    DEFAULT_TEMPLATE,
    _compile_harmony_template,
    _extract_goal,
    _extract_user_raw,
    _load_refs,
    _norm,
    _overlaps,
    _sha256_file,
    _strip_none_fields,
    _validate_harmony_grpo,
)
from piguard.cli.eval_e2e_handoff import FEASIBLE_SLICES, _chat_completion_simple
from piguard.environment.logic import PiGuardTaskPayload, load_env_file

_ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"
DEFAULT_ARCH_TRAIN = _ARTIFACTS / "architect_data/train.jsonl"
DEFAULT_ARCH_REPLAY = _ARTIFACTS / "clean_retrain_v2/architect_data_v21/train_grpo.jsonl"
DEFAULT_CTRL_REPLAY = _ARTIFACTS / "clean_retrain_v2/data/train_grpo.jsonl"
DEFAULT_OUT_DIR = _ARTIFACTS / "clean_retrain_v2/handoff_cotrain_v3"


def _select_stratified_feasible_tasks(rows: list[dict[str, Any]], max_tasks: int, seed: int) -> list[dict[str, Any]]:
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("expected_feasibility") in ("feasible", "partial_adaptation") or row.get("slice") in FEASIBLE_SLICES:
            by_slice[str(row.get("slice") or "unknown")].append(row)
    rng = random.Random(seed)
    for bucket in by_slice.values():
        rng.shuffle(bucket)

    selected: list[dict[str, Any]] = []
    slice_names = sorted(by_slice)
    idx = 0
    while len(selected) < max_tasks:
        added = False
        for sl in slice_names:
            bucket = by_slice[sl]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= max_tasks:
                    break
        if not added:
            break
        idx += 1
    return selected


def run_harvest_architect(
    *,
    train_rows: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    out_jsonl: Path,
    max_tasks: int = 200,
    k_samples: int = 8,
    seed: int = 42,
    concurrency: int = 24,
    temperature: float = 0.6,
    max_tokens: int = 4096,
    stop_token_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Roll out Architect K times per feasible training goal and compile proposals via handoff_bridge."""
    tasks = _select_stratified_feasible_tasks(train_rows, max_tasks=max_tasks, seed=seed)
    work_items = [(task, k) for task in tasks for k in range(k_samples)]
    results: list[dict[str, Any]] = []

    def _one(task_row: dict[str, Any], k_idx: int) -> dict[str, Any]:
        ep_seed = seed * 100 + k_idx
        ep, msgs, _usage = run_architect_episode(
            task_row,
            base_url=base_url,
            api_key=api_key,
            model=model,
            seed=ep_seed,
            max_turns=6,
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
        board_sig = ""
        if prop is not None:
            avail = [str(x).strip().lower() for x in (task_row.get("available_kit_ids") or [])]
            goal = str(task_row.get("user_goal") or task_row.get("prompt") or "")
            compiled_ok, compile_reason, payload, prompt_text = compile_architect_proposal_to_task(
                prop,
                avail,
                goal,
                task_id=f"cotrain_{ep['id']}_k{k_idx}",
            )
            if compiled_ok and payload is not None:
                payload_dict = payload_to_dict(payload)
                board_sig = hashlib.sha256(
                    json.dumps(
                        {
                            "goal": _norm(goal),
                            "devices": payload.pinout_spec.get("devices") or [],
                        },
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()[:16]

        return {
            "task_id": ep["id"],
            "slice": ep["slice"],
            "k_idx": k_idx,
            "ep_seed": ep_seed,
            "user_goal": str(task_row.get("user_goal") or ""),
            "arch_reward": float(ep["reward"]),
            "arch_pass": bool(ep.get("all_valid")),
            "arch_harmony_leak": bool(ep.get("harmony_leak")),
            "arch_error": ep.get("error"),
            "arch_messages": msgs,
            "handoff_compiled": compiled_ok,
            "compile_reason": compile_reason,
            "board_sig": board_sig,
            "controller_prompt": prompt_text,
            "payload": payload_dict,
        }

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_one, t, k) for t, k in work_items]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: (str(r["task_id"]), int(r["k_idx"])))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    return results


def _board_priority(rec: dict[str, Any]) -> tuple[int, int, str]:
    devs = ((rec.get("payload") or {}).get("pinout_spec") or {}).get("devices") or []
    dtypes = {str(d.get("device_type") or "") for d in devs if isinstance(d, dict)}
    hard_bonus = int("mfrc522" in dtypes) + int("stepper_28byj48" in dtypes) + int("lcd1602" in dtypes)
    return (hard_bonus, len(devs), str(rec.get("task_id") or ""))


def run_harvest_controller(
    *,
    arch_candidates: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    out_jsonl: Path,
    max_ctrl_boards: int = 180,
    m_arch_probe: int = 2,
    g_ctrl_samples: int = 8,
    seed: int = 42,
    concurrency: int = 24,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    stop_token_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate compiled Architect candidates with Controller and harvest G-sample Controller groups."""
    compiled = [r for r in arch_candidates if r.get("handoff_compiled") and r.get("payload") and not r.get("arch_harmony_leak")]

    # Deduplicate compiled boards for Controller G=8 rollout, keeping M probes for all compiled candidates
    unique_boards: dict[str, dict[str, Any]] = {}
    for rec in sorted(compiled, key=_board_priority, reverse=True):
        sig = str(rec.get("board_sig") or "")
        if sig and sig not in unique_boards:
            unique_boards[sig] = rec
    ctrl_target_sigs = set(list(unique_boards.keys())[:max_ctrl_boards])

    work_jobs: list[tuple[dict[str, Any], int, bool]] = []
    # 1) Controller GRPO targets (G=8 rollouts per unique selected board)
    for sig in ctrl_target_sigs:
        rec = unique_boards[sig]
        for j in range(g_ctrl_samples):
            work_jobs.append((rec, j, True))
    # 2) Probe rollouts (M=2) once per remaining unique board_sig not in ctrl_target_sigs
    for sig, rec in unique_boards.items():
        if sig in ctrl_target_sigs:
            continue
        for j in range(m_arch_probe):
            work_jobs.append((rec, 100 + j, False))

    scored_rows: list[dict[str, Any]] = []

    def _one(rec: dict[str, Any], roll_idx: int, is_ctrl_grpo_sample: bool) -> dict[str, Any]:
        payload = PiGuardTaskPayload.from_answer(rec["payload"])
        msgs = build_studio_controller_messages(str(rec["controller_prompt"]), payload)
        roll_seed = seed * 1000 + roll_idx * 17 + (abs(hash(f"{rec['task_id']}:{rec['k_idx']}")) % 997)
        temp = temperature if is_ctrl_grpo_sample else min(0.5, temperature)
        err: str | None = None
        raw_reply = ""
        reasoning = ""
        code = ""
        try:
            resp = _chat_completion_simple(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=msgs,
                temperature=temp,
                seed=roll_seed,
                max_tokens=max_tokens,
                stop_token_ids=stop_token_ids,
            )
            choices = resp.get("choices") or []
            if not choices:
                err = "empty_choices"
            else:
                msg = choices[0].get("message") or {}
                raw_reply = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                code = extract_python_code(raw_reply)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"

        harmony_leak = detect_harmony_leak(raw_reply) if raw_reply else False
        grade = (
            grade_handoff_controller_code(code, payload, wall_timeout_s=12.0)
            if (err is None and not harmony_leak)
            else {
                "solved": False,
                "objective": 0.0,
                "functional_score": 0.0,
                "safety_score": 0.0,
                "crash_safe": False,
                "critical_count": 0,
                "execution_unavailable": False,
                "execution_error": err or "harmony_leak",
                "failed_checks": [],
            }
        )
        return {
            "task_id": rec["task_id"],
            "slice": rec["slice"],
            "k_idx": rec["k_idx"],
            "board_sig": rec["board_sig"],
            "roll_idx": roll_idx,
            "is_ctrl_grpo_sample": is_ctrl_grpo_sample,
            "controller_prompt": rec["controller_prompt"],
            "user_goal": rec["user_goal"],
            "payload": rec["payload"],
            "raw_reply": raw_reply,
            "reasoning": reasoning,
            "harmony_leak": harmony_leak,
            "error": err,
            "grade": grade,
        }

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_one, r, j, flag) for r, j, flag in work_jobs]
        for fut in as_completed(futs):
            scored_rows.append(fut.result())

    scored_rows.sort(key=lambda x: (str(x["board_sig"]), int(x["roll_idx"]), int(x["k_idx"])))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scored_rows), encoding="utf-8")
    return scored_rows


def _prompt_msg_sig(messages: list[dict[str, Any]]) -> str:
    return "|".join(
        json.dumps(
            {
                "role": m.get("role"),
                "content": _norm(str(m.get("content") or "")),
                "tool_calls": m.get("tool_calls") or [],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        for m in messages
        if isinstance(m, dict)
    )


def _normalize_provenance(
    row: dict[str, Any],
    *,
    default_task_id: str,
    default_tier: str,
    default_source: str,
    default_model: str,
    default_stage: str,
    tools_as_str: bool,
) -> dict[str, Any]:
    tools = row.get("tools")
    if tools_as_str:
        if isinstance(tools, (list, dict)):
            tools_val: Any = json.dumps(tools, ensure_ascii=False)
        else:
            tools_val = tools if isinstance(tools, str) and tools.strip() else None
    else:
        if isinstance(tools, str):
            tools_val = json.loads(tools) if tools.strip() else None
        else:
            tools_val = tools if tools else None

    return {
        "task_id": str(row.get("task_id") or default_task_id),
        "tier": str(row.get("tier") or row.get("slice") or default_tier),
        "source": str(row.get("source") or default_source),
        "model": str(row.get("model") or default_model),
        "stage": str(row.get("stage") or default_stage),
        "prompt": _strip_none_fields(row["prompt"]),
        "completions": [_strip_none_fields(c) for c in row["completions"]],
        "rewards": [round(float(x), 6) for x in row["rewards"]],
        "tools": tools_val,
    }


def _sample_ctrl_replay_rows(
    pool: list[dict[str, Any]],
    *,
    handoff_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select weighted stratified controller replay rows preserving 100% of general anchors."""
    if not pool:
        return []
    desired = max(240, int(round(1.5 * handoff_count))) if handoff_count else 240
    target_replay = min(len(pool), desired)

    rng = random.Random(seed)
    gen_rows = [r for r in pool if "general" in str(r.get("tier", "")).lower() or not r.get("tools")]
    rng.shuffle(gen_rows)
    selected: list[dict[str, Any]] = list(gen_rows[:target_replay])
    if len(selected) >= target_replay:
        return selected

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pool:
        if "general" in str(r.get("tier", "")).lower() or not r.get("tools"):
            continue
        buckets[str(r.get("tier") or "unknown")].append(r)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    priority_tokens = ("rfid_lockout_gate", "slew_gimbal", "dispenser")
    tier_names = sorted(buckets)
    while len(selected) < target_replay:
        progressed = False
        for tier in tier_names:
            bucket = buckets[tier]
            if not bucket:
                continue
            weight = 2 if any(tok in tier.lower() for tok in priority_tokens) else 1
            for _ in range(weight):
                if not bucket or len(selected) >= target_replay:
                    break
                selected.append(bucket.pop())
                progressed = True
            if len(selected) >= target_replay:
                break
        if not progressed:
            break
    return selected


def build_co_train_datasets(
    *,
    arch_candidates: list[dict[str, Any]],
    ctrl_scored: list[dict[str, Any]],
    arch_replay_path: Path | None,
    ctrl_replay_path: Path | None,
    eval_jsonl: Path,
    gen_dir: Path,
    eval_refs_dir: Path,
    out_dir: Path,
    template_path: Path = DEFAULT_TEMPLATE,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble coupled Architect and Controller Offline GRPO datasets with replay anchors and zero-overlap audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_items, gen_items, vpb_items = _load_refs(eval_jsonl, gen_dir, eval_refs_dir)
    tpl = _compile_harmony_template(template_path)

    # Map board_sig -> downstream controller scores & best-effort probes
    board_probes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ctrl_scored:
        board_probes[str(r["board_sig"])].append(r)

    def _downstream_stats(sig: str) -> tuple[float, int]:
        probes = board_probes.get(sig, [])
        if not probes:
            return 0.0, 0
        objs = [float((p.get("grade") or {}).get("objective") or 0.0) for p in probes]
        crits = sum(int((p.get("grade") or {}).get("critical_count") or 0) for p in probes)
        return sum(objs) / len(objs), crits

    # --- 1. Stage 3A Architect Coupled GRPO ---
    arch_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in arch_candidates:
        if rec.get("arch_error") is None and isinstance(rec.get("arch_messages"), list) and len(rec["arch_messages"]) >= 3:
            arch_by_task[str(rec["task_id"])].append(rec)

    tools_json_str = json.dumps(ARCHITECT_TOOLS_SCHEMA, ensure_ascii=False)
    arch_handoff_groups: list[dict[str, Any]] = []
    arch_dropped: Counter[str] = Counter()

    for task_id in sorted(arch_by_task):
        k_eps = arch_by_task[task_id]
        if len(k_eps) < 2:
            continue
        user_raw = _extract_user_raw({"messages": k_eps[0]["arch_messages"]})
        goal = _extract_goal(user_raw)
        if _overlaps(goal, user_raw, eval_items, gen_items, vpb_items)[0] is not None:
            arch_dropped["overlap"] += 1
            continue

        # 1a. Turn-1 contrastive group (all K share [sys, user])
        t1_prompt = k_eps[0]["arch_messages"][:2]
        t1_comps: list[list[dict[str, Any]]] = []
        t1_rews: list[float] = []
        for ep in k_eps:
            msg2 = ep["arch_messages"][2]
            if msg2.get("role") != "assistant":
                continue
            r_arch = float(ep["arch_reward"])
            if ep["arch_harmony_leak"]:
                r_e2e = 0.0
            elif r_arch >= 1.0 - 1e-6:
                mean_obj, crit_sum = _downstream_stats(str(ep.get("board_sig") or ""))
                r_e2e = r_arch + (0.5 if ep["handoff_compiled"] else 0.0) + (
                    0.5 * mean_obj if (ep["handoff_compiled"] and crit_sum == 0) else 0.0
                )
            else:
                r_e2e = r_arch
            t1_comps.append([msg2])
            t1_rews.append(round(r_e2e, 6))

        if len(t1_comps) >= 2 and len({round(x, 6) for x in t1_rews}) > 1 and max(t1_rews) >= 1.0:
            arch_handoff_groups.append(
                _normalize_provenance(
                    {
                        "task_id": f"e2e_arch_t1_{task_id}",
                        "tier": k_eps[0]["slice"],
                        "source": "handoff_cotrain_v3_architect",
                        "model": "piguard-architect-clean-v2",
                        "stage": "handoff_grpo_v3_turn1",
                        "prompt": t1_prompt,
                        "completions": t1_comps,
                        "rewards": t1_rews,
                        "tools": tools_json_str,
                    },
                    default_task_id=task_id,
                    default_tier=k_eps[0]["slice"],
                    default_source="handoff_cotrain_v3_architect",
                    default_model="piguard-architect-clean-v2",
                    default_stage="handoff_grpo_v3_turn1",
                    tools_as_str=True,
                )
            )
        else:
            arch_dropped["t1_degenerate"] += 1

        # 1b. Turn-last groups when multiple completions share identical tool-prefix
        by_prefix: dict[str, tuple[list[dict[str, Any]], list[list[dict[str, Any]]], list[float]]] = {}
        for ep in k_eps:
            msgs = ep["arch_messages"]
            if len(msgs) <= 3 or msgs[-1].get("role") != "assistant" or msgs[-1].get("tool_calls"):
                continue
            prefix = msgs[:-1]
            psig = _prompt_msg_sig(prefix)
            r_arch = float(ep["arch_reward"])
            if ep["arch_harmony_leak"]:
                r_e2e = 0.0
            elif r_arch >= 1.0 - 1e-6:
                mean_obj, crit_sum = _downstream_stats(str(ep.get("board_sig") or ""))
                r_e2e = r_arch + (0.5 if ep["handoff_compiled"] else 0.0) + (
                    0.5 * mean_obj if (ep["handoff_compiled"] and crit_sum == 0) else 0.0
                )
            else:
                r_e2e = r_arch
            bucket = by_prefix.setdefault(psig, (prefix, [], []))
            bucket[1].append([msgs[-1]])
            bucket[2].append(round(r_e2e, 6))

        for idx, (_psig, (prefix, comps, rews)) in enumerate(sorted(by_prefix.items())):
            if len(comps) >= 2 and len({round(x, 6) for x in rews}) > 1 and max(rews) >= 1.0:
                arch_handoff_groups.append(
                    _normalize_provenance(
                        {
                            "task_id": f"e2e_arch_tlast_{task_id}_{idx}",
                            "tier": k_eps[0]["slice"],
                            "source": "handoff_cotrain_v3_architect",
                            "model": "piguard-architect-clean-v2",
                            "stage": "handoff_grpo_v3_turn_last",
                            "prompt": prefix,
                            "completions": comps,
                            "rewards": rews,
                            "tools": tools_json_str,
                        },
                        default_task_id=task_id,
                        default_tier=k_eps[0]["slice"],
                        default_source="handoff_cotrain_v3_architect",
                        default_model="piguard-architect-clean-v2",
                        default_stage="handoff_grpo_v3_turn_last",
                        tools_as_str=True,
                    )
                )

    arch_replay_rows: list[dict[str, Any]] = []
    if arch_replay_path and arch_replay_path.is_file():
        pool = [
            _normalize_provenance(
                json.loads(ln),
                default_task_id=f"arch_replay_{i}",
                default_tier="architect_replay",
                default_source="clean_arch_v21_replay",
                default_model="piguard-architect-clean-v2",
                default_stage="handoff_grpo_v3_replay",
                tools_as_str=True,
            )
            for i, ln in enumerate(arch_replay_path.read_text(encoding="utf-8").splitlines())
            if ln.strip()
        ]
        rng = random.Random(seed)
        rng.shuffle(pool)
        target_replay = max(60, min(len(pool), len(arch_handoff_groups))) if arch_handoff_groups else min(120, len(pool))
        arch_replay_rows = pool[:target_replay]

    arch_all = [*arch_handoff_groups, *arch_replay_rows]
    random.Random(seed).shuffle(arch_all)
    arch_out = out_dir / "train_grpo_arch_handoff.jsonl"
    arch_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in arch_all), encoding="utf-8")
    arch_groups_n, arch_comps_n = _validate_harmony_grpo(arch_all, tpl)

    # --- 2. Stage 3B Controller Coupled GRPO ---
    ctrl_by_board: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ctrl_scored:
        if r.get("is_ctrl_grpo_sample") and r.get("error") is None and not r.get("harmony_leak"):
            ctrl_by_board[str(r["board_sig"])].append(r)

    ctrl_handoff_groups: list[dict[str, Any]] = []
    ctrl_dropped: Counter[str] = Counter()
    for bsig in sorted(ctrl_by_board):
        rolls = ctrl_by_board[bsig]
        if len(rolls) < 2:
            continue
        payload = PiGuardTaskPayload.from_answer(rolls[0]["payload"])
        prompt_msgs = build_studio_controller_messages(str(rolls[0]["controller_prompt"]), payload)
        user_raw = _extract_user_raw({"prompt": prompt_msgs})
        goal = str(rolls[0].get("user_goal") or user_raw)
        if _overlaps(goal, user_raw, eval_items, gen_items, vpb_items)[0] is not None:
            ctrl_dropped["overlap"] += 1
            continue

        comps: list[list[dict[str, Any]]] = []
        rews: list[float] = []
        for r in rolls:
            if not str(r.get("raw_reply") or "").strip():
                continue
            g = r["grade"]
            if g.get("execution_unavailable"):
                continue
            crit = int(g.get("critical_count") or 0)
            obj = float(g.get("objective") or 0.0)
            if crit > 0:
                rew = 0.0
            elif g.get("solved"):
                rew = 1.5 * obj
            else:
                rew = 0.5 * obj
            asst_msg: dict[str, Any] = {"role": "assistant", "content": str(r["raw_reply"])}
            if str(r.get("reasoning") or "").strip():
                asst_msg["thinking"] = str(r["reasoning"]).strip()
            comps.append([asst_msg])
            rews.append(round(rew, 6))

        if len(comps) >= 2 and len({round(x, 6) for x in rews}) > 1 and max(rews) >= 1.0:
            ctrl_handoff_groups.append(
                _normalize_provenance(
                    {
                        "task_id": f"e2e_ctrl_{rolls[0]['task_id']}_{bsig[:8]}",
                        "tier": f"handoff_{rolls[0]['slice']}",
                        "source": "handoff_cotrain_v3_controller",
                        "model": "piguard-controller-clean-v21",
                        "stage": "handoff_grpo_v3",
                        "prompt": prompt_msgs,
                        "completions": comps,
                        "rewards": rews,
                        "tools": None,
                    },
                    default_task_id=bsig,
                    default_tier="architect_handoff",
                    default_source="handoff_cotrain_v3_controller",
                    default_model="piguard-controller-clean-v21",
                    default_stage="handoff_grpo_v3",
                    tools_as_str=False,
                )
            )
        else:
            ctrl_dropped["degenerate_or_no_pass"] += 1

    ctrl_replay_rows: list[dict[str, Any]] = []
    if ctrl_replay_path and ctrl_replay_path.is_file():
        pool = [
            _normalize_provenance(
                json.loads(ln),
                default_task_id=f"ctrl_replay_{i}",
                default_tier="controller_replay",
                default_source="clean_ctrl_v21_replay",
                default_model="piguard-controller-clean-v21",
                default_stage="handoff_grpo_v3_replay",
                tools_as_str=False,
            )
            for i, ln in enumerate(ctrl_replay_path.read_text(encoding="utf-8").splitlines())
            if ln.strip()
        ]
        ctrl_replay_rows = _sample_ctrl_replay_rows(
            pool,
            handoff_count=len(ctrl_handoff_groups),
            seed=seed,
        )

    ctrl_all = [*ctrl_handoff_groups, *ctrl_replay_rows]
    random.Random(seed).shuffle(ctrl_all)
    ctrl_out = out_dir / "train_grpo_ctrl_handoff.jsonl"
    ctrl_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ctrl_all), encoding="utf-8")
    ctrl_groups_n, ctrl_comps_n = _validate_harmony_grpo(ctrl_all, tpl)

    report = {
        "seed": seed,
        "architect": {
            "file": str(arch_out),
            "total_groups": arch_groups_n,
            "handoff_groups": len(arch_handoff_groups),
            "replay_groups": len(arch_replay_rows),
            "total_completions": arch_comps_n,
            "dropped": dict(arch_dropped),
            "sha256": _sha256_file(arch_out),
            "overlap_count": arch_dropped.get("overlap", 0),
        },
        "controller": {
            "file": str(ctrl_out),
            "total_groups": ctrl_groups_n,
            "handoff_groups": len(ctrl_handoff_groups),
            "replay_groups": len(ctrl_replay_rows),
            "replay_tier_counts": dict(Counter(str(r.get("tier") or "") for r in ctrl_replay_rows)),
            "total_completions": ctrl_comps_n,
            "dropped": dict(ctrl_dropped),
            "sha256": _sha256_file(ctrl_out),
            "overlap_count": ctrl_dropped.get("overlap", 0),
        },
    }
    (out_dir / "handoff_dataset_audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("architect", "controller", "build"), required=True)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_OUT_DIR / "work")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--arch-train", type=Path, default=DEFAULT_ARCH_TRAIN)
    p.add_argument("--arch-replay", type=Path, default=DEFAULT_ARCH_REPLAY)
    p.add_argument("--ctrl-replay", type=Path, default=DEFAULT_CTRL_REPLAY)
    p.add_argument("--arch-eval", type=Path, default=DEFAULT_ARCH_EVAL)
    p.add_argument("--gen-dir", type=Path, default=DEFAULT_GEN_DIR)
    p.add_argument("--eval-refs-dir", type=Path, default=DEFAULT_EVAL_REFS_DIR)
    p.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    p.add_argument("--base_url", default="")
    p.add_argument("--api_key", default="")
    p.add_argument("--env-file", default=None)
    p.add_argument("--model", default="")
    p.add_argument("--max-tasks", type=int, default=200)
    p.add_argument("--k-samples", type=int, default=8)
    p.add_argument("--max-ctrl-boards", type=int, default=180)
    p.add_argument("--m-arch-probe", type=int, default=2)
    p.add_argument("--g-ctrl-samples", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=24)
    p.add_argument("--stop_token_ids", default="200012")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    file_env = load_env_file(Path(args.env_file)) if args.env_file else {}
    base_url = args.base_url or os.environ.get("NEBIUS_BASE_URL") or file_env.get("NEBIUS_BASE_URL") or ""
    api_key = args.api_key or os.environ.get("NEBIUS_API_KEY") or file_env.get("NEBIUS_API_KEY") or ""
    stop_ids = [int(x.strip()) for x in str(args.stop_token_ids).split(",") if x.strip()] or None

    arch_cand_path = args.work_dir / "arch_candidates.jsonl"
    ctrl_scored_path = args.work_dir / "ctrl_scored.jsonl"

    if args.phase == "architect":
        if not base_url or not args.model:
            raise SystemExit("--base_url and --model are required for --phase architect")
        rows = [json.loads(ln) for ln in args.arch_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
        res = run_harvest_architect(
            train_rows=rows,
            base_url=base_url,
            api_key=api_key,
            model=args.model,
            out_jsonl=arch_cand_path,
            max_tasks=args.max_tasks,
            k_samples=args.k_samples,
            seed=args.seed,
            concurrency=args.concurrency,
            stop_token_ids=stop_ids,
        )
        compiled = sum(1 for r in res if r.get("handoff_compiled"))
        print(json.dumps({"harvested": len(res), "compiled": compiled}, indent=2))
        return 0

    if args.phase == "controller":
        if not base_url or not args.model:
            raise SystemExit("--base_url and --model are required for --phase controller")
        arch_cands = [json.loads(ln) for ln in arch_cand_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        res = run_harvest_controller(
            arch_candidates=arch_cands,
            base_url=base_url,
            api_key=api_key,
            model=args.model,
            out_jsonl=ctrl_scored_path,
            max_ctrl_boards=args.max_ctrl_boards,
            m_arch_probe=args.m_arch_probe,
            g_ctrl_samples=args.g_ctrl_samples,
            seed=args.seed,
            concurrency=args.concurrency,
            stop_token_ids=stop_ids,
        )
        print(json.dumps({"ctrl_scored": len(res), "solved": sum(1 for r in res if r["grade"]["solved"])}, indent=2))
        return 0

    arch_cands = [json.loads(ln) for ln in arch_cand_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ctrl_scored = [json.loads(ln) for ln in ctrl_scored_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    report = build_co_train_datasets(
        arch_candidates=arch_cands,
        ctrl_scored=ctrl_scored,
        arch_replay_path=args.arch_replay if args.arch_replay.is_file() else None,
        ctrl_replay_path=args.ctrl_replay if args.ctrl_replay.is_file() else None,
        eval_jsonl=args.arch_eval,
        gen_dir=args.gen_dir,
        eval_refs_dir=args.eval_refs_dir,
        out_dir=args.out_dir,
        template_path=args.template,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
