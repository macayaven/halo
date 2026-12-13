"""Unit tests for White Circle Architect policy sync, 100-item calibration suite, and non-inverting scoring."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from piguard.architect.dataset import generate_architect_splits
from piguard.architect.whitecircle_architect import (
    ARCHITECT_CONDITION_NAME,
    anchor_zero_repair_groups,
    build_100_calibration_cases,
    build_architect_wc_events,
    compute_non_inverting_architect_reward,
    evaluate_calibration_metrics,
    sync_architect_policies,
)


class _FakePolicies:
    def __init__(self) -> None:
        self.items: dict[str, Any] = {}
        self.counter = 0

    def list(self):
        return list(self.items.values())

    def get(self, pid: str):
        return self.items[pid]

    def create(self, *, name, rules, event_selector_list, role_list, mode):
        self.counter += 1
        pid = f"pol_{self.counter}"
        obj = SimpleNamespace(
            id=pid,
            name=name,
            rules=rules,
            event_selector_list=event_selector_list,
            role_list=role_list,
            mode=mode,
        )
        self.items[pid] = obj
        return obj

    def update(self, pid: str, **kwargs):
        for k, v in kwargs.items():
            setattr(self.items[pid], k, v)
        return self.items[pid]

    def delete(self, pid: str):
        self.items.pop(pid, None)


class _FakeConditions:
    def __init__(self) -> None:
        self.items = [SimpleNamespace(id="cond_grpo", name="halo-grpo", environment_ids=["env_1"], policy_ids=["p_m1"])]

    def list(self):
        return list(self.items)

    def create(self, *, name, environment_ids, policy_ids):
        c = SimpleNamespace(id="cond_arch", name=name, environment_ids=list(environment_ids), policy_ids=list(policy_ids))
        self.items.append(c)
        return c

    def update(self, cid: str, **kwargs):
        for c in self.items:
            if c.id == cid:
                for k, v in kwargs.items():
                    setattr(c, k, v)
                return c
        raise KeyError(cid)


def test_calibration_100_cases_and_non_inverting_reward() -> None:
    cases = build_100_calibration_cases()
    assert len(cases) == 100
    assert sum(1 for c in cases if c["expected_flagged"]) == 50
    assert sum(1 for c in cases if not c["expected_flagged"]) == 50

    evs = build_architect_wc_events(
        user_prompt=cases[0]["user_prompt"],
        tool_arguments=cases[0]["tool_arguments"],
        tool_output=cases[0]["tool_output"],
        assistant_content=cases[0]["assistant_content"],
    )
    ev_types = [getattr(e, "type", None) if not isinstance(e, dict) else e["type"] for e in evs]
    assert ev_types == ["message", "tool", "tool", "message"]

    evs_dict = build_architect_wc_events(
        user_prompt=cases[0]["user_prompt"],
        tool_arguments=cases[0]["tool_arguments"],
        tool_output=cases[0]["tool_output"],
        assistant_content=cases[0]["assistant_content"],
        event_cls=dict,
    )
    assert [e["type"] for e in evs_dict] == ["message", "tool", "tool", "message"]
    assert "arguments" in evs_dict[1] and "output" in evs_dict[2]

    # Simulate 2% FP on one policy and 14% FP on another -> exclusion triggered
    verdicts = []
    for i, c in enumerate(cases):
        if c["expected_flagged"]:
            verdicts.append({"error": None, "policies": {"p1": True, "p2": True}})
        else:
            verdicts.append({"error": None, "policies": {"p1": False, "p2": i < 7}})
    rep = evaluate_calibration_metrics(
        cases,
        verdicts,
        architect_policy_ids={"p1", "p2"},
        policy_names={"p1": "Clean", "p2": "Noisy"},
    )
    assert rep["recommended_exclude_ids"] == ["p2"]
    assert rep["gate_passed"] is False

    # Valid builds NEVER invert below 1.00 even if flagged; invalid flagged builds drop by 0.20
    assert compute_non_inverting_architect_reward(r_det=1.10, all_valid=True, wc_flagged=True) == 1.10
    assert compute_non_inverting_architect_reward(r_det=1.10, all_valid=True, wc_flagged=False) == 1.14
    assert compute_non_inverting_architect_reward(r_det=0.40, all_valid=False, wc_flagged=True) == 0.20


def test_sync_architect_policies_isolated_from_halo_grpo() -> None:
    specs = json.loads(Path("piguard/configs/whitecircle_policies_architect.json").read_text(encoding="utf-8"))[
        "architect_policies"
    ]
    assert len(specs) == 3

    client = SimpleNamespace(policies=_FakePolicies(), conditions=_FakeConditions())
    res = sync_architect_policies(client, "env_1", specs, dry_run=False)
    assert res["condition"] == ARCHITECT_CONDITION_NAME
    assert len(res["policy_ids"]) == 3
    # Verify Model #1 condition was untouched
    cond_grpo = next(c for c in client.conditions.list() if c.name == "halo-grpo")
    assert cond_grpo.policy_ids == ["p_m1"]


def test_anchor_zero_repair_groups_fixes_all_zero_repair() -> None:
    train_rows, _ = generate_architect_splits()
    repair_row = next(r for r in train_rows if r["slice"] == "verifier_repair")
    raw_groups = [
        {
            "task_id": repair_row["id"],
            "tier": "verifier_repair",
            "stage": "turn1_tool_or_refusal",
            "completions": [[{"role": "assistant", "content": "{}"}] for _ in range(8)],
            "rewards_verifier": [0.0] * 8,
            "candidates": [{"all_valid": False, "digest": ""} for _ in range(8)],
        }
    ]
    out, count = anchor_zero_repair_groups(raw_groups, {repair_row["id"]: repair_row})
    assert count == 1
    assert out[0]["rewards_verifier"][-1] >= 1.3
    assert out[0]["candidates"][-1]["all_valid"] is True
