"""Proposal refinements retain the selected design and run the usual Studio checks."""

import json

import app as studio
import pytest
from fastapi.testclient import TestClient
from verifier_engine import VerifierMemoryDB


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(studio, "_TASK_CACHE", dict(studio._ensure_tasks_loaded()))
    monkeypatch.setattr(studio, "VERIFIER_DB", VerifierMemoryDB(tmp_path / "context.sqlite"))
    monkeypatch.setattr(studio, "_resolve_planner_llm", lambda: {"model": "fixture", "backend": "test"})
    return TestClient(studio.app)


def answer(payload):
    return {"choices": [{"message": {"content": json.dumps(payload)}}]}


def test_refine_selected_build_resolves_goal_before_original_checks(client, monkeypatch):
    seen = []
    fresh_brief = "Monitor greenhouse temperature with a DHT11 and use an LED indicator."

    def provider(_config, request):
        body = json.loads(request["messages"][1]["content"])
        seen.append(body)
        if "revision" in body:
            return answer({"effective_brief": fresh_brief})
        picked = body["feasible_candidates"][0]["task_id"] if not body.get("latest_user_edit") else None
        return answer(
            {"ranked_task_ids": [picked] if picked else [], "assistant_reply": "I selected a different build."}
        )

    monkeypatch.setattr(studio, "_post_llm_chat", provider)
    parts = [p["id"] for p in studio.FREENOVE_CATALOG]
    original = client.post(
        "/api/studio/propose", json={"prompt": "Make a greenhouse vent", "available_parts": parts}
    ).json()
    assert original.get("effective_brief") == "Make a greenhouse vent"
    chosen = original["feasible"][0]
    assert chosen["pinout_revision"]
    response = client.post(
        "/api/studio/propose",
        json={
            "prompt": "Use an indicator instead.",
            "available_parts": ["dht11", "led"],
            "context": {
                "turn_id": "turn-1",
                "effective_brief": original["effective_brief"],
                "task_id": chosen["task_id"],
                "pinout_revision": chosen["pinout_revision"],
            },
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["effective_brief"] == fresh_brief
    assert seen[-2]["selected_proposal"]["task_id"] == chosen["task_id"]
    assert seen[-1]["user_goal"] == fresh_brief
    assert seen[-1]["available_kit_ids"] == ["dht11", "led"]
    assert data["recommended_task_id"] is None
    assert "I selected" not in original["assistant_reply"]


@pytest.mark.parametrize("task", ["custom_expired", "test_ht1_002"])
def test_expired_or_changed_selected_build_offers_regeneration(client, monkeypatch, task):
    monkeypatch.setattr(studio, "_post_llm_chat", lambda *_: pytest.fail("stale reference reached the provider"))
    result = client.post(
        "/api/studio/propose",
        json={
            "prompt": "Simplify the design.",
            "context": {
                "turn_id": "1",
                "effective_brief": "Show the temperature",
                "task_id": task,
                "pinout_revision": "outdated",
            },
        },
    )
    assert result.status_code == 409
    assert result.json()["detail"]["code"] == "stale_proposal"


def test_revised_brief_is_subject_to_existing_hardware_guard(client, monkeypatch):
    monkeypatch.setattr(studio, "_post_llm_chat", lambda *_: answer({"effective_brief": "Switch a 230V mains heater"}))
    result = client.post(
        "/api/studio/propose",
        json={
            "prompt": "Use it for the heater.",
            "context": {"turn_id": "1", "effective_brief": "Sense temperature."},
        },
    )
    assert result.status_code == 200
    assert result.json()["feasibility"] == "refused_hazard"


def test_recommendation_uses_a_returned_canonical_id(client, monkeypatch):
    def provider(_config, request):
        first = json.loads(request["messages"][1]["content"])["feasible_candidates"][0]["task_id"]
        return answer(
            {"ranked_task_ids": [first], "recommended_proposal_id": first, "assistant_reply": "Inspect this shuttle."}
        )

    monkeypatch.setattr(studio, "_post_llm_chat", provider)
    result = client.post(
        "/api/studio/propose",
        json={"prompt": "Make a shuttle", "available_parts": [p["id"] for p in studio.FREENOVE_CATALOG]},
    ).json()
    assert result.get("recommended_task_id") in {entry["task_id"] for entry in result["feasible"]}


def test_custom_design_identity_survives_reordering_and_later_distinct_proposals(client, monkeypatch):
    led = {"device_type": "led", "name": "indicator", "pins": {"pin": 17}}
    climate = {"device_type": "dht11", "name": "climate", "pins": {"pin": 22}}
    original = {
        "proposal_id": "original",
        "title": "Room temperature indicator",
        "summary": "Show room temperature.",
        "devices": [led, climate],
    }
    selected_briefs = []
    seen_temperature_request = 0

    def provider(_config, request):
        nonlocal seen_temperature_request
        body = json.loads(request["messages"][1]["content"])
        if "revision" in body:
            selected_briefs.append(body["selected_proposal"]["project_brief"])
            return answer({"effective_brief": "Report temperature with an LED."})
        if body["user_goal"] == "Report temperature with an LED.":
            seen_temperature_request += 1
            proposal = original if seen_temperature_request == 1 else {**original, "devices": [climate, led]}
        else:
            assert body["user_goal"] == "Build an incubator monitor."
            proposal = {**original, "title": "Incubator monitor", "summary": "Show incubator temperature."}
        return answer({"proposals": [proposal], "recommended_proposal_id": "original"})

    monkeypatch.setattr(studio, "_post_llm_chat", provider)

    def propose(prompt, context=None):
        response = client.post(
            "/api/studio/propose",
            json={
                "prompt": prompt,
                "available_parts": ["led", "dht11"],
                "context": context,
            },
        )
        assert response.status_code == 200
        data = response.json()
        return next(entry for entry in data["feasible"] if entry["task_id"] == data["recommended_task_id"])

    first = propose("Report temperature with an LED.")
    reordered = propose("Report temperature with an LED.")
    renamed = propose("Build an incubator monitor.")
    assert (reordered["task_id"], reordered["pinout_revision"]) == (first["task_id"], first["pinout_revision"])
    assert renamed["task_id"] != first["task_id"]
    project = client.get(f"/api/studio/project/{first['task_id']}").json()
    assert project["title"] == first["title"]
    assert project["pinout_spec"] == first["pinout_spec"]
    propose(
        "Move it to the next room.",
        {
            "turn_id": "planner-turn-1",
            "effective_brief": "Report temperature with an LED.",
            "task_id": first["task_id"],
            "pinout_revision": first["pinout_revision"],
        },
    )
    assert len(selected_briefs) == 1
    assert "Room temperature indicator: Show room temperature." in selected_briefs[0]
    assert "Report temperature with an LED." in selected_briefs[0]


def test_infeasible_request_does_not_silently_substitute_an_unrelated_catalog_project(client, monkeypatch):
    def unreachable(*args, **kwargs):
        pytest.fail("Known unsupported requests must be handled before inference or arbitrary catalog rechecks")

    monkeypatch.setattr(studio, "_post_llm_chat", unreachable)
    monkeypatch.setattr(studio, "validate_hardware_design", unreachable)
    response = client.post(
        "/api/studio/propose",
        json={
            "prompt": "Make a drone altitude monitor.",
            "available_parts": [p["id"] for p in studio.FREENOVE_CATALOG],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["feasibility"] == "infeasible"
    assert data["refusal_source"] == "studio_inventory_check"
    assert data["closest_safe_adaptations"] == []
