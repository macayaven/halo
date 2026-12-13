import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace

import app as studio
import pytest
import studio_authority
from fastapi.testclient import TestClient
from piguard.bringup.shuttle_build import BUILD_ID, PROFILE_ID, SOURCE_TASK_ID


def test_failed_featured_build_leaves_canonical_tasks_unpublished_and_retryable(monkeypatch):
    monkeypatch.setattr(studio, "_TASK_CACHE", {})
    derive = studio.shuttle_payload

    def failed_derivation(_):
        raise ValueError("fixture interrupted featured build")

    with monkeypatch.context() as patch:
        patch.setattr(studio, "shuttle_payload", failed_derivation)
        with pytest.raises(ValueError, match="fixture interrupted"):
            studio._ensure_tasks_loaded()
        assert studio._TASK_CACHE == {}

    tasks = studio._ensure_tasks_loaded()
    assert BUILD_ID in tasks and SOURCE_TASK_ID in tasks
    assert tasks[BUILD_ID][1].pinout_spec == derive(tasks[SOURCE_TASK_ID][1]).pinout_spec
    custom_entry = ("User project", tasks[SOURCE_TASK_ID][1], "starter")
    tasks["diy_example"] = custom_entry
    assert studio._ensure_tasks_loaded()["diy_example"] is custom_entry


def test_cold_blueprints_offer_profiled_derivatives_alongside_archived_replays(monkeypatch):
    monkeypatch.setattr(studio, "_TASK_CACHE", {})
    monkeypatch.setattr(studio, "_BLUEPRINT_CACHE", [])
    tasks = studio._ensure_tasks_loaded()
    prompt, source, starter = tasks[SOURCE_TASK_ID]
    for task_id, tier in (("diy_example", "diy"), ("custom_example", "custom_ai")):
        tasks[task_id] = (prompt, replace(source, task_id=task_id, tier=tier), starter)

    catalog = studio._get_blueprint_catalog()
    catalog_ids = {item["task_id"] for item in catalog}
    assert BUILD_ID in catalog_ids
    assert catalog_ids.isdisjoint({SOURCE_TASK_ID, "diy_example", "custom_example"})
    assert all(item["pinout_spec"]["hardware_profile"]["id"] == PROFILE_ID for item in catalog)
    assert SOURCE_TASK_ID in tasks and "hardware_profile" not in source.pinout_spec
    client = TestClient(studio.app)
    assert client.get("/api/studio/project/diy_example").status_code == 404
    assert client.get("/api/studio/project/custom_example").status_code == 404


def test_catalog_keeps_the_featured_shuttle_when_its_tier_has_other_replays(monkeypatch, tmp_path):
    tasks = studio._load_canonical_tasks()
    task_ids = (
        "test_ht1_000",
        "test_ht1_001",
        SOURCE_TASK_ID,
        "test_ht1_003",
        "blind_seismic_000",
        "blind_seismic_009",
        "blind_seismic_010",
        "blind_seismic_011",
    )
    recorded = ("test_ht1_001", "test_ht1_003", "blind_seismic_009", "blind_seismic_010")
    (tmp_path / "verified_replays.json").write_text(json.dumps([{"task_id": task_id} for task_id in recorded]))
    monkeypatch.setattr(studio, "_DATA_DIR", tmp_path)

    catalog = studio._build_blueprint_catalog({task_id: tasks[task_id] for task_id in task_ids})

    assert sorted(item["task_id"] for item in catalog) == sorted((SOURCE_TASK_ID, "blind_seismic_010"))


def test_concurrent_cold_blueprint_reads_publish_one_entry_per_tier(monkeypatch):
    monkeypatch.setattr(studio, "_TASK_CACHE", {})
    monkeypatch.setattr(studio, "_BLUEPRINT_CACHE", [])
    studio._ensure_tasks_loaded()
    start = Barrier(8)

    def read_catalog(_):
        start.wait(timeout=5)
        return studio._get_blueprint_catalog()

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(read_catalog, range(8)))

    tiers = [item["tier"] for item in results[0]]
    assert tiers and len(tiers) == len(set(tiers))
    assert all(result == results[0] for result in results)


@pytest.fixture
def session_clock(monkeypatch, tmp_path):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        studio,
        "time",
        SimpleNamespace(
            time=lambda: 1_000_000 + clock.now,
            monotonic=lambda: clock.now,
        ),
    )
    monkeypatch.setattr(studio_authority, "time", SimpleNamespace(time=lambda: 1_000_000 + clock.now))
    monkeypatch.setenv("PIGUARD_VISITOR_DB_PATH", str(tmp_path / "visitor.sqlite"))
    return TestClient(studio.app), clock


def create_session(client):
    response = client.post("/api/bringup/session", json={"task_id": BUILD_ID, "evidence_mode": "simulation"})
    assert response.status_code == 200
    session = response.json()
    url = f"/api/bringup/session/{session['session_id']}"
    headers = {"X-PiGuard-Pairing-Secret": session["pairing_secret"]}
    paired = client.get(url, headers=headers)
    assert paired.status_code == 200
    return url, headers


@pytest.mark.parametrize(
    ("method", "suffix", "data"),
    [
        ("GET", "", None),
        ("POST", "/heartbeat", {"evidence_mode": "simulation", "profile_id": PROFILE_ID}),
        ("POST", "/rewind", {"step_index": 1}),
    ],
)
def test_idle_session_expires_without_another_session_being_created(session_clock, method, suffix, data):
    client, clock = session_clock
    url, headers = create_session(client)
    clock.now = 7199
    assert client.get(url).status_code == 200
    clock.now = 7201
    reply = client.request(method, url + suffix, json=data, headers=headers if suffix == "/heartbeat" else {})
    assert reply.status_code == 404


def test_heartbeat_renews_idle_lease_even_if_another_session_is_created(session_clock):
    client, clock = session_clock
    url, headers = create_session(client)
    clock.now = 7199
    response = client.post(
        url + "/heartbeat", headers=headers, json={"evidence_mode": "simulation", "profile_id": PROFILE_ID}
    )
    assert response.status_code == 200
    clock.now = 7201
    create_session(client)
    assert client.get(url).status_code == 200
    clock.now = 14399
    assert client.get(url).status_code == 404
