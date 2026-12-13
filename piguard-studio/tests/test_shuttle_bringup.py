"""Fixed Pi shuttle derivative and attendant evidence regressions."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Event, current_thread
from urllib.error import URLError

import app as studio
import pytest
from fastapi.testclient import TestClient

from piguard.bringup import cli

BUILD_ID = "test_ht1_002_pi4_v1"
SOURCE = "test_ht1_002"
PROFILE = "pi4b-fnk0025-anode-v1" if studio.FREENOVE else "pi4b-feedback-console-v1"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PIGUARD_VISITOR_DB_PATH", str(tmp_path / "visitor.sqlite"))
    return TestClient(studio.app)


def _session(client, evidence_mode="hardware"):
    request = {"task_id": BUILD_ID, "evidence_mode": evidence_mode}
    if evidence_mode == "hardware":
        project = client.get(f"/api/studio/project/{BUILD_ID}").json()
        response = client.post(
            "/api/simulate",
            json={
                "task_id": BUILD_ID,
                "code": project["starter_code"],
                "pinout_revision": project["pinout_revision"],
            },
        )
        proof_id = response.json().get("proof_id")
        assert proof_id, "The featured controller must pass the isolated grader before hardware pairing."
        request.update(proof_id=proof_id, pinout_revision=project["pinout_revision"])
    response = client.post("/api/bringup/session", json=request)
    assert response.status_code == 200
    return response.json()


def _device_headers(session):
    return {"X-PiGuard-Pairing-Secret": session["pairing_secret"]}


def test_fixed_build_resolves_with_matching_scenario_and_standalone_pinout(client):
    original = client.get(f"/api/studio/project/{SOURCE}").json()
    derivative = client.get(f"/api/studio/project/{BUILD_ID}").json()
    assert derivative["source_task_id"] == SOURCE
    assert derivative["hardware_target"] == PROFILE
    assert derivative["hardware_tested"] is False
    pinout = derivative["pinout_spec"]
    assert pinout == cli._load_pinout_spec(BUILD_ID, None)
    pins_by_type = {d["device_type"]: d["pins"] for d in pinout["devices"]}
    assert pins_by_type == {
        "motor_l293d": {"in1": 17, "in2": 22, "en": 25},
        "hcsr04": {"trigger": 19, "echo": 21},
        "button": {"pin": 23},
        "led": {"pin": 27},
        "lcd1602": {},
    }
    lcd = next(d for d in pinout["devices"] if d["device_type"] == "lcd1602")
    assert lcd["shared_with"] == "console.lcd"
    assert lcd["address"] == 0x27
    assert (
        next(step for step in derivative["bringup"]["steps"] if step["bus"] == "i2c")["shared_with"] == "console.lcd"
    )
    featured = client.get("/api/studio/catalog").json()["featured_pi"]
    assert featured["task_id"] == BUILD_ID
    assert featured["source_task_id"] == SOURCE
    assert featured["pinout_spec"] == pinout
    assert {d["device_type"]: d["pins"] for d in original["pinout_spec"]["devices"]}["motor_l293d"] == {
        "in1": 5,
        "in2": 15,
        "en": 25,
    }
    _, payload, _ = studio._ensure_tasks_loaded()[BUILD_ID]
    for scenario in (*payload.visible_scenarios, *payload.hidden_scenarios):
        assert {d.device_type: d.pins for d in scenario.board_spec.devices} == pins_by_type


def test_real_session_requires_observations_and_handoff(client):
    session = _session(client)
    headers = _device_headers(session)
    assert session["evidence_mode"] == "hardware"
    path = f"/api/bringup/session/{session['session_id']}/heartbeat"
    step = session["state"]["current_step"]
    assert client.post(path, headers=headers, json={"active_gpio_pins": step["expected_pins"]}).status_code == 409
    identity = {"evidence_mode": "hardware", "profile_id": PROFILE}
    assert client.post(path, headers=headers, json={**identity, "evidence_mode": "simulation"}).status_code == 409
    assert client.post(path, headers=headers, json={**identity, "phase": "handoff"}).status_code == 409
    observations = {
        "operator": {"confirmed": True},
        "button": {"states": [False, True, False]},
        "beacon": {"observed": True, "duration_ms": 400},
        "sonar": {"distance_cm": 52.0},
        "lcd": {},
    }
    while step:
        kind = step["observation_kind"]
        fields = dict(observations[kind])
        if kind == "lcd":
            fields["code"] = step["challenge"]
        res = client.post(
            path,
            headers=headers,
            json={
                **identity,
                "step_id": step["step_id"],
                "challenge": step["challenge"],
                "observation": {"kind": kind, **fields},
            },
        )
        assert res.status_code == 200
        session = res.json()
        step = session["state"]["current_step"]
    assert session["state"]["status"] == "COMPLETE"
    for entry in session["state"]["history"]:
        assert entry["evidence"] in {"Operator checked", "Device observed"}
    assert session["hardware_handoff"] is False
    assert client.post(path, headers=headers, json={**identity, "phase": "controller"}).status_code == 409
    assert client.post(path, headers=headers, json={**identity, "phase": "handoff"}).json()["hardware_handoff"] is True
    assert client.post(path, headers=headers, json={**identity, "phase": "controller"}).status_code == 200


def test_wrong_profile_fails_before_opening_hardware(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("The console must remain unopened after a profile mismatch.")

    monkeypatch.setattr(cli, "PiBringUpConsole", fail)
    with pytest.raises(SystemExit, match="RGB"):
        cli.main(["--task-id", BUILD_ID, "--rgb-pins", "4,6,13"])


def test_wrong_observation_cannot_advance_hardware(client):
    session = _session(client)
    headers = _device_headers(session)
    path = f"/api/bringup/session/{session['session_id']}/heartbeat"
    step = session["state"]["current_step"]
    fields = {
        "evidence_mode": "hardware",
        "profile_id": PROFILE,
        "step_id": step["step_id"],
        "challenge": step["challenge"],
        "observation": {"kind": "operator", "confirmed": True},
    }
    assert client.post(path, headers=headers, json={**fields, "challenge": "NOTVALID"}).status_code == 409
    step = client.post(path, headers=headers, json=fields).json()["state"]["current_step"]
    assert client.post(path, headers=headers, json=fields).status_code == 409
    telemetry = {
        **fields,
        "step_id": step["step_id"],
        "challenge": step["challenge"],
        "observation": {"kind": "button", "states": [False, True]},
    }
    assert client.post(path, headers=headers, json=telemetry).status_code == 409
    assert client.get(path.removesuffix("/heartbeat")).json()["state"]["verified_indices"] == [1]


def test_simulated_companion_completes_only_simulation(client, monkeypatch, capsys):
    session = _session(client, "simulation")
    monkeypatch.setenv("PIGUARD_PAIRING_SECRET", session["pairing_secret"])

    def api(url, data=None, *, headers=None):
        path = "/" + url.split("/api/", maxsplit=1)[1]
        path = "/api" + path
        return (
            client.get(path, headers=headers) if data is None else client.post(path, headers=headers, json=data)
        ).json()

    def forbidden(*args, **kwargs):
        pytest.fail("A simulated companion opened hardware.")

    monkeypatch.setattr(cli, "_http_json", api)
    monkeypatch.setattr(cli, "ShuttleObservationConsole", forbidden)
    assert cli.main(["--dry-run", "--connect", "https://studio.example.test", "--session", session["session_id"]]) == 0
    assert '"evidence": "Simulated"' in capsys.readouterr().out
    result = client.get(f"/api/bringup/session/{session['session_id']}").json()
    assert result["state"]["status"] == "COMPLETE"
    assert result["hardware_handoff"] is False


def test_attended_pair_releases_console_and_lock_before_handoff(client, monkeypatch):
    session = _session(client)
    monkeypatch.setenv("PIGUARD_PAIRING_SECRET", session["pairing_secret"])
    events = []
    linked_during_input = Event()
    keepalive_threads = []

    def api(url, data=None, *, timeout=None, headers=None):
        path = "/api/" + url.split("/api/", maxsplit=1)[1]
        if timeout is not None:
            assert 0 < timeout < 6
            assert data == {"profile_id": PROFILE, "evidence_mode": "hardware"}
            keepalive_threads.append(current_thread())
            if len(keepalive_threads) == 1:
                raise URLError("temporary network failure")
        if data and data.get("phase") == "handoff":
            events.append("handoff")
            assert events[-3:] == ["console closed", "lock released", "handoff"]
            assert keepalive_threads and all(not thread.is_alive() for thread in keepalive_threads)
        response = client.get(path, headers=headers) if data is None else client.post(path, headers=headers, json=data)
        assert response.status_code == 200, response.text
        result = response.json()
        if timeout is not None and not linked_during_input.is_set():
            assert result["connected"]
            assert result["state"]["current_step"] == session["state"]["current_step"]
            linked_during_input.set()
        return result

    @contextmanager
    def lock():
        events.append("lock held")
        try:
            yield
        finally:
            events.append("lock released")

    class Console:
        def __init__(self):
            assert events[-2:] == ["lock held", "availability checked"]

        def indicate_connected(self):
            pass

        def render_state(self, state):
            pass

        def unexpected_i2c(self):
            return set()

        def observe(self, step):
            kind = step["observation_kind"]
            if kind == "operator":
                assert linked_during_input.wait(1), "Studio never received a heartbeat during attended input"
            details = {
                "operator": {"confirmed": True},
                "button": {"states": [False, True, False]},
                "beacon": {"observed": True, "duration_ms": 350},
                "sonar": {"distance_cm": 50},
                "lcd": {"code": step["challenge"]},
            }
            return {"kind": kind, **details[kind]}

        def close(self):
            events.append("console closed")

    monkeypatch.setattr(cli, "_http_json", api)
    monkeypatch.setattr(cli, "_WIRING_HEARTBEAT_INTERVAL_S", 0.02, raising=False)
    monkeypatch.setattr(cli, "acquire_hardware_lock", lock)
    monkeypatch.setattr(cli, "validate_hardware_availability", lambda: events.append("availability checked"))
    monkeypatch.setattr(cli, "ShuttleObservationConsole", Console)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert cli.main(["--connect", "https://studio.example.test", "--session", session["session_id"]]) == 0
    assert client.get(f"/api/bringup/session/{session['session_id']}").json()["hardware_handoff"] is True


def test_paired_override_pinout_checked_before_hardware(client, monkeypatch, tmp_path):
    session = _session(client, "simulation")
    monkeypatch.setenv("PIGUARD_PAIRING_SECRET", session["pairing_secret"])
    override = tmp_path / "override.json"
    override.write_text('{"devices": []}')

    def forbidden(*args, **kwargs):
        pytest.fail("A paired companion opened hardware despite a pinout mismatch.")

    monkeypatch.setattr(cli, "_http_json", lambda _url, **_kwargs: session)
    monkeypatch.setattr(cli, "ShuttleObservationConsole", forbidden)
    with pytest.raises(SystemExit, match="Pinout override"):
        cli.main(
            [
                "--connect",
                "https://studio.example.test",
                "--session",
                session["session_id"],
                "--pinout-json",
                str(override),
            ]
        )
