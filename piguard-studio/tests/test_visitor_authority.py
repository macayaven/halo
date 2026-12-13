"""Normal Studio workflows under separate visitor and device credentials."""

import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import app as studio
import pytest
import studio_authority
from fastapi.testclient import TestClient
from piguard.bringup.shuttle_build import BUILD_ID, SOURCE_TASK_ID


@pytest.fixture
def visitors(tmp_path, monkeypatch):
    cfg = {
        "PIGUARD_PUBLIC_ORIGIN": "https://studio.example.test",
        "PIGUARD_VISITOR_DB_PATH": str(tmp_path / "visitor.sqlite"),
    }
    monkeypatch.setattr(studio, "VERIFIER_DB", studio.VerifierMemoryDB(tmp_path / "verifier.sqlite"))
    for key, value in cfg.items():
        monkeypatch.setenv(key, value)
    with (
        TestClient(studio.app, base_url=cfg["PIGUARD_PUBLIC_ORIGIN"]) as owner,
        TestClient(studio.app, base_url=cfg["PIGUARD_PUBLIC_ORIGIN"]) as visitor,
    ):
        owner.get("/")
        visitor.get("/")
        yield owner, visitor


def test_project_reopens_under_its_owner_after_store_reopen(visitors, monkeypatch):
    owner, visitor = visitors
    project = owner.post(
        "/api/studio/diy/validate",
        json={
            "title": "Owner's motion display",
            "available_parts": ["pir"],
            "devices": [{"device_type": "pir", "name": "motion", "pins": {"pin": 17}}],
        },
    )
    assert project.status_code == 200 and project.json()["valid"]
    url = f"/api/studio/project/{project.json()['task_id']}"
    assert owner.get(url).json()["title"] == "Owner's motion display"
    assert visitor.get(f"/api/studio/project/{SOURCE_TASK_ID}").status_code == 200
    assert visitor.get(url).status_code == 404
    studio_authority._load_store.cache_clear()
    monkeypatch.setattr(studio, "_TASK_CACHE", {})
    monkeypatch.setattr(studio, "_BLUEPRINT_CACHE", [])
    with TestClient(studio.app, base_url=str(owner.base_url), cookies=owner.cookies) as resumed:
        assert resumed.get(url).json()["pinout_revision"] == project.json()["pinout_revision"]
    assert (
        owner.get("/api/studio/catalog").json()["tasks_loaded"]
        == visitor.get("/api/studio/catalog").json()["tasks_loaded"]
    )


def test_featured_and_generic_device_pairing_and_owner_rewind(visitors):
    owner, device = visitors
    for task in (BUILD_ID, SOURCE_TASK_ID):
        session = owner.post("/api/bringup/session", json={"task_id": task, "evidence_mode": "simulation"})
        assert session.status_code == 200
        details = session.json()
        assert details["evidence_mode"] == "simulation"
        url = f"/api/bringup/session/{details['session_id']}"
        assert device.get(url).status_code == 404
        credential = {"X-PiGuard-Pairing-Secret": details["pairing_secret"]}
        initial = device.get(url, headers=credential)
        assert initial.status_code == 200
        step = initial.json()["state"]["current_step"]
        assert (
            device.post(
                f"{url}/heartbeat",
                headers=credential,
                json={
                    "profile_id": details["profile_id"],
                    "evidence_mode": "simulation",
                    "active_gpio_pins": step["expected_pins"],
                    "i2c_addresses": [step["i2c_address"]] if step["i2c_address"] else [],
                },
            ).json()["state"]["current_step_index"]
            == 2
        )
        denied = device.post(f"{url}/rewind", headers=credential, json={"step_index": 1})
        assert denied.status_code == 404
        stale = owner.post(
            f"{url}/rewind", json={"step_index": 1, "session_revision": initial.json()["session_revision"]}
        )
        assert stale.status_code == 409
        studio_authority._load_store.cache_clear()
        assert owner.get(url).json()["state"]["current_step_index"] == 2
        assert owner.post(f"{url}/rewind", json={"step_index": 1}).json()["state"]["current_step_index"] == 1


def test_hardware_creation_requires_exact_simulation_evidence(visitors):
    owner, _ = visitors
    response = owner.post("/api/bringup/session", json={"task_id": BUILD_ID, "evidence_mode": "hardware"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "simulation_proof_required"


def test_canonical_https_metadata_ignores_internal_proxy_scheme(visitors):
    with TestClient(studio.app, base_url="http://127.0.0.1:7860") as inside_proxy:
        resource = inside_proxy.get("/.well-known/oauth-protected-resource").json()
        issuer = inside_proxy.get("/.well-known/oauth-authorization-server").json()
    assert resource["resource"] == "https://studio.example.test/mcp"
    assert issuer["issuer"] == "https://studio.example.test"
    assert issuer["response_types_supported"] == ["code"]
    assert issuer["authorization_endpoint"].startswith("https://studio.example.test/")


def _token(owner, agent, board_handle, scopes):
    verifier = "a" * 50
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    choice = owner.post(
        "/api/mcp/oauth/authorize",
        json={
            "board_handle": board_handle,
            "client_id": "studio-preview",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "scopes": scopes,
        },
    )
    assert choice.status_code == 200
    body = {
        "board_handle": board_handle,
        "client_id": "studio-preview",
        "code": choice.json()["code"],
        "code_verifier": verifier,
        "grant_type": "authorization_code",
    }
    token = agent.post("/api/mcp/oauth/token", json=body)
    assert token.status_code == 200
    assert agent.post("/api/mcp/oauth/token", json=body).status_code == 400
    return {"Authorization": f"Bearer {token.json()['access_token']}", "Origin": "https://studio.example.test"}


def test_mcp_owner_approves_exact_virtual_write_once_and_stop_stays_immediate(visitors):
    owner, agent = visitors
    board = owner.post("/api/mcp/board", json={"task_id": BUILD_ID, "mode": "virtual"}).json()
    handle = board["board_handle"]
    assert agent.get(f"/api/mcp/board/{handle}/audit").status_code == 404
    readonly = _token(owner, agent, handle, ["piguard:read"])
    full = _token(owner, agent, handle, ["piguard:read", "piguard:actuate", "piguard:estop"])

    def invoke(tool, args, headers, challenge_id=None):
        params = {"name": tool, "arguments": args}
        if challenge_id:
            params["inputResponses"] = {"challenge_id": challenge_id}
        return agent.post(
            f"/mcp?board_handle={handle}",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": params,
            },
        )

    assert not invoke("get_board_status", {}, readonly).json()["result"]["isError"]
    args = {"brightness": 0.35}
    assert invoke("set_status_led", args, readonly).status_code == 403
    pending = invoke("set_status_led", args, full).json()["result"]
    assert pending["resultType"] == "input_required"
    challenge = pending["inputRequest"]["challenge_id"]
    approval = f"/api/mcp/board/{handle}/approvals/{challenge}"
    assert agent.get(approval).status_code == 404
    assert owner.get(approval).json()["arguments"]["brightness"] == 0.35
    assert owner.post(approval, json={"approved": True}).status_code == 200
    different = invoke("set_status_led", {**args, "brightness": 0.45}, full, challenge).json()["result"]
    assert different.get("resultType") == "input_required"
    with ThreadPoolExecutor(max_workers=2) as threads:
        results = list(
            threads.map(lambda _: invoke("set_status_led", args, full, challenge).json()["result"], range(2))
        )
    assert sum(result.get("isError") is False for result in results) == 1
    assert invoke("emergency_stop", {}, full).json()["result"]["structuredContent"]["estop_latched"]
    assert owner.delete(f"/api/mcp/board/{handle}").status_code == 200
    revoked = invoke("get_board_status", {}, readonly)
    assert revoked.status_code == 404


def test_pairing_deadline_expires_before_owner_lease(visitors, monkeypatch):
    owner, device = visitors
    now = [1000.0]
    monkeypatch.setattr(studio_authority, "time", SimpleNamespace(time=lambda: now[0]))
    session = owner.post("/api/bringup/session", json={"task_id": BUILD_ID, "evidence_mode": "simulation"}).json()
    url = f"/api/bringup/session/{session['session_id']}"
    now[0] += 601
    result = device.get(url, headers={"X-PiGuard-Pairing-Secret": session["pairing_secret"]})
    assert result.status_code == 404
    assert owner.get(url).status_code == 200


def test_standard_oauth_browser_decision_and_form_exchange(visitors, monkeypatch):
    owner, agent = visitors
    callback = "http://127.0.0.1:28282/callback"
    monkeypatch.setenv("PIGUARD_MCP_OAUTH_CLIENTS", '{"fixture-client":["http://127.0.0.1:28282/callback"]}')
    board = owner.post("/api/mcp/board", json={"task_id": BUILD_ID}).json()
    verifier = "v" * 50
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    choice = {
        "response_type": "code",
        "board_handle": board["board_handle"],
        "resource": board["resource"],
        "client_id": "fixture-client",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "scope": "piguard:read",
        "state": "opaque-client-state",
        "redirect_uri": callback,
    }
    preview = owner.get("/api/mcp/oauth/authorize", params=choice)
    assert preview.status_code == 200 and "Connect an MCP client" in preview.text
    consent = owner.post("/api/mcp/oauth/authorize", data={**choice, "decision": "allow"}, follow_redirects=False)
    assert consent.status_code == 303
    location = urlsplit(consent.headers["location"])
    assert location._replace(query="").geturl() == callback
    parameters = parse_qs(location.query)
    assert parameters["iss"] == ["https://studio.example.test"] and parameters["state"] == [choice["state"]]
    result = agent.post(
        "/api/mcp/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": parameters["code"][0],
            "code_verifier": verifier,
            "client_id": "fixture-client",
            "redirect_uri": callback,
            "resource": board["resource"],
        },
    )
    assert result.status_code == 200
    assert result.json()["scope"] == "piguard:read"
    headers = {"Authorization": f"Bearer {result.json()['access_token']}", "Origin": "https://studio.example.test"}
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    with TestClient(studio.app, base_url="http://127.0.0.1:7860") as inside_proxy:
        read = inside_proxy.post("/mcp", headers=headers, json=body)
        assert read.status_code == 200 and read.json()["result"]["tools"]
        cross_origin = inside_proxy.post(
            "/mcp", headers={**headers, "Origin": "https://catalog.example.test"}, json=body
        )
        assert cross_origin.status_code == 403


def test_owner_approval_expires_before_retry(visitors, monkeypatch):
    owner, agent = visitors
    now = [1000.0]
    monkeypatch.setattr(studio_authority, "time", SimpleNamespace(time=lambda: now[0]))
    board = owner.post("/api/mcp/board", json={"task_id": BUILD_ID}).json()
    handle = board["board_handle"]
    access = _token(owner, agent, handle, ["piguard:actuate"])
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "set_status_led", "arguments": {"brightness": 0.4}},
    }
    pending = agent.post(f"/mcp?board_handle={handle}", headers=access, json=body)
    handle_id = pending.json()["result"]["inputRequest"]["challenge_id"]
    decision_url = f"/api/mcp/board/{handle}/approvals/{handle_id}"
    assert owner.post(decision_url, json={"approved": True}).status_code == 200
    now[0] += 121
    body["params"]["inputResponses"] = {"challenge_id": handle_id}
    retry = agent.post(f"/mcp?board_handle={handle}", headers=access, json=body)
    assert retry.json()["result"]["resultType"] == "input_required"
    assert owner.get(decision_url).status_code == 404


def test_shared_verifier_lessons_keep_only_generic_rule_text(visitors):
    owner, visitor = visitors
    accepted = owner.post(
        "/api/studio/diy/validate",
        json={
            "title": "Room monitor",
            "devices": [{"device_type": "led", "name": "Private foyer marker", "pins": {"pin": 5}}],
        },
    )
    assert accepted.status_code == 200 and not accepted.json()["valid"]
    public_stats = visitor.get("/api/verifier/stats")
    assert any(item["rule_code"] == "CONSOLE_GPIO_CONFLICT" for item in public_stats.json()["top_lessons"])
    assert "Private foyer marker" not in public_stats.text


def test_exact_proof_allows_verified_pdf_and_simulated_hardware_workflow(visitors, monkeypatch):
    owner, visitor = visitors
    project = owner.get(f"/api/studio/project/{BUILD_ID}").json()
    task = {"task_id": BUILD_ID, "pinout_revision": project["pinout_revision"]}
    code = project["starter_code"]
    simulation = owner.post("/api/simulate", json={**task, "code": code}).json()
    assert simulation["simulation_safety"]["status"] == "passed"
    assert simulation["requested_behavior"]["status"] == "passed"
    proof = simulation["proof_id"]
    assert proof
    binding = {**task, "code": code, "proof_id": proof}
    studio_authority._load_store.cache_clear()

    hardware = owner.post("/api/bringup/session", json={**binding, "evidence_mode": "hardware"})
    assert hardware.status_code == 200 and hardware.json()["evidence_mode"] == "hardware"
    guide = owner.post("/api/studio/export-pdf", json={**binding, "verified": True})
    assert guide.status_code == 200 and guide.headers["X-PiGuard-Guide-Evidence"] == "verified-simulation"

    other_owner = visitor.post("/api/studio/export-pdf", json={**binding, "verified": True})
    assert other_owner.status_code == 409
    updated = owner.post(
        "/api/bringup/session",
        json={
            **binding,
            "code": code + "\n# revised after simulation",
            "evidence_mode": "hardware",
        },
    )
    assert updated.status_code == 409
    archived = owner.post(
        "/api/studio/export-pdf", json={**binding, "task_id": SOURCE_TASK_ID, "pinout_revision": None}
    )
    assert archived.status_code == 200 and archived.headers["X-PiGuard-Guide-Evidence"] == "practice"
    monkeypatch.setattr(studio, "STUDIO_BEHAVIOR_GRADER_VERSION", "remediation-fixture-next-version")
    stale = owner.post("/api/studio/export-pdf", json={**binding, "verified": True})
    assert stale.status_code == 409
    session = hardware.json()
    device = {"X-PiGuard-Pairing-Secret": session["pairing_secret"]}
    stalled = visitor.post(
        f"/api/bringup/session/{session['session_id']}/heartbeat",
        headers=device,
        json={
            "profile_id": session["profile_id"],
            "evidence_mode": "hardware",
        },
    )
    assert stalled.status_code == 409
