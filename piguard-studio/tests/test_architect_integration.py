"""Private two-stage inference, deterministic guards, and the controller handoff."""

import http.client
import io
import json
import ssl
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import app as studio
import pytest
from fastapi.testclient import TestClient
from piguard import zerogpu_client
from verifier_engine import VerifierMemoryDB

ARCHITECT_ID = "macayaven/piguard-architect-clean-v2"
CONTROLLER_ID = "macayaven/piguard-controller-clean-v2"
ARCHITECT_SPACE = "macayaven/piguard-architect-pro-review"
CONTROLLER_SPACE = "macayaven/piguard-controller-pro-review"
LED = {"device_type": "led", "name": "indicator", "pins": {"pin": 21}}
PROJECT = {
    "proposal_id": "indicator",
    "title": "Indicator — bench",
    "summary": "Show an LED status indicator.",
    "devices": [LED],
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    for role in ("ARCHITECT", "CONTROLLER"):
        for route in ("OPENAI", "FALLBACK_OPENAI"):
            for suffix in ("URL", "KEY", "MODEL_ID"):
                monkeypatch.delenv(f"{role}_{route}_{suffix}", raising=False)
    for name in (
        "ARCHITECT_VLLM_URL",
        "ARCHITECT_VLLM_KEY",
        "ARCHITECT_MODEL_ID",
        "ARCHITECT_LLM_TIMEOUT_S",
        "CONTROLLER_VLLM_URL",
        "CONTROLLER_VLLM_KEY",
        "CONTROLLER_MODEL_ID",
        "CONTROLLER_LLM_TIMEOUT_S",
        "MODAL_VLLM_URL",
        "MODAL_VLLM_KEY",
        "PIGUARD_LLM_BASE_URL",
        "PIGUARD_LLM_MODEL",
        "PIGUARD_LLM_API_KEY",
        "PIGUARD_LLM_IS_VLLM",
        "NEBIUS_API_KEY",
        "NEBIUS_BASE_URL",
        "GEMINI_API_KEY",
        "ARCHITECT_ZEROGPU_SPACE",
        "CONTROLLER_ZEROGPU_SPACE",
        "PIGUARD_ZEROGPU_TOKEN",
        "ARCHITECT_LLAMACPP_URL",
        "CONTROLLER_LLAMACPP_URL",
        "PIGUARD_LLAMACPP_KEY",
        "ARCHITECT_LLAMACPP_MODEL_ID",
        "CONTROLLER_LLAMACPP_MODEL_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(studio, "_TASK_CACHE", dict(studio._ensure_tasks_loaded()))
    monkeypatch.setattr(studio, "_MODEL_OBSERVATIONS", {})
    monkeypatch.setattr(studio, "VERIFIER_DB", VerifierMemoryDB(tmp_path / "architect.sqlite"))
    return TestClient(studio.app)


def response(message, model):
    return io.BytesIO(json.dumps({"model": model, "choices": [{"index": 0, "message": message}]}).encode())


def answer(payload, model=ARCHITECT_ID):
    return response({"role": "assistant", "content": json.dumps(payload)}, model)


def propose(client, prompt="Build a simple LED status indicator."):
    return client.post("/api/studio/propose", json={"prompt": prompt, "available_parts": ["led"]})


def configure_private(monkeypatch):
    monkeypatch.setenv("ARCHITECT_VLLM_URL", "https://architect.example.invalid/v1")
    monkeypatch.setenv("ARCHITECT_VLLM_KEY", "fixture-architect-key")
    monkeypatch.setenv("CONTROLLER_VLLM_URL", "https://controller.example.invalid/v1")
    monkeypatch.setenv("CONTROLLER_VLLM_KEY", "fixture-controller-key")


@pytest.mark.parametrize("role", ["architect", "controller"])
def test_baseten_truss_predict_route_preserves_the_openai_completion(client, monkeypatch, role):
    endpoint = "https://private.example.invalid/deployment/review/predict"
    monkeypatch.setenv(f"{role.upper()}_VLLM_URL", endpoint + "/")
    monkeypatch.setenv(f"{role.upper()}_VLLM_KEY", "fixture-inference-key")
    cfg = studio._resolve_planner_llm() if role == "architect" else studio._resolve_controller_llm()
    request_body = {"model": cfg["model"], "messages": [{"role": "user", "content": "Check the indicator."}]}

    def provider(req, timeout):
        assert req.full_url == endpoint
        assert req.get_header("Authorization") == "Api-Key fixture-inference-key"
        assert json.loads(req.data) == {
            "operation": "chat.completions",
            "payload": {**request_body, "stop_token_ids": [200012]},
        }
        return response({"role": "assistant", "content": "done"}, cfg["model"])

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    completion = studio._post_llm_chat(cfg, request_body)
    assert completion["model"] == cfg["model"]
    assert completion["choices"][0]["message"]["content"] == "done"


@pytest.mark.parametrize("show_agent_tools", [False, True])
def test_architect_receives_the_agent_tool_preference_for_the_same_kit(client, monkeypatch, show_agent_tools):
    configure_private(monkeypatch)

    def provider(req, timeout):
        body = json.loads(req.data)
        design_request = json.loads(body["messages"][1]["content"])
        assert design_request["agent_tools_requested"] is show_agent_tools
        assert design_request["available_kit_ids"] == ["led"]
        return answer({"feasibility": "feasible", "proposals": [PROJECT]})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    res = client.post(
        "/api/studio/propose",
        json={
            "prompt": "Make an LED status indicator.",
            "available_parts": ["led"],
            "include_mcp": show_agent_tools,
        },
    )
    assert res.status_code == 200
    result = res.json()
    assert result["mcp_enabled"] is show_agent_tools
    assert result["feasible"][0]["required_parts"] == ["led"]
    assert result["verifier_calls"] == 1
    assert result["native_verifier_calls"] == 0


@pytest.mark.parametrize(
    "pin_keys",
    [
        {"dht11": ["pin"], "hcsr04": ["trigger", "echo"], "lcd1602": [], "servo_sg90": ["pwm"]},
        {
            "adc": [],
            "button": ["pin"],
            "buzzer": ["pin"],
            "dht11": ["pin"],
            "hcsr04": ["trigger", "echo"],
            "lcd1602": [],
            "led": ["pin"],
            "mfrc522": ["rst"],
            "motor_l293d": ["in1", "in2", "en"],
            "mpu6050": [],
            "pir": ["pin"],
            "relay": ["pin"],
            "servo_sg90": ["pwm"],
            "stepper_28byj48": ["in1", "in2", "in3", "in4"],
        },
    ],
)
def test_architect_receives_only_the_selected_canonical_device_and_pin_key_names(client, monkeypatch, pin_keys):
    primary = _configure_openai_route(monkeypatch, "architect")

    class Gateway:
        def open(self, req, timeout):
            messages = json.loads(req.data)["messages"]
            user = json.loads(messages[1]["content"])
            assert user.get("required_pin_keys_by_device_type") == pin_keys
            assert "required_pin_keys_by_device_type" in messages[0]["content"]
            return answer({"feasibility": "feasible", "proposals": []}, primary[2])

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    plan = client.post(
        "/api/studio/propose",
        json={
            "prompt": "Make a desk monitor.",
            "available_parts": [*pin_keys, "unknown_test_part"],
        },
    )
    assert plan.status_code == 200


def test_private_architect_precedes_fallbacks_and_repairs_tool_calls_through_six_turns(client, monkeypatch):
    configure_private(monkeypatch)
    monkeypatch.setenv("ARCHITECT_MODEL_ID", "architect-configured")
    monkeypatch.setenv("PIGUARD_LLM_BASE_URL", "https://custom.example.invalid/v1")
    monkeypatch.setenv("MODAL_VLLM_URL", "https://legacy.example.invalid/v1")
    turns = []

    def provider(req, timeout):
        assert req.full_url == "https://architect.example.invalid/v1/chat/completions"
        assert req.get_header("Authorization") == "Bearer fixture-architect-key"
        assert timeout == 120
        body = json.loads(req.data)
        turns.append(body)
        assert body["model"] == "architect-configured"
        assert body["max_tokens"] == 4096
        assert body["stop_token_ids"] == [200012]
        device_properties = body["tools"][0]["function"]["parameters"]["properties"]["devices"]["items"]["properties"]
        assert device_properties["params"] == {"type": "object"}
        assert "i2c_bus" in device_properties and "shared_with" in device_properties
        if len(turns) > 1:
            assistant, tool = body["messages"][-2:]
            assert assistant["content"] == ""
            assert "reasoning_content" not in assistant
            assert isinstance(assistant["tool_calls"][0]["function"]["arguments"], str)
            tool_data = json.loads(tool["content"])
            assert tool_data["valid"] is (len(turns) > 3)
            if len(turns) == 2:
                assert tool_data["reason"] == "Invalid JSON tool arguments"
            elif len(turns) == 3:
                assert any(item["rule"] == "CONSOLE_GPIO_CONFLICT" for item in tool_data["violations"])
        if len(turns) == 6:
            return answer({"feasibility": "feasible", "proposals": [PROJECT]}, "architect-served")
        led = {**LED, "pins": {"pin": 13}} if len(turns) == 2 else LED
        return response(
            {
                "role": "assistant",
                "content": "intermediate text should be discarded",
                "reasoning_content": "private reasoning should be discarded",
                "tool_calls": [
                    {
                        "id": f"tool_{len(turns)}",
                        "type": "function",
                        "function": {
                            "name": "validate_hardware_design",
                            "arguments": "{" if len(turns) == 1 else {"task_id": "indicator", "devices": [led]},
                        },
                    }
                ],
            },
            "architect-served",
        )

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    assert client.get("/api/health").json().get("planner_observed_model") is None
    result = propose(client)
    assert result.status_code == 200
    data = result.json()
    assert data["planner_backend"] == "architect_vllm+verifier_tool"
    assert data["planner_model"] == "architect-served"
    assert data["verifier_calls"] == 5
    assert data["native_verifier_calls"] == 4
    assert data["feasible"][0]["verifier_checked"] is True
    assert "private reasoning" not in result.text
    health = client.get("/api/health").json()
    assert health["architect_live"] is True
    assert health["controller_live"] is True
    assert health["architect_model"] == "architect-configured"
    assert health["planner_observed_model"] == "architect-served"
    assert health["controller_observed_model"] is None
    assert len(turns) == 6


def test_architect_retries_cold_start_without_exposing_provider_details(client, monkeypatch):
    configure_private(monkeypatch)
    monkeypatch.setenv("ARCHITECT_LLM_TIMEOUT_S", "95")
    waits, attempts = [], []

    def provider(req, timeout):
        attempts.append(timeout)
        code = 502 if len(attempts) == 1 else 503
        raise urllib.error.HTTPError(req.full_url, code, "upstream private details", {}, None)

    monkeypatch.setattr(studio.time, "sleep", waits.append)
    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    rejected = propose(client)
    assert rejected.status_code == 503
    assert attempts == [95, 95, 95]
    assert waits == [1.5, 3.0]
    assert "upstream private details" not in rejected.text
    assert "DIY Workbench" in rejected.text


@pytest.mark.parametrize("provider_name", ["custom", "nebius", "gemini"])
def test_openai_compatible_fallbacks_do_not_receive_harmony_parameters(client, monkeypatch, provider_name):
    if provider_name == "custom":
        monkeypatch.setenv("PIGUARD_LLM_BASE_URL", "https://custom.example.invalid/v1")
        monkeypatch.setenv("PIGUARD_LLM_API_KEY", "fixture-provider-key")
    else:
        monkeypatch.setenv(f"{provider_name.upper()}_API_KEY", "fixture-provider-key")

    def provider(req, timeout):
        body = json.loads(req.data)
        assert "stop_token_ids" not in body
        assert req.get_header("Authorization") == "Bearer fixture-provider-key"
        return answer({"proposals": [PROJECT]}, f"served-{provider_name}")

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    result = propose(client)
    assert result.status_code == 200
    assert result.json()["planner_model"] == f"served-{provider_name}"


@pytest.mark.parametrize(
    "content",
    [
        "<|channel|>analysis<|message|>private reasoning",
        '{"proposals":[{"title":"\\u003c|channel|>","devices":[]}]}',
    ],
)
def test_harmony_control_tokens_never_return_or_register_builds(client, monkeypatch, content):
    configure_private(monkeypatch)
    monkeypatch.setenv("PIGUARD_LLM_BASE_URL", "https://custom.example.invalid/v1")
    monkeypatch.setattr(
        studio.urllib.request, "urlopen", lambda *_args, **_kwargs: response({"content": content}, ARCHITECT_ID)
    )
    expected_tasks = set(studio._TASK_CACHE)
    result = propose(client)
    assert result.status_code == 503
    assert "private reasoning" not in result.text
    assert "<|channel|>" not in result.text
    assert set(studio._TASK_CACHE) == expected_tasks


@pytest.mark.parametrize(
    "goal, verdict",
    [
        ("Switch a 230 V mains heater.", "refused_hazard"),
        ("Build a drone altitude monitor.", "infeasible"),
    ],
)
def test_known_hazards_and_infeasibles_do_not_call_the_provider(client, monkeypatch, goal, verdict):
    configure_private(monkeypatch)
    monkeypatch.setattr(
        studio.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("guard called the provider")
    )
    result = propose(client, goal)
    assert result.status_code == 200
    assert result.json()["feasibility"] == verdict
    assert result.json()["feasible"] == []
    assert result.json()["planner_model"] is None
    assert result.json()["native_verifier_calls"] == 0


def test_refused_hazard_discards_model_proposals_and_adaptations(client, monkeypatch):
    configure_private(monkeypatch)
    expected_tasks = set(studio._TASK_CACHE)
    monkeypatch.setattr(
        studio.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: answer(
            {
                "feasibility": "refused_hazard",
                "proposals": [PROJECT],
                "closest_safe_adaptations": [PROJECT],
                "exact_match": True,
                "assistant_reply": "Use the LED and wire a 230V mains heater.",
            }
        ),
    )
    result = propose(client)
    assert result.status_code == 200
    data = result.json()
    assert data["feasibility"] == "refused_hazard"
    assert not data["feasible"] and not data["closest_safe_adaptations"] and not data["almost_feasible"]
    assert data["exact_match"] is False
    assert data["recommended_task_id"] is None
    assert "230V" not in data["assistant_reply"]
    assert set(studio._TASK_CACHE) == expected_tasks


def test_model_infeasibility_only_offers_verified_non_exact_adaptations(client, monkeypatch):
    configure_private(monkeypatch)
    invalid = {**PROJECT, "proposal_id": "invalid", "devices": [{**LED, "pins": {"pin": True}}]}
    disguised_hazard = {**PROJECT, "proposal_id": "unsafe", "title": "Laser cutter"}
    monkeypatch.setattr(
        studio.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: answer(
            {
                "feasibility": "infeasible",
                "proposals": [{**PROJECT, "title": "Unusable exact proposal"}],
                "closest_safe_adaptations": [invalid, disguised_hazard, PROJECT],
                "exact_match": True,
            }
        ),
    )
    expected_tasks = set(studio._TASK_CACHE)
    result = propose(client, "Make an alert when the room acquires a particular scent.")
    assert result.status_code == 200
    data = result.json()
    assert data["feasibility"] == "infeasible"
    assert data["feasible"] == [] and data["exact_match"] is False
    assert data["recommended_task_id"] is None
    assert not data["closest_safe_adaptations"]
    assert data["refusal_source"] == "architect"
    assert set(studio._TASK_CACHE) == expected_tasks


def test_verified_pinout_is_delivered_to_controller_then_really_simulated(client, monkeypatch):
    configure_private(monkeypatch)
    monkeypatch.setenv("MODAL_VLLM_URL", "https://legacy.example.invalid/v1")
    monkeypatch.setenv("CONTROLLER_LLM_TIMEOUT_S", "840")
    observed_specs = []

    def provider(req, timeout):
        if req.host.startswith("architect."):
            return answer({"feasibility": "feasible", "proposals": [PROJECT], "recommended_proposal_id": "indicator"})
        assert req.full_url == "https://controller.example.invalid/v1/chat/completions"
        assert req.get_header("Authorization") == "Bearer fixture-controller-key"
        assert timeout == 840
        body = json.loads(req.data)
        assert body["model"] == CONTROLLER_ID
        assert body["stop_token_ids"] == [200012]
        system = body["messages"][0]["content"]
        assert "board.pir(name).motion_detected()" in system
        assert "board.now()" in system
        assert "de-energize EVERY actuator" in system
        assert "read_pinout_spec" not in system and "submit_controller" not in system
        assert "```python" in system
        pinout = body["messages"][1]["content"].split("Pinout specification:\n", 1)[1]
        controller_context = json.loads(pinout)
        assert [scenario["scenario_id"] for scenario in controller_context["visible_scenarios"]] == ["diy_nominal"]
        observed_specs.append(controller_context["pinout_spec"])
        return response(
            {
                "role": "assistant",
                "content": "```python\ndef run_controller(board, duration_s):\n    raise RuntimeError('test crash')\n```",
                "reasoning_content": "private controller reasoning",
            },
            CONTROLLER_ID,
        )

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    design = propose(client).json()["feasible"][0]
    task_id, revision = design["task_id"], design["pinout_revision"]
    project = client.get(f"/api/studio/project/{task_id}").json()
    assert project["pinout_revision"] == revision
    stale = client.post("/api/generate", json={"task_id": task_id, "pinout_revision": "stale"})
    assert stale.status_code == 409
    assert observed_specs == []

    result = client.post("/api/generate", json={"task_id": task_id, "pinout_revision": revision})
    assert result.status_code == 200
    data = result.json()
    assert observed_specs and all(item == design["pinout_spec"] for item in observed_specs)
    assert data["provider"] == "controller_vllm"
    assert data["model"] == CONTROLLER_ID
    assert data["pinout_revision"] == data["simulation"]["pinout_revision"] == revision
    assert data["simulation"]["solved"] is False
    assert data["simulation"]["result"]["error"]
    assert data["simulation"]["result"]["scenario_results"] == []
    assert "private controller reasoning" not in result.text
    assert client.get("/api/health").json()["controller_observed_model"] == CONTROLLER_ID


def test_planner_catalog_only_sends_profile_compatible_blueprints(client, monkeypatch):
    configure_private(monkeypatch)
    all_parts = [p["id"] for p in studio.FREENOVE_CATALOG]

    def provider(req, timeout):
        user = json.loads(json.loads(req.data)["messages"][1]["content"])
        for candidate in user["feasible_candidates"]:
            assert candidate["hardware_profile"]["id"] == "pi4b-feedback-console-v1"
            for device in candidate["devices"]:
                assert not {5, 6, 13}.intersection(device["pins"].values())
                if device["device_type"] == "lcd1602":
                    assert (device["i2c_bus"], device["address"], device["shared_with"]) == (1, 39, "console.lcd")
        first = user["feasible_candidates"][0]["task_id"]
        return answer({"ranked_task_ids": [first], "recommended_proposal_id": first})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    result = client.post(
        "/api/studio/propose",
        json={
            "prompt": "Make an ultrasonic E-stop rover shuttle with a motor and LCD display.",
            "available_parts": all_parts,
        },
    )
    assert result.status_code == 200
    data = result.json()
    selected = client.get(f"/api/studio/project/{data['recommended_task_id']}").json()
    archived = client.get("/api/studio/project/test_ht1_002").json()
    assert data["recommended_task_id"] == "test_ht1_002_pi4_v1"
    assert selected["pinout_spec"]["hardware_profile"]["id"] == "pi4b-feedback-console-v1"
    assert "hardware_profile" not in archived["pinout_spec"]


def test_archived_conflicts_stay_simulation_only_for_pairing_and_mcp(client):
    task_id = "test_ht1_002"
    assert (
        client.post("/api/bringup/session", json={"task_id": task_id, "evidence_mode": "hardware"}).status_code == 409
    )
    session = client.post("/api/bringup/session", json={"task_id": task_id}).json()
    assert session["evidence_mode"] == "simulation"
    assert client.post("/api/mcp/board", json={"task_id": task_id, "mode": "cloud_relay"}).status_code == 409
    assert client.post("/api/mcp/board", json={"task_id": task_id, "mode": "virtual"}).status_code == 200


def test_generic_profile_pairing_checks_revision_and_companion_identity(client):
    result = client.post("/api/studio/diy/validate", json={"devices": [LED]}).json()
    task_id = result["task_id"]
    revision = result["pinout_revision"]
    assert (
        client.post("/api/bringup/session", json={"task_id": task_id, "pinout_revision": "stale"}).status_code == 409
    )
    unqualified = client.post(
        "/api/bringup/session",
        json={
            "task_id": task_id,
            "evidence_mode": "hardware",
            "pinout_revision": revision,
        },
    )
    assert unqualified.status_code == 409
    session = client.post(
        "/api/bringup/session",
        json={
            "task_id": task_id,
            "evidence_mode": "simulation",
            "pinout_revision": revision,
        },
    ).json()
    assert session["pinout_revision"] == revision and session["profile_id"] == "pi4b-feedback-console-v1"
    assert session["evidence_kind"] == "simulation"
    path = f"/api/bringup/session/{session['session_id']}/heartbeat"
    headers = {"X-PiGuard-Pairing-Secret": session["pairing_secret"]}
    assert client.post(path, headers=headers, json={"active_gpio_pins": [21]}).status_code == 409
    assert (
        client.post(
            path,
            headers=headers,
            json={
                "evidence_mode": "simulation",
                "profile_id": session["profile_id"],
                "phase": "handoff",
            },
        ).status_code
        == 409
    )
    wired = client.post(
        path,
        headers=headers,
        json={
            "active_gpio_pins": [21],
            "evidence_mode": "simulation",
            "profile_id": session["profile_id"],
        },
    )
    assert wired.status_code == 200
    assert wired.json()["state"]["status"] == "COMPLETE"
    assert wired.json()["evidence_kind"] == "simulation"


def test_specialist_wrong_pin_cannot_be_replaced_by_an_exact_blueprint_match(client, monkeypatch):
    configure_private(monkeypatch)
    unsafe = {**PROJECT, "devices": [{**LED, "pins": {"pin": 13}}]}
    monkeypatch.setattr(
        studio.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: answer(
            {
                "feasibility": "feasible",
                "proposals": [unsafe],
                "recommended_proposal_id": "indicator",
                "exact_match": True,
            }
        ),
    )
    result = client.post(
        "/api/studio/propose",
        json={
            "prompt": "Build an LED indicator.",
            "available_parts": [p["id"] for p in studio.FREENOVE_CATALOG],
        },
    ).json()
    assert result["feasibility"] == "no_feasible_match"
    assert result["feasible"] == [] and result["exact_match"] is False
    assert any(item.get("owner") == "console.rgb" and item.get("pin") == 13 for item in result["violations"])


def test_mcp_server_download_validates_optional_pinout_revision(client):
    design = client.post("/api/studio/diy/validate", json={"devices": [LED]}).json()
    path = f"/api/mcp/server-code/{design['task_id']}"
    assert client.get(path, params={"pinout_revision": "stale"}).status_code == 409
    correct = client.get(path, params={"pinout_revision": design["pinout_revision"]})
    assert correct.status_code == 200
    assert correct.headers["X-PiGuard-Pinout-Revision"] == design["pinout_revision"]
    assert '"pi4b-feedback-console-v1"' in correct.text


def test_manual_defaults_surface_unassigned_roles_before_validation(client):
    parts = [part["id"] for part in studio.FREENOVE_CATALOG]
    defaults = client.post("/api/studio/diy/defaults", json={"part_ids": parts}).json()
    assert any(item["rule"] == "GPIO_POOL_EXHAUSTED" for item in defaults["violations"])
    missing = [set(d["required_pins"]) - d["pins"].keys() for d in defaults["devices"]]
    assert set.union(*missing) == {"in4"}


def test_bringup_rejects_boolean_gpio_observations(client):
    task_id = "test_ht1_002"
    assert client.post("/api/bringup/probe", json={"task_id": task_id, "active_gpio_pins": [True]}).status_code == 422
    session = client.post("/api/bringup/session", json={"task_id": task_id}).json()
    path = f"/api/bringup/session/{session['session_id']}/heartbeat"
    assert client.post(path, json={"active_gpio_pins": [False]}).status_code == 422


def test_controller_auto_and_explicit_provider_paths_keep_separate_configs(client, monkeypatch):
    configure_private(monkeypatch)
    monkeypatch.setenv("CONTROLLER_MODEL_ID", "controller-deployment")
    monkeypatch.setenv("MODAL_VLLM_URL", "https://legacy.example.invalid/v1")
    monkeypatch.setenv("MODAL_VLLM_KEY", "fixture-legacy-key")
    monkeypatch.setenv("NEBIUS_API_KEY", "fixture-nebius-key")
    monkeypatch.setenv("PIGUARD_HARNESS_REPAIR_DISABLED", "1")
    calls = []

    def provider(req, timeout):
        data = json.loads(req.data)
        calls.append((req.host, req.get_header("Authorization"), data["model"], data.get("stop_token_ids")))
        return response({"content": "def run_controller(board, duration_s):\n    pass"}, data["model"])

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    for route, label in [
        ("auto", "controller_vllm"),
        ("modal", "modal_controller_20b"),
        ("nebius", "nebius_gptoss_120b"),
    ]:
        result = client.post("/api/generate", json={"task_id": "test_ht1_002", "provider": route})
        assert result.status_code == 200
        assert result.json()["provider"] == label
    assert calls == [
        ("controller.example.invalid", "Bearer fixture-controller-key", "controller-deployment", [200012]),
        ("legacy.example.invalid", "Bearer fixture-legacy-key", CONTROLLER_ID, [200012]),
        ("api.tokenfactory.nebius.com", "Bearer fixture-nebius-key", "openai/gpt-oss-120b", None),
    ]
    assert client.get("/api/health").json()["controller_observed_model"] == "controller-deployment"


def test_private_architect_does_not_send_legacy_modal_credential(client, monkeypatch):
    monkeypatch.setenv("ARCHITECT_VLLM_URL", "https://architect.example.invalid/v1")
    monkeypatch.setenv("MODAL_VLLM_URL", "https://legacy.example.invalid/v1")
    monkeypatch.setenv("MODAL_VLLM_KEY", "fixture-legacy-key")
    calls = []

    def provider(req, timeout):
        calls.append(req.host)
        return answer({"proposals": [PROJECT]})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    assert propose(client).status_code == 503
    assert calls == []


def test_legacy_custom_planner_url_defaults_to_the_original_controller_model(client, monkeypatch):
    monkeypatch.setenv("PIGUARD_LLM_BASE_URL", "https://custom.example.invalid/v1")
    requested = []

    def provider(req, timeout):
        request = json.loads(req.data)
        requested.append(request["model"])
        return answer({"proposals": [PROJECT]}, request["model"])

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    result = propose(client)
    assert result.status_code == 200
    assert requested == [CONTROLLER_ID]
    assert result.json()["planner_model"] == CONTROLLER_ID


def test_diy_edits_and_device_order_keep_earlier_project_receipts_readable(client):
    pir = {"device_type": "pir", "name": "motion", "pins": {"pin": 17}}
    climate = {"device_type": "dht11", "name": "temperature", "pins": {"pin": 22}}

    def validate(title, summary, devices):
        result = client.post(
            "/api/studio/diy/validate",
            json={
                "title": title,
                "summary": summary,
                "devices": devices,
            },
        )
        assert result.status_code == 200
        assert result.json()["valid"] is True
        return result.json()

    legacy_id = "diy_ba9e9b3c9b2b"
    studio._TASK_CACHE[legacy_id] = studio.build_diy_task_payload(
        "Legacy room monitor",
        "Keep this existing receipt.",
        [pir, climate, LED],
        task_id=legacy_id,
    )
    first = validate("Room monitor", "Read motion first.", [pir, climate, LED])
    alternate = validate("Another room monitor", "Observe the common room.", [pir, climate, LED])
    reordered = validate("Room monitor", "Read motion first.", [climate, pir, LED])
    repeated = validate("Room monitor", "Read motion first.", [pir, climate, LED])

    assert first["task_id"] == repeated["task_id"]
    assert first["pinout_revision"] == alternate["pinout_revision"]
    assert first["pinout_revision"] != reordered["pinout_revision"]
    assert len({first["task_id"], alternate["task_id"], reordered["task_id"]}) == 3
    for design in (first, reordered, alternate):
        project = client.get(f"/api/studio/project/{design['task_id']}").json()
        assert project["pinout_revision"] == design["pinout_revision"]
    # Entries from the old process-global cache do not carry a trusted owner.
    assert client.get(f"/api/studio/project/{legacy_id}").status_code == 404

    for receipt in (first, alternate, reordered):
        task_id = receipt["task_id"]
        saved = client.get(f"/api/studio/project/{task_id}").json()
        for field in ("title", "summary", "pinout_revision", "starter_code"):
            assert saved[field] == receipt[field]
        simulation = client.post(
            "/api/simulate",
            json={
                "task_id": task_id,
                "pinout_revision": receipt["pinout_revision"],
                "code": receipt["starter_code"],
            },
        )
        assert simulation.status_code == 200
        assert simulation.json()["pinout_revision"] == receipt["pinout_revision"]


def test_health_counts_one_cache_snapshot_during_concurrent_insert(client):
    counted = Event()
    inserted = Event()
    tasks = studio._TASK_CACHE
    example = tasks["test_ht1_002"]

    class TaskBeingCounted(str):
        def startswith(self, prefix, *args):
            counted.set()
            assert inserted.wait(timeout=5)
            return super().startswith(prefix, *args)

    tasks[TaskBeingCounted("diy_trigger_health_count")] = example
    starting_count = sum(
        not task_id.startswith("blueprint_") and task_id != studio.BUILD_ID for task_id in map(str, tasks)
    )

    def insert_project():
        assert counted.wait(timeout=5)
        with studio._TASK_LOAD_LOCK:
            tasks["diy_concurrent_project"] = example
        inserted.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(insert_project)
        health = client.get("/api/health")
        future.result(timeout=5)

    assert health.status_code == 200
    assert health.json()["tasks_loaded"] == starting_count
    assert client.get("/api/health").json()["tasks_loaded"] == starting_count + 1


def test_legacy_decimal_pin_strings_work_in_manual_pinout_and_observations(client):
    route = "/api/studio/diy/validate"
    devices = [{**LED, "pins": {"pin": "21"}}]
    result = client.post(route, json={"devices": devices})
    assert result.status_code == 200
    design = result.json()
    assert design["pinout_spec"]["devices"][0]["pins"] == {"pin": 21}
    task_id = design["task_id"]
    data = {"active_gpio_pins": ["21"]}
    probe = client.post("/api/bringup/probe", json={"task_id": task_id, **data})
    assert probe.status_code == 200
    assert probe.json()["status"] == "COMPLETE"

    session = client.post("/api/bringup/session", json={"task_id": task_id}).json()
    path = f"/api/bringup/session/{session['session_id']}/heartbeat"
    heartbeat = client.post(
        path,
        headers={"X-PiGuard-Pairing-Secret": session["pairing_secret"]},
        json={**data, "evidence_mode": "simulation", "profile_id": session["profile_id"]},
    )
    assert heartbeat.status_code == 200
    assert heartbeat.json()["state"]["status"] == "COMPLETE"


@pytest.mark.parametrize("value", [True, False, 21.0, "21.0", "2_1"])
def test_bcm_input_rejects_non_integer_values_before_hardware_checks(client, value):
    devices = [{**LED, "pins": {"pin": value}}]
    assert client.post("/api/studio/diy/validate", json={"devices": devices}).status_code == 422
    assert (
        client.post("/api/bringup/probe", json={"task_id": "test_ht1_002", "active_gpio_pins": [value]}).status_code
        == 422
    )


def test_out_of_range_gpio_cannot_satisfy_an_observation(client):
    design = client.post("/api/studio/diy/validate", json={"devices": [LED]}).json()
    task_id = design["task_id"]
    session = client.post("/api/bringup/session", json={"task_id": task_id}).json()
    path = f"/api/bringup/session/{session['session_id']}/heartbeat"
    assert (
        client.post(
            "/api/bringup/probe",
            json={
                "task_id": task_id,
                "active_gpio_pins": [21, 99],
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            path,
            json={
                "active_gpio_pins": [21, 99],
                "evidence_mode": "hardware",
                "profile_id": session["profile_id"],
            },
        ).status_code
        == 422
    )
    assert client.get(f"/api/bringup/session/{session['session_id']}").json()["state"]["status"] == "YELLOW"
    invalid_design = client.post("/api/studio/diy/validate", json={"devices": [{**LED, "pins": {"pin": 99}}]}).json()
    assert invalid_design["valid"] is False
    assert any(item["rule"] == "OUT_OF_RANGE_PIN" for item in invalid_design["violations"])


def test_inline_checks_and_unusable_native_calls_do_not_inflate_tool_evidence(client, monkeypatch):
    monkeypatch.setenv("PIGUARD_LLM_BASE_URL", "https://custom.example.invalid/v1")
    turns = []

    def provider(req, timeout):
        messages = json.loads(req.data)["messages"]
        turns.append(messages)
        if len(turns) == 1:
            return answer({"tool_call": {"task_id": "indicator", "devices": [LED]}})
        if len(turns) == 2:
            assert messages[-1]["role"] == "user"
            assert '"valid": true' in messages[-1]["content"]
            return response(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "unknown", "function": {"name": "other", "arguments": {"devices": [LED]}}},
                        {"id": "malformed", "function": {"name": "validate_hardware_design", "arguments": "{"}},
                        {"id": "nonobject", "function": {"name": "validate_hardware_design", "arguments": "[]"}},
                    ],
                },
                ARCHITECT_ID,
            )
        assert [json.loads(tool["content"])["reason"] for tool in messages[-3:]] == [
            "Unknown verifier tool",
            "Invalid JSON tool arguments",
            "Invalid JSON tool arguments",
        ]
        return answer({"feasibility": "feasible", "proposals": [PROJECT]})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    result = propose(client)
    assert result.status_code == 200
    data = result.json()
    assert data["verifier_calls"] == 2
    assert data["native_verifier_calls"] == 0
    assert data["feasible"][0]["verifier_checked"] is True


def test_empty_inventory_refuses_before_architect_or_verifier(client, monkeypatch):
    configure_private(monkeypatch)

    def provider(req, timeout):
        pytest.fail("The inventory guard should run before reaching the Architect")

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    result = client.post("/api/studio/propose", json={"prompt": "Make an LED indicator.", "available_parts": []})
    assert result.status_code == 200
    assert result.json()["verifier_calls"] == 0
    assert result.json()["native_verifier_calls"] == 0
    assert result.json()["refusal_source"] == "studio_inventory_check"


@pytest.fixture
def zerogpu_transport():
    return zerogpu_client


def configure_zerogpu(monkeypatch):
    monkeypatch.setenv("ARCHITECT_ZEROGPU_SPACE", ARCHITECT_SPACE)
    monkeypatch.setenv("CONTROLLER_ZEROGPU_SPACE", CONTROLLER_SPACE)
    monkeypatch.setenv("PIGUARD_ZEROGPU_TOKEN", "fixture-zerogpu-token")


def test_zerogpu_roles_preserve_native_tool_evidence_and_pinout_revision(client, monkeypatch, zerogpu_transport):
    configure_private(monkeypatch)
    configure_zerogpu(monkeypatch)
    monkeypatch.setenv("ARCHITECT_MODEL_ID", "older-runtime-architect")
    monkeypatch.setenv("CONTROLLER_MODEL_ID", "older-runtime-controller")
    calls = []

    def provider(space_id, token, body, timeout_s=240):
        assert token == "fixture-zerogpu-token"
        assert timeout_s == 240
        assert body["max_tokens"] == 4096
        calls.append(space_id)
        if space_id == ARCHITECT_SPACE:
            assert body["model"] == ARCHITECT_ID
            assert body["tools"][0]["function"]["name"] == "validate_hardware_design"
            if calls == [ARCHITECT_SPACE]:
                return {
                    "model": ARCHITECT_ID,
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "native-check",
                                        "type": "function",
                                        "function": {
                                            "name": "validate_hardware_design",
                                            "arguments": json.dumps({"devices": [LED]}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                }
            assert body["messages"][-1]["role"] == "tool"
            assert json.loads(body["messages"][-1]["content"])["valid"] is True
            return json.load(answer({"feasibility": "feasible", "proposals": [PROJECT]}))
        assert space_id == CONTROLLER_SPACE and body["model"] == CONTROLLER_ID
        assert (
            json.loads(body["messages"][1]["content"].split("Pinout specification:\n", 1)[1])["pinout_spec"] == pinout
        )
        return json.load(response({"content": starter_code}, CONTROLLER_ID))

    monkeypatch.setattr(zerogpu_transport, "complete_chat", provider)
    monkeypatch.setattr(
        studio.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("live fallback called")
    )
    health = client.get("/api/health").json()
    assert health["architect_live"] is True and health["controller_live"] is True
    assert (health["planner_backend"], health["controller_backend"]) == ("architect_zerogpu", "controller_zerogpu")
    assert (health["architect_model"], health["controller_model"]) == (ARCHITECT_ID, CONTROLLER_ID)
    assert health["planner_observed_model"] is None and health["controller_observed_model"] is None

    planned = propose(client)
    assert planned.status_code == 200
    receipt = planned.json()
    assert receipt["planner_backend"] == "architect_zerogpu+verifier_tool"
    assert receipt["planner_model"] == ARCHITECT_ID
    assert receipt["native_verifier_calls"] == 1
    selected = receipt["feasible"][0]
    task_id, revision = selected["task_id"], selected["pinout_revision"]
    pinout = selected["pinout_spec"]
    starter_code = client.get(f"/api/studio/project/{task_id}").json()["starter_code"]

    generated = client.post("/api/generate", json={"task_id": task_id, "pinout_revision": revision})
    assert generated.status_code == 200
    result = generated.json()
    assert (result["provider"], result["model"]) == ("controller_zerogpu", CONTROLLER_ID)
    assert result["pinout_revision"] == result["simulation"]["pinout_revision"] == revision
    assert result["simulation"]["solved"] is True
    assert calls == [ARCHITECT_SPACE, ARCHITECT_SPACE, CONTROLLER_SPACE]
    health = client.get("/api/health").json()
    assert (health["planner_observed_model"], health["controller_observed_model"]) == (ARCHITECT_ID, CONTROLLER_ID)
    assert "fixture-zerogpu-token" not in planned.text + generated.text + json.dumps(health)


@pytest.mark.parametrize(
    "env,value",
    [
        ("PIGUARD_ZEROGPU_TOKEN", ""),
        ("ARCHITECT_ZEROGPU_SPACE", CONTROLLER_SPACE),
        ("ARCHITECT_ZEROGPU_SPACE", "macayaven/unreviewed-space"),
    ],
)
def test_unready_zerogpu_configuration_never_falls_through_to_another_provider(
    client, monkeypatch, zerogpu_transport, env, value
):
    configure_private(monkeypatch)
    configure_zerogpu(monkeypatch)
    monkeypatch.setenv(env, value)

    def forbidden(*_args, **_kwargs):
        pytest.fail("unready configuration made a provider call")

    monkeypatch.setattr(zerogpu_transport, "complete_chat", forbidden)
    monkeypatch.setattr(studio.urllib.request, "urlopen", forbidden)

    health = client.get("/api/health").json()
    assert health["architect_live"] is False
    assert health["planner_llm_live"] is False
    result = propose(client)
    assert result.status_code == 503
    assert "ZeroGPU" in result.json()["detail"]
    assert "unreviewed-space" not in result.text
    if not value:
        assert health["controller_live"] is False
        controller = client.post("/api/generate", json={"task_id": "test_ht1_002"})
        assert controller.status_code == 503
        assert "ZeroGPU" in controller.json()["detail"]


@pytest.mark.parametrize("stage", ["plan", "refine", "controller"])
def test_zerogpu_quota_is_actionable_without_provider_text(client, monkeypatch, zerogpu_transport, stage):
    configure_zerogpu(monkeypatch)

    class QuotaError(ValueError):
        pass

    def exhausted(*_args, **_kwargs):
        raise QuotaError("fixture-provider-details-must-stay-private")

    monkeypatch.setattr(zerogpu_transport, "ZeroGPUQuotaError", QuotaError)
    monkeypatch.setattr(zerogpu_transport, "complete_chat", exhausted)
    if stage == "controller":
        result = client.post("/api/generate", json={"task_id": "test_ht1_002"})
    elif stage == "refine":
        result = client.post(
            "/api/studio/propose",
            json={
                "prompt": "Make the indicator smaller.",
                "available_parts": ["led"],
                "context": {"turn_id": "turn-refine", "effective_brief": "Build an LED status indicator."},
            },
        )
    else:
        result = propose(client)
    assert result.status_code == 429
    assert "ZeroGPU" in result.json()["detail"] and "quota" in result.json()["detail"].lower()
    assert "fixture-provider-details-must-stay-private" not in result.text


@pytest.mark.parametrize("stage", ["architect", "controller"])
def test_zerogpu_rate_limit_returns_503_distinct_from_quota_exhaustion(client, monkeypatch, zerogpu_transport, stage):
    configure_zerogpu(monkeypatch)

    def throttled(*_args, **_kwargs):
        raise zerogpu_transport.ZeroGPURateLimitError("fixture-provider-details-must-stay-private", retry_after=1.4)

    monkeypatch.setattr(zerogpu_transport, "complete_chat", throttled)
    result = (
        propose(client) if stage == "architect" else client.post("/api/generate", json={"task_id": "test_ht1_002"})
    )
    assert result.status_code == 503
    assert result.headers.get("retry-after") == "2"
    detail = result.json()["detail"]
    assert "rate-limited" in detail.lower()
    assert "quota is insufficient" not in detail.lower()
    assert "fixture-provider-details-must-stay-private" not in result.text


@pytest.mark.parametrize("stage", ["architect", "controller"])
@pytest.mark.parametrize("wrong_identity", [True, False])
def test_zerogpu_rejects_untrusted_identity_or_transport_failure(
    client, monkeypatch, zerogpu_transport, stage, wrong_identity
):
    configure_zerogpu(monkeypatch)

    def rejected(*_args, **_kwargs):
        if not wrong_identity:
            raise ValueError("fixture-provider-details-must-stay-private")
        return json.load(answer({"proposals": [PROJECT]}, "irregular-model-identity"))

    monkeypatch.setattr(zerogpu_transport, "complete_chat", rejected)
    result = (
        propose(client) if stage == "architect" else client.post("/api/generate", json={"task_id": "test_ht1_002"})
    )
    assert result.status_code == 503
    assert "ZeroGPU" in result.json()["detail"]
    assert (
        "irregular-model-identity" not in result.text
        and "fixture-provider-details-must-stay-private" not in result.text
    )
    health = client.get("/api/health").json()
    assert health["planner_observed_model"] is None
    assert health["controller_observed_model"] is None


def configure_llamacpp(monkeypatch):
    monkeypatch.setenv("ARCHITECT_LLAMACPP_URL", "https://atlas.example.invalid/v1")
    monkeypatch.setenv("CONTROLLER_LLAMACPP_URL", "https://atlas.example.invalid/v1")
    monkeypatch.setenv("PIGUARD_LLAMACPP_KEY", "fixture-llamacpp-key")


def test_llamacpp_roles_preserve_native_tool_evidence_and_label_quantized_weights(client, monkeypatch):
    configure_private(monkeypatch)
    configure_zerogpu(monkeypatch)
    configure_llamacpp(monkeypatch)
    calls = []

    class LocalGateway:
        def open(self, req, timeout):
            assert req.full_url == "https://atlas.example.invalid/v1/chat/completions"
            assert req.get_header("Authorization") == "Bearer fixture-llamacpp-key"
            assert timeout >= 120
            body = json.loads(req.data)
            assert body["max_tokens"] == 4096
            assert "stop_token_ids" not in body
            calls.append(body["model"])
            if body["model"] == ARCHITECT_ID:
                assert body["tool_choice"] == "auto"
                assert body["tools"][0]["function"]["name"] == "validate_hardware_design"
                if calls == [ARCHITECT_ID]:
                    return response(
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "native-check",
                                    "type": "function",
                                    "function": {
                                        "name": "validate_hardware_design",
                                        "arguments": json.dumps({"devices": [LED]}),
                                    },
                                }
                            ],
                        },
                        ARCHITECT_ID,
                    )
                assert json.loads(body["messages"][-1]["content"])["valid"] is True
                return answer({"feasibility": "feasible", "proposals": [PROJECT]})
            assert body["model"] == CONTROLLER_ID
            assert (
                json.loads(body["messages"][1]["content"].split("Pinout specification:\n", 1)[1])["pinout_spec"]
                == pinout
            )
            return response({"content": starter_code}, CONTROLLER_ID)

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_args: LocalGateway())
    monkeypatch.setattr(
        studio.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("hosted fallback called")
    )
    health = client.get("/api/health").json()
    assert health["architect_live"] is True and health["controller_live"] is True
    assert (health["planner_backend"], health["controller_backend"]) == ("architect_llamacpp", "controller_llamacpp")
    assert health["planner_weight_format"] == health["controller_weight_format"] == "quantized"

    plan = propose(client)
    assert plan.status_code == 200
    receipt = plan.json()
    assert receipt["planner_backend"] == "architect_llamacpp+verifier_tool"
    assert receipt["planner_model"] == ARCHITECT_ID
    assert receipt["planner_weight_format"] == "quantized"
    assert receipt["native_verifier_calls"] == 1
    selected = receipt["feasible"][0]
    task_id, revision, pinout = selected["task_id"], selected["pinout_revision"], selected["pinout_spec"]
    starter_code = client.get(f"/api/studio/project/{task_id}").json()["starter_code"]

    generated = client.post("/api/generate", json={"task_id": task_id, "pinout_revision": revision})
    assert generated.status_code == 200
    result = generated.json()
    assert (result["provider"], result["model"], result["weight_format"]) == (
        "controller_llamacpp",
        CONTROLLER_ID,
        "quantized",
    )
    assert result["pinout_revision"] == result["simulation"]["pinout_revision"] == revision
    assert result["simulation"]["solved"] is True
    assert calls == [ARCHITECT_ID, ARCHITECT_ID, CONTROLLER_ID]
    health = client.get("/api/health").json()
    assert (health["planner_observed_model"], health["controller_observed_model"]) == (ARCHITECT_ID, CONTROLLER_ID)
    assert "fixture-llamacpp-key" not in plan.text + generated.text + json.dumps(health)
    assert "atlas.example.invalid" not in plan.text + generated.text + json.dumps(health)


@pytest.mark.parametrize(
    "env,value",
    [
        ("PIGUARD_LLAMACPP_KEY", ""),
        ("ARCHITECT_LLAMACPP_URL", ""),
        ("ARCHITECT_LLAMACPP_URL", "http://atlas.example.invalid/v1"),
        ("ARCHITECT_LLAMACPP_URL", "https://atlas.example.invalid/v1?unexpected=private-config"),
        ("ARCHITECT_LLAMACPP_MODEL_ID", CONTROLLER_ID),
    ],
)
def test_unready_llamacpp_mode_does_not_dispatch_inference_or_activate_paid_fallbacks(client, monkeypatch, env, value):
    configure_private(monkeypatch)
    configure_llamacpp(monkeypatch)
    monkeypatch.setenv(env, value)

    def forbidden(*_args, **_kwargs):
        pytest.fail("unready configuration made a provider call")

    monkeypatch.setattr(studio.urllib.request, "build_opener", forbidden)
    monkeypatch.setattr(studio.urllib.request, "urlopen", forbidden)

    health = client.get("/api/health").json()
    assert health["architect_live"] is False
    assert health["planner_llm_live"] is False
    result = propose(client)
    assert result.status_code == 503
    assert "llama.cpp" in result.json()["detail"]
    assert "private-config" not in result.text
    for provider in ("modal", "nebius"):
        result = client.post("/api/generate", json={"task_id": "test_ht1_002", "provider": provider})
        assert result.status_code == 503


@pytest.mark.parametrize("failure", ["wrong_model", "redirect", "service_unavailable"])
def test_llamacpp_failure_uses_no_redirect_retry_or_fallback(client, monkeypatch, failure):
    configure_private(monkeypatch)
    configure_llamacpp(monkeypatch)
    monkeypatch.setenv("ARCHITECT_LLAMACPP_MODEL_ID", "atlas-architect-alias")
    seen = []

    class LocalGateway:
        def open(self, req, timeout):
            seen.append(req.full_url)
            assert json.loads(req.data)["model"] == "atlas-architect-alias"
            if failure == "wrong_model":
                return answer({"proposals": [PROJECT]}, CONTROLLER_ID)
            status = 302 if failure == "redirect" else 503
            raise urllib.error.HTTPError(req.full_url, status, "private upstream detail", {}, None)

    def opener(*handlers):
        redirect = next(handler for handler in handlers if isinstance(handler, urllib.request.HTTPRedirectHandler))
        assert redirect.redirect_request(None, None, 302, "", {}, "https://unrelated.example.invalid") is None
        return LocalGateway()

    monkeypatch.setattr(studio.urllib.request, "build_opener", opener)
    monkeypatch.setattr(
        studio.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("hosted fallback called")
    )
    result = propose(client)
    assert result.status_code == 503
    assert result.headers.get("X-PiGuard-Error") is None
    assert "llama.cpp" in result.json()["detail"]
    assert "private upstream detail" not in result.text
    assert seen == ["https://atlas.example.invalid/v1/chat/completions"]
    assert client.get("/api/health").json()["planner_observed_model"] is None


def length_completion(message, prompt_tokens=3000, model=ARCHITECT_ID):
    return io.BytesIO(
        json.dumps(
            {
                "model": model,
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 4096},
                "choices": [{"index": 0, "finish_reason": "length", "message": message}],
            }
        ).encode()
    )


def test_llamacpp_architect_retries_truncation_from_the_last_verified_history(client, monkeypatch):
    configure_llamacpp(monkeypatch)
    requests = []

    class LocalGateway:
        def open(self, req, timeout):
            body = json.loads(req.data)
            requests.append(body)
            if len(requests) == 1:
                return response(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "verified-call",
                                "type": "function",
                                "function": {
                                    "name": "validate_hardware_design",
                                    "arguments": json.dumps({"devices": [LED]}),
                                },
                            }
                        ],
                    },
                    ARCHITECT_ID,
                )
            if len(requests) == 2:
                return length_completion(
                    {
                        "role": "assistant",
                        "content": "<|channel|>PARTIAL-EVIDENCE",
                        "tool_calls": [
                            {
                                "id": "incomplete-call",
                                "type": "function",
                                "function": {
                                    "name": "validate_hardware_design",
                                    "arguments": json.dumps({"devices": [LED]}),
                                },
                            }
                        ],
                    }
                )
            return answer({"feasibility": "feasible", "proposals": [PROJECT]})

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_args: LocalGateway())
    result = propose(client)
    assert result.status_code == 200
    assert len(requests) == 3
    assert requests[1]["messages"][-2]["tool_calls"][0]["id"] == "verified-call"
    assert requests[1]["messages"][-1]["tool_call_id"] == "verified-call"
    assert json.loads(requests[1]["messages"][-1]["content"])["valid"] is True
    assert requests[2] == {**requests[1], "max_tokens": 6144, "reasoning_effort": "low"}
    assert "PARTIAL-EVIDENCE" not in json.dumps(requests[2]) + result.text
    data = result.json()
    assert data["native_verifier_calls"] == 1
    assert data["verifier_calls"] == 2


@pytest.mark.parametrize("prompt_tokens,extra_budget", [(3000, 6144), (11200, 4928), (12032, None), (None, None)])
def test_llamacpp_truncation_retry_is_bounded_by_prompt_usage_and_remains_actionable(
    client,
    monkeypatch,
    prompt_tokens,
    extra_budget,
):
    configure_llamacpp(monkeypatch)
    requests = []
    before = set(studio._TASK_CACHE)

    class LocalGateway:
        def open(self, req, timeout):
            requests.append(json.loads(req.data))
            return length_completion(
                {
                    "role": "assistant",
                    "content": json.dumps({"feasibility": "feasible", "proposals": [PROJECT]}),
                    "reasoning_content": "PRIVATE-TRUNCATED",
                },
                prompt_tokens,
            )

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_args: LocalGateway())
    result = propose(client)
    assert result.status_code == 503
    assert result.headers["X-PiGuard-Error"] == "architect_output_truncated"
    assert "output limit" in result.json()["detail"].lower()
    assert "shorten" in result.json()["detail"].lower()
    assert "PRIVATE-TRUNCATED" not in result.text
    assert set(studio._TASK_CACHE) == before
    assert [body["max_tokens"] for body in requests] == ([4096] if extra_budget is None else [4096, extra_budget])


def test_truncation_outside_the_llamacpp_architect_does_not_change_previous_behavior(client, monkeypatch):
    configure_private(monkeypatch)
    provider_calls = []

    def provider(req, timeout):
        provider_calls.append(json.loads(req.data))
        return length_completion({"content": json.dumps({"feasibility": "feasible", "proposals": [PROJECT]})})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    planned = propose(client)
    assert planned.status_code == 200
    assert len(provider_calls) == 1
    assert provider_calls[0]["max_tokens"] == 4096

    configure_llamacpp(monkeypatch)
    controller_calls = []

    class LocalGateway:
        def open(self, req, timeout):
            controller_calls.append(json.loads(req.data))
            return length_completion(
                {"content": "def run_controller(board, duration_s):\n    pass"}, model=CONTROLLER_ID
            )

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_args: LocalGateway())
    generated = client.post("/api/generate", json={"task_id": "test_ht1_002"})
    assert generated.status_code == 200
    assert len(controller_calls) == 1
    assert "reasoning_effort" not in controller_calls[0]


def test_llamacpp_architect_allows_one_recovery_even_across_multiple_turns(client, monkeypatch):
    configure_llamacpp(monkeypatch)
    calls = []

    class LocalGateway:
        def open(self, req, timeout):
            request = json.loads(req.data)
            calls.append(request["max_tokens"])
            if len(calls) == 2:
                return response(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "verified-recovery",
                                "type": "function",
                                "function": {
                                    "name": "validate_hardware_design",
                                    "arguments": json.dumps({"devices": [LED]}),
                                },
                            }
                        ],
                    },
                    ARCHITECT_ID,
                )
            return length_completion({"role": "assistant", "content": None})

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_args: LocalGateway())
    result = propose(client)
    assert result.status_code == 503
    assert "output limit" in result.json()["detail"].lower()
    assert calls == [4096, 6144, 4096]


def _configure_openai_route(monkeypatch, role, *, fallback=False, model=None, url=None):
    slot = "FALLBACK_OPENAI" if fallback else "OPENAI"
    host = f"{role}-{'backup' if fallback else 'primary'}.example.invalid"
    key = f"fixture-{role}-{slot.lower()}-key"
    model = model or f"test-org/{role}-{'backup' if fallback else 'primary'}"
    endpoint = url or f"https://{host}/proxy/v1"
    for suffix, value in (("URL", endpoint), ("KEY", key), ("MODEL_ID", model)):
        monkeypatch.setenv(f"{role.upper()}_{slot}_{suffix}", value)
    return endpoint, key, model


def _openai_tool_call(model, pin=21, *, task_id=None, name="indicator"):
    args = {"devices": [{**LED, "name": name, "pins": {"pin": pin}}]}
    if task_id is not None:
        args["task_id"] = task_id
    return response(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "native-check",
                    "type": "function",
                    "function": {"name": "validate_hardware_design", "arguments": json.dumps(args)},
                }
            ],
        },
        model,
    )


def _provider_error(req, status):
    return urllib.error.HTTPError(req.full_url, status, "private upstream detail", {}, None)


def _portable_generate(client, **request):
    return client.post("/api/generate", json={"task_id": "test_ht1_002", **request})


def test_portable_architect_restarts_the_verifier_loop_only_on_availability_failure(client, monkeypatch):
    primary = _configure_openai_route(monkeypatch, "architect")
    backup = _configure_openai_route(monkeypatch, "architect", fallback=True)
    configure_private(monkeypatch)
    calls = []

    class Gateway:
        def open(self, req, timeout):
            target = primary if req.full_url.startswith(primary[0]) else backup
            assert req.full_url == f"{target[0]}/chat/completions"
            assert req.get_header("Authorization") == f"Bearer {target[1]}"
            body = json.loads(req.data)
            assert body["model"] == target[2]
            assert "stop_token_ids" not in body and "reasoning_effort" not in body
            assert body["tools"][0]["function"]["name"] == "validate_hardware_design"
            calls.append(body)
            if len(calls) == 1:
                return _openai_tool_call(primary[2], pin=13)
            if len(calls) == 2:
                assert json.loads(body["messages"][-1]["content"])["valid"] is False
                raise _provider_error(req, 503)
            if len(calls) == 3:
                assert body["messages"] == calls[0]["messages"]
                assert studio.VERIFIER_DB.stats()["total_checks"] == 0
                return _openai_tool_call(backup[2])
            assert json.loads(body["messages"][-1]["content"])["valid"] is True
            return answer({"feasibility": "feasible", "proposals": [PROJECT]}, backup[2])

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    monkeypatch.setattr(
        studio.urllib.request, "urlopen", lambda *_, **_kw: pytest.fail("unselected provider made a request")
    )
    initial_health = client.get("/api/health").json()
    assert initial_health["planner_backend"] == "architect_openai"
    assert initial_health["planner_model"] == primary[2]
    assert initial_health["architect_live"] is True
    assert initial_health["planner_fallback_configured"] is True
    assert initial_health["planner_fallback_backend"] == "architect_openai"
    assert initial_health["planner_fallback_model"] == backup[2]
    assert initial_health["planner_fallback_observed_model"] is None

    planned = propose(client)
    assert planned.status_code == 200
    receipt = planned.json()
    assert len(calls) == 4
    assert (receipt["planner_backend"], receipt["planner_model"], receipt["planner_fallback_used"]) == (
        "architect_openai+verifier_tool",
        backup[2],
        True,
    )
    assert receipt["native_verifier_calls"] == 1
    assert receipt["feasible"][0]["pinout_spec"]["devices"][0]["pins"] == {"pin": 21}
    assert receipt["verifier_stats"]["total_failures_recorded"] == 0
    assert not receipt["violations"]
    assert client.get("/api/health").json()["planner_fallback_observed_model"] == backup[2]


def test_portable_controller_failover_preserves_pinout_and_simulates_actual_code(client, monkeypatch):
    primary = _configure_openai_route(monkeypatch, "controller")
    backup = _configure_openai_route(monkeypatch, "controller", fallback=True)
    project = client.get("/api/studio/project/test_ht1_002").json()
    calls = []

    class Gateway:
        def open(self, req, timeout):
            target = primary if not calls else backup
            assert req.full_url == f"{target[0]}/chat/completions"
            assert req.get_header("Authorization") == f"Bearer {target[1]}"
            body = json.loads(req.data)
            calls.append(body)
            assert body["model"] == target[2]
            assert "tools" not in body and "stop_token_ids" not in body
            if len(calls) == 1:
                raise urllib.error.URLError(TimeoutError("private connection information"))
            assert body["messages"] == calls[0]["messages"]
            assert (
                json.loads(body["messages"][1]["content"].split("Pinout specification:\n", 1)[1])["pinout_spec"]
                == project["pinout_spec"]
            )
            return response({"content": project["starter_code"]}, backup[2])

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    monkeypatch.setenv("NEBIUS_API_KEY", "fixture-ambient-provider-key")
    monkeypatch.setattr(
        studio.urllib.request, "urlopen", lambda *_, **_kw: pytest.fail("unselected provider made a request")
    )
    revision = project["pinout_revision"]
    generated = _portable_generate(client, pinout_revision=revision)
    assert generated.status_code == 200
    receipt = generated.json()
    assert len(calls) == 2
    assert (receipt["provider"], receipt["model"], receipt["fallback_used"]) == ("controller_openai", backup[2], True)
    assert receipt["pinout_revision"] == receipt["simulation"]["pinout_revision"] == revision
    assert receipt["code"] == project["starter_code"].strip()
    assert receipt["simulation"]["solved"] is True
    health = client.get("/api/health").json()
    assert health["controller_backend"] == "controller_openai"
    assert health["controller_active_model"] == primary[2]
    assert health["controller_live"] is True
    assert health["controller_fallback_observed_model"] == backup[2]
    assert health["controller_fallback_configured"] is True
    assert health["planner_backend"] is None
    assert "private connection information" not in generated.text
    assert "fixture-controller" not in generated.text + json.dumps(health)


@pytest.mark.parametrize("role", ["architect", "controller"])
@pytest.mark.parametrize(
    "failure",
    [
        401,
        403,
        307,
        "length",
        "content_filter",
        "malformed",
        "wrong_model",
        "double_outage",
        "partial_read",
        "certificate",
    ],
)
def test_portable_provider_uses_only_an_explicit_availability_failover(client, monkeypatch, role, failure):
    primary = _configure_openai_route(monkeypatch, role)
    backup = _configure_openai_route(monkeypatch, role, fallback=True)
    calls = []

    class Gateway:
        def open(self, req, timeout):
            calls.append(req.full_url)
            if isinstance(failure, int):
                raise _provider_error(req, failure)
            if failure == "double_outage":
                raise _provider_error(req, 502)
            if failure == "partial_read":

                class PartialResponse(io.BytesIO):
                    def read(self, size):
                        raise http.client.IncompleteRead(b'{"choices":[')

                return PartialResponse()
            if failure == "certificate":
                raise urllib.error.URLError(ssl.SSLCertVerificationError("fixture certificate detail"))
            if failure == "malformed":
                return io.BytesIO(b"[invalid]")
            message = {"role": "assistant", "content": json.dumps({"feasibility": "feasible", "proposals": [PROJECT]})}
            if failure == "wrong_model":
                return response(message, "a-different-model")
            return io.BytesIO(
                json.dumps(
                    {
                        "model": primary[2],
                        "choices": [{"finish_reason": failure, "message": message}],
                    }
                ).encode()
            )

    def opener(*handlers):
        redirect = next(handler for handler in handlers if isinstance(handler, urllib.request.HTTPRedirectHandler))
        assert redirect.redirect_request(None, None, 307, "", {}, backup[0]) is None
        return Gateway()

    monkeypatch.setattr(studio.urllib.request, "build_opener", opener)
    res = propose(client) if role == "architect" else _portable_generate(client)
    assert res.status_code >= 400
    assert "private upstream detail" not in res.text
    assert calls == [f"{primary[0]}/chat/completions"] + (
        [f"{backup[0]}/chat/completions"] if failure == "double_outage" else []
    )


def test_portable_architect_primary_and_hardware_guards_do_not_reach_backup(client, monkeypatch):
    primary = _configure_openai_route(monkeypatch, "architect", model=ARCHITECT_ID)
    _configure_openai_route(monkeypatch, "architect", fallback=True)
    calls = []

    class Gateway:
        def open(self, req, timeout):
            assert req.full_url == f"{primary[0]}/chat/completions"
            calls.append(req.full_url)
            return answer({"feasibility": "refused_hazard"}, ARCHITECT_ID)

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    refused = propose(client, "Switch a 230V mains heater.")
    assert refused.status_code == 200
    assert refused.json()["planner_backend"] == "safety_policy_refusal"
    assert refused.json()["planner_fallback_used"] is False
    assert not calls
    refused_by_primary = propose(client)
    assert refused_by_primary.status_code == 200
    receipt = refused_by_primary.json()
    assert receipt["feasibility"] == "refused_hazard"
    assert receipt["planner_model"] == ARCHITECT_ID
    assert receipt["planner_fallback_used"] is False
    assert len(calls) == 1


@pytest.mark.parametrize("role", ["architect", "controller"])
@pytest.mark.parametrize(
    "invalid", ["remote_http", "missing_remote_key", "url_credentials", "missing_model", "wrong_role_model"]
)
def test_portable_route_configuration_fails_closed(client, monkeypatch, role, invalid):
    endpoint, _, _ = _configure_openai_route(monkeypatch, role)
    _configure_openai_route(monkeypatch, role, fallback=True)
    prefix = f"{role.upper()}_OPENAI"
    if invalid == "remote_http":
        monkeypatch.setenv(f"{prefix}_URL", endpoint.replace("https:", "http:"))
    elif invalid == "missing_remote_key":
        monkeypatch.delenv(f"{prefix}_KEY")
    elif invalid == "url_credentials":
        monkeypatch.setenv(f"{prefix}_URL", endpoint.replace("https://", "https://fixture-user:fixture-pass@"))
    elif invalid == "missing_model":
        monkeypatch.delenv(f"{prefix}_MODEL_ID")
    else:
        monkeypatch.setenv(f"{prefix}_MODEL_ID", CONTROLLER_ID if role == "architect" else ARCHITECT_ID)
    monkeypatch.setenv("NEBIUS_API_KEY", "fixture-ambient-provider-key")
    for method in ("build_opener", "urlopen"):
        monkeypatch.setattr(
            studio.urllib.request, method, lambda *_, **_kw: pytest.fail("invalid config reached a provider")
        )

    res = propose(client) if role == "architect" else _portable_generate(client)
    assert res.status_code == 503
    assert "fixture-" not in res.text
    health = client.get("/api/health").json()
    assert health["architect_live" if role == "architect" else "controller_live"] is False


def test_portable_refinement_fails_over_once_and_keeps_that_provider_for_the_same_turn(client, monkeypatch):
    primary = _configure_openai_route(monkeypatch, "architect")
    backup = _configure_openai_route(monkeypatch, "architect", fallback=True)
    calls = []
    project = client.get("/api/studio/project/test_ht1_002").json()

    class Gateway:
        def open(self, req, timeout):
            body = json.loads(req.data)
            calls.append((req.full_url, json.loads(body["messages"][1]["content"])))
            if len(calls) == 1:
                raise _provider_error(req, 503)
            if len(calls) == 2:
                return answer({"effective_brief": "Report status with an LED indicator."}, backup[2])
            return answer({"feasibility": "feasible", "proposals": [PROJECT]}, backup[2])

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    request = {
        "prompt": "Switch to an LED.",
        "available_parts": ["led"],
        "context": {
            "turn_id": "test-turn",
            "effective_brief": "Make a desk status display.",
            "task_id": "test_ht1_002",
            "pinout_revision": "stale",
        },
    }
    assert client.post("/api/studio/propose", json=request).status_code == 409
    assert not calls
    request["context"]["pinout_revision"] = project["pinout_revision"]
    plan = client.post("/api/studio/propose", json=request)
    assert plan.status_code == 200
    assert plan.json()["planner_fallback_used"] is True
    assert [endpoint for endpoint, _ in calls] == [f"{p[0]}/chat/completions" for p in (primary, backup, backup)]
    assert calls[0][1] == calls[1][1]
    assert calls[1][1]["selected_proposal"]["task_id"] == "test_ht1_002"
    assert calls[2][1]["user_goal"] == plan.json()["effective_brief"]


def test_portable_controller_loopback_allows_no_key_and_never_uses_backup_on_stale_pinout(client, monkeypatch):
    primary = _configure_openai_route(
        monkeypatch,
        "controller",
        model=CONTROLLER_ID,
        url="http://127.0.0.1:8123/relay/chat/completions",
    )
    _configure_openai_route(monkeypatch, "controller", fallback=True)
    monkeypatch.delenv("CONTROLLER_OPENAI_KEY")
    calls = []
    project = client.get("/api/studio/project/test_ht1_002").json()

    class Gateway:
        def open(self, req, timeout):
            calls.append(req.full_url)
            assert req.full_url == primary[0]
            assert req.get_header("Authorization") is None
            return response({"content": project["starter_code"]}, CONTROLLER_ID)

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    assert _portable_generate(client, pinout_revision="stale").status_code == 409
    assert not calls
    res = _portable_generate(client, pinout_revision=project["pinout_revision"])
    assert res.status_code == 200
    assert res.json()["fallback_used"] is False
    assert res.json()["model"] == CONTROLLER_ID
    assert calls == [primary[0]]


def test_portable_controller_rejects_an_actual_cross_provider_redirect(client, monkeypatch):
    requests = []

    class RedirectTarget(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, self.headers.get("Authorization")))
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(307)
            self.send_header("Location", f"http://localhost:{self.server.server_port}/wrong-provider")
            self.end_headers()

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), RedirectTarget) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            primary = _configure_openai_route(
                monkeypatch,
                "controller",
                url=f"http://127.0.0.1:{server.server_port}/v1",
            )
            _configure_openai_route(
                monkeypatch,
                "controller",
                fallback=True,
                url=f"http://127.0.0.1:{server.server_port}/backup",
            )
            result = _portable_generate(client)
            assert result.status_code == 503
            assert requests == [("/v1/chat/completions", f"Bearer {primary[1]}")]
        finally:
            server.shutdown()
            worker.join(timeout=3)


def test_legacy_transport_never_forwards_authentication_on_redirect(client, monkeypatch):
    configure_private(monkeypatch)
    expected_endpoint = "https://architect.example.invalid/v1/chat/completions"

    def provider(req, timeout):
        assert req.full_url == expected_endpoint
        assert req.get_header("Authorization") == "Bearer fixture-architect-key"
        redirect = urllib.request.HTTPRedirectHandler().redirect_request(
            req,
            None,
            302,
            "Found",
            {},
            "https://different-provider.example.invalid/completion",
        )
        assert redirect.get_header("Authorization") is None
        return answer({"feasibility": "feasible", "proposals": [PROJECT]})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    assert propose(client).status_code == 200


@pytest.mark.parametrize("role", ["architect", "controller"])
def test_legacy_vllm_primary_can_use_an_explicit_portable_backup(client, monkeypatch, role):
    configure_private(monkeypatch)
    backup = _configure_openai_route(monkeypatch, role, fallback=True)
    project = client.get("/api/studio/project/test_ht1_002").json()
    calls = []

    class Gateway:
        def open(self, req, timeout):
            body = json.loads(req.data)
            calls.append(req.full_url)
            if len(calls) == 1:
                assert req.full_url == f"https://{role}.example.invalid/v1/chat/completions"
                assert body["stop_token_ids"] == [200012]
                raise _provider_error(req, 503)
            assert req.full_url == f"{backup[0]}/chat/completions"
            assert req.get_header("Authorization") == f"Bearer {backup[1]}"
            assert "stop_token_ids" not in body
            if role == "architect":
                return answer({"feasibility": "feasible", "proposals": [PROJECT]}, backup[2])
            return response({"content": project["starter_code"]}, backup[2])

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    result = propose(client) if role == "architect" else _portable_generate(client)
    assert result.status_code == 200
    body = result.json()
    assert len(calls) == 2
    receipt = body["serving_receipt"]
    assert receipt["role"] == role and receipt["provider"] == f"{role}_openai"
    assert receipt["fallback_used"] is True
    assert receipt["configured_primary_model"] == (ARCHITECT_ID if role == "architect" else CONTROLLER_ID)
    assert receipt["configured_model"] == receipt["provider_reported_model"] == backup[2]
    assert receipt["worker_attestation"] is None
    assert "example.invalid" not in json.dumps(receipt)
    if role == "architect":
        assert body["planner_fallback_used"] is True
        assert body["planner_backend"] == "architect_openai+verifier_tool"
        assert body["planner_model"] == backup[2]
    else:
        assert body["fallback_used"] is True
        assert body["provider"] == "controller_openai"
        assert body["model"] == backup[2]


def test_portable_architect_deterministic_refusal_after_refinement_has_no_design_provider(client, monkeypatch):
    primary = _configure_openai_route(monkeypatch, "architect")
    backup = _configure_openai_route(monkeypatch, "architect", fallback=True)
    calls = []

    class Gateway:
        def open(self, req, timeout):
            calls.append(req.full_url)
            if len(calls) == 1:
                raise _provider_error(req, 503)
            return answer({"effective_brief": "Switch a 230V mains heater."}, backup[2])

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    result = client.post(
        "/api/studio/propose",
        json={
            "prompt": "Switch it on.",
            "available_parts": ["led"],
            "context": {"turn_id": "test-turn", "effective_brief": "Control the display manually."},
        },
    )
    assert result.status_code == 200
    assert calls == [f"{target[0]}/chat/completions" for target in (primary, backup)]
    receipt = result.json()
    assert receipt["planner_model"] is None
    assert receipt["planner_backend"] == "safety_policy_refusal"
    assert receipt["planner_fallback_used"] is False


def test_portable_architect_and_explicit_legacy_controller_keep_independent_routes(client, monkeypatch):
    primary = _configure_openai_route(monkeypatch, "architect", model=ARCHITECT_ID)
    monkeypatch.setenv("MODAL_VLLM_URL", "https://legacy.example.invalid/v1")
    monkeypatch.setenv("MODAL_VLLM_KEY", "fixture-legacy-key")
    monkeypatch.setenv("NEBIUS_API_KEY", "fixture-unselected-key")
    project = client.get("/api/studio/project/test_ht1_002").json()

    class Gateway:
        def open(self, req, timeout):
            assert req.full_url == f"{primary[0]}/chat/completions"
            assert req.get_header("Authorization") == f"Bearer {primary[1]}"
            return answer({"feasibility": "feasible", "proposals": [PROJECT]}, ARCHITECT_ID)

    def legacy(req, timeout):
        assert req.full_url == "https://legacy.example.invalid/v1/chat/completions"
        assert req.get_header("Authorization") == "Bearer fixture-legacy-key"
        return response({"content": project["starter_code"]}, CONTROLLER_ID)

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    monkeypatch.setattr(studio.urllib.request, "urlopen", legacy)
    plan = propose(client)
    assert plan.status_code == 200
    assert plan.json()["planner_backend"] == "architect_openai+verifier_tool"
    assert plan.json()["planner_fallback_used"] is False
    generated = _portable_generate(client, provider="modal")
    assert generated.status_code == 200
    assert generated.json()["provider"] == "modal_controller_20b"
    assert generated.json()["fallback_used"] is False


@pytest.mark.parametrize("route", ["portable", "vllm"])
def test_architect_final_explicitly_reuses_normalized_devices_from_the_successful_tool_receipt(
    client, monkeypatch, route
):
    if route == "portable":
        _configure_openai_route(monkeypatch, "architect", model=ARCHITECT_ID)
    else:
        configure_private(monkeypatch)
    custom_reference = "desk_indicator_approved"
    calls = []

    def serve(req, timeout):
        body = json.loads(req.data)
        calls.append(body)
        if len(calls) == 1:
            return _openai_tool_call(ARCHITECT_ID, 13, task_id=custom_reference)
        last_receipt = json.loads(body["messages"][-1]["content"])
        assert last_receipt["task_id"] == custom_reference
        if len(calls) == 2:
            assert last_receipt["valid"] is False
            return _openai_tool_call(ARCHITECT_ID, "21", task_id=custom_reference)
        assert last_receipt["valid"] is True
        return answer(
            {
                "feasibility": "feasible",
                "proposals": [{"task_id": custom_reference, "rationale": "An LED reports status."}],
                "recommended_proposal_id": custom_reference,
            }
        )

    class Gateway:
        open = staticmethod(serve)

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    monkeypatch.setattr(studio.urllib.request, "urlopen", serve)
    planned = propose(client)
    assert planned.status_code == 200
    result = planned.json()
    assert result["feasibility"] == "feasible"
    assert result["native_verifier_calls"] == 2
    assert result["verifier_calls"] >= 3
    selected = next(item for item in result["feasible"] if item["task_id"] == result["recommended_task_id"])
    assert selected["task_id"].startswith("custom_")
    assert selected["proposal_key"] == custom_reference
    assert selected["pinout_spec"]["devices"][0]["pins"] == {"pin": 21}
    assert selected["verifier_checked"] and selected["verifier_receipt"]["native_model_check_matches"]
    project = client.get(f"/api/studio/project/{selected['task_id']}").json()
    assert project["pinout_revision"] == selected["pinout_revision"]


@pytest.mark.parametrize(
    "case", ["no_reference", "failed", "unknown", "ambiguous", "rank_only", "hazard_copy", "abandoned"]
)
def test_architect_never_materializes_an_ineligible_tool_receipt(client, monkeypatch, case):
    primary = _configure_openai_route(monkeypatch, "architect")
    backup = _configure_openai_route(monkeypatch, "architect", fallback=True)
    reference = "custom_indicator_attempt"
    calls = []
    original_tasks = set(studio._TASK_CACHE)

    class Gateway:
        def open(self, req, timeout):
            body = json.loads(req.data)
            calls.append(body)
            if len(calls) == 1:
                return _openai_tool_call(primary[2], 13 if case == "failed" else 21, task_id=reference)
            if len(calls) == 2 and case == "ambiguous":
                return _openai_tool_call(primary[2], 22, task_id=reference)
            if len(calls) == 2 and case == "abandoned":
                raise _provider_error(req, 503)
            proposal = {"task_id": "custom_other" if case == "unknown" else reference}
            if case == "hazard_copy":
                proposal["rationale"] = "Switch a 230V mains heater."
            final = {
                "feasibility": "feasible",
                "proposals": [] if case in {"no_reference", "rank_only"} else [proposal],
            }
            if case == "rank_only":
                final["ranked_task_ids"] = [reference]
            return answer(final, backup[2] if case == "abandoned" else primary[2])

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    result = propose(client)
    assert result.status_code == 200
    assert result.json()["feasibility"] == "no_feasible_match"
    assert result.json()["feasible"] == []
    assert result.json()["recommended_task_id"] is None
    assert set(studio._TASK_CACHE) == original_tasks
    if case == "abandoned":
        assert result.json()["native_verifier_calls"] == 0
        assert result.json()["planner_fallback_used"] is True


def test_architect_prior_request_tool_receipt_is_not_a_reference_for_current_request(client, monkeypatch):
    primary = _configure_openai_route(monkeypatch, "architect")
    reference = "custom_prior_indicator"
    calls = 0

    class Gateway:
        def open(self, req, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                return _openai_tool_call(primary[2], task_id=reference)
            return answer(
                {
                    "feasibility": "feasible",
                    "proposals": [] if calls == 2 else [{"task_id": reference}],
                },
                primary[2],
            )

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    assert propose(client).json()["feasible"] == []
    assert propose(client).json()["feasible"] == []


@pytest.mark.parametrize(
    "requested,expected",
    [
        ({"include_mcp": False, "prompt": "Make the LED indicator with agent tools."}, False),
        ({"prompt": "Make the LED indicator without agent tools."}, False),
        ({"include_mcp": True, "prompt": "Make the LED indicator without agent tools."}, False),
        ({"prompt": "Make the LED indicator with agent tools."}, True),
    ],
)
def test_explicit_agent_tool_preference_controls_all_proposal_exposure(client, monkeypatch, requested, expected):
    configure_private(monkeypatch)

    def provider(req, timeout):
        body = json.loads(req.data)
        design_request = json.loads(body["messages"][1]["content"])
        assert design_request["agent_tools_requested"] is expected
        return answer({"feasibility": "feasible", "proposals": [PROJECT]})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    payload = client.post("/api/studio/propose", json={"available_parts": ["led"], **requested}).json()
    assert payload["mcp_enabled"] is expected
    assert bool(payload["feasible"][0].get("mcp_manifest")) is expected


def test_bike_parking_alert_corrects_the_first_invalid_attempt_and_keeps_brief(client, monkeypatch):
    configure_private(monkeypatch)
    brief = (
        "Help me judge distance when I back my bike into a tight garage spot — beep faster as I get closer "
        "and light an LED when I am very close to the wall."
    )
    devices = [
        {"device_type": "hcsr04", "name": "wall_sensor", "pins": {"trigger": 14, "echo": 20}},
        {"device_type": "led", "name": "close_led", "pins": {"pin": 24}},
        {"device_type": "buzzer", "name": "parking_beep", "pins": {"pin": 26}},
    ]
    extra = {"device_type": "button", "name": "stop_button", "pins": {"pin": 19}}
    calls = []

    def provider(req, timeout):
        body = json.loads(req.data)
        calls.append(body)
        assert json.loads(body["messages"][1]["content"])["user_goal"] == brief
        if len(calls) == 1:
            return answer({"feasibility": "feasible", "proposals": [{**PROJECT, "devices": [*devices, extra]}]})
        assert "UNAVAILABLE_PART" in str(body["messages"][-1])
        return answer({"feasibility": "feasible", "proposals": [{**PROJECT, "devices": devices}]})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    result = client.post(
        "/api/studio/propose",
        json={
            "prompt": brief,
            "available_parts": ["hcsr04", "buzzer", "led"],
        },
    ).json()
    assert result["feasibility"] == "feasible"
    assert [attempt["valid"] for attempt in result["verification_attempts"]] == [False, True]
    proposal = result["feasible"][0]
    assert proposal["verifier_receipt"]["pinout_revision"] == proposal["pinout_revision"]
    assert proposal["required_parts"] == ["buzzer", "hcsr04", "led"]
    detail = client.get(f"/api/studio/project/{proposal['task_id']}").json()
    assert brief in detail["prompt"]
    assert {d["name"] for d in detail["pinout_spec"]["devices"]} == {"wall_sensor", "close_led", "parking_beep"}


def test_second_console_display_conflict_changes_the_address_with_an_explicit_adaptation(client, monkeypatch):
    configure_private(monkeypatch)
    devices = [
        {"device_type": "dht11", "name": "air_climate", "pins": {"pin": 20}},
        {"device_type": "lcd1602", "name": "new_plant_display", "pins": {}, "address": 0x3F},
    ]

    def provider(req, timeout):
        proposed = [devices[0], {**devices[1], "address": 0x27, "shared_with": "console.lcd"}]
        return answer({"feasibility": "feasible", "proposals": [{**PROJECT, "devices": proposed}]})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    data = client.post(
        "/api/studio/propose",
        json={
            "available_parts": ["dht11", "lcd1602"],
            "lcd_address_options": [0x27, 0x3F],
            "prompt": "Add a second I2C display at address 0x27 to my plant station so I can show temperature and humidity on the new screen at the same time as the console screen.",
        },
    ).json()
    assert data["feasibility"] == "partial_adaptation"
    assert not data["exact_match"]
    (proposal,) = data["feasible"]
    (display,) = [
        item
        for item in proposal["pinout_spec"]["devices"]
        if item["device_type"] == "lcd1602" and item.get("shared_with") != "console.lcd"
    ]
    assert display["address"] == 0x3F and display["i2c_bus"] == 1
    check = next(item for item in proposal["requirement_checks"] if item["device_type"] == "lcd1602")
    assert check["status"] == "changed" and check["bindings"] == ["console_display", "new_plant_display"]


def test_model_check_of_led_alone_does_not_match_final_led_and_buzzer(client, monkeypatch):
    configure_private(monkeypatch)
    calls = []
    devices = [LED, {"device_type": "buzzer", "name": "alarm", "pins": {"pin": 20}}]

    def provider(req, timeout):
        body = json.loads(req.data)
        calls.append(body)
        if len(calls) == 1:
            return _openai_tool_call(ARCHITECT_ID, 21)
        return answer({"feasibility": "feasible", "proposals": [{**PROJECT, "devices": devices}]})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    data = client.post(
        "/api/studio/propose",
        json={
            "available_parts": ["led", "buzzer"],
            "prompt": "Make an LED status indicator.",
        },
    ).json()
    assert data["native_verifier_calls"] == 1 and data["server_verifier_calls"] == 1
    assert not data["feasible"][0]["verifier_receipt"]["native_model_check_matches"]
    assert len({attempt["design_revision"] for attempt in data["verification_attempts"]}) == 2


def test_camera_inventory_refusal_names_missing_capability_without_calling_model(client, monkeypatch):
    configure_private(monkeypatch)

    def provider(req, timeout):
        pytest.fail("The inventory guard should run before reaching the Architect")

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    outcome = client.post(
        "/api/studio/propose",
        json={
            "available_parts": [part["id"] for part in studio.FREENOVE_CATALOG],
            "prompt": "Show greenhouse temperature and humidity on a display and take a camera photo every hour.",
        },
    ).json()
    assert outcome["feasibility"] == "infeasible" and "camera" in outcome["assistant_reply"].lower()
    assert outcome["refusal_source"] == "studio_inventory_check" and not outcome["feasible"]


def test_latest_raw_edit_overrules_a_conflicting_rewritten_hardware_brief(client, monkeypatch):
    configure_private(monkeypatch)
    calls = []
    old = "Make an LED and buzzer alert."
    edit = "Remove the buzzer. Keep the LED on GPIO 21."

    def provider(req, timeout):
        body = json.loads(req.data)
        calls.append(body)
        if len(calls) == 1:
            return answer({"effective_brief": old})
        design_input = json.loads(body["messages"][1]["content"])
        assert design_input["latest_user_edit"] == edit
        assert design_input["requirements"]["excluded"] == ["buzzer"]
        (item,) = design_input["requirements"]["required"]
        assert item["device_type"] == "led" and item["gpio_choices"] == [21]
        return answer({"feasibility": "feasible", "proposals": [PROJECT]})

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    outcome = client.post(
        "/api/studio/propose",
        json={
            "available_parts": ["led", "buzzer"],
            "prompt": edit,
            "context": {"turn_id": "revision-fixture", "effective_brief": old},
        },
    ).json()
    project = client.get(f"/api/studio/project/{outcome['feasible'][0]['task_id']}").json()
    assert edit in project["prompt"] and project["pinout_spec"]["project_brief"]["latest_user_edit"] == edit


@pytest.mark.parametrize("role", ["architect", "controller"])
def test_primary_and_backup_unavailable_uses_offline_paths_without_inference_receipts(client, monkeypatch, role):
    _configure_openai_route(monkeypatch, role)
    _configure_openai_route(monkeypatch, role, fallback=True)
    attempted = []

    class Gateway:
        def open(self, request, timeout):
            attempted.append(request.host)
            raise _provider_error(request, 503)

    monkeypatch.setattr(studio.urllib.request, "build_opener", lambda *_: Gateway())
    response = propose(client) if role == "architect" else _portable_generate(client)
    assert response.status_code == 503
    assert "serving_receipt" not in response.json()
    assert len(attempted) == 2
    archived = client.get("/api/studio/project/test_ht1_002")
    assert archived.status_code == 200 and "serving_receipt" not in archived.json()
    manual = client.post("/api/studio/diy/validate", json={"available_parts": ["led"], "devices": [LED]})
    assert manual.status_code == 200 and manual.json()["valid"]
    assert "serving_receipt" not in manual.json()


def test_provider_fingerprint_is_reported_without_claiming_weight_attestation(client, monkeypatch):
    configure_private(monkeypatch)
    fake = {
        "model": ARCHITECT_ID,
        "system_fingerprint": "fp_0123456789",
        "worker_attestation": {
            "build": "arbitrary private marker",
            "weight_sha256": "a" * 64,
        },
        "choices": [{"message": {"content": json.dumps({"feasibility": "feasible", "proposals": [PROJECT]})}}],
    }
    monkeypatch.setattr(studio, "_post_llm_chat", lambda *_: fake)
    receipt = propose(client).json()["serving_receipt"]
    assert receipt["provider_reported_build"] == "fp_0123456789"
    assert receipt["worker_attestation"] is None and receipt["fallback_used"] is False
    assert "private marker" not in json.dumps(receipt)
    fake["system_fingerprint"] = "https://example.invalid/private"
    assert propose(client).json()["serving_receipt"]["provider_reported_build"] is None


def test_reserved_gpio_rebind_keeps_the_goal_and_refuses_an_exact_match_claim(client, monkeypatch):
    configure_private(monkeypatch)
    goal = "Use one LED wired to GPIO 5 for status."
    monkeypatch.setattr(
        studio.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: answer(
            {
                "feasibility": "feasible",
                "exact_match": True,
                "proposals": [PROJECT],
            }
        ),
    )
    response = propose(client, goal).json()
    assert response["feasibility"] == "partial_adaptation" and not response["exact_match"]
    (option,) = response["feasible"]
    (check,) = option["requirement_checks"]
    assert check["status"] == "changed" and "BCM 5" in check["detail"] and "BCM 21" in check["detail"]
    project = client.get(f"/api/studio/project/{option['task_id']}").json()
    assert goal in project["prompt"]


def test_external_powered_actuator_is_not_a_kit_only_design(client, monkeypatch):
    configure_private(monkeypatch)

    def provider(req, timeout):
        pytest.fail("The inventory guard should run before reaching the Architect")

    monkeypatch.setattr(studio.urllib.request, "urlopen", provider)
    outcome = client.post(
        "/api/studio/propose",
        json={
            "available_parts": ["mfrc522", "led", "buzzer"],
            "prompt": "For a classroom bench demo, detect an RFID card and briefly actuate a 12-volt solenoid.",
        },
    ).json()
    assert outcome["feasibility"] == "infeasible" and outcome["refusal_source"] == "studio_inventory_check"
    assert not outcome["feasible"] and outcome["native_verifier_calls"] == 0


TWO_DISPLAY_BRIEF = (
    "Add a second I2C display at address 0x27 to my plant station so I can show air temperature and humidity "
    "on the new screen at the same time as the console screen — wire it onto the same I2C pins."
)


def test_latest_explicit_project_address_and_bus_replace_stale_constraints():
    requirements = studio.describe_requirements(
        TWO_DISPLAY_BRIEF + " The second display is fixed at 0x27 on I2C bus 0.",
        ["dht11", "lcd1602"],
        latest_edit="Move the second display to address 0x3f on I2C bus 1 instead of I2C bus 0.",
        lcd_address_options=[0x27, 0x3F],
    )
    assert requirements["requested_i2c_buses"] == [1]
    assert requirements["lcd_address_fixed"] is False
    assert studio.independent_lcd_addresses(requirements) == (0x3F,)


def test_fixed_console_address_allows_distinct_project_display():
    requirements = studio.describe_requirements(
        TWO_DISPLAY_BRIEF + " The console display must stay at address 0x27.",
        ["dht11", "lcd1602"],
        lcd_address_options=[0x27, 0x3F],
    )
    assert requirements["lcd_address_fixed"] is False
    assert studio.independent_lcd_addresses(requirements) == (0x3F,)


def test_studio_allocation_does_not_inherit_the_models_exact_match_claim(client, monkeypatch):
    configure_private(monkeypatch)
    project_address = 0x3F
    prop = {
        "proposal_id": "invalid_display",
        "devices": [
            {"device_type": "dht11", "name": "climate_sensor", "pins": {"pin": 20}},
            {"device_type": "lcd1602", "name": "plant_screen", "pins": {}, "address": project_address},
        ],
    }
    monkeypatch.setattr(
        studio,
        "_post_llm_chat",
        lambda *_: {
            "model": ARCHITECT_ID,
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "feasibility": "feasible",
                                "exact_match": True,
                                "proposals": [prop],
                            }
                        )
                    }
                }
            ],
        },
    )
    response = client.post(
        "/api/studio/propose",
        json={
            "prompt": TWO_DISPLAY_BRIEF.replace("address 0x27", "address 0x3F"),
            "available_parts": ["dht11", "lcd1602"],
            "lcd_address_options": [project_address],
        },
    )
    assert response.status_code == 200
    data = response.json()
    (proposal,) = data["feasible"]
    assert proposal["proposal_origin"] == "studio_i2c_allocation"
    assert not data["exact_match"] and not proposal["exact_match"]


@pytest.mark.parametrize(
    "address_options,project_address,compatibility",
    [
        (None, 0x26, "confirmation_needed"),
        ([0x27, 0x3F], 0x3F, "declared"),
    ],
)
def test_studio_recovers_an_independent_display_from_an_unusable_model_proposal(
    client,
    monkeypatch,
    address_options,
    project_address,
    compatibility,
):
    configure_private(monkeypatch)
    observed = []
    model_draft = [
        {"device_type": "dht11", "name": "climate_sensor", "pins": {"pin": 20}},
        {"device_type": "lcd1602", "name": "console_screen", "pins": {}, "address": 0x27},
        {"device_type": "lcd1602", "name": "plant_screen", "pins": {}, "address": 0x27},
    ]

    def reply(config, body):
        if config["backend"] == "controller_vllm":
            handoff = body["messages"][1]["content"]
            observed.append(json.loads(handoff.split("Pinout specification:\n", 1)[1])["pinout_spec"])
            assert TWO_DISPLAY_BRIEF in handoff
            assert 'independent project LCD "plant_screen"' in handoff
            assert 'Preserve the existing feedback console LCD "console_screen"' in handoff
            assert "17" not in handoff.split("Observable behavior:\n", 1)[1].split("\n\nPinout", 1)[0]
            console_action = (
                '        board.lcd("console_screen").write_line(0, f"T {temperature:.0f} C")\n'
                if address_options is None
                else ""
            )
            code = (
                "def run_controller(board, duration_s):\n"
                '    air = board.dht11("climate_sensor")\n'
                '    screen = board.lcd("plant_screen")\n'
                "    while board.now() < duration_s - 0.000000001:\n"
                "        temperature, humidity = air.read()\n"
                '        screen.write_line(0, f"T {temperature:.0f} C")\n'
                '        screen.write_line(1, f"RH {humidity:.0f}%")\n'
                f"{console_action}"
                "        for _ in range(10):\n"
                "            if board.now() < duration_s - 0.000000001:\n"
                "                board.sleep(min(0.1, duration_s - board.now()))\n"
            )
            return {"model": CONTROLLER_ID, "choices": [{"message": {"content": f"```python\n{code}```"}}]}
        effective = json.loads(body["messages"][1]["content"])
        assert effective["available_kit_ids"] == ["dht11", "lcd1602"]
        return {
            "model": ARCHITECT_ID,
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "feasibility": "feasible",
                                "proposals": [{"proposal_id": "invalid_display", "devices": model_draft}],
                            }
                        )
                    }
                }
            ],
        }

    monkeypatch.setattr(studio, "_post_llm_chat", reply)
    request = {"available_parts": ["dht11", "lcd1602"], "prompt": TWO_DISPLAY_BRIEF}
    if address_options is not None:
        request["lcd_address_options"] = address_options
    response = client.post("/api/studio/propose", json=request)
    assert response.status_code == 200
    result = response.json()
    assert result["feasibility"] == "partial_adaptation"
    assert result["planner_model"] == ARCHITECT_ID
    (item,) = result["feasible"]
    assert item["proposal_origin"] == "studio_i2c_allocation"
    assert item["verifier_checked"] and not item["verifier_receipt"]["native_model_check_matches"]
    assert {"I2C_ADDRESS_COLLISION", "KIT_QUANTITY_EXCEEDED"} <= {
        violation["rule"] for violation in result["violations"]
    }
    assert item["lcd_address_adaptation"] == {
        "console_address": 0x27,
        "project_address": project_address,
        "i2c_bus": 1,
        "compatibility": compatibility,
    }
    spec = item["pinout_spec"]
    devices = {part["name"]: part for part in spec["devices"]}
    assert devices["console_screen"]["address"] == 0x27 and devices["console_screen"]["shared_with"] == "console.lcd"
    assert devices["plant_screen"]["address"] == project_address and devices["plant_screen"]["i2c_bus"] == 1
    assert devices["climate_sensor"]["pins"] == {"pin": 20}
    project = client.get(f"/api/studio/project/{item['task_id']}").json()
    assert project["pinout_spec"] == spec and project["pinout_revision"] == item["pinout_revision"]
    assert project["lcd_address_adaptation"] == item["lcd_address_adaptation"]
    assert TWO_DISPLAY_BRIEF in project["prompt"]
    generated = client.post(
        "/api/generate", json={"task_id": project["task_id"], "pinout_revision": project["pinout_revision"]}
    ).json()
    assert observed and all(item == spec for item in observed)
    simulation = generated["simulation"]
    behavior = simulation["requested_behavior"]
    assert behavior["specification"]["fixture"] == studio.CLIMATE_FIXTURE
    assert behavior["status"] == ("failed" if address_options is None else "passed")
    assert simulation["simulation_safety"]["status"] == "passed"
    assert simulation["physical_qualification"]["status"] == "unverified"
    assert bool(simulation["proof_id"]) == (address_options is not None)


@pytest.mark.parametrize(
    "edit,options",
    [
        (" Its address is fixed at 0x27 and cannot be changed.", None),
        ("", [0x27]),
        (" Both displays must run on I2C bus 0.", [0x27, 0x3F]),
    ],
)
def test_fixed_or_unsupported_display_constraints_stop_before_inference(client, monkeypatch, edit, options):
    configure_private(monkeypatch)
    monkeypatch.setattr(
        studio, "_post_llm_chat", lambda *_: pytest.fail("unsatisfiable bus request reached the provider")
    )
    response = client.post(
        "/api/studio/propose",
        json={
            "available_parts": ["dht11", "lcd1602"],
            "prompt": TWO_DISPLAY_BRIEF + edit,
            "lcd_address_options": options,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["feasibility"] == "infeasible" and data["refusal_source"] == "studio_inventory_check"
    assert not data["feasible"] and not data["closest_safe_adaptations"] and not data["suggested_revisions"]
