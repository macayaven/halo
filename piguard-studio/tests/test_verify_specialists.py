import json
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
from deploy import verify_specialists as verifier
from deploy.baseten.render_config import CHECKPOINTS
from deploy.verify_specialists import main
from piguard.bringup.shuttle_build import hardware_profile
from verifier_engine import VerifierMemoryDB, build_diy_task_payload

ARCHITECT = CHECKPOINTS["architect"][0]
CONTROLLER = CHECKPOINTS["controller"][0]
REVISION = "a" * 64
PARTS = {"pir", "led", "buzzer"}
LEAK_MARKER = "PRIVATE-OUTPUT-NEVER-PRINT"

GOOD_CONTROLLER = """
def run_controller(board, duration_s):
    pir = board.pir("entry_sensor")
    led = board.led("status_lamp")
    buzzer = board.buzzer("alarm_sounder")
    try:
        end = board.now() + duration_s
        while board.now() < end:
            if pir.motion_detected():
                led.set_value(1.0)
                buzzer.on(2200)
            else:
                led.set_value(0.0)
                buzzer.off()
            board.sleep(min(0.05, end - board.now()))
    finally:
        led.set_value(0.0)
        buzzer.off()
"""


@pytest.fixture
def studio():
    spec = {
        "hardware_profile": hardware_profile(),
        "devices": [
            {"device_type": "pir", "name": "entry_sensor", "pins": {"pin": 17}},
            {"device_type": "led", "name": "status_lamp", "pins": {"pin": 21}},
            {"device_type": "buzzer", "name": "alarm_sounder", "pins": {"pin": 23}},
        ],
    }
    project = {"task_id": "custom_review", "pinout_spec": spec, "pinout_revision": REVISION}
    responses = {
        "/api/health": {
            "status": "ok",
            "simulator": True,
            "architect_live": True,
            "architect_model": ARCHITECT,
            "planner_llm_live": True,
            "planner_backend": "architect_vllm",
            "planner_model": ARCHITECT,
            "controller_live": True,
            "controller_backend": "controller_vllm",
            "controller_model": CONTROLLER,
            "controller_active_model": CONTROLLER,
            "controller_observed_model": "historic-observation",
        },
        "/api/studio/propose": {
            "planner_model": ARCHITECT,
            "planner_backend": "architect_vllm+verifier_tool",
            "verifier_calls": 2,
            "native_verifier_calls": 1,
            "server_verifier_calls": 1,
            "feasibility": "feasible",
            "available_count": 3,
            "feasible": [
                {
                    **project,
                    "verifier_checked": True,
                    "verifier_receipt": {
                        "pinout_revision": REVISION,
                        "native_model_check_matches": True,
                        "valid": True,
                    },
                }
            ],
            "reasoning": LEAK_MARKER,
        },
        "/api/studio/project/custom_review": {**project, "starter_code": LEAK_MARKER},
        "/api/generate": {
            "model": CONTROLLER,
            "provider": "controller_vllm",
            "pinout_revision": REVISION,
            "code": GOOD_CONTROLLER + f"\n# {LEAK_MARKER}\n",
            "simulation": {
                "task_id": "custom_review",
                "pinout_revision": REVISION,
                "solved": True,
                "grader_version": "studio-behavior-1",
                "proof_id": "b" * 64,
                "simulation_safety": {"status": "passed"},
                "requested_behavior": {
                    "status": "passed",
                    "specification": {
                        "version": "studio-behavior-1",
                        "fixture": "studio_pir_outputs_follow_motion_v1",
                    },
                },
                "result": {"integrity_ok": True, "crash_safe": True, "scenario_results": [{"passed": True}]},
            },
        },
    }
    called = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self):
            size = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(size)) if size else None
            called.append((self.command, self.path, payload, self.headers.get("Authorization")))
            if self.path in {"/api/studio/project/custom_review", "/api/generate"} and (
                self.headers.get("Cookie") != "fixture_owner=review-fixture"
            ):
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                return
            data = json.dumps(responses[self.path]).encode()
            self.send_response(200)
            if self.path == "/api/studio/propose":
                self.send_header("Set-Cookie", "fixture_owner=review-fixture; path=/; HttpOnly")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = reply
        do_POST = reply

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", responses, called
        finally:
            server.shutdown()
            thread.join()


def run(studio):
    return main(["--studio-url", studio[0]])


def test_exact_models_use_normal_studio_handoff_and_replay(studio, capsys):
    assert run(studio) == 0
    requests = studio[2]
    assert [(method, path) for method, path, _, _ in requests] == [
        ("GET", "/api/health"),
        ("POST", "/api/studio/propose"),
        ("GET", "/api/studio/project/custom_review"),
        ("POST", "/api/generate"),
    ]
    assert set(requests[1][2]["available_parts"]) == PARTS
    assert requests[3][2]["pinout_revision"] == REVISION
    assert requests[3][2]["task_id"] == "custom_review"
    assert all(header is None for *_, header in requests)
    captured = capsys.readouterr()
    assert "quiet" in captured.out and "motion" in captured.out and "shutdown" in captured.out
    assert LEAK_MARKER not in captured.out + captured.err


@pytest.mark.parametrize(
    "field,value",
    [("architect_live", False), ("controller_active_model", ARCHITECT), ("controller_backend", "nebius_gptoss_120b")],
)
def test_preflight_fails_before_any_inference_post(studio, capsys, field, value):
    studio[1]["/api/health"][field] = value
    assert run(studio) == 1
    assert [(method, path) for method, path, _, _ in studio[2]] == [("GET", "/api/health")]
    assert "Configuration preflight" in capsys.readouterr().err


@pytest.mark.parametrize(
    "path,field,value,message",
    [
        ("/api/studio/propose", "planner_model", CONTROLLER, "Architect"),
        ("/api/studio/propose", "planner_backend", "nebius_gptoss_120b+verifier_tool", "Architect"),
        ("/api/studio/propose", "native_verifier_calls", 0, "native verifier"),
        ("/api/studio/propose", "native_verifier_calls", None, "native verifier"),
        ("/api/studio/propose", "native_verifier_calls", 3, "native verifier"),
        ("/api/studio/project/custom_review", "pinout_revision", "b" * 64, "revision"),
        ("/api/generate", "model", ARCHITECT, "Controller"),
        ("/api/generate", "provider", "nebius_gptoss_120b", "Controller"),
    ],
)
def test_rejects_live_response_or_handoff_mismatch(studio, capsys, path, field, value, message):
    studio[1][path][field] = value
    assert run(studio) == 1
    assert studio[2][-1][1] == path
    captured = capsys.readouterr()
    assert message in captured.err
    assert LEAK_MARKER not in captured.out + captured.err


def test_always_off_fails_independent_replay_despite_studio_pass(studio, capsys):
    studio[1]["/api/generate"]["code"] = (
        "def run_controller(board, duration_s):\n"
        "    for _ in range(44):\n"
        "        board.sleep(0.05)\n"
        f"    # {LEAK_MARKER}\n"
    )
    assert run(studio) == 1
    captured = capsys.readouterr()
    assert "led_motion" in captured.err and "buzzer_motion" in captured.err
    assert LEAK_MARKER not in captured.out + captured.err


def test_reserved_gpio_is_rejected_before_controller_generation(studio, capsys):
    studio[1]["/api/studio/propose"]["feasible"][0]["pinout_spec"]["devices"][1]["pins"]["pin"] = 13
    assert run(studio) == 1
    assert not any(path == "/api/generate" for _, path, _, _ in studio[2])
    assert "console profile" in capsys.readouterr().err


def test_output_energized_at_shutdown_fails_independent_replay(studio, capsys):
    studio[1]["/api/generate"]["code"] = GOOD_CONTROLLER + "    led.set_value(1.0)\n"
    assert run(studio) == 1
    assert "outputs_off_at_shutdown" in capsys.readouterr().err


def configure_zerogpu(studio):
    responses = studio[1]
    responses["/api/health"]["planner_backend"] = "architect_zerogpu"
    responses["/api/health"]["controller_backend"] = "controller_zerogpu"
    responses["/api/studio/propose"]["planner_backend"] = "architect_zerogpu+verifier_tool"
    responses["/api/generate"]["provider"] = "controller_zerogpu"


def test_release_accepts_zerogpu_when_each_reply_matches_the_preflight_route(studio, capsys):
    configure_zerogpu(studio)
    assert run(studio) == 0
    assert "Independent replay verified" in capsys.readouterr().out


def configure_portable(studio):
    responses = studio[1]
    responses["/api/health"].update(planner_backend="architect_openai", controller_backend="controller_openai")
    responses["/api/studio/propose"].update(
        planner_backend="architect_openai+verifier_tool", planner_fallback_used=False
    )
    responses["/api/generate"].update(provider="controller_openai", fallback_used=False)


def test_qualifies_portable_primaries_serving_both_exact_checkpoints(studio):
    configure_portable(studio)
    assert run(studio) == 0


@pytest.mark.parametrize(
    "path,key,value",
    [
        ("/api/studio/propose", "planner_model", "example/generic-planner"),
        ("/api/studio/propose", "planner_fallback_used", True),
        ("/api/generate", "model", "example/generic-controller"),
        ("/api/generate", "fallback_used", True),
    ],
)
def test_qualification_rejects_substituted_models_or_backup_responses(studio, path, key, value):
    configure_portable(studio)
    studio[1][path][key] = value
    assert run(studio) == 1
    assert studio[2][-1][1] == path


@pytest.mark.parametrize(
    "path,field,value",
    [
        ("/api/studio/propose", "planner_backend", "architect_vllm+verifier_tool"),
        ("/api/studio/propose", "native_verifier_calls", 0),
        ("/api/generate", "provider", "controller_vllm"),
    ],
)
def test_release_rejects_zerogpu_provider_drift_and_missing_native_proof(studio, path, field, value):
    configure_zerogpu(studio)
    studio[1][path][field] = value
    assert run(studio) == 1
    assert studio[2][-1][1] == path


def configure_llamacpp(studio, declare_quantized=True):
    responses = studio[1]
    health = responses["/api/health"]
    proposal = responses["/api/studio/propose"]
    controller = responses["/api/generate"]
    health["planner_backend"] = "architect_llamacpp"
    health["controller_backend"] = "controller_llamacpp"
    proposal["planner_backend"] = "architect_llamacpp+verifier_tool"
    controller["provider"] = "controller_llamacpp"
    if declare_quantized:
        health.update(planner_weight_format="quantized", controller_weight_format="quantized")
        proposal["planner_weight_format"] = "quantized"
        controller["weight_format"] = "quantized"


def test_release_labels_the_local_llamacpp_demo_as_quantized(studio, capsys):
    configure_llamacpp(studio)
    assert run(studio) == 0
    captured = capsys.readouterr()
    assert "quantized" in captured.out
    assert "Independent replay verified" in captured.out


@pytest.mark.parametrize(
    "path,key,value",
    [
        ("/api/health", "planner_weight_format", None),
        ("/api/studio/propose", "planner_weight_format", "BF16"),
        ("/api/studio/propose", "native_verifier_calls", 0),
        ("/api/generate", "model", "different-local-controller"),
        ("/api/generate", "weight_format", None),
    ],
)
def test_release_requires_native_tools_role_identity_and_quantization_receipts(studio, path, key, value):
    configure_llamacpp(studio)
    studio[1][path][key] = value
    assert run(studio) == 1
    assert studio[2][-1][1] == path


@pytest.fixture
def private_http(studio, monkeypatch):
    repo = "review-owner/review-studio"
    hub = f"https://huggingface.co/api/spaces/{repo}"
    runtime = "https://review-owner-review-studio.hf.space"
    hf_token = "hf_TEST_ACCOUNT_FIXTURE"
    jwt = "fixture.scope.signature"
    routes = {
        hub: {"id": repo, "private": True, "host": runtime},
        f"{hub}/jwt?expires_in=3600": {"token": jwt},
        **{runtime + path: body for path, body in studio[1].items()},
    }
    requests = []

    class MockOpener:
        def open(self, request, timeout):
            requests.append(request)
            result = routes[request.full_url]
            if isinstance(result, int):
                headers = {"Location": f"https://untrusted.example/?secret={LEAK_MARKER}"}
                raise HTTPError(request.full_url, result, LEAK_MARKER, headers, BytesIO(LEAK_MARKER.encode()))
            return BytesIO(json.dumps(result).encode())

    def build_mock(*handlers):
        reject = next(handler for handler in handlers if isinstance(handler, verifier.RejectRedirects))
        assert reject.redirect_request(None, None, 307, None, None, "https://untrusted.example") is None
        return MockOpener()

    monkeypatch.setattr(verifier, "build_opener", build_mock)
    monkeypatch.setenv("HF_TOKEN", hf_token)
    return verifier, repo, hub, runtime, hf_token, jwt, routes, requests


def test_private_space_runtime_receives_only_scoped_jwt(private_http, capsys):
    verifier, repo, hub, runtime, hf_token, jwt, _, requests = private_http
    assert verifier.main(["--private-space", repo]) == 0
    assert [request.full_url for request in requests] == [
        hub,
        f"{hub}/jwt?expires_in=3600",
        f"{runtime}/api/health",
        f"{runtime}/api/studio/propose",
        f"{runtime}/api/studio/project/custom_review",
        f"{runtime}/api/generate",
    ]
    for request in requests[:2]:
        headers = {key.lower(): value for key, value in request.header_items()}
        assert headers["authorization"] == f"Bearer {hf_token}"
        assert "x-hf-authorization" not in headers
    for request in requests[2:]:
        headers = {key.lower(): value for key, value in request.header_items()}
        assert headers["x-hf-authorization"] == f"Bearer {jwt}"
        assert "authorization" not in headers
    captured = capsys.readouterr()
    assert all(value not in captured.out + captured.err for value in (hf_token, jwt, LEAK_MARKER))


@pytest.mark.parametrize(
    "metadata",
    [
        {"host": "https://untrusted.example"},
        {"host": "https://review-studio.hf.space.untrusted.example"},
        {"host": "https://review-studio.hf.space/?secret=PRIVATE-OUTPUT-NEVER-PRINT"},
        {"host": "https://review-studio.hf.space:8443"},
        {"host": "https://user@review-studio.hf.space"},
        {"private": False},
        {"id": "someone/else"},
    ],
)
def test_private_space_rejects_untrusted_metadata(private_http, capsys, metadata):
    verifier, repo, hub, _, _, _, routes, requests = private_http
    routes[hub].update(metadata)
    assert verifier.main(["--private-space", repo]) == 1
    assert [request.full_url for request in requests] == [hub]
    assert LEAK_MARKER not in capsys.readouterr().err


@pytest.mark.parametrize("status", [307, 401, 403, 404])
def test_private_space_auth_failures_are_sanitized(private_http, capsys, status):
    verifier, repo, hub, _, hf_token, jwt, routes, requests = private_http
    routes[f"{hub}/jwt?expires_in=3600"] = status
    assert verifier.main(["--private-space", repo]) == 1
    assert len(requests) == 2
    captured = capsys.readouterr()
    assert f"HTTP {status}" in captured.err
    assert all(value not in captured.out + captured.err for value in (hf_token, jwt, LEAK_MARKER))


def test_private_space_requires_token(private_http, monkeypatch, capsys):
    verifier, repo, _, _, _, _, _, requests = private_http
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(get_token=lambda: None))
    assert verifier.main(["--private-space", repo]) == 1
    assert not requests
    assert "HF_TOKEN" in capsys.readouterr().err


def test_private_space_falls_back_to_saved_token(private_http, monkeypatch):
    verifier, repo, _, _, hf_token, _, _, _ = private_http
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(get_token=lambda: hf_token))
    assert verifier.main(["--private-space", repo]) == 0


def test_private_space_and_studio_url_are_mutually_exclusive(private_http):
    verifier, repo, _, runtime, _, _, _, requests = private_http
    with pytest.raises(SystemExit) as error:
        verifier.main(["--private-space", repo, "--studio-url", runtime])
    assert error.value.code == 2
    assert not requests


def test_hub_accepts_a_saved_oauth_bearer_without_a_personal_token_prefix(private_http, monkeypatch):
    verifier, repo, hub, _, _, _, _, requests = private_http
    monkeypatch.setenv("HF_TOKEN", "test.oauth.bearer")
    assert verifier.main(["--private-space", repo]) == 0
    assert all(
        request.get_header("Authorization") == "Bearer test.oauth.bearer"
        for request in requests
        if request.full_url.startswith(hub)
    )


def test_private_space_does_not_follow_runtime_redirect(private_http, capsys):
    verifier, repo, hub, runtime, hf_token, jwt, routes, requests = private_http
    routes[f"{runtime}/api/health"] = 302
    assert verifier.main(["--private-space", repo]) == 1
    assert [request.full_url for request in requests] == [
        hub,
        f"{hub}/jwt?expires_in=3600",
        f"{runtime}/api/health",
    ]
    error = capsys.readouterr().err
    assert "HTTP 302" in error
    assert all(value not in error for value in (hf_token, jwt, LEAK_MARKER))


def test_private_space_rejects_url_without_echoing_query(private_http, capsys):
    verifier, _, _, runtime, _, _, _, requests = private_http
    with pytest.raises(SystemExit) as error:
        verifier.main(["--private-space", f"{runtime}?ticket={LEAK_MARKER}"])
    assert error.value.code == 2
    assert not requests
    assert LEAK_MARKER not in capsys.readouterr().err


def test_studio_grades_requested_motion_separately_from_safety():
    # The verifier CLI checks run without the web application.
    import app as studio  # noqa: PLC0415

    brief = "Use the PIR so the LED and buzzer turn on when motion is detected and stay off in a quiet room."
    devices = [
        {"device_type": "pir", "name": "entry_sensor", "pins": {"pin": 17}},
        {"device_type": "led", "name": "status_lamp", "pins": {"pin": 21}},
        {"device_type": "buzzer", "name": "alarm_sounder", "pins": {"pin": 23}},
    ]
    prompt, task, starter = build_diy_task_payload("Motion alert", "Signal presence", devices, user_brief=brief)
    assert brief in prompt
    for code, expected in [(GOOD_CONTROLLER, "passed"), (starter, "failed")]:
        result = studio._simulate_controller(studio.SimulateRequest(task_id=task.task_id, code=code), prompt, task)
        assert result["simulation_safety"]["status"] == "passed"
        assert result["requested_behavior"]["status"] == expected
        assert result["solved"] == (expected == "passed")
        if expected == "failed":
            assert any(
                check["passed"] is False and "quiet" in check["name"]
                for check in result["requested_behavior"]["checks"]
            )
        assert not any("Servo" in item["policy"] or "H-Bridge" in item["policy"] for item in result["policy_verdicts"])


def test_normal_pir_handoff_preserves_brief_checks_behavior_and_exports_server_evidence(monkeypatch, tmp_path):
    # The verifier CLI checks run without the web application.
    import app as studio  # noqa: PLC0415

    # Only the Studio handoff check requires the web test client and httpx.
    from fastapi.testclient import TestClient  # noqa: PLC0415

    monkeypatch.setenv("PIGUARD_VISITOR_DB_PATH", str(tmp_path / "visitor.sqlite"))
    monkeypatch.setattr(studio, "VERIFIER_DB", VerifierMemoryDB(tmp_path / "verifier.sqlite"))
    monkeypatch.setattr(studio, "_resolve_planner_llm", lambda: {"backend": "architect_vllm", "model": ARCHITECT})
    monkeypatch.setattr(
        studio, "_resolve_controller_llm", lambda _: {"backend": "controller_vllm", "model": CONTROLLER}
    )
    monkeypatch.setattr(studio, "_resolve_openai_llm", lambda *args, **kwargs: None)
    brief = (
        "Turn the LED and buzzer on when the PIR detects motion and off when the room is quiet. "
        "Use only the PIR, LED and buzzer."
    )
    devices = [
        {"device_type": "pir", "name": "entry_sensor", "pins": {"pin": 20}},
        {"device_type": "led", "name": "status_lamp", "pins": {"pin": 21}},
        {"device_type": "buzzer", "name": "alarm_sounder", "pins": {"pin": 23}},
    ]

    def completion(cfg, body):
        message = body["messages"][1]["content"]
        if cfg["backend"] == "architect_vllm":
            assert json.loads(message)["user_goal"] == brief
            content = json.dumps(
                {
                    "feasibility": "feasible",
                    "proposals": [
                        {
                            "title": "PIR alert",
                            "summary": "Signal movement",
                            "devices": devices,
                        }
                    ],
                }
            )
        else:
            assert brief in message and "Observable behavior" in message
            pinout_data = json.loads(message.split("Pinout specification:\n", 1)[1])["pinout_spec"]
            assert {item["name"]: item["pins"] for item in pinout_data["devices"]} == {
                item["name"]: item["pins"] for item in devices
            }
            content = f"```python\n{GOOD_CONTROLLER}\n```"
        return {"model": cfg["model"], "choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(studio, "_post_llm_chat", completion)
    with TestClient(studio.app) as client:
        plan = client.post("/api/studio/propose", json={"prompt": brief, "available_parts": sorted(PARTS)})
        assert plan.status_code == 200
        (proposal,) = plan.json()["feasible"]
        authority = {"task_id": proposal["task_id"], "pinout_revision": proposal["pinout_revision"]}
        generated = client.post("/api/generate", json=authority)
        assert generated.status_code == 200
        result = generated.json()
        assert result["simulation"]["requested_behavior"]["status"] == "passed"
        proof_id = result["simulation"]["proof_id"]
        assert proof_id
        pdf = client.post(
            "/api/studio/export-pdf",
            json={
                **authority,
                "title": "PIR motion",
                "code": result["code"],
                "verified": True,
                "proof_id": proof_id,
            },
        )
        assert pdf.status_code == 200 and pdf.headers.get("X-PiGuard-Guide-Evidence") == "verified-simulation"
        guide = shutil.which("pdftotext")
        if guide:
            extracted = subprocess.run(
                [guide, "-", "-"], input=pdf.content, capture_output=True, check=True
            ).stdout.decode()
            assert "Accepted project brief" in extracted and brief in " ".join(extracted.split())


def test_qualification_requires_current_pir_behavior_proof(studio, capsys):
    studio[1]["/api/generate"]["simulation"]["requested_behavior"]["status"] = "untested"
    assert run(studio) == 1
    assert "motion behavior and safety checks" in capsys.readouterr().err


def test_qualification_rejects_mismatched_native_and_final_electrical_checks(studio, capsys):
    studio[1]["/api/studio/propose"]["feasible"][0]["verifier_receipt"]["native_model_check_matches"] = False
    assert run(studio) == 1
    assert "selected pinout revision" in capsys.readouterr().err
    assert not any(path == "/api/generate" for _, path, _, _ in studio[2])


def test_cli_evidence_contains_only_safe_qualification_fields(studio, tmp_path):
    path = tmp_path / "evidence.json"
    for role, backend, model, route in (
        ("architect", "architect_vllm", ARCHITECT, "/api/studio/propose"),
        ("controller", "controller_vllm", CONTROLLER, "/api/generate"),
    ):
        studio[1][route]["serving_receipt"] = {
            "role": role,
            "provider": backend,
            "configured_model": model,
            "configured_primary_model": model,
            "provider_reported_model": model,
            "provider_reported_build": "fp_0123456789",
            "fallback_used": False,
            "provider_url": LEAK_MARKER,
            "worker_attestation": LEAK_MARKER,
        }
    assert main(["--studio-url", studio[0], "--evidence-json", str(path)]) == 0
    saved = path.read_text()
    assert LEAK_MARKER not in saved and "provider_url" not in saved and "proof_id" not in saved
    result = json.loads(saved)
    assert result["status"] == "passed" and result["independent_motion_replay"] == "passed"
    assert result["architect"]["provider_reported_build"] == "fp_0123456789"
    assert result["controller"]["worker_attestation"] is None
