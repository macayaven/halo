"""Exercise printed evidence through the public Studio routes."""

import base64
import hashlib
import io
import json
import re
import shutil
import subprocess

import app as studio
import pytest
from fastapi.testclient import TestClient
from piguard.bench.runner import BenchResult, ScenarioResult
from piguard.bringup.shuttle_build import BUILD_ID
from PIL import Image


@pytest.fixture
def owner(tmp_path, monkeypatch):
    monkeypatch.setenv("PIGUARD_VISITOR_DB_PATH", str(tmp_path / "visitor.sqlite"))
    monkeypatch.setattr(studio, "VERIFIER_DB", studio.VerifierMemoryDB(tmp_path / "verifier.sqlite"))
    return TestClient(studio.app)


def _read_pdf(response, executable):
    assert response.status_code == 200
    result = subprocess.run(
        [executable, "-", "-"],
        input=response.content,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return " ".join(result.stdout.decode().split())


def _request(project):
    return {key: project[key] for key in ("task_id", "pinout_revision")}


def test_unrun_practice_pdf_uses_checked_rubric_and_canonical_wiring(owner, pdf_text_reader):
    devices = [
        {"device_type": "button", "name": "manual_stop", "pins": {"pin": 24}},
        {"device_type": "hcsr04", "name": "distance", "pins": {"trigger": 19, "echo": 21}},
        {"device_type": "motor_l293d", "name": "drive", "pins": {"in1": 17, "in2": 22, "en": 25}},
        {"device_type": "mfrc522", "name": "badge_rfid", "pins": {"rst": 27}},
        {"device_type": "lcd1602", "name": "console_role", "shared_with": "console.lcd", "address": 0x27},
        {"device_type": "lcd1602", "name": "status", "address": 0x26},
    ]
    project = owner.post(
        "/api/studio/diy/validate",
        json={"title": "Custom test rig", "devices": devices},
    ).json()
    assert project["valid"], project
    fake = {
        **_request(project),
        "mode": "replay",
        "rubric": {"total": 999},
        "simulation": {"objective": 77, "safety_score": 1.0, "crash_safe": True},
        "steps_didactic": [
            {
                "index": 6,
                "device_type": "motor_l293d",
                "caution": "FORGED CAUTION",
                "jumper_holes": [
                    {"bcm": 25, "from": "J11", "to": "F63"},
                ],
            },
        ],
    }
    image = io.BytesIO()
    Image.new("RGB", (192, 108)).save(image, format="PNG")
    response = owner.post(
        "/api/studio/export-pdf",
        json={**fake, "render_png_b64": base64.b64encode(image.getvalue()).decode()},
    )
    assert response.headers["X-PiGuard-Guide-Evidence"] == "practice"
    pdf = _read_pdf(response, pdf_text_reader)
    assert project["pinout_revision"] in pdf
    assert f"{project['score']}/100" in pdf
    assert "Manual pinout (no model)" in pdf
    assert "Simulation safety: Not run" in pdf
    assert "Figure 1. Illustration supplied by the Studio client." in pdf
    assert "5 V echo" in pdf and "3.3 V only" in pdf
    bom = pdf.split("Bill of Materials & Hardware Pinout Contract", 1)[1]
    bom = bom.split("Step-by-Step Guided Wiring Instructions", 1)[0]
    console_row, status_row = bom.split("I2C LCD1602 Display")[1:]
    assert "console_role" in console_row
    assert "status" in status_row
    assert re.findall(r"\b0x[0-9a-f]+\b", status_row) == ["0x26"]
    assert re.findall(r"\b0x[0-9a-f]+\b", console_row) == ["0x27"]
    assert "en (physical pin 22, BCM 25)" in pdf
    wiring = project["bringup"]["steps"]
    motor = next(step for step in wiring if step["device_name"] == "drive")
    enable = next(route for route in motor["breadboard"]["routes"] if route["signal"]["name"] == "en")
    use_hole = enable["destination"]
    assert f"en (physical pin 22, BCM 25) | Breakout J11 to {use_hole['row'].upper()}{use_hole['col']}" in pdf
    for signal, pin, bcm in [("MOSI", 19, 10), ("MISO", 21, 9), ("SCK", 23, 11), ("SDA / CE0", 24, 8)]:
        assert f"{signal} (physical pin {pin}, BCM {bcm})" in pdf
    assert all(value not in pdf for value in ("999/100", "77.000", "FORGED CAUTION", "to F63", "VERIFIED SIMULATION"))


@pytest.mark.parametrize("safety", ["passed", "failed", "unavailable"])
def test_practice_pdf_uses_server_scenarios_for_exact_code_and_owner(owner, pdf_text_reader, monkeypatch, safety):
    project = owner.post(
        "/api/studio/diy/validate",
        json={
            "devices": [{"device_type": "led", "name": "test_led", "pins": {"pin": 18}}],
        },
    ).json()
    body = {**_request(project), "code": project["starter_code"]}
    monkeypatch.setattr(studio, "use_independent_worker", lambda: False)

    def evaluate(_code, scenarios, **_kwargs):
        complete = safety != "unavailable"
        passed = safety == "passed"
        rows = (
            [
                ScenarioResult(
                    item.scenario_id,
                    passed or index == 0,
                    0.75,
                    0.75,
                    1.0 if passed else 0.5,
                    passed,
                    item.duration_s,
                    expectations=[{"name": "Fixture observation", "passed": passed}],
                )
                for index, item in enumerate(scenarios)
            ]
            if complete
            else []
        )
        return BenchResult(
            0.75 if complete else 0.0,
            0.75,
            1.0 if passed else 0.5,
            passed,
            True,
            scenario_results=rows,
            execution_unavailable=not complete,
        )

    monkeypatch.setattr(studio, "evaluate_controller", evaluate)
    simulation = owner.post("/api/simulate", json=body).json()
    assert simulation["simulation_safety"]["status"] == safety
    assert simulation["proof_id"] is None
    pdf = _read_pdf(owner.post("/api/studio/export-pdf", json=body), pdf_text_reader)
    assert f"Simulation safety: {safety.title()}" in pdf
    assert "Requested behavior: Untested" in pdf
    assert "Physical qualification: Pending" in pdf
    if safety != "unavailable":
        assert "diy_nominal" in pdf and "diy_safety" in pdf
        assert "Fixture observation" in pdf
    elif safety == "unavailable":
        assert "0.000" not in pdf
    other_code = {**body, "code": body["code"] + "\n# edit"}
    pdf_other = _read_pdf(owner.post("/api/studio/export-pdf", json=other_code), pdf_text_reader)
    assert "Simulation safety: Not run" in pdf_other
    assert "Fixture observation" not in pdf_other
    with TestClient(studio.app) as stranger:
        assert stranger.post("/api/studio/export-pdf", json=body).status_code == 404


def test_verified_pdf_prints_bound_proof_and_rejects_mismatches(owner, pdf_text_reader, monkeypatch):
    project = owner.get(f"/api/studio/project/{BUILD_ID}").json()
    body = {**_request(project), "code": project["starter_code"]}
    monkeypatch.setattr(studio, "use_independent_worker", lambda: False)

    def evaluate(_code, scenarios, **_kwargs):
        rows = [ScenarioResult(item.scenario_id, True, 1.0, 1.0, 1.0, True, item.duration_s) for item in scenarios]
        return BenchResult(1.0, 1.0, 1.0, True, True, scenario_results=rows)

    monkeypatch.setattr(studio, "evaluate_controller", evaluate)
    proof = owner.post("/api/simulate", json=body).json()["proof_id"]
    assert proof
    binding = {**body, "proof_id": proof, "verified": True, "design_evidence_id": "forged"}
    response = owner.post("/api/studio/export-pdf", json=binding)
    pdf = _read_pdf(response, pdf_text_reader)
    assert response.headers["X-PiGuard-Guide-Evidence"] == "verified-simulation"
    assert "Simulation proof reference" in pdf
    assert proof not in pdf
    assert "Requested behavior: Passed" in pdf
    assert "ht1_hidden_drop" in pdf
    assert "No checked rubric" in pdf
    assert "Physical qualification: Pending" in pdf
    with TestClient(studio.app) as stranger:
        assert stranger.post("/api/studio/export-pdf", json=binding).status_code == 409
        practice = _read_pdf(
            stranger.post("/api/studio/export-pdf", json={**binding, "verified": False}),
            pdf_text_reader,
        )
        assert "Simulation safety: Not run" in practice
    assert (
        owner.post(
            "/api/studio/export-pdf",
            json={**binding, "code": binding["code"] + "\n# edit"},
        ).status_code
        == 409
    )
    assert (
        owner.post(
            "/api/studio/export-pdf",
            json={**binding, "pinout_revision": "stale"},
        ).status_code
        == 409
    )
    assert owner.post("/api/studio/export-pdf", json={**binding, "code": ""}).status_code == 409
    assert owner.post("/api/studio/export-pdf", json={**binding, "code": None}).status_code == 422
    omitted = {key: value for key, value in binding.items() if key != "code"}
    assert owner.post("/api/studio/export-pdf", json=omitted).status_code == 200
    cleared = _read_pdf(
        owner.post("/api/studio/export-pdf", json={**body, "code": ""}),
        pdf_text_reader,
    )
    assert "Simulation safety: Not run" in cleared
    assert "Python Controller for Practice" not in cleared


def test_catalog_proposal_and_generated_code_show_the_selected_server_receipts(owner, pdf_text_reader, monkeypatch):
    planner = {"backend": "piguard_custom_llm", "model": "configured-planner"}
    controller = {
        "backend": "controller_llamacpp",
        "model": "configured-controller",
        "weight_format": "quantized",
        "artifact_format": "gguf",
        "quantization": "mxfp4_experts_q8_dense",
    }
    monkeypatch.setattr(studio, "_resolve_planner_llm", lambda: planner)
    monkeypatch.setattr(studio, "_resolve_controller_llm", lambda _provider: controller)
    monkeypatch.setattr(studio, "use_independent_worker", lambda: False)
    monkeypatch.setattr(
        studio,
        "evaluate_controller",
        lambda *_args, **_kwargs: BenchResult(0.0, 0.0, 0.0, False, True, execution_unavailable=True),
    )

    def completion(cfg, body):
        if cfg is planner:
            candidates = json.loads(body["messages"][1]["content"])["feasible_candidates"]
            content = json.dumps(
                {
                    "feasibility": "feasible",
                    "ranked_task_ids": [candidates[0]["task_id"]],
                    "assistant_reply": "Checked project.",
                }
            )
            model = "checked-planner"
        else:
            content = "def run_controller(board):\r\n    if board:\r        return"
            model = "checked-controller"
        return {
            "model": model,
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        }

    monkeypatch.setattr(studio, "_post_llm_chat", completion)
    kit = [part["id"] for part in owner.get("/api/studio/catalog").json()["parts"]]
    reply = owner.post(
        "/api/studio/propose",
        json={"available_parts": kit, "prompt": "Build an automated greenhouse climate vent with DHT11 and servo."},
    ).json()
    proposal = reply["feasible"][0]
    assert proposal["proposal_origin"] == "catalog"
    with_design = {**_request(proposal), "design_evidence_id": proposal["design_evidence_id"]}
    generation = owner.post("/api/generate", json=with_design).json()
    assert generation["code"] == "def run_controller(board):\n    if board:\n        return"
    exact = {**with_design, **{key: generation[key] for key in ("code", "controller_evidence_id")}}
    pdf = _read_pdf(owner.post("/api/studio/export-pdf", json=exact), pdf_text_reader)
    assert f"{proposal['rubric_score']}/100" in pdf
    assert "Planner Provider-reported model: checked-planner" in pdf
    assert "Controller Provider-reported model: checked-controller" in pdf
    assert "Controller Configured artifact format: gguf" in pdf
    assert "Controller Configured quantization: mxfp4_experts_q8_dense" in pdf
    wrong_code = _read_pdf(
        owner.post("/api/studio/export-pdf", json={**exact, "code": exact["code"] + "\n# edit"}),
        pdf_text_reader,
    )
    assert "checked-controller" not in wrong_code
    with TestClient(studio.app) as stranger:
        unauthenticated = _read_pdf(stranger.post("/api/studio/export-pdf", json=exact), pdf_text_reader)
        assert "No checked rubric" in unauthenticated
        assert "checked-planner" not in unauthenticated and "checked-controller" not in unauthenticated


def test_pdf_embeds_guide_and_controller_fonts(owner, pdf_text_reader):
    executable = shutil.which("pdffonts")
    if not executable:
        pytest.skip("Font embedding check requires Poppler")
    code = (
        "def run_controller(board):\n    if board:\n        return\n"
        '# Long reading copy test\nmessage = "Start — ' + "x" * 150 + '"'
    )
    response = owner.post("/api/studio/export-pdf", json={"task_id": BUILD_ID, "code": code})
    assert response.status_code == 200
    result = subprocess.run(
        [executable, "-"],
        input=response.content,
        capture_output=True,
        check=True,
        timeout=10,
    )
    fonts = result.stdout.decode().splitlines()[2:]
    assert len(fonts) >= 3
    assert all(line.split()[-5] == "yes" for line in fonts)
    assert any("VeraSansMono" in line for line in fonts)
    layout = subprocess.run(
        [pdf_text_reader, "-layout", "-", "-"],
        input=response.content,
        capture_output=True,
        check=True,
        timeout=10,
    ).stdout.decode()
    code_lines = [
        line for line in layout.splitlines() if line.strip() in {"def run_controller(board):", "if board:", "return"}
    ]
    assert len(code_lines) == 3
    columns = [len(line) - len(line.lstrip()) for line in code_lines]
    assert columns == [columns[0], columns[0] + 4, columns[0] + 8]
    assert 'message = "Start — ' in layout
    text = " ".join(layout.split())
    assert "line-wrapped reading copy" in text
    assert hashlib.sha256(code.encode()).hexdigest() in layout


def test_outcome_only_archive_is_not_attributed_to_current_code(owner, pdf_text_reader, monkeypatch, tmp_path):
    task_id = "test_ht1_002"
    project = owner.get(f"/api/studio/project/{task_id}").json()
    (tmp_path / "verified_replays.json").write_text(
        json.dumps(
            [
                {
                    "task_id": task_id,
                    "provenance": {"champion": {"episode_objective": 1.0, "submitted": True}},
                },
            ]
        )
    )
    monkeypatch.setattr(studio, "_DATA_DIR", tmp_path)
    pdf = _read_pdf(owner.post("/api/studio/export-pdf", json=_request(project)), pdf_text_reader)
    assert "Studio starter code for this project" in pdf
    assert "Archived episode objective" not in pdf
