import json
import subprocess
import sys
from pathlib import Path

import app as studio
from app import app
from fastapi.testclient import TestClient
from mcp_codegen import build_mcp_manifest, validate_mcp_manifest
from piguard.bringup import BringUpVerifier
from piguard.bringup.shuttle_build import BUILD_ID


def test_greenhouse_relay_has_two_permitted_states_and_keeps_actuation_approval():
    project = TestClient(app).get("/api/studio/project/blind_vent_002").json()
    spec = project["pinout_spec"]
    manifest = build_mcp_manifest(spec)
    assert validate_mcp_manifest(manifest, spec)["valid"]
    relay = next(tool for tool in manifest["tools"] if tool["name"] == "set_relay")
    assert relay["inputSchema"]["properties"]["closed"]["enum"] == [False, True]
    assert relay["security"]["mrtr_approval_required"]
    assert relay["security"]["required_scope"] != "piguard:read"


def test_exported_worker_reports_simulation_even_on_pi_with_gpio_installed(tmp_path):
    client = TestClient(app)
    response = client.get("/api/mcp/server-code/test_ht1_002")
    assert response.status_code == 200
    script = tmp_path / "worker.py"
    script.write_bytes(response.content)
    (tmp_path / "gpiozero.py").write_text("raise AssertionError('MCP preview tried to load hardware')\n")
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "get_board_status", "arguments": {}},
    }
    run = subprocess.run(
        [sys.executable, str(script), "--transport", "stdio"],
        input=json.dumps(request) + "\n",
        text=True,
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    state = json.loads(run.stdout)["result"]["structuredContent"]
    assert state["dry_run"] is True
    assert state["execution_target"] == "simulation"


def test_shared_lcd_has_no_second_set_of_project_jumpers():
    steps = BringUpVerifier(
        {
            "enable_i2c": True,
            "devices": [
                {"device_type": "lcd1602", "address": "0x27", "shared_with": "console.lcd"},
                {"device_type": "adc", "address": "0x48"},
            ],
        }
    ).snapshot()["steps"]
    assert steps[0]["breadboard"] == {"slot": None, "routes": []}
    assert [route["sourceKind"] for route in steps[1]["breadboard"]["routes"]] == ["breakout", "breakout"]
    script = """
      const { defaultConsoleConflictNote } = await import('./static/feedback-console.js');
      console.log(defaultConsoleConflictNote(JSON.parse(process.argv[1])));
    """
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script, json.dumps(steps)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == ""


def test_shuttle_pdf_uses_its_own_wiring_evidence_and_pinout(monkeypatch):
    template = {}

    def receive_pdf(**kwargs):
        template.update(kwargs)
        return b"%PDF-"

    monkeypatch.setattr(studio, "build_project_guide_pdf", receive_pdf)
    response = TestClient(app).post(
        "/api/studio/export-pdf",
        json={
            "task_id": BUILD_ID,
            "mode": "replay",
            "steps_didactic": [{"index": 2, "device_type": "button", "caution": "outdated polarity"}],
        },
    )
    assert response.status_code == 200
    assert template["mode"] == "pi"
    assert len(template["steps"]) == 5
    button = next(step for step in template["steps"] if step["device_type"] == "button")
    assert "3.3 V" in button["caution"]
    lcd = next(step for step in template["steps"] if step["device_type"] == "lcd1602")
    assert "Connect I2C" not in lcd["instruction"]
    assert "shared" in lcd["instruction"]
