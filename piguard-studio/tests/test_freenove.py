"""FNK0025 plan, deliberate faults and simulated Pi handoff. No GPIO access."""

import json
import os
import subprocess
import sys
import tarfile
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import verifier_engine as engine

from piguard.bringup import freenove, shuttle_build, shuttle_hardware
from piguard.bringup.cli import _load_pinout_spec


@pytest.fixture(scope="module")
def shuttle():
    return _load_pinout_spec(shuttle_build.BUILD_ID, None)["devices"]


def test_frame_17_and_breakout(shuttle):
    plan = freenove.compile_plan(shuttle)
    actions = plan["actions"]
    assert [a["points"] for a in actions[:8]] == [
        ["C47", "C48", "C49", "C50"],
        ["E47", "E52"],
        ["D49", "D53"],
        ["B50", "B54"],
        ["A15", "C52"],
        ["A16", "C53"],
        ["A17", "C54"],
        ["B9", "A48"],
    ]
    assert actions[0]["labels"] == ["R", "+", "G", "B"]
    assert all(a["value"] == 220 for a in actions[1:4])
    assert actions[8]["points"] == [
        "E34",
        "E35",
        "E36",
        "E37",
        "E38",
        "E39",
        "E40",
        "E41",
        "F41",
        "F40",
        "F39",
        "F38",
        "F37",
        "F36",
        "F35",
        "F34",
    ]
    assert [a["id"] for a in actions if "signal" in a] == [
        "A6-E22",
        "A8-E24",
        "J11-E26",
        "J8-F22",
        "J20-E60",
        "A18-E58",
        "A7-F58",
    ]
    assert plan["stats"]["occupied"] == 114
    assert plan["stats"]["ports"] == 10
    assert len(actions) == 53
    assert actions[48]["id"] == "A7-F58"


@pytest.mark.parametrize("console_only", [True, False])
def test_freenove_four_wire_lcd(shuttle, console_only):
    plan = freenove.compile_plan([] if console_only else shuttle)
    assert plan["revision"] == "FNK0025-830-r2"
    assert "3.3 V" in plan["lcd_check"] and "SDA" in plan["lcd_check"] and "SCL" in plan["lcd_check"]
    assert "No power-up" in plan["power"]
    assert "SHIFT." not in json.dumps(plan)
    lcd = [a for a in plan["actions"] if a["chapter"] == "lcd1602"]
    assert lcd == plan["actions"][-4:]
    assert [a["points"] for a in lcd] == [
        ["J3", "LCD.GND"],
        ["J1", "LCD.VCC"],
        ["A2", "LCD.SDA"],
        ["A3", "LCD.SCL"],
    ]
    assert [a["header_pin"] for a in lcd] == [1, 2, 3, 4]
    assert all(a["kind"] == "wire" for a in lcd)
    assert sum(p["count"] for p in plan["bom"] if p["kind"] == "wire") == (8 if console_only else 40)


def test_reject_swapped_lcd_lines(shuttle):
    actions = freenove.compile_plan(shuttle)["actions"]
    actions[-1]["points"][0], actions[-2]["points"][0] = "A2", "A3"
    with pytest.raises(freenove.PlanError):
        freenove.validate(actions, shuttle)


def test_reject_reversed_lcd_header_label(shuttle):
    actions = freenove.compile_plan(shuttle)["actions"]
    actions[-4]["header_pin"] = 4
    with pytest.raises(freenove.PlanError, match="LCD header"):
        freenove.validate(actions, shuttle)


@pytest.mark.parametrize(
    "ref,point,hole",
    [
        ("U1", 0, "E33"),
        ("RGB", 0, "B47"),
        ("R-red", 1, "C52"),  # package and occupancy
        ("B9-A48", 0, "B5"),
        ("B9-A48", 0, "I1"),  # common anode on 5 V instead of 3.3 V
        ("J20-E60", 1, "E63"),
        ("J20-E60", 1, "J61"),  # raw ECHO, wrong bank
        ("R-top", 1, "D62"),
        ("R-top", 0, "D64"),
        ("R-low", 1, "B57"),
        ("H44-A41", 0, "H1"),
        ("I44-J34", 0, "J44"),  # motor tied to Pi, reserved strip
        ("A15-C52", 0, "D15"),
        ("A7-F58", 0, "A6"),
        ("A2-LCD.SDA", 0, "I2"),
        ("A3-LCD.SCL", 0, "A4"),
        ("J1-LCD.VCC", 0, "A1"),
        ("J3-LCD.GND", 0, "H1"),
        ("A2-LCD.SDA", 1, "SHIFT.LV1"),
        ("A37-C42", 1, "C44"),
        ("J41-G43", 0, "J39"),
        ("R-EN", 1, "D39"),
        ("A9-J32", 1, "J30"),
        ("D1", 0, "H59"),
        ("B26-A34", 1, "A36"),
    ],
)
def test_bad_endpoint(shuttle, ref, point, hole):
    a = freenove.compile_plan(shuttle)["actions"]
    next(item for item in a if item["id"] == ref)["points"][point] = hole
    with pytest.raises(freenove.PlanError):
        freenove.validate(a, shuttle)


def test_correct_voltage_on_equivalent_supply_is_not_a_short(shuttle):
    actions = freenove.compile_plan(shuttle)["actions"]
    next(a for a in actions if a["id"] == "B9-A48")["points"][0] = "B1"
    freenove.validate(actions, shuttle)


def test_no_missing_connections(shuttle):
    a = freenove.compile_plan(shuttle)["actions"]
    for i in range(len(a)):
        with pytest.raises(freenove.PlanError):
            freenove.validate(a[:i] + a[i + 1 :], shuttle)


@pytest.mark.parametrize("ref", ["R-blue", "R-red", "R-green", "R-top", "R-low", "R-EN", "R-led", "C1", "C2"])
def test_passive_value(shuttle, ref):
    a = freenove.compile_plan(shuttle)["actions"]
    next(item for item in a if item["id"] == ref)["value"] *= 10
    with pytest.raises(freenove.PlanError):
        freenove.validate(a, shuttle)


@pytest.mark.parametrize("ref", ["U1", "D1", "RGB", "SW1"])
def test_reverse_package(shuttle, ref):
    a = freenove.compile_plan(shuttle)["actions"]
    next(item for item in a if item["id"] == ref)["points"].reverse()
    with pytest.raises(freenove.PlanError):
        freenove.validate(a, shuttle)


def test_pinout_drives_placement_and_unsupported_footprints_fail(shuttle):
    devices = deepcopy(shuttle)
    button = next(d for d in devices if d["device_type"] == "button")
    button["pins"]["pin"] = 24
    assert any(a["id"] == "J9-F22" for a in freenove.compile_plan(devices)["actions"])
    for extra in [button, {"device_type": "pir", "pins": {"pin": 11}}]:
        with pytest.raises(freenove.PlanError):
            freenove.compile_plan([*devices, extra])
    for pin in (2, 3, 5, 6, 13, 17, 28):
        button["pins"]["pin"] = pin
        with pytest.raises(freenove.PlanError):
            freenove.compile_plan(devices)


def test_active_low_constructor(monkeypatch):
    captured = {}

    def rgb(*pins, **options):
        captured.update(pins=pins, **options)
        return nullcontext(SimpleNamespace())

    monkeypatch.setitem(sys.modules, "gpiozero", SimpleNamespace(RGBLED=rgb))
    monkeypatch.setitem(
        sys.modules,
        "gpiozero.pins.lgpio",
        SimpleNamespace(LGPIOFactory=lambda chip: SimpleNamespace(close=lambda: None)),
    )
    monkeypatch.setitem(sys.modules, "smbus2", SimpleNamespace(SMBus=lambda bus: nullcontext(None)))
    monkeypatch.setattr(shuttle_hardware, "_PCF8574Lcd1602", lambda *a, **kw: None)
    console = shuttle_hardware.ShuttleObservationConsole()
    console._devices.close()
    assert captured["pins"] == (5, 6, 13)
    assert captured["active_high"] is shuttle_build.RGB_ACTIVE_HIGH


@pytest.mark.parametrize(
    "kit, profile, count",
    [("", "pi4b-feedback-console-v1", 0), ("fnk0025", "pi4b-fnk0025-anode-v1", 53)],
)
def test_variant_and_cli_are_bound(kit, profile, count):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "piguard.bringup.cli", "--dry-run", "--task-id", shuttle_build.BUILD_ID],
        env={**os.environ, "PIGUARD_KIT": kit},
        capture_output=True,
        check=True,
    )
    state = json.loads(result.stdout)
    assert state["profile_id"] == profile
    assert state["evidence_mode"] == "simulation" and state["status"] == "COMPLETE"
    assert len(state["verified_indices"]) == 5
    assert len(state.get("assembly", {}).get("actions", [])) == count
    assert len(json.dumps(state)) < 65536


def test_unknown_kit_cannot_silently_change_rgb_polarity():
    result = subprocess.run(
        [sys.executable, "-B", "-c", "import piguard.bringup.shuttle_build"],
        env={**os.environ, "PIGUARD_KIT": "fnk0026"},
        capture_output=True,
    )
    assert result.returncode != 0
    assert b"Unknown PIGUARD_KIT" in result.stderr


def test_packaged_companion_is_source_only_and_runs_without_studio(tmp_path):
    source = Path(__file__).resolve().parents[1]
    archive = tmp_path / "companion.tgz"
    subprocess.run([sys.executable, source / "scripts" / "package-freenove.py", archive], check=True)
    with tarfile.open(archive) as package:
        assert all(m.isfile() and m.name.endswith(".py") and not m.uname and not m.gname for m in package)
        assert "piguard/tasks/collect_offline_grpo.py" not in package.getnames()
        package.extractall(tmp_path, filter="data")
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "piguard.bringup.cli", "--dry-run", "--task-id", shuttle_build.BUILD_ID],
        cwd=tmp_path,
        env={"PIGUARD_KIT": "fnk0025"},
        capture_output=True,
        check=True,
    )
    state = json.loads(result.stdout)
    assert state["assembly"]["revision"] == "FNK0025-830-r2"
    assert state["evidence_mode"] == "simulation" and state["status"] == "COMPLETE"


def test_verifier_refuses_incompatible_handoff(monkeypatch, shuttle):
    monkeypatch.setattr(engine, "FREENOVE", True)
    result = engine.validate_hardware_design(shuttle, [])
    assert result["valid"]
    result = engine.validate_hardware_design(
        [{"name": "motion", "device_type": "pir", "pins": {"pin": 21}, "params": {}}], []
    )
    assert not result["valid"] and result["violations"][0]["rule"] == "KIT_LAYOUT_UNAVAILABLE"
    spec = {
        "devices": shuttle,
        "hardware_profile": {
            **shuttle_build.hardware_profile(),
            "rgb_active_high": not shuttle_build.RGB_ACTIVE_HIGH,
        },
    }
    assert engine.validate_studio_pinout(spec)["violations"][0]["rule"] == "PI_PROFILE_MISMATCH"
    spec["hardware_profile"] = {**shuttle_build.hardware_profile(), "assembly_revision": "stale"}
    assert engine.validate_studio_pinout(spec)["violations"][0]["rule"] == "PI_PROFILE_MISMATCH"
