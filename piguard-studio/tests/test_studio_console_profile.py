import json
import shutil
import subprocess
from contextlib import contextmanager

import pytest
import verifier_engine as verifier
from mcp_codegen import build_mcp_manifest, validate_mcp_manifest
from mcp_runtime import _build_live_virtual_board
from pdf_export import build_project_guide_pdf
from piguard.bench.scenario import DeviceConfig
from piguard.bringup import cli
from piguard.bringup.shuttle_build import hardware_profile
from piguard.bringup.shuttle_verifier import make_verifier
from piguard.bringup.verifier import BringUpVerifier

FIXTURE_PAIRING_SECRET = "p" * 43
FIXTURE_SESSION = "pg-" + "0" * 24


def device(kind, name, pins=None, **extra):
    return {"device_type": kind, "name": name, "pins": pins or {}, **extra}


@pytest.mark.parametrize("pin", [5, "6", 13])
def test_console_rgb_conflict_names_owner_and_project_role(pin):
    result = verifier.validate_hardware_design(
        [
            device("led", "beacon", {"pin": pin}),
            device("button", "stop", {"pin": 21}),
        ],
        ["led", "button"],
    )
    assert not result["valid"]
    conflict = next(v for v in result["violations"] if v["owner"] == "console.rgb")
    assert conflict["role"] == "beacon.pin"
    assert conflict["pin"] == int(pin)
    assert conflict["suggested_pins"] == [17, 25, 23]
    assert result["normalized_devices"][0]["pins"]["pin"] == int(pin)


@pytest.mark.parametrize("value", [True, False, 17.9])
def test_malformed_pin_is_rejected_before_gpio_coercion(value):
    result = verifier.validate_hardware_design([device("led", "beacon", {"pin": value})], ["led"])
    assert result["violations"][0]["rule"] == "INVALID_PIN_VALUE"
    with pytest.raises(ValueError):
        DeviceConfig.from_dict(device("led", "beacon", {"pin": value}))


@pytest.mark.parametrize(
    "override,rule",
    [
        ({"address": "0x27"}, "I2C_ADDRESS_COLLISION"),
        ({"address": "39", "i2c_bus": 0}, "UNSUPPORTED_I2C_BUS"),
        ({"address": 0x26, "shared_with": "console.lcd"}, "INVALID_SHARED_RESOURCE"),
        ({"address": 0x27, "shared_with": "console.gpio"}, "INVALID_SHARED_RESOURCE"),
        ({"address": 0x27, "i2c_bus": True}, "UNSUPPORTED_I2C_BUS"),
        ({"shared_with": "console.lcd", "params": {"shared_with": "other"}}, "INVALID_SHARED_RESOURCE"),
    ],
)
def test_i2c_ownership_rejects_implicit_or_inconsistent_sharing(override, rule):
    result = verifier.validate_hardware_design([device("lcd1602", "panel", **override)], ["lcd1602"])
    assert not result["valid"]
    assert rule in {v["rule"] for v in result["violations"]}


def test_one_shared_console_lcd_and_separate_project_addresses():
    parts = ["lcd1602", "adc"]
    panel = device("lcd1602", "panel", address="0x27", shared_with="console.lcd")
    project = [panel, device("lcd1602", "secondary", address=0x26), device("adc", "knob", address="0x48")]
    result = verifier.validate_hardware_design(project, parts)
    assert result["valid"], result["violations"]
    assert result["hardware_profile"]["id"] == "pi4b-feedback-console-v1"
    assert result["normalized_devices"][0]["shared_with"] == "console.lcd"
    assert all(d["i2c_bus"] == 1 for d in result["normalized_devices"])
    duplicate_alias = device("lcd1602", "second_role", address=39, shared_with="console.lcd")
    result = verifier.validate_hardware_design([panel, duplicate_alias], parts)
    assert not result["valid"]
    assert any(v["rule"] == "I2C_ADDRESS_COLLISION" and v["address"] == 39 for v in result["violations"])


def test_defaults_preserve_named_resources_when_gpio_pool_is_exhausted():
    parts = list(verifier.REQUIRED_PIN_KEYS)
    defaults = verifier.auto_assign_default_devices(parts)
    assert set(parts) == {d["device_type"] for d in defaults}
    pins = [pin for d in defaults for pin in d["pins"].values()]
    assert not set(pins) & {0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13}
    assert len(set(pins)) == len(pins) == 16
    result = verifier.validate_hardware_design(defaults, parts)
    assert not result["valid"]
    assert [v["rule"] for v in result["violations"]] == ["GPIO_POOL_EXHAUSTED"]
    assert result["violations"][0]["role"] == "indexer_stepper.in4"


def test_design_cache_keys_record_policy_and_shared_identity(tmp_path):
    lcd = device("lcd1602", "panel", address=39)
    explicit = {**lcd, "shared_with": "console.lcd"}
    legacy_key = "5bc022196dcd88b6f8b87107"  # pre-profile cache key for this exact device
    cache = verifier.VerifierMemoryDB(tmp_path / "designs.sqlite")
    assert cache.canonical_hash([lcd], ["lcd1602"]) != legacy_key
    assert cache.canonical_hash([lcd], ["lcd1602"]) != cache.canonical_hash([explicit], ["lcd1602"])


def test_payload_preserves_shared_identity_in_spec_scenarios_steps_and_mcp():
    parts = ["lcd1602", "adc"]
    config = [device("lcd1602", "panel", shared_with="console.lcd"), device("adc", "knob")]
    result = verifier.validate_hardware_design(config, parts)
    assert result["valid"], result["violations"]
    _, payload, _ = verifier.build_diy_task_payload("Sensor panel", "Read a sensor", result["normalized_devices"])
    spec = payload.pinout_spec
    assert spec["hardware_profile"]["id"] == "pi4b-feedback-console-v1"
    assert spec["devices"][0]["shared_with"] == "console.lcd"
    assert payload.visible_scenarios[0].to_dict()["board_spec"]["devices"][0]["shared_with"] == "console.lcd"
    mcp_board = _build_live_virtual_board(payload.task_id, spec)
    assert mcp_board.scenario.board_spec.devices[0].shared_with == "console.lcd"
    steps = BringUpVerifier(spec).snapshot()["steps"]
    assert next(step for step in steps if step["device_name"] == "panel")["shared_with"] == "console.lcd"
    manifest = build_mcp_manifest(spec)
    assert manifest["hardware_profile"]["id"] == "pi4b-feedback-console-v1"
    assert manifest["shared_device_bindings"] == {"panel": "console.lcd"}
    assert validate_mcp_manifest({**manifest, "shared_device_bindings": {}}, spec)["valid"] is False


def test_console_ack_does_not_satisfy_an_adc_or_hide_an_unexpected_address():
    spec = {"hardware_profile": hardware_profile(), "devices": [device("adc", "knob", address=0x48, i2c_bus=1)]}
    wiring = BringUpVerifier(spec)
    assert wiring.evaluate_probe([], ["0x27"])["status"] == "YELLOW"
    state = wiring.evaluate_probe([], ["0x27", "0x48", "0x49"])
    assert state["status"] == "RED" and "0x49" in state["last_error"]
    assert wiring.evaluate_probe([], ["0x27", "0x48"])["status"] == "COMPLETE"


def test_cli_rejects_an_archived_conflict_before_opening_gpio(tmp_path, monkeypatch):
    spec = tmp_path / "legacy.json"
    spec.write_text(json.dumps({"devices": [device("led", "beacon", {"pin": 5})]}))
    monkeypatch.setattr(cli, "PiBringUpConsole", lambda *a, **k: pytest.fail("A conflicting plan opened GPIO"))
    with pytest.raises(SystemExit, match="BCM 5"):
        cli.main(["--pinout-json", str(spec)])


@pytest.mark.parametrize("regressed", [False, True])
def test_paired_dry_run_restores_previously_verified_wiring(monkeypatch, regressed):
    spec = {
        "devices": [
            device("button", "stop", {"pin": 17}),
            device("adc", "knob", address="0x48"),
            device("led", "first", {"pin": 21}),
            device("led", "second", {"pin": 23}),
        ]
    }
    wiring = BringUpVerifier(spec)
    wiring.evaluate_probe({17}, set())
    state = wiring.evaluate_probe({17}, {"0x48"})
    if regressed:
        state = wiring.evaluate_probe({17}, set())
    assert state["verified_indices"] == [1, 2]
    assert state["regressed_step"] == (2 if regressed else None)
    session = {"task_id": "archive", "pinout_spec": spec, "evidence_mode": "simulation", "profile_id": None}
    heartbeats = []
    delays = []

    def api(_url, payload=None, *, headers):
        assert headers == {"X-PiGuard-Pairing-Secret": FIXTURE_PAIRING_SECRET}
        if payload is not None:
            assert payload["evidence_mode"] == "simulation"
            assert payload["i2c_addresses"] == ["0x48"], "Resume dropped previously verified I²C wiring"
            assert 17 in payload["active_gpio_pins"], "Resume dropped previously verified GPIO wiring"
            heartbeats.append(payload)
            assert len(heartbeats) <= 3, "The dry run did not advance"
            wiring.evaluate_probe(payload["active_gpio_pins"], payload["i2c_addresses"])
        return {**session, "state": wiring.snapshot()}

    monkeypatch.setenv("PIGUARD_PAIRING_SECRET", FIXTURE_PAIRING_SECRET)
    monkeypatch.setattr(cli, "_http_json", api)
    monkeypatch.setattr(cli.time, "sleep", delays.append)
    assert (
        cli.main(
            ["--connect", "http://127.0.0.1", "--session", FIXTURE_SESSION, "--dry-run", "--poll-interval-s", "0"]
        )
        == 0
    )
    assert wiring.snapshot()["verified_indices"] == [1, 2, 3, 4]
    assert wiring.snapshot()["lcd_line1"] == "SIMULATION ONLY"
    assert len(delays) == len(heartbeats) - 1
    assert all(delay > 0 for delay in delays)


def test_generic_wiring_telemetry_names_the_evidence_on_completion():
    spec = {"hardware_profile": hardware_profile(), "devices": [device("led", "beacon", {"pin": 17})]}
    for mode, label in (("hardware", "PROBES COMPLETE"), ("simulation", "PRACTICE PASS")):
        state = make_verifier("custom_project", spec, mode).evaluate_probe([17], [])
        assert state["status"] == "COMPLETE"
        assert state["lcd_line0"] == label


def test_stored_profile_is_checked_again_before_physical_use():
    devices = [device("led", "beacon", {"pin": 17})]
    assert verifier.validate_studio_pinout({"devices": devices}, require_profile=False)["valid"]
    assert not verifier.validate_studio_pinout({"devices": devices})["valid"]
    spec = {"hardware_profile": hardware_profile(), "devices": devices}
    assert verifier.validate_studio_pinout(spec)["valid"]
    changed = {**spec, "hardware_profile": {**spec["hardware_profile"], "rgb_pins": [4, 6, 13]}}
    assert verifier.validate_studio_pinout(changed)["violations"][0]["rule"] == "PI_PROFILE_MISMATCH"
    changed = {**spec, "devices": [device("led", "beacon", {"pin": 5})]}
    assert verifier.validate_studio_pinout(changed)["violations"][0]["rule"] == "CONSOLE_GPIO_CONFLICT"


def test_profiled_generic_companion_checks_availability_and_releases_gpio(monkeypatch, capsys):
    spec = {
        "hardware_profile": hardware_profile(),
        "devices": [
            device("led", "beacon", {"pin": 17}),
            device("adc", "knob", address=0x48),
        ],
    }
    wiring = BringUpVerifier(spec)
    session = {
        "task_id": "custom_123",
        "pinout_spec": spec,
        "state": wiring.snapshot(),
        "evidence_mode": "hardware",
        "profile_id": "pi4b-feedback-console-v1",
    }
    events = []

    @contextmanager
    def lock():
        events.append("lock")
        yield
        events.append("unlock")

    class Console:
        def __init__(self, _spec, **kwargs):
            assert events == ["lock", ("availability", [17])]
            assert not kwargs["dry_run"]

        def indicate_connected(self, *args, **kwargs):
            pass

        def render_state(self, _state):
            pass

        def probe_inputs(self, pins, **kwargs):
            assert pins == [17]
            gpio = {17} if wiring.current_idx else set()
            return gpio, {"0x27", "0x48"}

        def close(self):
            events.append("close")

    def api(_url, payload=None, *, headers):
        assert headers == {"X-PiGuard-Pairing-Secret": FIXTURE_PAIRING_SECRET}
        if payload is None:
            return session
        assert payload["evidence_mode"] == "hardware"
        assert payload["profile_id"] == "pi4b-feedback-console-v1"
        state = wiring.evaluate_probe(payload["active_gpio_pins"], payload["i2c_addresses"])
        return {**session, "state": state}

    monkeypatch.setenv("PIGUARD_PAIRING_SECRET", FIXTURE_PAIRING_SECRET)
    monkeypatch.setattr(cli, "_http_json", api)
    monkeypatch.setattr(cli, "acquire_hardware_lock", lock)
    monkeypatch.setattr(cli, "validate_hardware_availability", lambda pins: events.append(("availability", pins)))
    monkeypatch.setattr(cli, "PiBringUpConsole", Console)
    assert cli.main(["--connect", "http://127.0.0.1", "--session", FIXTURE_SESSION]) == 0
    assert events == ["lock", ("availability", [17]), "close", "unlock"]
    assert "Physical qualification is pending" in capsys.readouterr().out


def test_profiled_pdf_keeps_shared_lcd_without_shuttle_instructions():
    pdftotext = shutil.which("pdftotext")
    if pdftotext is None:
        pytest.skip("PDF text checks require Poppler")
    spec = {
        "hardware_profile": hardware_profile(),
        "devices": [
            device("lcd1602", "panel", address=0x27, i2c_bus=1, shared_with="console.lcd"),
        ],
    }
    pdf = build_project_guide_pdf(
        title="Sensor Panel",
        summary="Show a reading",
        task_id="custom_panel",
        mode="diy",
        pinout_spec=spec,
        steps=BringUpVerifier(spec).snapshot()["steps"],
        rubric=None,
        simulation=None,
        code="",
    )
    rendered = subprocess.run([pdftotext, "-", "-"], input=pdf, capture_output=True, check=True).stdout.decode()
    assert "shared console LCD" in rendered
    assert "shuttle_runner" not in rendered
    assert "--task-id custom_panel" not in rendered
    assert "Open the project in Studio to practice the wiring in simulation" in " ".join(rendered.split())
    assert "PRACTICE GUIDE" in rendered
    assert "VERIFIED SIMULATION" not in rendered
