"""Revision-bound wiring practice and the shared project breadboard layout."""

from unittest.mock import patch

import app as studio
import pytest
from fastapi.testclient import TestClient
from piguard.bringup import BringUpVerifier
from piguard.bringup.shuttle_build import BUILD_ID


@pytest.mark.parametrize("task_id", ["test_ht1_002", BUILD_ID])
def test_practice_rejects_stale_revision_before_constructing_verifier(task_id):
    client = TestClient(studio.app)
    project = client.get(f"/api/studio/project/{task_id}").json()
    revision = project["pinout_revision"]
    with patch.object(studio, "make_verifier", side_effect=AssertionError("stale pinout reached verifier")):
        initial = client.get(f"/api/bringup/{task_id}", params={"pinout_revision": "stale"})
        probe = client.post(
            "/api/bringup/probe",
            json={"task_id": task_id, "pinout_revision": "stale", "verified_indices": [1]},
        )
    for result in (initial, probe):
        assert result.status_code == 409
        assert result.json()["detail"]["code"] == "stale_proposal"

    legacy = client.get(f"/api/bringup/{task_id}")
    bound = client.get(f"/api/bringup/{task_id}", params={"pinout_revision": revision})
    assert bound.status_code == legacy.status_code == 200
    assert bound.json() == legacy.json()
    assert bound.json()["pinout_revision"] == revision

    step = bound.json()["current_step"]
    observation = {"task_id": task_id, "active_gpio_pins": step["expected_pins"]}
    if step["i2c_address"]:
        observation["i2c_addresses"] = [step["i2c_address"]]
    result = client.post("/api/bringup/probe", json={**observation, "pinout_revision": revision})
    assert result.status_code == 200
    assert result.json()["verified_indices"] == [1]
    assert result.json() == client.post("/api/bringup/probe", json=observation).json()
    assert client.get(f"/api/bringup/{task_id}", params={"pinout_revision": revision}).json()["verified_indices"] == []


def test_rc522_bus_connections_are_displayed_without_probing_reserved_gpio():
    verifier = BringUpVerifier(
        {"enable_spi": True, "devices": [{"name": "badge", "device_type": "mfrc522", "pins": {"rst": 27}}]}
    )
    step = verifier.snapshot()["current_step"]
    assert {
        route["signal"]["name"]: (route["signal"]["bcm"], route["signal"]["physPin"])
        for route in step["breadboard"]["routes"]
    } == {
        "SDA / CE0": (8, 24),
        "SCK": (11, 23),
        "MOSI": (10, 19),
        "MISO": (9, 21),
        "rst": (27, 13),
    }
    assert step["expected_pins"] == [27]
    assert "3.3 V" in step["instruction"]
    assert "GND" in step["instruction"]
    assert verifier.evaluate_probe([27])["status"] == "COMPLETE"


def test_full_kit_layout_routes_each_signal_to_its_own_terminal_strip():
    devices = [
        {"device_type": name, "name": name, **configuration}
        for name, configuration in [
            ("button", {"pins": {"pin": 23}}),
            ("lcd1602", {"address": "0x26"}),
            ("dht11", {"pins": {"pin": 4}}),
            ("hcsr04", {"pins": {"trigger": 17, "echo": 22}}),
            ("pir", {"pins": {"pin": 18}}),
            ("mpu6050", {"address": "0x68"}),
            ("adc", {"address": "0x48"}),
            ("mfrc522", {"pins": {"rst": 27}}),
            ("relay", {"pins": {"pin": 12}}),
            ("buzzer", {"pins": {"pin": 14}}),
            ("led", {"pins": {"pin": 6}}),
            ("servo_sg90", {"pins": {"pin": 15}}),
            ("motor_l293d", {"pins": {"in1": 16, "in2": 24, "en": 25}}),
            ("stepper_28byj48", {"pins": {"in1": 19, "in2": 20, "in3": 21, "in4": 26}}),
        ]
    ]
    steps = BringUpVerifier({"enable_i2c": True, "enable_spi": True, "devices": devices}).snapshot()["steps"]
    occupied = set()
    holes = set()
    previous_tap = {}
    for step in steps:
        layout = step["breadboard"]
        assert layout["slot"] is not None, step["device_name"]
        slot = layout["slot"]
        routes = layout["routes"]
        assert [(route["signal"]["name"], route["signal"]["bcm"]) for route in routes] == [
            (signal["name"], signal["bcm"]) for signal in step["signals"]
        ]
        for col in range(slot["col"], slot["col"] + slot["width"]):
            strip = (slot["bank"], col)
            assert 22 <= col <= 63
            assert strip not in occupied
            occupied.add(strip)
        for route in routes:
            pin = route["signal"]["physPin"]
            source = route["source"]
            destination = route["destination"]
            if pin in previous_tap:
                assert route["sourceKind"] == "project"
                assert source == previous_tap[pin]
            else:
                assert route["sourceKind"] == "breakout"
                assert source == {"col": (pin + 1) // 2, "row": "a" if pin % 2 else "j"}
            assert destination["row"] == slot["wireRow"]
            assert slot["col"] <= destination["col"] < slot["col"] + slot["width"]
            previous_tap[pin] = {"col": destination["col"], "row": "a" if slot["bank"] == "top" else "j"}
            for hole in (source, destination):
                coord = (hole["row"], hole["col"])
                assert coord not in holes
                holes.add(coord)
    by_type = {step["device_type"]: step for step in steps}
    assert [signal["name"] for signal in by_type["hcsr04"]["signals"]] == ["trigger", "echo"]
    assert [signal["name"] for signal in by_type["motor_l293d"]["signals"]] == ["in1", "in2", "en"]
    assert [signal["name"] for signal in by_type["stepper_28byj48"]["signals"]] == ["in1", "in2", "in3", "in4"]


def test_two_virtual_rc522_readers_leave_chip_select_unassigned():
    steps = BringUpVerifier(
        {
            "enable_spi": True,
            "devices": {
                "first": {"device_type": "mfrc522", "pins": {"rst": 17}},
                "second": {"device_type": "mfrc522", "pins": {"rst": 27}},
            },
        }
    ).snapshot()["steps"]
    for step, reset in zip(steps, (17, 27), strict=True):
        assert {signal["bcm"] for signal in step["signals"]} == {9, 10, 11, reset}
        assert "distinct chip select" in step["instruction"]
        assert step["expected_pins"] == [reset]
    assert [route["sourceKind"] for route in steps[1]["breadboard"]["routes"]] == [
        "project",
        "project",
        "project",
        "breakout",
    ]


def test_small_plans_keep_three_groups_spread_across_the_board():
    steps = BringUpVerifier(
        {"devices": {str(pin): {"device_type": "led", "pins": {"pin": pin}} for pin in range(17, 23)}}
    ).snapshot()["steps"]
    slots = [step["breadboard"]["slot"] for step in steps]
    assert [slot["col"] for slot in slots] == [22, 22, 40, 40, 58, 58]


def test_dense_layout_compacts_and_leaves_excess_steps_with_textual_signals():
    steps = BringUpVerifier(
        {
            "enable_i2c": True,
            "devices": [
                {"name": f"display_{address:02x}", "device_type": "lcd1602", "address": address}
                for address in range(0x20, 0x3E)
            ],
        }
    ).snapshot()["steps"]
    terminal_strips = set()
    for index, step in enumerate(steps):
        diagram = step["breadboard"]
        assert [signal["name"] for signal in step["signals"]] == ["SDA", "SCL"]
        if index >= 28:
            assert diagram == {"slot": None, "routes": []}
            continue
        slot = diagram["slot"]
        assert (slot["col"], slot["width"]) == (22 + 3 * (index // 2), 3)
        assert len(diagram["routes"]) == 2
        for route in diagram["routes"]:
            terminal = (route["destination"]["row"], route["destination"]["col"])
            assert 22 <= terminal[1] <= 63
            assert terminal not in terminal_strips
            terminal_strips.add(terminal)


def test_practice_keeps_the_private_project_ownership_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("PIGUARD_PUBLIC_ORIGIN", "https://studio.example.test")
    monkeypatch.setenv("PIGUARD_VISITOR_DB_PATH", str(tmp_path / "visitor.sqlite"))
    with (
        TestClient(studio.app, base_url="https://studio.example.test") as owner,
        TestClient(studio.app, base_url="https://studio.example.test") as visitor,
    ):
        owner.get("/")
        visitor.get("/")
        project = owner.post(
            "/api/studio/diy/validate",
            json={
                "title": "Private wiring practice",
                "available_parts": ["pir"],
                "devices": [{"device_type": "pir", "name": "motion", "pins": {"pin": 17}}],
            },
        ).json()
        assert project["valid"]
        task_id, revision = project["task_id"], project["pinout_revision"]
        request = {"task_id": task_id, "pinout_revision": revision, "active_gpio_pins": [17]}
        assert owner.get(f"/api/bringup/{task_id}", params={"pinout_revision": revision}).status_code == 200
        assert owner.post("/api/bringup/probe", json=request).json()["status"] == "COMPLETE"
        assert visitor.get(f"/api/bringup/{task_id}", params={"pinout_revision": revision}).status_code == 404
        assert visitor.post("/api/bringup/probe", json=request).status_code == 404
