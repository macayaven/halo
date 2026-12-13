"""CPU unit tests for Freenove BringUpVerifier and dry-run CLI."""

from __future__ import annotations

import json

from piguard.bringup import BringUpVerifier, build_bringup_steps
from piguard.bringup.cli import main as bringup_cli_main
from piguard.tasks.blind_challenge import generate_blind_challenge
from piguard.tasks.hard_generator import generate_hard_dataset


def test_build_steps_from_hard_and_blind_pinouts() -> None:
    _, hard_test = generate_hard_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=2027)
    blind_tasks = generate_blind_challenge(per_family=12, seed=4049)

    for task in (hard_test[0], blind_tasks[0]):
        steps = build_bringup_steps(task.pinout_spec)
        assert len(steps) >= 3
        for s in steps:
            assert len(s.lcd_line0) <= 16
            assert len(s.lcd_line1) <= 16
            assert s.instruction


def test_bringup_yellow_red_green_complete_and_i2c_flow() -> None:
    spec = {
        "enable_i2c": True,
        "devices": [
            {"device_type": "button", "name": "estop", "pins": {"pin": 17}, "address": None},
            {"device_type": "mpu6050", "name": "imu", "pins": {}, "address": 104},
            {"device_type": "relay", "name": "fan_relay", "pins": {"pin": 22}, "address": None},
        ],
    }
    verifier = BringUpVerifier(spec)
    assert verifier.status == "YELLOW"
    assert verifier.steps[0].device_name == "estop"

    # 1. Idle probe -> stays YELLOW on step 1
    s1 = verifier.evaluate_probe(set(), set())
    assert s1["status"] == "YELLOW"
    assert len(s1["lcd_line0"]) <= 16 and len(s1["lcd_line1"]) <= 16

    # 2. Wrong GPIO -> RED catching exact unexpected pin
    s2 = verifier.evaluate_probe({27}, set())
    assert s2["status"] == "RED"
    assert "WRONG PIN" in s2["lcd_line0"]
    assert "27" in s2["lcd_line1"]

    # 3. Fix GPIO -> GREEN, advances to I2C IMU
    s3 = verifier.evaluate_probe({17}, set())
    assert s3["status"] == "GREEN"
    assert "PASS" in s3["lcd_line1"]

    # 4. Wrong I2C address -> RED
    s4 = verifier.evaluate_probe({17}, {"0x77"})
    assert s4["status"] == "RED"
    assert "WRONG I2C" in s4["lcd_line0"]

    # 5. Correct I2C address -> GREEN, advances to relay
    s5 = verifier.evaluate_probe({17}, {"0x68"})
    assert s5["status"] == "GREEN"

    # 6. Complete relay wiring -> COMPLETE
    s6 = verifier.evaluate_probe({17, 22}, {"0x68"})
    assert s6["status"] == "COMPLETE"
    assert s6["verified_indices"] == [1, 2, 3]
    assert json.dumps(s6)


def test_bringup_cli_dry_run_end_to_end(capsys) -> None:
    rc = bringup_cli_main(["--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[COMPLETE]" in out
