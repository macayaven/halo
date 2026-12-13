"""CLI entrypoint for real-time Raspberry Pi physical wiring bring-up verification."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from piguard.bringup.hardware_pi import PiBringUpConsole
from piguard.tasks.blind_challenge import generate_blind_challenge
from piguard.tasks.hard_generator import generate_hard_dataset

_CANDIDATE_PROBE_PINS = [4, 5, 6, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]


def _load_pinout_spec(task_id: str | None, pinout_json: str | None) -> dict[str, Any]:
    if pinout_json:
        return json.loads(Path(pinout_json).read_text(encoding="utf-8"))
    _, hard_test = generate_hard_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=2027)
    blind_tasks = generate_blind_challenge(per_family=12, seed=4049)
    all_tasks = [*hard_test, *blind_tasks]
    if not task_id:
        return all_tasks[0].pinout_spec
    for t in all_tasks:
        if t.task_id == task_id:
            return t.pinout_spec
    raise SystemExit(f"Task ID {task_id!r} not found in Hard/Blind VirtualPiBench splits.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for PiBringUpConsole."""
    p = argparse.ArgumentParser(description="Freenove LCD1602 + RGB LED physical wiring verifier.")
    p.add_argument("--task-id", default=None, help="VirtualPiBench Hard or Blind task_id.")
    p.add_argument("--pinout-json", default=None, help="Optional JSON file containing a pinout_spec object.")
    p.add_argument("--dry-run", action="store_true", help="Simulate step-by-step wiring probes without Pi hardware.")
    p.add_argument("--lcd-addr", default="0x27", help="PCF8574 I2C address (hex), default 0x27.")
    p.add_argument("--rgb-pins", default="5,6,13", help="BCM pins for R,G,B LED channels.")
    p.add_argument("--poll-interval-s", type=float, default=0.25, help="Hardware polling cadence in seconds.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run Freenove bring-up verification loop until all substeps pass."""
    args = parse_args(argv)
    spec = _load_pinout_spec(args.task_id, args.pinout_json)
    rgb = tuple(int(x.strip()) for x in args.rgb_pins.split(","))
    if len(rgb) != 3:
        raise SystemExit("--rgb-pins must contain exactly 3 BCM pin numbers.")
    lcd_addr = int(args.lcd_addr, 16) if args.lcd_addr.lower().startswith("0x") else int(args.lcd_addr)

    console = PiBringUpConsole(spec, dry_run=args.dry_run, lcd_addr=lcd_addr, rgb_pins=rgb)
    try:
        initial = console.verifier.snapshot()
        console.render_state(initial)
        if args.dry_run:
            sim_pins: set[int] = set()
            sim_i2c: set[str] = set()
            while console.verifier.status != "COMPLETE":
                step = console.verifier.steps[console.verifier.current_idx]
                if step.bus == "i2c" and step.i2c_address:
                    sim_i2c.add(step.i2c_address)
                else:
                    sim_pins.update(step.expected_pins)
                console.poll_once(_CANDIDATE_PROBE_PINS, simulated_gpio=sim_pins, simulated_i2c=sim_i2c)
            sys.stdout.write(json.dumps(console.verifier.snapshot(), indent=2) + "\n")
            return 0

        while console.verifier.status != "COMPLETE":
            console.poll_once(_CANDIDATE_PROBE_PINS)
            time.sleep(args.poll_interval_s)
        return 0
    finally:
        console.close()


if __name__ == "__main__":
    raise SystemExit(main())
