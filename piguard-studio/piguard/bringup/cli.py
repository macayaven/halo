"""CLI entrypoint for real-time Raspberry Pi physical wiring bring-up verification."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from typing import Any

from verifier_engine import validate_studio_pinout

from piguard.bringup.hardware_pi import PiBringUpConsole
from piguard.bringup.pairing import NoPairingRedirect, pairing_headers, session_endpoint
from piguard.bringup.shuttle_build import (
    BUILD_ID,
    FREENOVE,
    LCD_BUS,
    PROFILE_ID,
    RGB_ACTIVE_HIGH,
    SOURCE_TASK_ID,
    acquire_hardware_lock,
    shuttle_pinout,
    validate_profile,
)
from piguard.bringup.shuttle_hardware import (
    ShuttleObservationConsole,
    validate_hardware_availability,
)
from piguard.bringup.shuttle_verifier import make_verifier
from piguard.tasks.blind_challenge import generate_blind_challenge
from piguard.tasks.hard_generator import generate_hard_dataset


def _load_pinout_spec(task_id: str | None, pinout_json: str | None) -> dict[str, Any]:
    if pinout_json:
        return json.loads(Path(pinout_json).read_text(encoding="utf-8"))
    _, hard_test = generate_hard_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=2027)
    blind_tasks = generate_blind_challenge(per_family=12, seed=4049)
    all_tasks = [*hard_test, *blind_tasks]
    if not task_id:
        return all_tasks[0].pinout_spec
    if task_id == BUILD_ID:
        sources = (task for task in hard_test if task.task_id == SOURCE_TASK_ID)
        return shuttle_pinout(next(sources).pinout_spec)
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
    p.add_argument("--i2c-bus", type=int, default=LCD_BUS, help="LCD I²C bus (default 1).")
    p.add_argument("--lcd-addr", default="0x27", help="PCF8574 I2C address (hex), default 0x27.")
    p.add_argument("--rgb-pins", default="5,6,13", help="BCM pins for R,G,B LED channels.")
    p.add_argument("--poll-interval-s", type=float, default=0.25, help="Hardware polling cadence in seconds.")
    p.add_argument("--connect", default=None, help="PiGuard Studio base URL for live cloud or LAN pairing.")
    p.add_argument("--session", default=None, help="Live bring-up pairing session ID from PiGuard Studio.")
    p.add_argument(
        "--common-anode",
        action="store_true",
        default=not RGB_ACTIVE_HIGH,
        help="Active-low RGB. Automatic for the FNK0025 common-anode profile.",
    )
    return p.parse_args(argv)


_WIRING_HEARTBEAT_INTERVAL_S = 1.5
_WIRING_HEARTBEAT_TIMEOUT_S = 2.0


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 10.0,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = dict(headers or {})
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    with urllib.request.build_opener(NoPairingRedirect()).open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@contextmanager
def _wiring_keepalive(url: str | None, identity: dict[str, str], transport):
    if url is None:
        yield
        return

    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(_WIRING_HEARTBEAT_INTERVAL_S):
            try:
                # The foreground owns step state and submits every observation.
                transport(url, identity, timeout=_WIRING_HEARTBEAT_TIMEOUT_S)
            except urllib.error.HTTPError as error:
                error.close()
            except (OSError, ValueError):
                pass

    worker = threading.Thread(target=heartbeat, name="shuttle-wiring-heartbeat", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join(timeout=_WIRING_HEARTBEAT_TIMEOUT_S + 1.0)
        if worker.is_alive():
            raise RuntimeError("The wiring heartbeat did not stop. Start a new session before handoff.")


def _run_shuttle(args, rgb, lcd_addr, *, session_url=None, initial=None, transport=None) -> int:
    mode = "simulation" if args.dry_run else "hardware"
    try:
        validate_profile(
            rgb_pins=rgb, rgb_active_high=not args.common_anode, lcd_bus=args.i2c_bus, lcd_address=lcd_addr
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    spec = _load_pinout_spec(BUILD_ID, None)
    if args.pinout_json and _load_pinout_spec(None, args.pinout_json) != spec:
        raise SystemExit("Pinout override differs from the versioned Pi 4B shuttle. Remove --pinout-json.")
    if initial is not None:
        if initial.get("task_id") != BUILD_ID or initial.get("pinout_spec") != spec:
            raise SystemExit("Paired session task or pinout differs from the versioned Pi 4B shuttle.")
        if initial.get("evidence_mode") != mode or initial.get("profile_id") != PROFILE_ID:
            raise SystemExit(f"Select {mode} with profile {PROFILE_ID} in the paired session.")
        if initial.get("hardware_handoff"):
            raise SystemExit("This session already released IO. Start a new wiring session.")

    identity = {"profile_id": PROFILE_ID, "evidence_mode": mode}
    hb_url = f"{session_url}/heartbeat" if session_url is not None else None
    local = make_verifier(BUILD_ID, spec, mode)
    state = initial["state"] if initial is not None else local.snapshot()
    revision = initial.get("session_revision") if initial is not None else None
    if args.dry_run:
        while step := state["current_step"]:
            pins, address = step["expected_pins"], step["i2c_address"]
            addresses = [address] if address else []
            if hb_url is None:
                state = local.evaluate_probe(pins, addresses)
            else:
                response = transport(
                    hb_url,
                    {
                        **identity,
                        "active_gpio_pins": pins,
                        "i2c_addresses": addresses,
                        "session_revision": revision,
                    },
                )
                state, revision = response["state"], response.get("session_revision")
        sys.stdout.write(json.dumps(state, indent=2) + "\n")
        return 0

    if not sys.stdin.isatty():
        raise SystemExit("Physical shuttle wiring requires an operator at an interactive Pi terminal.")
    try:
        with _wiring_keepalive(hb_url, identity, transport):
            if FREENOVE:
                sys.stdout.write(
                    "FNK0025 common-anode RGB. Check the sonar divider and confirm 3.3 V-safe LCD signals "
                    "on SDA and SCL before proceeding.\n"
                )
            if (
                input("Keep motor supply disconnected throughout wiring. Start the attended checks [y/N]? ")
                .strip()
                .lower()
                != "y"
            ):
                raise SystemExit("Shuttle wiring checks stopped.")
            if hb_url is not None:
                state = transport(hb_url, identity)["state"]
            with acquire_hardware_lock():
                validate_hardware_availability()
                console = ShuttleObservationConsole()
                try:
                    console.indicate_connected()
                    while step := state["current_step"]:
                        sys.stdout.write(f"{step['instruction']}\n")
                        sys.stdout.flush()
                        sys.stdout.write(f"{step['caution']}\n")
                        sys.stdout.flush()
                        console.render_state(state)
                        if step["bus"] == "i2c" and (unexpected := console.unexpected_i2c()):
                            raise SystemExit(f"Unexpected I²C devices: {', '.join(sorted(unexpected))}.")
                        observation = console.observe(step)
                        args_obs = {
                            "step_id": step["step_id"],
                            "challenge": step["challenge"],
                            "observation": observation,
                        }
                        try:
                            if hb_url is None:
                                state = local.observe(**args_obs)
                            else:
                                state = transport(hb_url, {**identity, **args_obs})["state"]
                        except ValueError as exc:
                            sys.stderr.write(f"{exc}\n")
                        except urllib.error.HTTPError as exc:
                            if exc.code != 409:
                                raise
                            detail = json.load(exc).get("detail", "Observation rejected.")
                            sys.stderr.write(f"{detail}\n")
                            state = transport(session_url)["state"]
                    console.render_state(state)
                finally:
                    console.close()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Shuttle wiring stopped: {exc}") from exc
    if hb_url is not None:
        result = transport(hb_url, {**identity, "phase": "handoff"})
        if result.get("hardware_handoff") is not True:
            raise SystemExit("GPIO and LCD were released locally. Studio did not confirm the handoff.")
    sys.stdout.write(json.dumps(state, indent=2) + "\n")
    sys.stdout.write(
        "Attended wiring steps complete. GPIO and LCD released. Keep motor power disconnected until ready for the controller.\n"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run Freenove bring-up verification loop until all substeps pass."""
    args = parse_args(argv)
    rgb = tuple(int(x.strip()) for x in args.rgb_pins.split(","))
    if len(rgb) != 3:
        raise SystemExit("--rgb-pins must contain exactly 3 BCM pin numbers.")
    lcd_addr = int(args.lcd_addr, 16) if args.lcd_addr.lower().startswith("0x") else int(args.lcd_addr)

    if args.connect and args.session:
        try:
            session_url = session_endpoint(args.connect, args.session)
            transport = partial(_http_json, headers=pairing_headers(session_url))
            initial = transport(session_url)
        except (OSError, ValueError) as error:
            raise SystemExit(f"Studio pairing failed: {error}") from error
        if BUILD_ID in (args.task_id, initial.get("task_id")):
            if args.task_id not in (None, BUILD_ID):
                raise SystemExit("The requested task ID does not match the paired Pi 4B shuttle.")
            return _run_shuttle(args, rgb, lcd_addr, session_url=session_url, initial=initial, transport=transport)
        if args.task_id not in (None, initial.get("task_id")):
            raise SystemExit("The requested task ID does not match the paired project.")
        spec = initial.get("pinout_spec")
        if not spec:
            raise SystemExit("The paired session must supply its verified pinout.")
        if args.pinout_json and _load_pinout_spec(None, args.pinout_json) != spec:
            raise SystemExit("Pinout override differs from the paired project. Remove --pinout-json.")
        return _run_generic_console(
            args, rgb, lcd_addr, spec, session_url=session_url, initial=initial, transport=transport
        )

    if args.connect or args.session:
        raise SystemExit("Paired wiring requires both --connect and --session.")
    if args.task_id == BUILD_ID:
        return _run_shuttle(args, rgb, lcd_addr)
    spec = _load_pinout_spec(args.task_id, args.pinout_json)
    return _run_generic_console(args, rgb, lcd_addr, spec)


def _run_generic_console(args, rgb, lcd_addr, spec, *, session_url=None, initial=None, transport=None) -> int:
    """Probe project pin levels and I2C acknowledgements, with no controller handoff."""
    evidence_mode = "simulation" if args.dry_run else "hardware"
    if initial is not None:
        paired_mode = initial.get("evidence_mode") or "simulation"
        if paired_mode != evidence_mode or (not args.dry_run and initial.get("profile_id") != PROFILE_ID):
            raise SystemExit(f"Select {evidence_mode} with profile {PROFILE_ID} in the paired session.")
    if not args.dry_run:
        result = validate_studio_pinout(spec, require_profile=initial is not None)
        if not result["valid"]:
            raise SystemExit(result["reason"])
        try:
            validate_profile(
                rgb_pins=rgb, rgb_active_high=not args.common_anode, lcd_bus=args.i2c_bus, lcd_address=lcd_addr
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        spec = {**spec, "hardware_profile": result["hardware_profile"], "devices": result["normalized_devices"]}

    identity = {"evidence_mode": evidence_mode}
    if initial is not None and initial.get("profile_id") == PROFILE_ID:
        identity["profile_id"] = PROFILE_ID
    verifier = make_verifier("", spec, evidence_mode)
    probe_pins = sorted({pin for step in verifier.steps for pin in step.expected_pins})
    wiring_lock = nullcontext() if args.dry_run else acquire_hardware_lock()
    with wiring_lock:
        if not args.dry_run:
            try:
                validate_hardware_availability(probe_pins)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                raise SystemExit(str(exc)) from exc
        console = PiBringUpConsole(
            spec,
            dry_run=args.dry_run,
            lcd_addr=lcd_addr,
            rgb_pins=rgb,
            active_high=not args.common_anode,
            i2c_bus_num=args.i2c_bus,
        )
        try:
            console.indicate_connected(args.session, hold_s=0.0 if args.dry_run else 1.5)
            state = initial["state"] if initial is not None else verifier.snapshot()
            response = initial
            console.render_state(state)
            while state["status"] != "COMPLETE":
                simulated_pins: set[int] = set()
                simulated_i2c: set[str] = set()
                if args.dry_run:
                    # Rebuild simulated observations from the session so resumes and rewinds follow its state.
                    verified_indices = set(state["verified_indices"])
                    simulated_steps = [step for step in state["steps"] if step["index"] in verified_indices]
                    if state["current_step"] and not state["regressed_step"]:
                        simulated_steps.append(state["current_step"])
                    simulated_pins.update(pin for step in simulated_steps for pin in step["expected_pins"])
                    simulated_i2c.update(step["i2c_address"] for step in simulated_steps if step["i2c_address"])
                active, addresses = console.probe_inputs(
                    probe_pins,
                    simulated_gpio=simulated_pins,
                    simulated_i2c=simulated_i2c,
                )
                if session_url is None:
                    state = verifier.evaluate_probe(active, addresses)
                else:
                    try:
                        response = transport(
                            f"{session_url}/heartbeat",
                            {
                                "active_gpio_pins": sorted(active),
                                "i2c_addresses": sorted(addresses),
                                **identity,
                                "session_revision": response.get("session_revision"),
                            },
                        )
                    except urllib.error.HTTPError as error:
                        if error.code != 409:
                            raise
                        error.close()
                        response = transport(session_url)
                    state = response["state"]
                console.render_state(state)
                if state["status"] != "COMPLETE":
                    time.sleep(max(0.2, args.poll_interval_s))
        finally:
            console.close()
    if args.dry_run:
        sys.stdout.write(json.dumps(state, indent=2) + "\n")
    else:
        sys.stdout.write(
            "GPIO levels and I2C acknowledgements checked. GPIO and LCD released. Physical qualification is pending.\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
