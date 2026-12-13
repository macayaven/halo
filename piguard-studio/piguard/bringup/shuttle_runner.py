"""Attended Pi 4B shuttle bench controller. Hardware is initialized only by main."""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from subprocess import SubprocessError

from piguard.bringup.pairing import pairing_headers, session_endpoint
from piguard.bringup.shuttle_build import BUILD_ID, acquire_hardware_lock
from piguard.bringup.shuttle_hardware import validate_hardware_availability
from piguard.bringup.shuttle_io import Worker, open_drive

PWM_DUTY = 0.70
CHANGEOVER_S = 0.045
ECHO_TIMEOUT_S = 0.500
PAIR_TIMEOUT_S = 1.0
POLL_S = 0.010


class DriveSupervisor:
    """Own the bridge and beacon. Each tick checks stop and expiring inputs."""

    def __init__(self, drive, *, paired=False, clock=None):
        self.drive = drive
        self.paired = paired
        self.clock = clock
        self.armed = False
        self.direction = None
        self.earliest_start = 0.0
        self.echo = None
        self.heartbeat = None

    @staticmethod
    def _fresh(timestamp, now, lifetime):
        return timestamp is not None and 0 <= now - timestamp < lifetime

    def observe_echo(self, distance, timestamp, *, now):
        if (
            distance is not None
            and math.isfinite(distance)
            and 2 <= distance <= 400
            and self._fresh(timestamp, now, ECHO_TIMEOUT_S)
            and (self.echo is None or timestamp > self.echo[0])
        ):
            self.echo = (timestamp, distance)

    def observe_heartbeat(self, timestamp, *, now):
        if self._fresh(timestamp, now, PAIR_TIMEOUT_S) and (self.heartbeat is None or timestamp > self.heartbeat):
            self.heartbeat = timestamp

    def _disable(self, now):
        if self.direction is not None:
            self.drive.disable()
            self.direction = None
            # Include time in the driver call before starting the deadtime.
            self.earliest_start = (self.clock() if self.clock else now) + CHANGEOVER_S

    def _inhibit(self, now):
        if self.paired and not self._fresh(self.heartbeat, now, PAIR_TIMEOUT_S):
            return "PAIR LINK LOST"
        if self.echo is None or not self._fresh(self.echo[0], now, ECHO_TIMEOUT_S):
            return "NO ECHO"
        return None

    def expire(self, now):
        """Latch off before accepting replacements for already expired reports."""
        if not self.armed or not self._inhibit(now):
            return False
        self.armed = False
        self._disable(now)
        return True

    def step(self, now, *, arm=False, disarm=False, ready=True):
        fault = "ESTOP HALT" if self.drive.stop_pressed() else None
        fault = fault or ("STARTING" if not ready else self._inhibit(now))
        if fault or disarm:
            self.armed = False
            self._disable(now)
            return fault or "DISARMED"
        if arm:
            self.armed = True
        if not self.armed:
            return "DISARMED"

        desired = "REV" if self.echo[1] < 32.0 else "FWD"
        if self.direction == desired:
            return desired
        if self.direction is not None:
            self._disable(now)
            return "DEADTIME"
        if now < self.earliest_start:
            return "DEADTIME"
        self.drive.drive(desired, PWM_DUTY)
        self.direction = desired
        return desired


def run_supervisor(drive, worker, command, *, paired=False, clock=time.monotonic, sleep=time.sleep):
    supervisor = DriveSupervisor(drive, paired=paired, clock=clock)
    ready = False
    previous_state = None
    try:
        while True:
            if not worker.alive():
                raise RuntimeError("Shuttle I/O worker exited")
            expired = supervisor.expire(clock())
            for report in worker.reports():
                received = clock()
                # A scheduling delay during the drain must not let a queued report
                # replace an input whose deadline already passed.
                expired = supervisor.expire(received) or expired
                if report[0] == "ready":
                    ready = True
                elif report[0] == "echo":
                    supervisor.observe_echo(report[2], report[1], now=received)
                elif report[0] == "heartbeat":
                    supervisor.observe_heartbeat(report[1], now=received)
            local_input = command()
            if local_input == "quit":
                return
            state = supervisor.step(
                clock(),
                arm=local_input == "arm" and not expired,
                disarm=local_input == "disarm",
                ready=ready,
            )
            if state != previous_state and worker.publish(state) is not False:
                previous_state = state
            sleep(POLL_S)
    finally:
        drive.disable()


def pair_endpoint(server, session_id):
    """Build the outbound-only lease URL for one verified hardware session."""
    return f"{session_endpoint(server, session_id)}/heartbeat"


def main(argv=None):
    # The physical runner requires a POSIX terminal. The supervisor is also used in simulation.
    import termios  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", action="store_true", required=True, help="Require actual Pi hardware.")
    parser.add_argument("--server", "--connect", help="Studio base URL for optional outbound heartbeats.")
    parser.add_argument("--session", help="Verified Studio hardware session after bring-up handoff.")
    args = parser.parse_args(argv)
    if bool(args.server) != bool(args.session):
        parser.error("--server and --session must be supplied together.")
    try:
        endpoint = pair_endpoint(args.server, args.session) if args.session else None
        headers = pairing_headers(endpoint) if endpoint else None
    except ValueError as error:
        parser.error(str(error))

    try:
        model = Path("/proc/device-tree/model").read_text().rstrip("\0")
    except OSError:
        parser.exit(1, "Shuttle requires a Raspberry Pi 4 Model B.\n")
    if not model.startswith("Raspberry Pi 4 Model B"):
        parser.exit(1, "Shuttle requires a Raspberry Pi 4 Model B.\n")

    try:
        with ExitStack() as stack:
            if not sys.stdin.isatty():
                raise RuntimeError("Run the shuttle in a foreground interactive terminal.")
            tty = os.open("/dev/tty", os.O_RDONLY | os.O_NONBLOCK)
            stack.callback(os.close, tty)
            if not termios.tcgetattr(tty)[3] & termios.ICANON or os.tcgetpgrp(tty) != os.getpgrp():
                raise RuntimeError("Run the shuttle in a foreground interactive terminal.")

            stopping = False

            def request_shutdown(_signal, _frame):
                nonlocal stopping
                stopping = True

            for watched in (
                signal.SIGINT,
                signal.SIGTERM,
                signal.SIGHUP,
                signal.SIGTSTP,
                signal.SIGTTIN,
                signal.SIGTTOU,
            ):
                stack.callback(signal.signal, watched, signal.signal(watched, request_shutdown))

            def command():
                if stopping or os.tcgetpgrp(tty) != os.getpgrp():
                    return "quit"
                try:
                    line = os.read(tty, 4096)
                except BlockingIOError:
                    return None
                if line in (b"", b"quit\n"):
                    return "quit"
                if line == b"disarm\n":
                    return "disarm"
                if line == b"arm\n":
                    return "arm"
                return None

            sys.stdout.write(f"{BUILD_ID} | Type arm, disarm, or quit, then Enter.\n")
            sys.stdout.flush()
            stack.enter_context(acquire_hardware_lock())
            validate_hardware_availability()
            drive = stack.enter_context(open_drive())
            worker = stack.enter_context(Worker(endpoint, args.session, headers=headers))
            run_supervisor(drive, worker, command, paired=bool(endpoint))
    except ImportError:
        parser.exit(1, "Pi hardware dependencies are required: gpiozero, lgpio and smbus2.\n")
    except (OSError, RuntimeError, SubprocessError, ValueError) as error:
        # Never log a session URL from a dependency error.
        message = error.args[0] if isinstance(error, RuntimeError) and error.args else None
        if message in (
            "Shuttle I/O worker exited",
            "The shuttle GPIO and LCD are already in use.",
            "Run the shuttle in a foreground interactive terminal.",
        ):
            parser.exit(1, f"{message}\n")
        parser.exit(1, "Shuttle stopped after a hardware or terminal error.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
