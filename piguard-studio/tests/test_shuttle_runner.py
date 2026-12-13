import json
import math
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import pytest
from piguard.bringup.shuttle_build import BUILD_ID, PROFILE_ID
from piguard.bringup.shuttle_io import PiDrive, Worker, echo_distance, open_drive, valid_handoff
from piguard.bringup.shuttle_runner import DriveSupervisor, main, pair_endpoint, run_supervisor


class FakeDrive:
    def __init__(self):
        self.pressed = False
        self.actions = []
        self.failure = None

    def stop_pressed(self):
        return self.pressed

    def disable(self):
        self.actions.append(("disabled",))

    def drive(self, direction, duty):
        self.actions.append((direction, duty))
        if self.failure:
            raise self.failure


def test_start_requires_fresh_echo_and_local_arm():
    motor = FakeDrive()
    supervisor = DriveSupervisor(motor)
    for distance in (None, math.nan, math.inf, 0, 401):
        supervisor.observe_echo(distance, 0.0, now=0.0)
    assert supervisor.step(0.0, arm=True) == "NO ECHO"
    assert motor.actions == []
    supervisor.observe_echo(32.0, 0.01, now=0.01)
    assert supervisor.step(0.01) == "DISARMED"
    assert supervisor.step(0.02, arm=True) == "FWD"
    assert motor.actions == [("FWD", 0.70)]


def test_reversal_waits_with_drive_and_beacon_off_and_tracks_latest_echo():
    motor = FakeDrive()
    supervisor = DriveSupervisor(motor)
    supervisor.observe_echo(33.0, 0.0, now=0.0)
    supervisor.step(0.0, arm=True)
    supervisor.observe_echo(31.0, 0.10, now=0.10)
    assert supervisor.step(0.10) == "DEADTIME"
    assert supervisor.step(0.144) == "DEADTIME"
    assert motor.actions == [("FWD", 0.70), ("disabled",)]
    assert supervisor.step(0.146) == "REV"
    supervisor.observe_echo(32.0, 0.20, now=0.20)
    assert supervisor.step(0.20) == "DEADTIME"
    assert supervisor.step(0.244) == "DEADTIME"
    assert supervisor.step(0.246) == "FWD"


def test_reversal_deadtime_survives_disarm_and_immediate_rearm():
    motor = FakeDrive()
    supervisor = DriveSupervisor(motor)
    supervisor.observe_echo(33.0, 0.0, now=0.0)
    supervisor.step(0.0, arm=True)
    supervisor.observe_echo(31.0, 0.10, now=0.10)
    assert supervisor.step(0.10, disarm=True) == "DISARMED"
    assert supervisor.step(0.12, arm=True) == "DEADTIME"
    assert supervisor.step(0.146) == "REV"


def test_estop_during_deadtime_and_button_release_discard_arm():
    motor = FakeDrive()
    supervisor = DriveSupervisor(motor)
    supervisor.observe_echo(33.0, 0.0, now=0.0)
    supervisor.step(0.0, arm=True)
    supervisor.observe_echo(31.0, 0.10, now=0.10)
    supervisor.step(0.10)
    motor.pressed = True
    assert supervisor.step(0.11, arm=True) == "ESTOP HALT"
    motor.pressed = False
    assert supervisor.step(0.12) == "DISARMED"
    assert supervisor.step(0.16) == "DISARMED"
    assert supervisor.step(0.17, arm=True) == "REV"


def test_stale_echo_latches_and_late_echo_cannot_refresh_capture_time():
    motor = FakeDrive()
    supervisor = DriveSupervisor(motor)
    supervisor.observe_echo(33.0, 0.0, now=0.0)
    supervisor.step(0.0, arm=True)
    supervisor.observe_echo(33.0, 0.01, now=0.51)
    assert supervisor.step(0.51) == "NO ECHO"
    assert motor.actions[-1] == ("disabled",)
    supervisor.observe_echo(33.0, 0.52, now=0.52)
    assert supervisor.step(0.52) == "DISARMED"


def test_optional_heartbeat_expires_and_restored_link_stays_disarmed():
    motor = FakeDrive()
    supervisor = DriveSupervisor(motor, paired=True)
    supervisor.observe_echo(33.0, 0.0, now=0.0)
    assert supervisor.step(0.0, arm=True) == "PAIR LINK LOST"
    supervisor.observe_heartbeat(0.0, now=0.0)
    assert supervisor.step(0.0, arm=True) == "FWD"
    supervisor.observe_echo(33.0, 0.9, now=0.9)
    assert supervisor.step(1.0) == "PAIR LINK LOST"
    supervisor.observe_heartbeat(1.01, now=1.01)
    assert supervisor.step(1.01) == "DISARMED"
    assert motor.actions == [("FWD", 0.70), ("disabled",)]


class FakeWorker:
    def __init__(self, alive):
        self._alive = iter(alive)
        self.states = []

    def alive(self):
        return next(self._alive)

    def reports(self):
        return [("ready",), ("echo", 0.0, 33.0)]

    def publish(self, state):
        self.states.append(state)


def test_abnormal_worker_exit_disables_drive():
    motor = FakeDrive()
    worker = FakeWorker([True, False])
    with pytest.raises(RuntimeError, match="worker"):
        run_supervisor(motor, worker, lambda: "arm", clock=lambda: 0.0, sleep=lambda _: None)
    assert motor.actions == [("FWD", 0.70), ("disabled",)]


def test_driver_failure_disables_drive():
    motor = FakeDrive()
    motor.failure = OSError("driver fault")
    worker = FakeWorker([True])
    with pytest.raises(OSError, match="driver fault"):
        run_supervisor(motor, worker, lambda: "arm", clock=lambda: 0.0, sleep=lambda _: None)
    assert motor.actions == [("FWD", 0.70), ("disabled",)]


def test_hardware_driver_cancels_pwm_and_forces_low_before_beacon_off():
    events = []

    class Output:
        def __setattr__(self, name, value):
            events.append((name, value))

        def off(self):
            events.append(("off",))

    driver = PiDrive(Output(), Output(), Output(), Output(), None)
    driver.disable()
    assert events == [("frequency", None), ("value", 0), ("off",)]


def test_echo_pulse_requires_fresh_rising_then_falling_edges():
    assert echo_distance([(5.0001, False), (5.0002, True)], 5, 5.025) is None
    assert echo_distance([(4.9999, True), (5.002, False)], 5, 5.025) is None
    assert echo_distance([(5.001, True), (5.026, False)], 5, 5.025) is None
    assert echo_distance([(5.001, True), (5.003, False)], 5, 5.025) == pytest.approx(34.3)


def test_paired_heartbeat_requires_verified_live_handoff_and_identity():
    response = {
        "task_id": BUILD_ID,
        "profile_id": PROFILE_ID,
        "evidence_mode": "hardware",
        "hardware_handoff": True,
        "session_id": "expected-session",
        "state": {"status": "COMPLETE"},
    }
    assert valid_handoff(response, "expected-session")
    assert not valid_handoff(response | {"hardware_handoff": False}, "expected-session")
    assert not valid_handoff(response | {"profile_id": "other"}, "expected-session")
    assert not valid_handoff(response | {"evidence_mode": "simulated"}, "expected-session")
    assert not valid_handoff(response | {"task_id": "other"}, "expected-session")
    assert not valid_handoff(response | {"session_id": "other"}, "expected-session")
    assert not valid_handoff(response | {"state": {"status": "GREEN"}}, "expected-session")


def test_quit_deenergizes_drive():
    motor = FakeDrive()
    worker = FakeWorker([True, True])
    commands = iter(["arm", "quit"])
    run_supervisor(motor, worker, lambda: next(commands), clock=lambda: 0.0, sleep=lambda _: None)
    assert motor.actions == [("FWD", 0.70), ("disabled",)]


def test_non_hardware_launch_fails_before_board_probe():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_pair_endpoint_requires_exact_session_and_protected_transport():
    sid = "pg-123456789012345678901234"
    assert pair_endpoint("https://studio.example", sid).endswith(f"/{sid}/heartbeat")
    assert pair_endpoint("http://127.0.0.1:8000", sid).startswith("http://127.0.0.1:8000/")
    with pytest.raises(ValueError):
        pair_endpoint("http://studio.example", sid)
    with pytest.raises(ValueError):
        pair_endpoint("https://studio.example", "../other")
    with pytest.raises(ValueError):
        pair_endpoint("https://user:pass@studio.example", sid)


def test_expired_sensor_cannot_consume_and_clear_same_tick_stop():
    motor = FakeDrive()
    motor.stop_pressed = lambda: next(stop)
    stop = iter([False, True])
    worker = FakeWorker([True, True, True])
    times = iter([0.0, 0.6, 0.61])
    now = next(times)
    commands = iter(["arm", "arm", "quit"])

    def advance(_):
        nonlocal now
        now = next(times)

    initial = worker.reports
    worker.reports = lambda: initial() if now == 0 else [("echo", now, 33.0)]
    run_supervisor(motor, worker, lambda: next(commands), clock=lambda: now, sleep=advance)
    assert worker.states == ["FWD", "ESTOP HALT"]


def test_changeover_measured_from_after_output_low():
    motor = FakeDrive()
    supervisor = DriveSupervisor(motor, clock=lambda: 0.112)
    supervisor.observe_echo(33.0, 0.0, now=0.0)
    supervisor.step(0.0, arm=True)
    supervisor.observe_echo(31.0, 0.1, now=0.1)
    assert supervisor.step(0.1) == "DEADTIME"
    assert supervisor.step(0.155) == "DEADTIME"
    assert supervisor.step(0.158) == "REV"


def test_driver_setup_failure_does_not_close_a_live_pwm_enable(monkeypatch):
    events = []

    class Enable:
        def __setattr__(self, name, value):
            events.append((name, value))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            events.append(("enable closed",))

    def enable(pin, **kwargs):
        events.append(("initial enable", pin, kwargs["initial_value"]))
        return Enable()

    def init_output(*_, **__):
        raise OSError("direction gpio failed")

    factory = SimpleNamespace(close=lambda: events.append(("factory closed",)))
    gpiozero = ModuleType("gpiozero")
    gpiozero.DigitalInputDevice = None
    gpiozero.DigitalOutputDevice = init_output
    gpiozero.PWMOutputDevice = enable
    lgpio = ModuleType("gpiozero.pins.lgpio")
    lgpio.LGPIOFactory = lambda **_: factory
    monkeypatch.setitem(sys.modules, "gpiozero", gpiozero)
    monkeypatch.setitem(sys.modules, "gpiozero.pins.lgpio", lgpio)
    with pytest.raises(OSError, match="direction gpio failed"), open_drive():
        pytest.fail("A failed initialization must not yield a drive")
    assert events == [
        ("initial enable", 25, 0),
        ("frequency", None),
        ("value", 0),
        ("enable closed",),
        ("factory closed",),
    ]


def _stalled_io_worker(channel, _endpoint, _session_id):
    channel.send(json.dumps(["ready"]).encode())
    channel.send(json.dumps(["echo", time.monotonic(), 33.0]).encode())
    threading.Event().wait()


def test_stop_remains_available_with_a_stalled_io_subprocess():
    motor = FakeDrive()
    deadline = time.monotonic() + 3

    with Worker(None, None, target=_stalled_io_worker) as worker:
        armed_once = False

        def command():
            nonlocal armed_once
            if motor.actions == [("FWD", 0.70), ("disabled",)]:
                return "quit"
            if motor.actions == [("FWD", 0.70)]:
                motor.pressed = True
                return None
            if not armed_once and received_echo:
                armed_once = True
                return "arm"
            if time.monotonic() >= deadline:
                pytest.fail("The stalled worker must still allow the local stop test to finish")
            return None

        receive = worker.reports
        received_echo = False

        def reports():
            nonlocal received_echo
            for report in receive():
                if report[0] == "echo":
                    received_echo = True
                yield report

        worker.reports = reports
        run_supervisor(motor, worker, command)

    assert motor.actions == [("FWD", 0.70), ("disabled",), ("disabled",)]


@pytest.mark.parametrize(
    ("paired", "pre_expiry", "post_expiry"),
    [
        (False, 0.499, 0.501),
        (True, 0.999, 1.001),
    ],
)
def test_report_iteration_crossing_expiry_latches_off(paired, pre_expiry, post_expiry):
    motor = FakeDrive()
    earlier_ticks = [0.4, 0.8] if paired else []
    worker = FakeWorker([True] * (4 + len(earlier_ticks)))
    commands = iter(["arm", *([None] * len(earlier_ticks)), "arm", None, "quit"])
    now = 0.0
    ticks = iter([*earlier_ticks, pre_expiry, post_expiry + 0.01, post_expiry + 0.02])

    def reports():
        nonlocal now
        if now == 0:
            yield ("ready",)
            yield ("echo", now, 33.0)
            if paired:
                yield ("heartbeat", now)
        elif now in earlier_ticks:
            yield ("echo", now, 33.0)
        elif now == pre_expiry:
            now = post_expiry
            yield ("heartbeat", now) if paired else ("echo", now, 33.0)

    def advance(_):
        nonlocal now
        now = next(ticks)

    worker.reports = reports
    run_supervisor(
        motor,
        worker,
        lambda: next(commands),
        paired=paired,
        clock=lambda: now,
        sleep=advance,
    )
    assert motor.actions == [("FWD", 0.70), ("disabled",), ("disabled",)]
    assert worker.states == ["FWD", "DISARMED"]
