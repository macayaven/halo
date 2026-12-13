"""Pi adapters and an isolated, motor-free worker for the shuttle."""

from __future__ import annotations

import json
import multiprocessing
import queue
import select
import socket
import threading
import time
from contextlib import ExitStack, contextmanager, suppress
from urllib.error import URLError
from urllib.request import Request, build_opener

from piguard.bringup import shuttle_build as build
from piguard.bringup.hardware_pi import _PCF8574Lcd1602
from piguard.bringup.pairing import NoPairingRedirect

_PWM_FREQUENCY_HZ = 100
_ECHO_WINDOW_S = 0.025
_PING_INTERVAL_S = 0.060


class PiDrive:
    def __init__(self, enable, beacon, in1, in2, button):
        self.enable = enable
        self.beacon = beacon
        self.in1 = in1
        self.in2 = in2
        self.button = button
        self._pressed = threading.Event()
        if button is not None:
            button.when_activated = self._pressed.set

    def stop_pressed(self):
        if self._pressed.is_set():
            self._pressed.clear()
            return True
        return self.button.is_active

    def disable(self):
        try:
            # Cancel lgpio PWM and write a static LOW to the output.
            try:
                self.enable.frequency = None
            finally:
                self.enable.value = 0
        finally:
            self.beacon.off()

    def drive(self, direction, duty):
        self.in1.value = direction == "FWD"
        self.in2.value = direction == "REV"
        self.enable.frequency = _PWM_FREQUENCY_HZ
        self.enable.value = duty
        self.beacon.on()


@contextmanager
def open_drive():
    # Motor GPIO bindings are only required on the Pi.
    from gpiozero import DigitalInputDevice, DigitalOutputDevice, PWMOutputDevice  # noqa: PLC0415
    from gpiozero.pins.lgpio import LGPIOFactory  # noqa: PLC0415

    pins = build.PROJECT_PINS
    with ExitStack() as devices:
        factory = LGPIOFactory(chip=0)
        devices.callback(factory.close)
        enable = devices.enter_context(
            PWMOutputDevice(pins["motor_enable"], initial_value=0, frequency=_PWM_FREQUENCY_HZ, pin_factory=factory)
        )
        enable.frequency = None
        enable.value = 0

        def output(role):
            return devices.enter_context(DigitalOutputDevice(pins[role], initial_value=False, pin_factory=factory))

        in1 = output("motor_in1")
        in2 = output("motor_in2")
        beacon = output("beacon")
        button = devices.enter_context(DigitalInputDevice(pins["stop_button"], pull_up=False, pin_factory=factory))
        drive = PiDrive(enable, beacon, in1, in2, button)
        try:
            yield drive
        finally:
            drive.disable()


def echo_distance(edges, started, deadline):
    """Deduce cm from a rising/falling pair in one ping's capture window."""
    rising = None
    for timestamp, high in edges:
        if not started <= timestamp <= deadline:
            continue
        if high:
            rising = timestamp
        elif rising is not None:
            distance = (timestamp - rising) * 17150
            return distance if 2 <= distance <= 400 else None
    return None


def _sonar(report, done):
    # The sonar worker only needs these GPIO bindings on the Pi.
    from gpiozero import DigitalOutputDevice, GPIODevice  # noqa: PLC0415
    from gpiozero.pins.lgpio import LGPIOFactory  # noqa: PLC0415

    pins = build.PROJECT_PINS
    with ExitStack() as devices:
        factory = LGPIOFactory(chip=0)
        devices.callback(factory.close)
        trigger = devices.enter_context(
            DigitalOutputDevice(pins["sonar_trigger"], initial_value=False, pin_factory=factory)
        )
        echo = devices.enter_context(GPIODevice(pins["sonar_echo"], pin_factory=factory))
        echo.pin.function = "input"
        echo.pin.pull = "down"
        echo.pin.edges = "both"
        edges = queue.Queue(maxsize=32)

        def capture(timestamp, high):
            with suppress(queue.Full):
                edges.put_nowait((timestamp, high))

        echo.pin.when_changed = capture
        devices.callback(setattr, echo.pin, "when_changed", None)
        while not done.is_set():
            started = time.monotonic()
            if not echo.pin.state:
                trigger.on()
                try:
                    time.sleep(0.00001)
                finally:
                    trigger.off()
                deadline = started + _ECHO_WINDOW_S
                done.wait(max(0, deadline - time.monotonic()))
                pulse_edges = []
                for _ in range(edges.maxsize):
                    try:
                        pulse_edges.append(edges.get_nowait())
                    except queue.Empty:
                        break
                distance = echo_distance(pulse_edges, started, deadline)
                if distance is not None:
                    report(("echo", started, distance))
            done.wait(max(0, started + _PING_INTERVAL_S - time.monotonic()))


def valid_handoff(response, session_id):
    return (
        isinstance(response, dict)
        and response.get("task_id") == build.BUILD_ID
        and response.get("session_id") == session_id
        and response.get("profile_id") == build.PROFILE_ID
        and response.get("evidence_mode") == "hardware"
        and response.get("hardware_handoff") is True
        and isinstance(response.get("state"), dict)
        and response["state"].get("status") == "COMPLETE"
    )


def _heartbeat(report, done, endpoint, session_id, headers=None):
    opener = build_opener(NoPairingRedirect())
    payload = json.dumps({"evidence_mode": "hardware", "phase": "controller", "profile_id": build.PROFILE_ID}).encode()
    while not done.is_set():
        started = time.monotonic()
        try:
            request = Request(endpoint, data=payload, headers={"Content-Type": "application/json", **(headers or {})})
            with opener.open(request, timeout=0.4) as response:
                reply = json.loads(response.read(65536))
            if valid_handoff(reply, session_id):
                # Timeout age starts with the request, never with a delayed response.
                report(("heartbeat", started))
        except (URLError, OSError, ValueError):
            pass
        done.wait(max(0, started + 0.20 - time.monotonic()))


def _send(channel, message):
    try:
        channel.send(json.dumps(message).encode())
    except BlockingIOError:
        return False
    return True


def _receive(channel):
    # Bound total work per tick even if a worker briefly floods its socket.
    for _ in range(32):
        try:
            yield json.loads(channel.recv(1024))
        except BlockingIOError:
            return


def _display(report, done, channel):
    from smbus2 import SMBus  # noqa: PLC0415 - Pi-only I2C binding

    with SMBus(build.LCD_BUS) as bus:
        lcd = _PCF8574Lcd1602(bus, address=build.LCD_ADDRESS)
        lcd.display("SHUTTLE", "DISARMED")
        report(("ready",))
        while not done.is_set():
            if select.select([channel], [], [], 0.1)[0]:
                state = None
                for message in _receive(channel):
                    state = message
                if state == "SHUTDOWN":
                    lcd.display("DISARMED", "RUNNER EXITED")
                    return
                if state:
                    lcd.display(state, "SHUTTLE BENCH")


def _worker_main(channel, endpoint, session_id, headers=None):
    channel.setblocking(False)
    done = threading.Event()

    def report(message):
        return _send(channel, message)

    def serve(operation, *args):
        try:
            operation(report, done, *args)
        finally:
            # Failure or unexpected return of any I/O service ends the worker.
            done.set()

    operations = [(_sonar, ()), (_display, (channel,))]
    if endpoint:
        operations.append((_heartbeat, (endpoint, session_id, headers)))
    for operation, args in operations:
        threading.Thread(target=serve, args=(operation, *args), daemon=True).start()

    parent = multiprocessing.parent_process()
    while parent is not None and parent.is_alive() and not done.wait(0.1):
        pass
    raise SystemExit(1)


class Worker:
    """Transport only. The child never claims motor, stop or beacon pins."""

    def __init__(self, endpoint, session_id, *, headers=None, target=_worker_main):
        self.endpoint = endpoint
        self.session_id = session_id
        self.headers = headers
        self.target = target

    def __enter__(self):
        context = multiprocessing.get_context("spawn")
        self.channel, other = socket.socketpair(type=socket.SOCK_DGRAM)
        self.channel.setblocking(False)
        worker_args = (other, self.endpoint, self.session_id)
        if self.headers is not None:
            worker_args += (self.headers,)
        self.process = context.Process(target=self.target, args=worker_args, daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.channel.close()
            raise
        finally:
            other.close()
        return self

    def __exit__(self, *_):
        try:
            with suppress(OSError):
                self.publish("SHUTDOWN")
            self.process.join(0.25)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(0.25)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
            self.process.close()
        finally:
            self.channel.close()

    def alive(self):
        return self.process.is_alive()

    def reports(self):
        return _receive(self.channel)

    def publish(self, state):
        return _send(self.channel, state)
