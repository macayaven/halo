"""Non-motor checks for the fixed Pi 4B shuttle."""

from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from piguard.bringup.hardware_pi import _RGB_MAP, _PCF8574Lcd1602
from piguard.bringup.shuttle_build import LCD_ADDRESS, LCD_BUS, PROJECT_PINS, RGB_ACTIVE_HIGH, RGB_PINS

_BLINK_MS = 350


@contextmanager
def _observation_output(gpio, pin: int):
    """Return a claimed probe pin to input before the next availability check."""
    chip = gpio.gpiochip_open(0)
    try:
        gpio.gpio_claim_output(chip, pin, 0)
        try:
            yield chip
        finally:
            try:
                gpio.gpio_write(chip, pin, 0)
            finally:
                # Closing a chip handle alone can leave a low output muxed on the Pi.
                gpio.gpio_free(chip, pin)
                gpio.gpio_claim_input(chip, pin, gpio.SET_PULL_DOWN)
    finally:
        gpio.gpiochip_close(chip)


def validate_hardware_availability(project_pins: Iterable[int] | None = None) -> None:
    """Check board identity, pin mux and kernel consumers before claiming GPIO."""
    # Pi GPIO bindings may be absent on hosts using only the Studio simulator.
    from lgpio import gpio_get_line_info, gpiochip_close, gpiochip_open  # noqa: PLC0415

    model = Path("/proc/device-tree/model").read_text().rstrip("\0\n")
    if not model.startswith("Raspberry Pi 4 Model B"):
        raise ValueError(f"Expected Raspberry Pi 4 Model B, found {model!r}.")
    if not Path("/dev/i2c-1").exists():
        raise ValueError("Enable I²C bus 1 on BCM 2/3 and restart the Pi.")
    signals = PROJECT_PINS.values() if project_pins is None else project_pins
    gpios = sorted({*signals, *RGB_PINS})
    raw = subprocess.run(
        ["pinctrl", "get", ",".join(map(str, sorted([2, 3, *gpios])))],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout
    functions = {int(number): mode for number, mode in re.findall(r"^\s*(\d+):\s+(\w+)", raw, re.MULTILINE)}
    for pin in (2, 3):
        if functions.get(pin) != "a0":
            raise ValueError(f"BCM {pin} must be muxed to I²C bus 1 (ALT0).")
    chip = gpiochip_open(0)
    try:
        for pin in gpios:
            # Bit 0 denotes an existing kernel line claim.
            _, _, flags, _, consumer = gpio_get_line_info(chip, pin)
            if functions.get(pin) != "ip" or flags & 1:
                reason = consumer or functions.get(pin) or "unknown pin mode"
                raise ValueError(f"BCM {pin} is unavailable ({reason}); stop its owner and check overlays.")
    finally:
        gpiochip_close(chip)


class ShuttleObservationConsole:
    """Open console IO once, then acquire only the signal needed for each test."""

    def __init__(self) -> None:
        # The GPIO and I2C packages are only needed on physical hardware.
        from gpiozero import RGBLED  # noqa: PLC0415
        from gpiozero.pins.lgpio import LGPIOFactory  # noqa: PLC0415
        from smbus2 import SMBus  # noqa: PLC0415

        self._devices = ExitStack()
        with ExitStack() as initializing:
            self._factory = LGPIOFactory(chip=0)
            initializing.callback(self._factory.close)
            self._bus = initializing.enter_context(SMBus(LCD_BUS))
            self._lcd = _PCF8574Lcd1602(self._bus, address=LCD_ADDRESS)
            self._rgb = initializing.enter_context(
                RGBLED(*RGB_PINS, active_high=RGB_ACTIVE_HIGH, pin_factory=self._factory)
            )
            self._devices = initializing.pop_all()

    def indicate_connected(self) -> None:
        self._rgb.color = _RGB_MAP["CONNECTED"]
        self._lcd.display("PIGUARD LINKED", "SHUTTLE CONSOLE")
        time.sleep(1.0)

    def render_state(self, state: dict[str, Any]) -> None:
        self._rgb.color = _RGB_MAP[state["status"]]
        self._lcd.display(state["lcd_line0"], state["lcd_line1"])

    def observe(self, step: dict[str, Any]) -> dict[str, Any]:
        kind = step["observation_kind"]
        if kind == "operator":
            confirmed = input(
                "Confirm the motor supply is disconnected and the bridge wires and enable pulldown are checked [y/N]: "
            )
            return {"kind": kind, "confirmed": confirmed.strip().lower() == "y"}
        if kind == "button":
            return {"kind": kind, "states": self._button_cycle()}
        if kind == "beacon":
            input("Press Enter when watching the project beacon. ")
            self._blink()
            confirmed = input("Did the project beacon light and turn off [y/N]? ")
            return {"kind": kind, "observed": confirmed.strip().lower() == "y", "duration_ms": _BLINK_MS}
        if kind == "sonar":
            confirmed = input("Confirm the echo is protected for 3.3 V and a target is 5-200 cm away [y/N]: ")
            distance = self._distance_cm() if confirmed.strip().lower() == "y" else None
            return {"kind": kind, "distance_cm": distance}
        self._lcd.display("READ THIS CODE", step["challenge"])
        code = input("Enter the code visible on the shared console LCD: ").strip().upper()
        return {"kind": "lcd", "code": code}

    def _button_cycle(self) -> list[bool]:
        from gpiozero import Button  # noqa: PLC0415 - Pi-only GPIO binding

        # The stop switch closes to 3.3 V, so the Pi input is pulled down.
        with Button(PROJECT_PINS["stop_button"], pull_up=False, bounce_time=0.01, pin_factory=self._factory) as button:
            sys.stdout.write("Release the stop button, then press and release it.\n")
            sys.stdout.flush()
            states = []
            for pressed in (False, True, False):
                deadline = time.monotonic() + 15
                while button.is_pressed != pressed and time.monotonic() < deadline:
                    time.sleep(0.01)
                if button.is_pressed != pressed:
                    break
                states.append(pressed)
            return states

    def _blink(self) -> None:
        import lgpio  # noqa: PLC0415 - Pi-only GPIO binding

        pin = PROJECT_PINS["beacon"]
        with _observation_output(lgpio, pin) as chip:
            lgpio.tx_pulse(chip, pin, _BLINK_MS * 1000, 1000, pulse_cycles=1)
            time.sleep(_BLINK_MS / 1000 + 0.02)

    def _distance_cm(self) -> float | None:
        import lgpio  # noqa: PLC0415 - Pi-only GPIO binding

        trigger, echo = PROJECT_PINS["sonar_trigger"], PROJECT_PINS["sonar_echo"]
        ready = threading.Event()
        rises: list[int] = []
        widths: list[int] = []

        def edge(_chip, _pin, level, ticks):
            if level == 1 and not rises:
                rises.append(ticks)
            elif level == 0 and rises and not widths:
                widths.append(ticks - rises[0])
                ready.set()

        with ExitStack() as resources:
            chip = resources.enter_context(_observation_output(lgpio, trigger))
            lgpio.gpio_claim_alert(chip, echo, lgpio.BOTH_EDGES, lgpio.SET_PULL_DOWN)
            if lgpio.gpio_read(chip, echo):
                return None
            callback = lgpio.callback(chip, echo, lgpio.BOTH_EDGES, edge)
            resources.callback(callback.cancel)
            lgpio.tx_pulse(chip, trigger, 12, 100, pulse_cycles=1)
            if ready.wait(0.1):
                return widths[0] * 34300 / 2e9
            return None

    def unexpected_i2c(self) -> set[str]:
        found = set()
        for address in range(0x08, 0x78):
            if address == LCD_ADDRESS:
                continue
            try:
                self._bus.read_byte(address)
            except OSError:
                continue
            found.add(f"0x{address:02x}")
        return found

    def close(self) -> None:
        self._devices.close()
