"""Freenove I2C LCD1602 (PCF8574) + Colorful RGB LED hardware console for PiBringUpVerifier."""

from __future__ import annotations

import sys
import time
from typing import Any

from piguard.bringup.verifier import BringUpStatus, BringUpVerifier

_RGB_MAP: dict[str, tuple[float, float, float]] = {
    "CONNECTED": (0.0, 0.0, 1.0),
    "YELLOW": (1.0, 1.0, 0.0),
    "GREEN": (0.0, 1.0, 0.0),
    "RED": (1.0, 0.0, 0.0),
    "COMPLETE": (0.0, 1.0, 0.0),
}

_PCF8574_BACKLIGHT = 0x08
_PCF8574_EN = 0x04
_PCF8574_RS = 0x01


class _PCF8574Lcd1602:
    """Minimal 4-bit PCF8574 I2C driver matching Freenove 20.1.1_I2CLCD1602."""

    def __init__(self, bus: Any, address: int = 0x27) -> None:
        self._bus = bus
        self._addr = address
        self._init_display()

    def _write_byte(self, data: int) -> None:
        self._bus.write_byte(self._addr, data | _PCF8574_BACKLIGHT)

    def _pulse(self, nibble_byte: int) -> None:
        self._write_byte(nibble_byte | _PCF8574_EN)
        time.sleep(0.0005)
        self._write_byte(nibble_byte & ~_PCF8574_EN)
        time.sleep(0.0005)

    def _send(self, value: int, mode: int = 0) -> None:
        high = (value & 0xF0) | mode
        low = ((value << 4) & 0xF0) | mode
        self._pulse(high)
        self._pulse(low)

    def _init_display(self) -> None:
        for cmd in (0x33, 0x32, 0x28, 0x0C, 0x06, 0x01):
            self._send(cmd, 0)
            time.sleep(0.002)

    def display(self, line0: str, line1: str) -> None:
        """Write two 16-char rows to the LCD1602 screen."""
        self._send(0x80, 0)
        for ch in line0[:16].ljust(16):
            self._send(ord(ch), _PCF8574_RS)
        self._send(0xC0, 0)
        for ch in line1[:16].ljust(16):
            self._send(ord(ch), _PCF8574_RS)


class PiBringUpConsole:
    """Drive Freenove RGB LED + I2C LCD1602 (or dry-run stdout) during physical wiring verification."""

    def __init__(
        self,
        pinout_spec: dict[str, Any],
        *,
        dry_run: bool = False,
        lcd_addr: int = 0x27,
        rgb_pins: tuple[int, int, int] = (5, 6, 13),
        i2c_bus_num: int = 1,
        active_high: bool = True,
    ) -> None:
        self.verifier = BringUpVerifier(pinout_spec, "simulation" if dry_run else "hardware")
        self.dry_run = dry_run
        self._lcd: _PCF8574Lcd1602 | None = None
        self._rgb: Any = None
        self._smbus: Any = None
        self._gpio_mod: Any = None
        self._exclude_pins = set(rgb_pins)

        if not dry_run:
            # The simulation also runs on hosts without Pi hardware packages.
            from gpiozero import RGBLED, DigitalInputDevice  # noqa: PLC0415
            from smbus2 import SMBus  # noqa: PLC0415

            self._gpio_mod = DigitalInputDevice
            self._smbus = SMBus(i2c_bus_num)
            self._lcd = _PCF8574Lcd1602(self._smbus, address=lcd_addr)
            self._rgb = RGBLED(red=rgb_pins[0], green=rgb_pins[1], blue=rgb_pins[2], active_high=active_high)

    def indicate_connected(self, session_id: str | None = None, hold_s: float = 1.5) -> None:
        """Signal healthy PiGuard console pairing via solid BLUE RGB LED and LCD greeting."""
        line0 = "PIGUARD LINKED"
        line1 = f"SESS {session_id}"[:16] if session_id else "CONSOLE READY"
        if self.dry_run:
            sys.stdout.write(f"[CONNECTED] {line0:<16s} | {line1:<16s}\n")
            sys.stdout.flush()
            return
        if self._rgb is not None:
            self._rgb.color = _RGB_MAP["CONNECTED"]
        if self._lcd is not None:
            self._lcd.display(line0, line1)
        if hold_s > 0:
            time.sleep(hold_s)

    def render_state(self, state: dict[str, Any]) -> None:
        """Push current YELLOW/GREEN/RED/COMPLETE status to RGB LED and LCD1602."""
        status: BringUpStatus = state["status"]
        line0 = str(state["lcd_line0"])
        line1 = str(state["lcd_line1"])
        if self.dry_run:
            sys.stdout.write(f"[{status:8s}] {line0:<16s} | {line1:<16s}\n")
            sys.stdout.flush()
            return
        if self._rgb is not None:
            self._rgb.color = _RGB_MAP[status]
        if self._lcd is not None:
            self._lcd.display(line0, line1)

    def scan_i2c_addresses(self) -> set[str]:
        """Probe standard 7-bit I2C addresses on SMBus when running on Pi hardware."""
        if self._smbus is None:
            return set()
        found: set[str] = set()
        for addr in range(0x08, 0x78):
            try:
                self._smbus.read_byte(addr)
                found.add(f"0x{addr:02x}")
            except OSError:
                continue
        return found

    def probe_inputs(
        self,
        probe_pins: list[int],
        *,
        simulated_gpio: set[int] | None = None,
        simulated_i2c: set[str] | None = None,
    ) -> tuple[set[int], set[str]]:
        """Scan physical GPIO/I2C inputs (or return simulated inputs when dry_run=True)."""
        if self.dry_run or self._gpio_mod is None:
            return set(simulated_gpio or ()), set(simulated_i2c or ())
        active: set[int] = set()
        for pin in probe_pins:
            if pin in self._exclude_pins:
                continue
            dev = self._gpio_mod(pin, pull_up=False)
            try:
                if dev.value:
                    active.add(pin)
            finally:
                dev.close()
        return active, self.scan_i2c_addresses()

    def poll_once(
        self,
        probe_pins: list[int],
        *,
        simulated_gpio: set[int] | None = None,
        simulated_i2c: set[str] | None = None,
    ) -> dict[str, Any]:
        """Run one physical or simulated probe cycle and update display output."""
        active, i2c_addrs = self.probe_inputs(
            probe_pins,
            simulated_gpio=simulated_gpio,
            simulated_i2c=simulated_i2c,
        )
        state = self.verifier.evaluate_probe(active, i2c_addrs)
        self.render_state(state)
        return state

    def close(self) -> None:
        """Release RGB LED and SMBus handles cleanly."""
        if self._rgb is not None:
            self._rgb.close()
        if self._smbus is not None:
            self._smbus.close()
