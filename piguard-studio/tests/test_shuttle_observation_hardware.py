"""Fake Pi adapters for non-motor bring-up IO."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from piguard.bringup import shuttle_hardware


def test_link_confirmation_reaches_both_console_devices(monkeypatch):
    seen = []
    console = object.__new__(shuttle_hardware.ShuttleObservationConsole)
    console._rgb = SimpleNamespace(color=None)
    console._lcd = SimpleNamespace(display=lambda *lines: seen.append(lines))
    monkeypatch.setattr(shuttle_hardware.time, "sleep", lambda _: None)
    console.indicate_connected()
    assert console._rgb.color == (0.0, 0.0, 1.0)
    assert seen and seen[0][0] == "PIGUARD LINKED"


def test_beacon_is_one_finite_pulse_on_the_project_pin(monkeypatch):
    events = []
    gpio = SimpleNamespace(
        gpiochip_open=lambda chip: 7,
        gpio_claim_output=lambda *args: events.append(("claim", args)),
        tx_pulse=lambda *args, **kwargs: events.append(("pulse", args, kwargs)),
        gpio_write=lambda *args: events.append(("write", args)),
        gpio_free=lambda *args: events.append(("free", args)),
        gpio_claim_input=lambda *args: events.append(("input", args)),
        SET_PULL_DOWN=4,
        gpiochip_close=lambda chip: events.append(("close", chip)),
    )
    monkeypatch.setitem(sys.modules, "lgpio", gpio)
    monkeypatch.setattr(shuttle_hardware.time, "sleep", lambda _: None)
    console = object.__new__(shuttle_hardware.ShuttleObservationConsole)
    console._blink()
    assert events == [
        ("claim", (7, 27, 0)),
        ("pulse", (7, 27, 350000, 1000), {"pulse_cycles": 1}),
        ("write", (7, 27, 0)),
        ("free", (7, 27)),
        ("input", (7, 27, 4)),
        ("close", 7),
    ]


@pytest.mark.parametrize("kind", ["beacon", "sonar"])
@pytest.mark.parametrize("failure", ["pulse", "write", "claim"])
def test_observation_cleanup_after_io_fault(monkeypatch, kind, failure):
    events = []

    def operation(name):
        def call(*args, **kwargs):
            events.append((name, args))
            if name == failure:
                raise OSError(name)

        return call

    gpio = SimpleNamespace(
        gpiochip_open=lambda chip: 7,
        gpio_claim_output=operation("claim"),
        gpio_claim_alert=operation("alert"),
        gpio_read=lambda *_: False,
        callback=lambda *_: SimpleNamespace(cancel=operation("cancel")),
        tx_pulse=operation("pulse"),
        gpio_write=operation("write"),
        gpio_free=operation("free"),
        gpio_claim_input=operation("input"),
        gpiochip_close=operation("close"),
        SET_PULL_DOWN=4,
        BOTH_EDGES=3,
    )
    monkeypatch.setitem(sys.modules, "lgpio", gpio)
    monkeypatch.setattr(shuttle_hardware.time, "sleep", lambda _: None)
    console = object.__new__(shuttle_hardware.ShuttleObservationConsole)
    action, pin = (console._blink, 27) if kind == "beacon" else (console._distance_cm, 19)
    with pytest.raises(OSError, match=failure):
        action()
    if failure == "claim":
        assert events == [("claim", (7, pin, 0)), ("close", (7,))]
    else:
        assert events[-4:] == [
            ("write", (7, pin, 0)),
            ("free", (7, pin)),
            ("input", (7, pin, 4)),
            ("close", (7,)),
        ]
        if kind == "sonar":
            assert events[-5] == ("cancel", ())


def test_preflight_names_a_claimed_pin_and_closes_chip(monkeypatch):
    monkeypatch.setattr(shuttle_hardware.Path, "read_text", lambda _: "Raspberry Pi 4 Model B Rev 1.4\0")
    monkeypatch.setattr(shuttle_hardware.Path, "exists", lambda _: True)
    gpios = {2, 3, 5, 6, 13, 17, 19, 21, 22, 23, 25, 27}
    modes = "\n".join(f"{pin:2d}: {'a0' if pin in (2, 3) else 'ip'} -- pd | lo" for pin in sorted(gpios))
    monkeypatch.setattr(shuttle_hardware.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=modes))
    closed = []

    def info(chip, pin):
        return (0, pin, 1, "GPIO", "already-owned") if pin == 22 else (0, pin, 0, "GPIO", "")

    monkeypatch.setitem(
        sys.modules,
        "lgpio",
        SimpleNamespace(
            gpio_get_line_info=info,
            gpiochip_open=lambda chip: 4,
            gpiochip_close=closed.append,
        ),
    )
    with pytest.raises(ValueError, match="BCM 22.*already-owned"):
        shuttle_hardware.validate_hardware_availability()
    assert closed == [4]
