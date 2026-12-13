"""FNK0025, 830 contacts, Pi 4B breakout. Power-off placement, never evidence.

Coordinates, intended nets and physical terminals are separate. A jumper
joins two strips. Components and resistors do not implicitly short their legs.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from .breadboard import BCM_TO_PHYS
from .shuttle_build import ASSEMBLY_REVISION, LCD_ADDRESS, RGB_PINS

CHAPTERS = {
    "console": "Console RGB",
    "motor_l293d": "L293D bridge",
    "button": "Stop button",
    "hcsr04": "Ultrasonic sensor",
    "led": "Red beacon",
    "lcd1602": "Shared LCD",
}
LCD_CHECK = (
    "Keep both supplies disconnected. Before power, verify that SDA and SCL stay within the Pi’s "
    "3.3 V limit with the LCD on a 5 V supply."
)
ORIENTATION = (
    "Ribbon left. Numbers increase to the right. J is at the top, A at the bottom. The center gap separates F from E."
)
SUPPLY = "Keep the Pi unplugged and the motor supply disconnected. J44 and F43 are reserved. No power-up is part of this guide."
HEADER = {
    **{p: f"GPIO{b}" for b, p in BCM_TO_PHYS.items()},
    **dict.fromkeys((1, 17), "3V3"),
    **dict.fromkeys((2, 4), "5V"),
    **dict.fromkeys((6, 9, 14, 20, 25, 30, 34, 39), "GND"),
}
PINS = {
    "motor_l293d": ("in1", "in2", "en"),
    "button": ("pin",),
    "hcsr04": ("trigger", "echo"),
    "led": ("pin",),
    "lcd1602": (),
}
PORTS = {
    "SONAR.VCC": "5V",
    "SONAR.TRIG": "trigger",
    "SONAR.ECHO": "raw",
    "SONAR.GND": "GND",
    "MOTOR.1": "out1",
    "MOTOR.2": "out2",
    "LCD.VCC": "5V",
    "LCD.GND": "GND",
    "LCD.SDA": "GPIO2",
    "LCD.SCL": "GPIO3",
}
LCD_HEADER = ("LCD.GND", "LCD.VCC", "LCD.SDA", "LCD.SCL")
DIP = [f"E{i}" for i in range(34, 42)] + [f"F{i}" for i in range(41, 33, -1)]
DIP_NAMES = [
    "1,2EN",
    "1A",
    "1Y",
    "GND",
    "GND",
    "2Y",
    "2A",
    "VCC2",
    "3,4EN",
    "3A",
    "3Y",
    "GND",
    "GND",
    "4Y",
    "4A",
    "VCC1",
]


class PlanError(ValueError):
    """No executable placement for this specific board."""


def header(pin):
    return ("A" if pin % 2 else "J") + str((pin + 1) // 2)


def strip(point):
    if point in PORTS:
        return point
    if not re.fullmatch(r"[A-J](?:[1-9]|[1-5]\d|6[0-3])", point):
        raise PlanError(f"Unknown terminal {point}")
    return ("A" if point[0] <= "E" else "J") + point[1:]


def _pins(devices):
    selected = {}
    used = {2, 3, *RGB_PINS}
    for dev in devices:
        kind = dev["device_type"]
        if kind not in PINS or kind in selected:
            raise PlanError(f"No free FNK0025 footprint for {kind}.")
        pins = dev.get("pins", {})
        if set(pins) != set(PINS[kind]):
            raise PlanError(f"Incomplete signal mapping for {kind}.")
        if kind == "lcd1602" and (dev.get("address") != LCD_ADDRESS or dev.get("i2c_bus", 1) != 1):
            raise PlanError("This board has one LCD at 0x27 on I2C1.")
        for bcm in pins.values():
            if type(bcm) is not int or bcm not in BCM_TO_PHYS or bcm in used:
                raise PlanError(f"Unavailable BCM {bcm} for {kind}.")
            used.add(bcm)
        selected[kind] = pins
    return selected


def validate(actions, devices):
    """Independently trace the strip graph to required package and port nets."""
    pins = _pins(devices)
    expected = {}
    fixed = {}

    def part(ref, kind, value, nets, holes=None):
        expected[ref] = (kind, value, nets)
        if holes:
            fixed[ref] = holes

    def gpio(kind, key="pin"):
        return f"GPIO{pins[kind][key]}"

    part("RGB", "rgb", None, ["red", "3V3", "green", "blue"], ["C47", "C48", "C49", "C50"])
    for channel, bcm in zip(("red", "green", "blue"), RGB_PINS, strict=True):
        part("R-" + channel, "resistor", 220, [channel, f"GPIO{bcm}"])
    ports = {k: v for k, v in PORTS.items() if k.startswith("LCD.")}
    if "motor_l293d" in pins:
        m = "motor_l293d"
        en = gpio(m, "en")
        part(
            "U1",
            "dip",
            None,
            [
                en,
                gpio(m, "in1"),
                "out1",
                "GND",
                "GND",
                "out2",
                gpio(m, "in2"),
                "motor5",
                "GND",
                "GND",
                "nc11",
                "GND",
                "GND",
                "nc14",
                "GND",
                "motor5",
            ],
            DIP,
        )
        part("R-EN", "resistor", 10000, [en, "GND"])
        for cap in ("C1", "C2"):
            part(cap, "cap", 100, ["motor5", "GND"])
        ports.update({"MOTOR.1": "out1", "MOTOR.2": "out2", "F43": "GND", "J44": "motor5"})
    if "button" in pins:
        part("SW1", "button", None, [gpio("button"), "switch2", "switch3", "3V3"], ["D30", "D32", "G30", "G32"])
    if "hcsr04" in pins:
        echo = gpio("hcsr04", "echo")
        part("R-top", "resistor", 1000, ["raw", echo])
        part("R-low", "resistor", 1000, [echo, "GND"])
        ports.update({k: v for k, v in PORTS.items() if k.startswith("SONAR.")})
        ports["SONAR.TRIG"] = gpio("hcsr04", "trigger")
    if "led" in pins:
        part("D1", "led", None, ["anode", "GND"], ["H61", "H60"])
        part("R-led", "resistor", 220, [gpio("led"), "anode"])
    graph = defaultdict(set)
    terminals = defaultdict(set)
    for pin, net in HEADER.items():
        terminals[header(pin)].add(net)
    for port, net in ports.items():
        terminals[strip(port)].add(net)
    occupied = set()
    seen = set()
    for a in actions:
        ref, kind, points = a["id"], a["kind"], a["points"]
        if ref in seen:
            raise PlanError(f"Repeated item {ref}")
        seen.add(ref)
        for hole in points:
            strip(hole)
            if hole in occupied:
                raise PlanError(f"Two leads occupy {hole}")
            if hole in ("J44", "F43") or (
                hole not in PORTS and int(hole[1:]) <= 20 and (hole[0] in "DEFG" or strip(hole) not in terminals)
            ):
                raise PlanError(f"{hole} is reserved or covered by the breakout")
            occupied.add(hole)
        if kind == "wire":
            if len(points) != 2:
                raise PlanError(f"Bad wire {ref}")
            if (a["chapter"] == "lcd1602" or any(p in LCD_HEADER for p in points)) and (
                a["chapter"] != "lcd1602"
                or points[1] not in LCD_HEADER
                or a.get("header_pin") != LCD_HEADER.index(points[1]) + 1
            ):
                raise PlanError(f"Incorrect four-pin LCD header on {ref}")
            x, y = map(strip, points)
            if x == y or y in graph[x]:
                raise PlanError(f"Redundant link {ref}")
            graph[x].add(y)
            graph[y].add(x)
        else:
            spec = expected.pop(ref, None)
            if not spec or (kind, a.get("value")) != spec[:2] or len(points) != len(spec[2]):
                raise PlanError(f"Wrong part or value for {ref}")
            if ref in fixed and points != fixed[ref]:
                raise PlanError(f"Incorrect footprint or pin 1 on {ref}")
            if kind == "resistor" and (
                points[0][0] != points[1][0] or abs(int(points[0][1:]) - int(points[1][1:])) < 3
            ):
                raise PlanError(f"Insufficient resistor span for {ref}")
            for hole, net in zip(points, spec[2], strict=True):
                terminals[strip(hole)].add(net)
    if expected:
        raise PlanError(f"Missing {next(iter(expected))}")
    if not set(ports) - {"F43", "J44"} <= occupied:
        raise PlanError("Missing off-board connection")
    # Equivalent Pi supply contacts are already joined inside the Pi.
    for net in ("3V3", "GND", "5V"):
        root = next(header(pin) for pin, value in HEADER.items() if value == net)
        for pin, value in HEADER.items():
            if value == net:
                graph[root].add(header(pin))
                graph[header(pin)].add(root)
    remaining = set(graph) | set(terminals)
    found = set()
    while remaining:
        todo = [next(iter(remaining))]
        nets = set()
        while todo:
            s = todo.pop()
            if s in remaining:
                remaining.remove(s)
                todo.extend(graph[s])
                nets.update(terminals[s])
        if len(nets) != 1:
            raise PlanError(f"Short or floating link at {s}: {sorted(nets)}")
        net = nets.pop()
        if net in found:
            raise PlanError(f"Open connection on {net}")
        found.add(net)
    for end, peers in graph.items():
        if end not in terminals and len(peers) < 2:
            raise PlanError(f"Loose wire at {end}")
    return {
        "occupied": len(occupied - PORTS.keys()),
        "ports": len(occupied & PORTS.keys()),
        "nets": len(found),
    }


def compile_plan(devices):
    pins = _pins(devices)
    actions = []
    chapter = "console"

    def add(ref, kind, title, points, detail="", **meta):
        actions.append(dict(id=ref, chapter=chapter, kind=kind, title=title, points=points, detail=detail, **meta))

    def wire(a, b, title, color="black", detail="", **meta):
        add(f"{a}-{b}", "wire", title, [a, b], detail, color=color, **meta)

    def resistor(ref, a, b, value, title):
        add(ref, "resistor", title, [a, b], "One axial resistor. Either direction.", value=value)

    def signal(role, dest, title, color):
        bcm = pins[chapter][role]
        pin = BCM_TO_PHYS[bcm]
        wire(header(pin), dest, title, color, f"BCM {bcm} · physical pin {pin}.", signal=role, bcm=bcm)

    add(
        "RGB",
        "rgb",
        "Seat the clear four-leg RGB LED",
        ["C47", "C48", "C49", "C50"],
        "Left to right: red, long common (+), green, blue. Match the tested common-anode part.",
        labels=["R", "+", "G", "B"],
    )
    for channel, a, b in (("red", "E47", "E52"), ("green", "D49", "D53"), ("blue", "B50", "B54")):
        resistor("R-" + channel, a, b, 220, f"{channel.title()} channel · 220 ohm")
    for color, bcm, col in zip(("red", "green", "blue"), RGB_PINS, (52, 53, 54), strict=True):
        wire(
            header(BCM_TO_PHYS[bcm]),
            f"C{col}",
            f"{color.title()} signal",
            color,
            f"BCM {bcm}. Route below the board.",
        )
    wire(
        "B9",
        "A48",
        "Common positive · 3.3 V",
        "orange",
        "Pin 17 to the long leg. The three channels are active low.",
    )
    if "motor_l293d" in pins:
        chapter = "motor_l293d"
        add(
            "U1",
            "dip",
            "Seat the L293D across the gap",
            DIP.copy(),
            "Notch left toward the ribbon. Dot at E34. Pins 1–8 run right to E41. Pins 9–16 return from F41 to F34.",
            labels=DIP_NAMES,
        )
        for a, b, what in (
            ("A20", "J42", "Start common ground"),
            ("I42", "J43", "Extend ground"),
            ("F42", "E42", "Bridge ground across the gap"),
            ("A37", "C42", "Ground pin 4"),
            ("A38", "B42", "Ground pin 5"),
            ("J38", "I43", "Ground pin 12"),
            ("J37", "G42", "Ground pin 13"),
            ("J41", "G43", "Hold pin 9 low"),
            ("J40", "H43", "Hold pin 10 low"),
            ("J35", "H42", "Hold pin 15 low"),
        ):
            wire(a, b, what)
        resistor("R-EN", "D34", "D38", 10000, "Enable pulldown · 10 kilohm")
        for cap, a, b, pin in (("C1", "H34", "H37", 16), ("C2", "C41", "C38", 8)):
            add(
                cap,
                "cap",
                f"Bypass pin {pin} · 100 nF",
                [a, b],
                "Use a nonpolar ceramic capacitor.",
                value=100,
            )
        for role, dest, a, b, title, color in (
            ("in1", "E22", "B22", "A35", "IN1", "blue"),
            ("in2", "E24", "B24", "A40", "IN2", "green"),
            ("en", "E26", "B26", "A34", "Enable", "yellow"),
        ):
            signal(role, dest, title + " signal", color)
            wire(a, b, title + " to chip", color)
        wire("I44", "J34", "Logic feed · pin 16", "red", "Keep J44 empty. This strip is separate from Pi 5 V.")
        wire("H44", "A41", "Motor feed · pin 8", "red", "Keep both external supply leads disconnected.")
        for pin, a, b, color in ((3, "A36", "MOTOR.1", "blue"), (6, "A39", "MOTOR.2", "orange")):
            wire(
                a,
                b,
                f"Motor lead · pin {pin}",
                color,
                "Secure the motor first. No traction power. Check its rating and stall current separately.",
            )
    if "button" in pins:
        chapter = "button"
        add(
            "SW1",
            "button",
            "Fit the yellow stop button",
            ["D30", "D32", "G30", "G32"],
            "Straddle the gap. Verify the diagonal contacts are open until pressed.",
        )
        signal("pin", "F22", "Stop signal", "yellow")
        wire("H22", "A30", "Connect the first corner", "yellow")
        wire(
            "A9",
            "J32",
            "Opposite corner · 3.3 V",
            "orange",
            "Active high with a pull-down. Check release separately.",
        )
    if "hcsr04" in pins:
        chapter = "hcsr04"
        wire("J15", "A56", "Ground for the divider")
        resistor("R-low", "B60", "B56", 1000, "Lower divider · 1 kilohm")
        resistor("R-top", "D63", "D60", 1000, "Upper divider · 1 kilohm")
        wire(
            "C56",
            "SONAR.GND",
            "HC-SR04 ground",
            "black",
            "Two silver cylinders. Read the module labels. Keep it off the board.",
        )
        wire(
            "C63",
            "SONAR.ECHO",
            "Raw ECHO to divider",
            "orange",
            "5 V side only. Never connect raw ECHO to the Pi.",
        )
        signal("echo", "E60", "Protected ECHO only", "blue")
        signal("trigger", "E58", "Trigger signal", "brown")
        wire("C58", "SONAR.TRIG", "TRIG on the sensor", "brown")
        wire(
            "J2",
            "SONAR.VCC",
            "Sensor supply · 5 V",
            "red",
            "Check the divider junction at column 60 before any later power test.",
        )
    if "led" in pins:
        chapter = "led"
        add(
            "D1",
            "led",
            "Fit the separate red beacon",
            ["H61", "H60"],
            "Long leg at H61. Short leg at H60.",
            labels=["+", "−"],
        )
        resistor("R-led", "G58", "G61", 220, "Beacon resistor · 220 ohm")
        wire("A5", "J60", "Short leg to ground")
        signal("pin", "F58", "Beacon signal", "red")
    chapter = "lcd1602"
    # Freenove FNK0025 chapter 20, pp. 161–162. The integrated four-pin header
    # is separate from the row of 16 pads. Connectivity cannot certify bus levels.
    for pin, (hole, terminal, title, color, detail) in enumerate(
        (
            ("J3", "GND", "Display ground", "black", "Pin 1 on the four-pin LCD header. Pi physical pin 6."),
            (
                "J1",
                "VCC",
                "Display supply · 5 V",
                "red",
                "LCD pin 2 (VCC or VDD). Pi physical pin 2. Keep power off.",
            ),
            ("A2", "SDA", "Display data · SDA", "white", "LCD pin 3. BCM 2 on Pi physical pin 3."),
            (
                "A3",
                "SCL",
                "Display clock · SCL",
                "yellow",
                "LCD pin 4. BCM 3 on Pi physical pin 5. Stop before power.",
            ),
        ),
        1,
    ):
        wire(hole, f"LCD.{terminal}", title, color, detail, header_pin=pin)
    stats = validate(actions, devices)
    bom = Counter((a["kind"], a.get("value")) for a in actions)
    return {
        "revision": ASSEMBLY_REVISION,
        "orientation": ORIENTATION,
        "power": SUPPLY,
        "lcd_check": LCD_CHECK,
        "chapters": {k: v for k, v in CHAPTERS.items() if any(a["chapter"] == k for a in actions)},
        "actions": actions,
        "stats": stats,
        "bom": [{"kind": k, "value": v, "count": n} for (k, v), n in bom.items()],
    }


def step_layout(step, plan):
    def address(point):
        return {"row": point[0].lower(), "col": int(point[1:])}

    chapter = step["device_type"]
    routes = []
    for signal in step["signals"]:
        action = next(
            (a for a in plan["actions"] if a["chapter"] == chapter and a.get("signal") == signal["name"]),
            None,
        )
        if action:
            a, b = action["points"]
            routes.append(
                {"signal": signal, "source": address(a), "sourceKind": "breakout", "destination": address(b)}
            )
    locations = {"motor_l293d": ("E34", 8), "button": ("D30", 3), "hcsr04": ("D60", 4), "led": ("H60", 2)}
    slot = None
    if chapter in locations:
        pos, width = locations[chapter]
        slot = {
            **address(pos),
            "width": width,
            "compRow": pos[0].lower(),
            "wireRow": pos[0].lower(),
            "bank": "top" if pos[0] > "E" else "bottom",
        }
    return {"slot": slot, "routes": routes}
