"""Deterministic real-time GPIO/I2C wiring verifier driven by VirtualPiBench pinout_spec."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

BringUpStatus = Literal["YELLOW", "GREEN", "RED", "COMPLETE"]

_INPUT_PRIORITY: dict[str, int] = {
    "button": 0,
    "lcd1602": 1,
    "dht11": 2,
    "hcsr04": 3,
    "pir": 4,
    "mpu6050": 5,
    "adc": 6,
    "mfrc522": 7,
    "relay": 8,
    "buzzer": 9,
    "led": 10,
    "servo_sg90": 11,
    "motor_l293d": 12,
    "stepper_28byj48": 13,
}

_SHORT_LABEL: dict[str, str] = {
    "button": "BTN",
    "lcd1602": "LCD",
    "dht11": "DHT",
    "hcsr04": "SONAR",
    "pir": "PIR",
    "mpu6050": "IMU",
    "adc": "ADC",
    "mfrc522": "RFID",
    "relay": "RELAY",
    "buzzer": "BUZZ",
    "led": "LED",
    "servo_sg90": "SERVO",
    "motor_l293d": "MOTOR",
    "stepper_28byj48": "STEP",
}


def _fit16(text: str) -> str:
    """Truncate and normalize text cleanly for a 16-column LCD1602 display row."""
    clean = str(text).replace("\n", " ").strip()
    return clean[:16]


def _normalize_i2c_addr(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, int):
        return f"0x{raw:02x}"
    txt = str(raw).strip().lower()
    if not txt:
        return None
    if txt.startswith("0x"):
        return f"0x{int(txt, 16):02x}"
    return f"0x{int(txt):02x}"


@dataclass(frozen=True)
class BringUpStep:
    """One atomic physical wiring verification substep derived from pinout_spec."""

    index: int
    total: int
    device_name: str
    device_type: str
    bus: str
    expected_pins: list[int]
    i2c_address: str | None
    instruction: str
    lcd_line0: str
    lcd_line1: str


@dataclass(frozen=True)
class BringUpState:
    """Serializable snapshot of the BringUpVerifier feedback loop (LED + LCD1602)."""

    status: BringUpStatus
    current_step_index: int
    total_steps: int
    verified_indices: list[int]
    lcd_line0: str
    lcd_line1: str
    last_error: str | None
    current_step: dict[str, Any] | None
    steps: list[dict[str, Any]]
    history: list[dict[str, Any]]


def _iter_device_entries(pinout_spec: dict[str, Any]) -> list[dict[str, Any]]:
    raw_devices = pinout_spec.get("devices")
    if isinstance(raw_devices, list):
        return [d for d in raw_devices if isinstance(d, dict)]
    if isinstance(raw_devices, dict):
        entries: list[dict[str, Any]] = []
        for name, spec in raw_devices.items():
            if isinstance(spec, dict):
                entries.append({"name": name, **spec})
        return entries
    return []


def build_bringup_steps(pinout_spec: dict[str, Any]) -> list[BringUpStep]:
    """Build ordered safety-first physical wiring steps from a VirtualPiBench pinout_spec."""
    entries = _iter_device_entries(pinout_spec)
    ordered = sorted(
        entries,
        key=lambda d: (_INPUT_PRIORITY.get(str(d.get("device_type") or ""), 50), str(d.get("name") or "")),
    )

    total = len(ordered)
    steps: list[BringUpStep] = []
    for idx, dev in enumerate(ordered, start=1):
        dev_type = str(dev.get("device_type") or "device")
        dev_name = str(dev.get("name") or dev_type)
        raw_pins = dev.get("pins") or {}
        pin_pairs = sorted((str(k), int(v)) for k, v in raw_pins.items()) if isinstance(raw_pins, dict) else []
        expected_pins = sorted({pin for _, pin in pin_pairs})
        i2c_addr = _normalize_i2c_addr(dev.get("address"))

        if i2c_addr is not None and not expected_pins:
            bus = "i2c"
            instruction = f"Connect I2C {dev_name} ({dev_type}) to SDA/SCL @ {i2c_addr}."
            short = _SHORT_LABEL.get(dev_type, dev_type[:6].upper())
            lcd0 = _fit16(f"S{idx}/{total}: {short}")
            lcd1 = _fit16(f"I2C -> {i2c_addr}")
        else:
            bus = "spi" if dev_type == "mfrc522" else "gpio"
            pins_desc = ", ".join(f"{k}=GPIO{v}" for k, v in pin_pairs) if pin_pairs else "default pins"
            instruction = f"Wire {dev_name} ({dev_type}) -> {pins_desc}."
            short = _SHORT_LABEL.get(dev_type, dev_type[:6].upper())
            lcd0 = _fit16(f"S{idx}/{total}: {short}")
            pin_csv = ",".join(str(p) for p in expected_pins)
            lcd1 = _fit16(f"WIRE GPIO {pin_csv}")

        steps.append(
            BringUpStep(
                index=idx,
                total=total,
                device_name=dev_name,
                device_type=dev_type,
                bus=bus,
                expected_pins=expected_pins,
                i2c_address=i2c_addr,
                instruction=instruction,
                lcd_line0=lcd0,
                lcd_line1=lcd1,
            )
        )
    return steps


class BringUpVerifier:
    """Stateful real-time physical wiring verifier returning YELLOW, RED, GREEN, or COMPLETE."""

    def __init__(self, pinout_spec: dict[str, Any]) -> None:
        self.pinout_spec = pinout_spec
        self.steps: list[BringUpStep] = build_bringup_steps(pinout_spec)
        self.current_idx: int = 0
        self.verified_indices: list[int] = []
        self.history: list[dict[str, Any]] = []
        self.last_error: str | None = None
        if self.steps:
            self.status: BringUpStatus = "YELLOW"
            self.lcd_line0 = self.steps[0].lcd_line0
            self.lcd_line1 = self.steps[0].lcd_line1
        else:
            self.status = "COMPLETE"
            self.lcd_line0 = _fit16("ALL STEPS PASS")
            self.lcd_line1 = _fit16("READY TO RUN")

        self._known_i2c_addrs: set[str] = {
            addr for s in self.steps if s.i2c_address is not None for addr in (s.i2c_address,)
        }

    def _already_verified_pins(self) -> set[int]:
        verified_set = set(self.verified_indices)
        pins: set[int] = set()
        for step in self.steps:
            if step.index in verified_set:
                pins.update(step.expected_pins)
        return pins

    def _verified_i2c_addrs(self) -> set[str]:
        verified_set = set(self.verified_indices)
        addrs: set[str] = set()
        for step in self.steps:
            if step.index in verified_set and step.i2c_address is not None:
                addrs.add(step.i2c_address)
        return addrs

    def _advance_after_pass(self, passed_step: BringUpStep) -> None:
        self.verified_indices.append(passed_step.index)
        self.last_error = None
        if self.current_idx + 1 >= len(self.steps):
            self.current_idx = len(self.steps)
            self.status = "COMPLETE"
            self.lcd_line0 = _fit16("ALL STEPS PASS")
            self.lcd_line1 = _fit16("READY TO RUN")
        else:
            self.current_idx += 1
            self.status = "GREEN"
            self.lcd_line0 = _fit16(f"OK: STEP {passed_step.index}/{passed_step.total}")
            self.lcd_line1 = _fit16(f"{passed_step.device_name[:11]} PASS")

    def evaluate_probe(
        self,
        active_gpio_pins: set[int] | list[int],
        i2c_addresses: set[str] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate live GPIO/I2C scan readings against the current substep."""
        if self.status == "COMPLETE" or self.current_idx >= len(self.steps):
            self.status = "COMPLETE"
            self.lcd_line0 = _fit16("ALL STEPS PASS")
            self.lcd_line1 = _fit16("READY TO RUN")
            return self.snapshot()

        step = self.steps[self.current_idx]
        active_pins = {int(p) for p in active_gpio_pins}
        norm_i2c = {addr for raw in (i2c_addresses or ()) if (addr := _normalize_i2c_addr(raw)) is not None}

        if step.bus == "i2c":
            unexpected_i2c = sorted(norm_i2c - self._known_i2c_addrs - self._verified_i2c_addrs())
            if unexpected_i2c:
                self.status = "RED"
                self.last_error = f"Unexpected I2C address {unexpected_i2c[0]} instead of {step.i2c_address}"
                self.lcd_line0 = _fit16("ERR: WRONG I2C!")
                self.lcd_line1 = _fit16(f"GOT {unexpected_i2c[0]}!={step.i2c_address}")
            elif step.i2c_address and step.i2c_address in norm_i2c:
                self._advance_after_pass(step)
            else:
                self.status = "YELLOW"
                self.last_error = None
                self.lcd_line0 = step.lcd_line0
                self.lcd_line1 = step.lcd_line1
        else:
            expected = set(step.expected_pins)
            unexpected = sorted(active_pins - self._already_verified_pins() - expected)
            if unexpected:
                got_pin = unexpected[0]
                exp_pin = sorted(expected)[0] if expected else "?"
                self.status = "RED"
                self.last_error = f"Unexpected GPIO {got_pin} active while expecting GPIO {sorted(expected)}"
                self.lcd_line0 = _fit16("ERR: WRONG PIN!")
                self.lcd_line1 = _fit16(f"GOT {got_pin} != {exp_pin}")
            elif expected.issubset(active_pins):
                self._advance_after_pass(step)
            else:
                self.status = "YELLOW"
                self.last_error = None
                self.lcd_line0 = step.lcd_line0
                self.lcd_line1 = step.lcd_line1

        self.history.append(
            {
                "step_index": step.index,
                "device_name": step.device_name,
                "status": self.status,
                "lcd_line0": self.lcd_line0,
                "lcd_line1": self.lcd_line1,
                "error": self.last_error,
            }
        )
        return self.snapshot()

    def state(self) -> BringUpState:
        """Return typed BringUpState snapshot."""
        cur = asdict(self.steps[self.current_idx]) if self.current_idx < len(self.steps) else None
        return BringUpState(
            status=self.status,
            current_step_index=min(self.current_idx + 1, len(self.steps)),
            total_steps=len(self.steps),
            verified_indices=list(self.verified_indices),
            lcd_line0=self.lcd_line0,
            lcd_line1=self.lcd_line1,
            last_error=self.last_error,
            current_step=cur,
            steps=[asdict(s) for s in self.steps],
            history=list(self.history[-16:]),
        )

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-serializable state dictionary for Pi console and Studio UI."""
        return asdict(self.state())
