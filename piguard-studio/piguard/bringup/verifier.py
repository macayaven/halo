"""Deterministic real-time GPIO/I2C wiring verifier driven by VirtualPiBench pinout_spec."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from piguard.bench.scenario import parse_bcm_pin
from piguard.bringup.breadboard import BCM_TO_PHYS, ProjectSignal, build_breadboard_layout
from piguard.bringup.freenove import compile_plan, step_layout
from piguard.bringup.shuttle_build import FREENOVE, LCD_ADDRESS, LCD_BUS, LCD_OWNER, PROFILE_ID
from piguard.bringup.wiring_notes import step_wiring_notes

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


_WIRING_ORDER = {"hcsr04": ("trigger", "echo"), "motor_l293d": ("in1", "in2", "en")}
_I2C_SIGNALS = (("SDA", 2), ("SCL", 3))
_SPI0_SIGNALS = (("SCK", 11), ("MOSI", 10), ("MISO", 9))
_SPI0_CE0 = ("SDA / CE0", 8)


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
    signals: list[ProjectSignal]
    i2c_address: str | None
    instruction: str
    lcd_line0: str
    lcd_line1: str
    i2c_bus: int | None = None
    shared_with: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for field in ("i2c_bus", "shared_with"):
            if result[field] is None:
                result.pop(field)
        result.update(step_wiring_notes(self.device_type, shared_with=self.shared_with))
        return result


@dataclass(frozen=True)
class BringUpState:
    """Serializable snapshot of the BringUpVerifier feedback loop (LED + LCD1602)."""

    status: BringUpStatus
    current_step_index: int
    total_steps: int
    verified_indices: list[int]
    regressed_step: int | None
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
    single_reader = sum(dev.get("device_type") == "mfrc522" for dev in ordered) == 1
    steps: list[BringUpStep] = []
    for idx, dev in enumerate(ordered, start=1):
        dev_type = str(dev.get("device_type") or "device")
        dev_name = str(dev.get("name") or dev_type)
        raw_pins = dev.get("pins") or {}
        pin_pairs = (
            sorted((str(k), parse_bcm_pin(v)) for k, v in raw_pins.items()) if isinstance(raw_pins, dict) else []
        )
        declared_pins = dict(pin_pairs)
        role_order = _WIRING_ORDER.get(dev_type, ())
        leads = [(role, declared_pins[role]) for role in role_order if role in declared_pins]
        leads.extend((role, pin) for role, pin in pin_pairs if role not in role_order)
        expected_pins = sorted({pin for _, pin in pin_pairs})
        i2c_addr = _normalize_i2c_addr(dev.get("address"))
        shared_with = None
        i2c_bus = None

        if i2c_addr is not None and not expected_pins:
            bus = "i2c"
            shared_with = dev.get("shared_with")
            i2c_bus = dev.get("i2c_bus")
            leads = [] if shared_with == LCD_OWNER else list(_I2C_SIGNALS)
            if shared_with == LCD_OWNER:
                instruction = f"Reuse the shared console LCD for {dev_name} on I2C{LCD_BUS} at {i2c_addr}."
            else:
                instruction = f"Connect I2C {dev_name} ({dev_type}) to SDA/SCL @ {i2c_addr}."
            short = _SHORT_LABEL.get(dev_type, dev_type[:6].upper())
            lcd0 = _fit16(f"S{idx}/{total}: {short}")
            lcd1 = _fit16(f"I2C -> {i2c_addr}")
        else:
            bus = "spi" if dev_type == "mfrc522" else "gpio"
            pins_desc = ", ".join(f"{k}=GPIO{v}" for k, v in pin_pairs) if pin_pairs else "default pins"
            if bus == "spi":
                leads = [*_SPI0_SIGNALS, *leads]
                if single_reader:
                    leads.insert(0, _SPI0_CE0)
                signal_text = ", ".join(f"{role}=GPIO{pin}" for role, pin in leads)
                select = (
                    "Use SPI0 CE0 (/dev/spidev0.0) for the module's SDA chip-select pad."
                    if single_reader
                    else "Assign each reader a distinct chip select and configure the driver to match before wiring."
                )
                instruction = (
                    f"Connect {dev_name} (MFRC522) to SPI0: {signal_text}. {select} "
                    "Connect 3.3 V and GND. Leave IRQ unused. "
                    "A GPIO probe checks reset only. Test RFID communication separately."
                )
            else:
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
                signals=[{"name": role, "bcm": pin, "physPin": BCM_TO_PHYS.get(pin)} for role, pin in leads],
                i2c_address=i2c_addr,
                instruction=instruction,
                lcd_line0=lcd0,
                lcd_line1=lcd1,
                i2c_bus=i2c_bus,
                shared_with=shared_with,
            )
        )
    return steps


class BringUpVerifier:
    """Stateful real-time physical wiring verifier returning YELLOW, RED, GREEN, or COMPLETE."""

    def __init__(self, pinout_spec: dict[str, Any], evidence_mode: str = "simulation") -> None:
        self.pinout_spec = pinout_spec
        self.assembly = None
        if FREENOVE and (pinout_spec.get("hardware_profile") or {}).get("id") == PROFILE_ID:
            self.assembly = compile_plan(_iter_device_entries(pinout_spec))
        self._completion_lines = (
            ("PROBES COMPLETE", "QUAL. PENDING")
            if evidence_mode == "hardware"
            else ("PRACTICE PASS", "SIMULATION ONLY")
        )
        self.steps: list[BringUpStep] = build_bringup_steps(pinout_spec)
        self.current_idx: int = 0
        self.verified_indices: list[int] = []
        self.regressed_step: int | None = None
        self.history: list[dict[str, Any]] = []
        self.last_error: str | None = None
        if self.steps:
            self.status: BringUpStatus = "YELLOW"
            self.lcd_line0 = self.steps[0].lcd_line0
            self.lcd_line1 = self.steps[0].lcd_line1
        else:
            self._set_complete()

        self._known_i2c_addrs: set[str] = {
            addr for s in self.steps if s.i2c_address is not None for addr in (s.i2c_address,)
        }
        profile = pinout_spec.get("hardware_profile") or {}
        if profile.get("id") == PROFILE_ID:
            self._known_i2c_addrs.add(f"0x{LCD_ADDRESS:02x}")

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

    def _set_complete(self) -> None:
        self.status = "COMPLETE"
        self.lcd_line0, self.lcd_line1 = self._completion_lines

    def _advance_after_pass(self, passed_step: BringUpStep) -> None:
        self.verified_indices.append(passed_step.index)
        self.regressed_step = None
        self.last_error = None
        if self.current_idx + 1 >= len(self.steps):
            self.current_idx = len(self.steps)
            self._set_complete()
        else:
            self.current_idx += 1
            self.status = "GREEN"
            self.lcd_line0 = _fit16(f"OK: STEP {passed_step.index}/{passed_step.total}")
            self.lcd_line1 = _fit16(f"{passed_step.device_name[:11]} PASS")

    def rewind_to_step(self, step_index: int) -> dict[str, Any]:
        """Reset verification back to ``step_index`` so the user can re-verify a failed substep."""
        if not self.steps:
            return self.snapshot()
        target = max(1, min(int(step_index), len(self.steps)))
        self.verified_indices = sorted(i for i in self.verified_indices if i < target)
        self.current_idx = target - 1
        step = self.steps[self.current_idx]
        self.regressed_step = None
        self.last_error = None
        self.status = "YELLOW"
        self.lcd_line0 = step.lcd_line0
        self.lcd_line1 = step.lcd_line1
        self.history.append(
            {
                "step_index": step.index,
                "device_name": step.device_name,
                "status": self.status,
                "lcd_line0": self.lcd_line0,
                "lcd_line1": self.lcd_line1,
                "error": None,
            }
        )
        return self.snapshot()

    def evaluate_probe(
        self,
        active_gpio_pins: set[int] | list[int],
        i2c_addresses: set[str] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Continuously check all verified substeps first, then evaluate the current substep."""
        active_pins = {parse_bcm_pin(p) for p in active_gpio_pins}
        norm_i2c = {addr for raw in (i2c_addresses or ()) if (addr := _normalize_i2c_addr(raw)) is not None}

        verified_set = set(self.verified_indices)
        for prev in self.steps:
            if prev.index not in verified_set:
                continue
            lost = False
            if prev.bus == "i2c":
                lost = bool(prev.i2c_address and prev.i2c_address not in norm_i2c)
            elif prev.expected_pins:
                lost = not set(prev.expected_pins).issubset(active_pins)
            if lost:
                self.status = "RED"
                self.regressed_step = prev.index
                self.last_error = (
                    f"Previously verified Step {prev.index} ({prev.device_name}) disconnected. "
                    f"Progress paused; return to Step {prev.index} and check wiring."
                )
                self.lcd_line0 = _fit16(f"ERR: S{prev.index} LOST!")
                self.lcd_line1 = _fit16(f"CHECK {prev.device_name[:10]}")
                self.history.append(
                    {
                        "step_index": prev.index,
                        "device_name": prev.device_name,
                        "status": self.status,
                        "lcd_line0": self.lcd_line0,
                        "lcd_line1": self.lcd_line1,
                        "error": self.last_error,
                    }
                )
                return self.snapshot()

        self.regressed_step = None

        if self.status == "COMPLETE" or self.current_idx >= len(self.steps):
            self._set_complete()
            return self.snapshot()

        step = self.steps[self.current_idx]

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
                exp_pin = min(expected) if expected else "?"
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
        steps = [step.to_dict() for step in self.steps]
        layouts = (
            [step_layout(step, self.assembly) for step in steps]
            if self.assembly
            else build_breadboard_layout([step.signals for step in self.steps])
        )
        for step, layout in zip(steps, layouts, strict=True):
            step["breadboard"] = layout
        cur = steps[self.current_idx] if self.current_idx < len(steps) else None
        return BringUpState(
            status=self.status,
            current_step_index=min(self.current_idx + 1, len(self.steps)),
            total_steps=len(self.steps),
            verified_indices=list(self.verified_indices),
            regressed_step=self.regressed_step,
            lcd_line0=self.lcd_line0,
            lcd_line1=self.lcd_line1,
            last_error=self.last_error,
            current_step=cur,
            steps=steps,
            history=list(self.history[-16:]),
        )

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-serializable state dictionary for Pi console and Studio UI."""
        state = asdict(self.state())
        if self.assembly:
            state["assembly"] = self.assembly
        return state
