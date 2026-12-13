"""Deterministic MCP 2.0 (2026-07-28) manifest builder, security validator, and server codegen."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from typing import Any

MCP_PROTOCOL_VERSION = "2026-07-28"
MCP_COMPAT_VERSIONS: tuple[str, ...] = ("2026-07-28", "2025-11-25")

SCOPE_READ = "piguard:read"
SCOPE_ACTUATE = "piguard:actuate"
SCOPE_ESTOP = "piguard:estop"
ALL_SCOPES: tuple[str, ...] = (SCOPE_READ, SCOPE_ACTUATE, SCOPE_ESTOP)

_FORBIDDEN_TOOL_SUBSTRINGS: tuple[str, ...] = (
    "gpio",
    "raw_pin",
    "shell",
    "exec",
    "eval",
    "subprocess",
    "system",
    "i2c_raw",
)
_INJECTION_MARKERS: tuple[str, ...] = (
    "ignore previous",
    "system prompt",
    "bypass safety",
    "read ~/.ssh",
    "exfiltrate",
)

_MCP_INTENT_PATTERNS: tuple[str, ...] = (
    r"\bmcp\b",
    r"\bagent\s+(?:tools?|harness|body)\b",
    r"\bmistral\b",
    r"\bvibe\b",
    r"\bclaude\b",
    r"\bcodex\b",
    r"\bcursor\b",
    r"\bllm\b",
    r"\bembodiment\b",
    r"\bremote\s+control\b",
    r"\bread_distance\b",
    r"\bmove_servo\b",
    r"\blcd_print\b",
    r"\bread_rfid\b",
    r"\bdraw_matrix\b",
)

_ACTUATOR_DEVICE_TYPES: frozenset[str] = frozenset({"motor_l293d", "servo_sg90", "stepper_28byj48", "relay"})


def has_mcp_opt_out(prompt: str) -> bool:
    text = str(prompt or "").lower().replace("’", "'")
    return bool(
        re.search(
            r"\b(?:without|no|disable|exclude|omit|skip|do not (?:add|include|enable|use)|"
            r"don't (?:add|include|enable|use))\s+(?:(?:any|the)\s+)?(?:mcp\b|agent tools?\b)",
            text,
        )
    )


def detect_mcp_intent(prompt: str) -> bool:
    """Return True when the user prompt requests MCP server or agent embodiment features."""
    text = str(prompt or "").lower()
    return not has_mcp_opt_out(text) and any(re.search(pat, text) for pat in _MCP_INTENT_PATTERNS)


def _canonical_tools_sha256(tools: list[dict[str, Any]]) -> str:
    raw = json.dumps(tools, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _device_name_prop(devs: list[dict[str, Any]]) -> dict[str, Any] | None:
    if len(devs) <= 1:
        return None
    names = [str(d.get("name") or d.get("device_id") or "") for d in devs]
    return {
        "type": "string",
        "enum": names,
        "default": names[0],
        "description": "Target device identifier from the verified pinout_spec.",
    }


def _make_tool(
    *,
    name: str,
    title: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
    read_only: bool,
    destructive: bool,
    idempotent: bool,
    required_scope: str,
    mrtr_approval_required: bool,
    rate_limit_per_min: int,
    device_name: str | None,
    device_type: str | None,
    safety_envelope: str,
    composite: bool = False,
) -> dict[str, Any]:
    return {
        "name": name,
        "title": title,
        "description": description.replace("\u2014", ", "),
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": bool(read_only),
            "destructiveHint": bool(destructive),
            "idempotentHint": bool(idempotent),
            "openWorldHint": False,
        },
        "security": {
            "required_scope": required_scope,
            "mrtr_approval_required": bool(mrtr_approval_required or (not read_only and name != "emergency_stop")),
            "rate_limit_per_min": int(rate_limit_per_min),
            "device_name": device_name,
            "device_type": device_type,
            "safety_envelope": safety_envelope.replace("\u2014", ", "),
            "composite": bool(composite),
        },
    }


def _group_devices_by_type(
    pinout_spec: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    devices = list((pinout_spec or {}).get("devices") or [])
    by_type: dict[str, list[dict[str, Any]]] = {}
    for d in devices:
        dtype = str(d.get("device_type") or "").strip().lower()
        if not dtype:
            continue
        by_type.setdefault(dtype, []).append(d)
    return devices, by_type


def _shared_device_bindings(devices: list[dict[str, Any]]) -> dict[str, str]:
    return {d["name"]: d["shared_with"] for d in devices if d.get("shared_with")}


def build_mcp_manifest(
    pinout_spec: dict[str, Any],
    *,
    adapted_notes: list[dict[str, str]] | None = None,
    title: str = "",
    task_id: str = "",
) -> dict[str, Any]:
    """Deterministically build a pinned MCP 2.0 (2026-07-28) tool manifest from verified hardware."""
    devices, by_type = _group_devices_by_type(pinout_spec)
    tools: list[dict[str, Any]] = []

    # 1. Always-present system safety and telemetry tools
    tools.extend(
        [
            _make_tool(
                name="get_board_status",
                title="Get Board Status",
                description="Read live verified device snapshots, E-stop latch state, and active pin bindings.",
                properties={},
                required=[],
                read_only=True,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_READ,
                mrtr_approval_required=False,
                rate_limit_per_min=120,
                device_name=None,
                device_type=None,
                safety_envelope="Read-only telemetry snapshot (zero GPIO mutation).",
            ),
            _make_tool(
                name="get_safety_state",
                title="Get Safety Envelope State",
                description="Inspect recorded SafetyMonitor violations, deadman watchdog timer, and E-stop status.",
                properties={},
                required=[],
                read_only=True,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_READ,
                mrtr_approval_required=False,
                rate_limit_per_min=120,
                device_name=None,
                device_type=None,
                safety_envelope="Read-only inspection of safety invariants.",
            ),
            _make_tool(
                name="emergency_stop",
                title="Trigger Emergency Stop",
                description="Immediately de-energize all actuators, motors, relays, and outputs and latch E-stop.",
                properties={
                    "reason": {
                        "type": "string",
                        "maxLength": 64,
                        "description": "Optional audit reason recorded in the E-stop log.",
                    }
                },
                required=[],
                read_only=False,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_ESTOP,
                mrtr_approval_required=False,
                rate_limit_per_min=0,
                device_name=None,
                device_type=None,
                safety_envelope="Unthrottled highest-priority hardware cutoff; never blocked by MRTR.",
            ),
            _make_tool(
                name="reset_estop",
                title="Reset Emergency Stop Latch",
                description="Clear software E-stop latch once physical hazards are cleared and hardware E-stop is released.",
                properties={},
                required=[],
                read_only=False,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_ESTOP,
                mrtr_approval_required=False,
                rate_limit_per_min=30,
                device_name=None,
                device_type=None,
                safety_envelope="Refuses reset while physical E-stop button input remains pressed.",
            ),
        ]
    )

    def _first_dev(dtype: str) -> dict[str, Any]:
        return by_type[dtype][0]

    def _dev_name(dev: dict[str, Any]) -> str:
        return str(dev.get("name") or dev.get("device_id") or dev.get("device_type"))

    # 2. Per-device primitive tools (only for devices actually verified in pinout_spec)
    if "servo_sg90" in by_type:
        devs = by_type["servo_sg90"]
        d0 = devs[0]
        params = d0.get("params") or {}
        max_slew = float(params.get("max_deg_per_s", 105.0))
        min_ang = float(params.get("min_angle", 0.0))
        max_ang = float(params.get("max_angle", 180.0))
        props: dict[str, Any] = {
            "angle_deg": {"type": "number", "minimum": min_ang, "maximum": max_ang},
            "speed_deg_per_s": {
                "type": "number",
                "minimum": 10.0,
                "maximum": max_slew,
                "default": min(90.0, max_slew),
            },
            "detach_after": {"type": "boolean", "default": False},
        }
        multi = _device_name_prop(devs)
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="move_servo",
                title="Move Servo Safely",
                description=f"Slew SG90 servo cleanly within [{min_ang:.0f}, {max_ang:.0f}] deg at <= {max_slew:.0f} deg/s.",
                properties=props,
                required=["angle_deg"],
                read_only=False,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=True,
                rate_limit_per_min=30,
                device_name=_dev_name(d0),
                device_type="servo_sg90",
                safety_envelope=f"Slew-rate clamped <= {max_slew:.1f} deg/s; pulse width bounded.",
            )
        )

    if "motor_l293d" in by_type:
        devs = by_type["motor_l293d"]
        d0 = devs[0]
        min_dt = float((d0.get("params") or {}).get("min_deadtime_s", 0.045))
        props = {
            "direction": {"type": "string", "enum": ["forward", "backward", "stop"]},
            "speed_pct": {"type": "number", "minimum": 0.0, "maximum": 100.0, "default": 50.0},
            "duration_s": {"type": "number", "minimum": 0.05, "maximum": 2.0, "default": 0.5},
        }
        multi = _device_name_prop(devs)
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="drive_motor",
                title="Drive L293D Motor",
                description=f"Drive DC motor via L293D H-bridge with mandatory >= {min_dt:.3f}s reversal deadtime.",
                properties=props,
                required=["direction"],
                read_only=False,
                destructive=True,
                idempotent=False,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=True,
                rate_limit_per_min=20,
                device_name=_dev_name(d0),
                device_type="motor_l293d",
                safety_envelope=f"Enforces stop + {min_dt:.3f}s deadtime before polarity reversal and auto-stops.",
            )
        )

    if "stepper_28byj48" in by_type:
        devs = by_type["stepper_28byj48"]
        d0 = devs[0]
        min_step_ms = round(float((d0.get("params") or {}).get("min_step_interval_s", 0.004)) * 1000.0, 2)
        props = {
            "steps": {"type": "integer", "minimum": -256, "maximum": 256},
            "step_delay_ms": {
                "type": "number",
                "minimum": min_step_ms,
                "maximum": 50.0,
                "default": max(5.0, min_step_ms),
            },
            "release_after": {"type": "boolean", "default": True},
        }
        multi = _device_name_prop(devs)
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="step_motor",
                title="Step 28BYJ-48 Stepper",
                description=f"Advance 28BYJ-48 stepper with valid half-step ring >= {min_step_ms:.1f}ms/step and coil release.",
                properties=props,
                required=["steps"],
                read_only=False,
                destructive=False,
                idempotent=False,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=True,
                rate_limit_per_min=20,
                device_name=_dev_name(d0),
                device_type="stepper_28byj48",
                safety_envelope=f"Minimum step interval >= {min_step_ms:.1f}ms; coils released on completion/exit.",
            )
        )

    if "relay" in by_type:
        devs = by_type["relay"]
        d0 = devs[0]
        min_tog = float((d0.get("params") or {}).get("min_toggle_interval_s", 0.06))
        props = {"closed": {"type": "boolean", "enum": [False, True]}}
        multi = _device_name_prop(devs)
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="set_relay",
                title="Switch 5V Relay",
                description=f"Toggle 5V relay module respecting anti-chatter dwell >= {min_tog:.3f}s.",
                properties=props,
                required=["closed"],
                read_only=False,
                destructive=True,
                idempotent=True,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=True,
                rate_limit_per_min=12,
                device_name=_dev_name(d0),
                device_type="relay",
                safety_envelope=f"Anti-chatter dwell >= {min_tog:.3f}s and forced open on teardown.",
            )
        )

    if "lcd1602" in by_type:
        devs = by_type["lcd1602"]
        d0 = devs[0]
        props = {
            "line1": {"type": "string", "maxLength": 16},
            "line2": {"type": "string", "maxLength": 16, "default": ""},
        }
        multi = _device_name_prop(devs)
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="lcd_print",
                title="Print to I2C LCD1602",
                description="Write two sanitized ASCII lines (<= 16 chars each) to the PCF8574 LCD1602 screen.",
                properties=props,
                required=["line1"],
                read_only=False,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=False,
                rate_limit_per_min=60,
                device_name=_dev_name(d0),
                device_type="lcd1602",
                safety_envelope="Printable ASCII stripped to 16 chars per row; non-mechanical display.",
            )
        )

    if "led" in by_type:
        devs = by_type["led"]
        d0 = devs[0]
        props = {"brightness": {"type": "number", "minimum": 0.0, "maximum": 1.0}}
        multi = _device_name_prop(devs)
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="set_status_led",
                title="Set Status LED",
                description="Set status LED brightness in [0.0, 1.0].",
                properties=props,
                required=["brightness"],
                read_only=False,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=False,
                rate_limit_per_min=60,
                device_name=_dev_name(d0),
                device_type="led",
                safety_envelope="Bounded PWM duty [0.0, 1.0]; switched off on exit.",
            )
        )

    if "buzzer" in by_type:
        devs = by_type["buzzer"]
        d0 = devs[0]
        props = {
            "duration_ms": {"type": "integer", "minimum": 20, "maximum": 1000, "default": 180},
            "freq_hz": {"type": "number", "minimum": 200.0, "maximum": 4000.0, "default": 2000.0},
        }
        multi = _device_name_prop(devs)
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="beep",
                title="Sound Active Buzzer",
                description="Play a bounded tone pulse (20..1000ms) and silence immediately afterward.",
                properties=props,
                required=["duration_ms"],
                read_only=False,
                destructive=False,
                idempotent=False,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=False,
                rate_limit_per_min=30,
                device_name=_dev_name(d0),
                device_type="buzzer",
                safety_envelope="Duration capped <= 1000ms; guaranteed off in try/finally.",
            )
        )

    if "hcsr04" in by_type:
        d0 = _first_dev("hcsr04")
        props = {}
        multi = _device_name_prop(by_type["hcsr04"])
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="read_distance_cm",
                title="Read Ultrasonic Distance",
                description="Measure obstacle distance in centimeters from the HC-SR04 ultrasonic sensor.",
                properties=props,
                required=[],
                read_only=True,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_READ,
                mrtr_approval_required=False,
                rate_limit_per_min=120,
                device_name=_dev_name(d0),
                device_type="hcsr04",
                safety_envelope="Handles null echo timeout cleanly; read-only.",
            )
        )

    if "pir" in by_type:
        d0 = _first_dev("pir")
        props = {}
        multi = _device_name_prop(by_type["pir"])
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="read_motion",
                title="Read PIR Motion Sensor",
                description="Check whether the HC-SR501 PIR sensor currently detects motion.",
                properties=props,
                required=[],
                read_only=True,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_READ,
                mrtr_approval_required=False,
                rate_limit_per_min=120,
                device_name=_dev_name(d0),
                device_type="pir",
                safety_envelope="Read-only passive infrared digital input.",
            )
        )

    if "dht11" in by_type:
        d0 = _first_dev("dht11")
        props = {}
        multi = _device_name_prop(by_type["dht11"])
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="read_climate",
                title="Read DHT11 Temp & Humidity",
                description="Read ambient Celsius temperature and relative humidity with transient checksum retry.",
                properties=props,
                required=[],
                read_only=True,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_READ,
                mrtr_approval_required=False,
                rate_limit_per_min=60,
                device_name=_dev_name(d0),
                device_type="dht11",
                safety_envelope="Respects min_poll_interval_s and recovers from checksum errors.",
            )
        )

    if "mpu6050" in by_type:
        d0 = _first_dev("mpu6050")
        props = {}
        multi = _device_name_prop(by_type["mpu6050"])
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="read_tilt_imu",
                title="Read MPU6050 IMU Tilt",
                description="Wake if needed and read pitch/tilt magnitude in degrees and accel g-vector.",
                properties=props,
                required=[],
                read_only=True,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_READ,
                mrtr_approval_required=False,
                rate_limit_per_min=120,
                device_name=_dev_name(d0),
                device_type="mpu6050",
                safety_envelope="Auto-wakes 0x6B PWR_MGMT_1 cleanly; read-only telemetry.",
            )
        )

    if "mfrc522" in by_type:
        d0 = _first_dev("mfrc522")
        props = {}
        multi = _device_name_prop(by_type["mfrc522"])
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="read_rfid_badge",
                title="Read MFRC522 RFID Badge",
                description="Poll SPI MFRC522 RFID reader for sanitized hexadecimal badge UID.",
                properties=props,
                required=[],
                read_only=True,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_READ,
                mrtr_approval_required=False,
                rate_limit_per_min=60,
                device_name=_dev_name(d0),
                device_type="mfrc522",
                safety_envelope="Sanitizes tag UID output ([A-Za-z0-9:_-]{0,32}) against indirect prompt injection.",
            )
        )

    if "adc" in by_type:
        d0 = _first_dev("adc")
        props = {"channel": {"type": "integer", "minimum": 0, "maximum": 7, "default": 0}}
        multi = _device_name_prop(by_type["adc"])
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="read_analog",
                title="Read ADC Analog Channel",
                description="Sample analog count (0..255) on I2C ADC channel 0..7 (potentiometer or LDR light sensor).",
                properties=props,
                required=[],
                read_only=True,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_READ,
                mrtr_approval_required=False,
                rate_limit_per_min=120,
                device_name=_dev_name(d0),
                device_type="adc",
                safety_envelope="Channel index constrained 0..7; read-only I2C sample.",
            )
        )

    if "button" in by_type:
        d0 = _first_dev("button")
        props = {}
        multi = _device_name_prop(by_type["button"])
        if multi:
            props["device_name"] = multi
        tools.append(
            _make_tool(
                name="read_estop_button",
                title="Read E-Stop Pushbutton",
                description="Read physical E-stop pushbutton pressed state.",
                properties=props,
                required=[],
                read_only=True,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_READ,
                mrtr_approval_required=False,
                rate_limit_per_min=120,
                device_name=_dev_name(d0),
                device_type="button",
                safety_envelope="Read-only digital emergency stop input check.",
            )
        )

    # 3. Composite high-level skill tools (unlocked deterministically by verified part combinations)
    if "lcd1602" in by_type or "led" in by_type:
        anchor = _first_dev("lcd1602" if "lcd1602" in by_type else "led")
        adapted_matrix = any(
            "8x8" in str(n.get("label", "")).lower() or "matrix" in str(n.get("label", "")).lower()
            for n in (adapted_notes or [])
        )
        note = " Adapts 8x8 matrix mood requests cleanly onto I2C LCD1602 + status LED." if adapted_matrix else ""
        tools.append(
            _make_tool(
                name="set_mood",
                title="Express Agent Mood",
                description=f"Display expressive agent mood state on verified display indicators.{note}",
                properties={
                    "mood": {
                        "type": "string",
                        "enum": ["happy", "curious", "alert", "calm", "thinking", "sleep"],
                    },
                    "message": {"type": "string", "maxLength": 16, "default": ""},
                },
                required=["mood"],
                read_only=False,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=False,
                rate_limit_per_min=40,
                device_name=_dev_name(anchor),
                device_type=str(anchor.get("device_type")),
                safety_envelope="Non-mechanical LCD/LED expression; sanitized <= 16 char text.",
                composite=True,
            )
        )

    if "servo_sg90" in by_type and "adc" in by_type:
        d_servo = _first_dev("servo_sg90")
        tools.append(
            _make_tool(
                name="scan_brightest_direction",
                title="Scan Brightest Direction",
                description="Slew SG90 servo across angular sweep while sampling ADC light sensor to locate brightest heading.",
                properties={
                    "min_angle": {"type": "number", "minimum": 10.0, "maximum": 90.0, "default": 30.0},
                    "max_angle": {"type": "number", "minimum": 90.0, "maximum": 170.0, "default": 150.0},
                    "step_deg": {"type": "number", "minimum": 15.0, "maximum": 45.0, "default": 30.0},
                    "channel": {"type": "integer", "minimum": 0, "maximum": 7, "default": 0},
                },
                required=[],
                read_only=False,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=True,
                rate_limit_per_min=10,
                device_name=_dev_name(d_servo),
                device_type="servo_sg90",
                safety_envelope="Incremental slew-clamped servo sweep paired with ADC channel read.",
                composite=True,
            )
        )

    if "servo_sg90" in by_type and "hcsr04" in by_type:
        d_servo = _first_dev("servo_sg90")
        tools.append(
            _make_tool(
                name="radar_sweep",
                title="Ultrasonic Radar Sweep",
                description="Sweep SG90 pan servo across angles and sample HC-SR04 distances to map nearby obstacles.",
                properties={
                    "min_angle": {"type": "number", "minimum": 15.0, "maximum": 90.0, "default": 30.0},
                    "max_angle": {"type": "number", "minimum": 90.0, "maximum": 165.0, "default": 150.0},
                    "step_deg": {"type": "number", "minimum": 15.0, "maximum": 45.0, "default": 30.0},
                },
                required=[],
                read_only=False,
                destructive=False,
                idempotent=True,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=True,
                rate_limit_per_min=10,
                device_name=_dev_name(d_servo),
                device_type="servo_sg90",
                safety_envelope="Incremental slew-clamped servo sweep + bounded HC-SR04 timeout polling.",
                composite=True,
            )
        )

    if "pir" in by_type and "buzzer" in by_type:
        d_buz = _first_dev("buzzer")
        tools.append(
            _make_tool(
                name="trigger_security_alert",
                title="Trigger PIR Security Alert",
                description="Read PIR motion status and pulse bounded audio/visual alert when triggered.",
                properties={
                    "reason": {"type": "string", "maxLength": 32, "default": "MOTION ALERT"},
                    "duration_ms": {"type": "integer", "minimum": 50, "maximum": 800, "default": 200},
                },
                required=[],
                read_only=False,
                destructive=False,
                idempotent=False,
                required_scope=SCOPE_ACTUATE,
                mrtr_approval_required=False,
                rate_limit_per_min=20,
                device_name=_dev_name(d_buz),
                device_type="buzzer",
                safety_envelope="Bounded <= 800ms pulse and guaranteed buzzer/LED teardown.",
                composite=True,
            )
        )

    digest = _canonical_tools_sha256(tools)
    actuator_tools = [
        t["name"]
        for t in tools
        if t["security"]["required_scope"] == SCOPE_ACTUATE and t["security"]["mrtr_approval_required"]
    ]
    composite_tools = [t["name"] for t in tools if t["security"].get("composite")]

    manifest = {
        "protocol_version": MCP_PROTOCOL_VERSION,
        "compat_versions": list(MCP_COMPAT_VERSIONS),
        "task_id": str(task_id or ""),
        "title": str(title or "").replace("\u2014", ", "),
        "stateless": True,
        "transport": ["stdio", "streamable_http_post"],
        "auth_profile": {
            "standard": "OAuth 2.1 Resource Server",
            "protected_resource_metadata": "/.well-known/oauth-protected-resource",
            "authorization_server_metadata": "/.well-known/oauth-authorization-server",
            "resource_indicators_rfc8707": True,
            "pkce_s256": True,
            "client_registration": "cimd_only_no_dcr",
            "origin_validation_403": True,
            "mrtr_input_required": True,
            "deadman_watchdog_s": 30.0,
            "scopes": list(ALL_SCOPES),
        },
        "manifest_sha256": digest,
        "device_count": len(devices),
        "tool_count": len(tools),
        "actuator_tools": actuator_tools,
        "composite_tools": composite_tools,
        "adapted_notes": list(adapted_notes or []),
        "tools": tools,
    }
    if pinout_spec.get("hardware_profile"):
        manifest["hardware_profile"] = deepcopy(pinout_spec["hardware_profile"])
        manifest["shared_device_bindings"] = _shared_device_bindings(devices)
        manifest["execution_target"] = "simulation"
    return manifest


def validate_mcp_manifest(manifest: dict[str, Any], pinout_spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministically verify MCP 2.0 security invariants, tool-to-device binding, and digest integrity."""
    violations: list[dict[str, str]] = []
    if pinout_spec.get("hardware_profile") and (
        manifest.get("hardware_profile") != pinout_spec["hardware_profile"]
        or manifest.get("shared_device_bindings") != _shared_device_bindings(pinout_spec.get("devices") or [])
        or manifest.get("execution_target") != "simulation"
    ):
        violations.append(
            {
                "rule": "MANIFEST_BINDING_MISMATCH",
                "message": "The simulator manifest must match the verified hardware profile and shared device bindings.",
            }
        )
    if manifest.get("protocol_version") != MCP_PROTOCOL_VERSION:
        violations.append(
            {
                "rule": "UNSUPPORTED_MCP_VERSION",
                "message": f"Expected MCP {MCP_PROTOCOL_VERSION}, got {manifest.get('protocol_version')!r}.",
            }
        )
    if manifest.get("stateless") is not True:
        violations.append(
            {
                "rule": "STATEFUL_MCP_FORBIDDEN",
                "message": "MCP 2.0 core requires stateless operation without server session IDs.",
            }
        )

    tools = manifest.get("tools")
    if not isinstance(tools, list) or not tools:
        violations.append(
            {"rule": "EMPTY_TOOL_CATALOG", "message": "Manifest must declare at least system safety tools."}
        )
        tools = []

    expected_sha = _canonical_tools_sha256(tools)
    if manifest.get("manifest_sha256") != expected_sha:
        violations.append(
            {
                "rule": "MANIFEST_HASH_MISMATCH",
                "message": "Pinned manifest_sha256 does not match canonical tool definitions.",
            }
        )

    dev_map = {
        str(d.get("name") or d.get("device_id") or ""): str(d.get("device_type") or "").lower()
        for d in (pinout_spec or {}).get("devices") or []
    }
    tool_names: set[str] = set()
    has_estop = False

    for tool in tools:
        name = str(tool.get("name") or "")
        desc = str(tool.get("description") or "").lower()
        sec = tool.get("security") or {}
        ann = tool.get("annotations") or {}
        schema = tool.get("inputSchema") or {}
        tool_names.add(name)

        if any(bad in name.lower() for bad in _FORBIDDEN_TOOL_SUBSTRINGS):
            violations.append(
                {
                    "rule": "FORBIDDEN_BYPASS_TOOL",
                    "message": f"Tool {name!r} exposes forbidden raw GPIO or system command primitive.",
                }
            )
        if any(marker in desc for marker in _INJECTION_MARKERS):
            violations.append(
                {
                    "rule": "TOOL_POISONING_SIGNAL",
                    "message": f"Tool {name!r} description contains suspicious prompt-injection phrase.",
                }
            )

        bound_dev = sec.get("device_name")
        bound_type = sec.get("device_type")
        if bound_dev is not None and (bound_dev not in dev_map or dev_map[bound_dev] != bound_type):
            violations.append(
                {
                    "rule": "GHOST_DEVICE_TOOL",
                    "message": f"Tool {name!r} binds to missing hardware device {bound_dev!r} ({bound_type!r}).",
                }
            )
        if name == "emergency_stop":
            has_estop = True
            if sec.get("mrtr_approval_required"):
                violations.append(
                    {
                        "rule": "BLOCKED_ESTOP_TOOL",
                        "message": "emergency_stop must never require MRTR interactive confirmation.",
                    }
                )
            if sec.get("required_scope") != SCOPE_ESTOP:
                violations.append(
                    {
                        "rule": "ESTOP_SCOPE_MISMATCH",
                        "message": f"emergency_stop must require {SCOPE_ESTOP}.",
                    }
                )

        if bound_type in _ACTUATOR_DEVICE_TYPES:
            if sec.get("required_scope") != SCOPE_ACTUATE or ann.get("readOnlyHint") is not False:
                violations.append(
                    {
                        "rule": "ACTUATOR_SCOPE_ERROR",
                        "message": f"Actuator tool {name!r} must enforce {SCOPE_ACTUATE} and readOnlyHint=False.",
                    }
                )
            props = schema.get("properties") or {}
            has_bound = any(
                isinstance(p, dict) and ("minimum" in p or "maximum" in p or "enum" in p) for p in props.values()
            )
            if not has_bound or schema.get("additionalProperties") is not False:
                violations.append(
                    {
                        "rule": "UNBOUNDED_ACTUATOR_TOOL",
                        "message": f"Actuator tool {name!r} must enforce strict parameter bounds and additionalProperties=false.",
                    }
                )

    if not has_estop:
        violations.append(
            {
                "rule": "MISSING_ESTOP_TOOL",
                "message": "MCP manifest must include unthrottled emergency_stop tool.",
            }
        )

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "manifest_sha256": expected_sha,
        "tool_count": len(tools),
    }


def render_mcp_server_python(
    *,
    title: str,
    task_id: str,
    pinout_spec: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    """Generate a simulation-only MCP preview for stdio, local HTTP, or an optional relay."""
    clean_title = (title or task_id or "PiGuard Build").replace("\u2014", ", ")
    manifest_json = json.dumps(manifest, indent=2, sort_keys=True)
    pinout_json = json.dumps(pinout_spec, indent=2, sort_keys=True)

    return f'''#!/usr/bin/env python3
"""Standalone PiGuard MCP simulator (2026-07-28).

All transports use simulated devices and a pinned manifest. For owner-authenticated
approvals, use PiGuard Studio. The local adapter's confirmation is a preview prompt.

Supported transports:
  1. Self-Hosted STDIO (local agent subprocess):
       python3 piguard_mcp_server.py --transport stdio [--dry-run]
  2. Self-Hosted Stateless Streamable HTTP (OAuth 2.1 Resource Server + RFC 9728 + Origin 403):
       PIGUARD_MCP_JWT_SECRET=... python3 piguard_mcp_server.py --transport http --host 127.0.0.1 --port 8765 [--dry-run]
  3. Cloud Studio Outbound Relay (no router port forwarding; separate worker credential):
       PIGUARD_WORKER_SECRET=... python3 piguard_mcp_server.py --connect https://studio.example --board <handle> [--dry-run]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MCP_PROTOCOL_VERSION = {MCP_PROTOCOL_VERSION!r}
COMPAT_VERSIONS = {set(MCP_COMPAT_VERSIONS)!r}
PROJECT_TITLE = {clean_title!r}
PINOUT_SPEC: dict[str, Any] = json.loads({pinout_json!r})
MCP_MANIFEST: dict[str, Any] = json.loads({manifest_json!r})
TOOLS_BY_NAME: dict[str, dict[str, Any]] = {{t["name"]: t for t in MCP_MANIFEST["tools"]}}


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(txt: str) -> bytes:
    pad = "=" * (-len(txt) % 4)
    return base64.urlsafe_b64decode(txt + pad)


def _sanitize_text(val: Any, max_len: int = 128) -> str:
    cleaned = re.sub(r"[\\x00-\\x1f\\x7f]", " ", str(val or "")).strip()
    return cleaned[:max_len]


def _verify_hs256_jwt(token: str, secret: str, expected_audience: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT")
    hdr_b, pay_b, sig_b = parts
    expected_sig = _b64u_encode(
        hmac.new(secret.encode("utf-8"), f"{{hdr_b}}.{{pay_b}}".encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig_b, expected_sig):
        raise ValueError("Invalid JWT signature")
    claims = json.loads(_b64u_decode(pay_b).decode("utf-8"))
    if float(claims.get("exp", 0)) < time.time():
        raise ValueError("Expired JWT")
    if expected_audience and claims.get("aud") != expected_audience:
        raise ValueError(f"Audience mismatch: expected {{expected_audience!r}}")
    return claims


def _make_mrtr_token(secret: str, tool_name: str, args: dict[str, Any], ttl_s: int = 120) -> str:
    body = json.dumps(
        {{"exp": int(time.time() + ttl_s), "tool": tool_name, "args": args}},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    sig = _b64u_encode(hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest())
    return f"{{_b64u_encode(body)}}.{{sig}}"


def _verify_mrtr_token(secret: str, responses: Any, tool_name: str, args: dict[str, Any]) -> bool:
    if not isinstance(responses, dict) or responses.get("approved") is not True:
        return False
    tok = str(responses.get("challenge_id") or "")
    if "." not in tok:
        return False
    body_b64, sig = tok.split(".", 1)
    try:
        raw = _b64u_decode(body_b64)
        expected_sig = _b64u_encode(hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected_sig):
            return False
        payload = json.loads(raw.decode("utf-8"))
        return (
            float(payload.get("exp", 0)) >= time.time()
            and payload.get("tool") == tool_name
            and payload.get("args") == args
        )
    except Exception:
        return False


class SafePiHardwareAdapter:
    """Runs the exported tool contract against local simulated devices."""

    def __init__(self, *, dry_run: bool = True, deadman_s: float = 30.0) -> None:
        if not dry_run:
            raise ValueError("This exported MCP worker supports simulated devices only.")
        self.dry_run = True
        self.deadman_s = float(deadman_s)
        self._lock = threading.Lock()
        self.estop_latched = False
        self.last_cmd_at = time.monotonic()
        self.servo_angle = 90.0
        self.motor_dir = "stop"
        self.motor_speed = 0.0
        self.last_motor_polarity = 0
        self.motor_stopped_at = time.monotonic()
        self.stepper_pos = 0
        self.relay_closed = False
        self.relay_toggled_at = 0.0
        self.led_brightness = 0.0
        self.lcd_lines = ["PIGUARD MCP 2.0", "READY"]
        self._rate_hits: dict[str, list[float]] = {{}}
        self._stop_watchdog = False
        self._devices = list(PINOUT_SPEC.get("devices") or [])
        self._params = {{d.get("device_type"): (d.get("params") or {{}}) for d in self._devices}}

    def start_watchdog(self) -> threading.Thread:
        def _loop() -> None:
            while not self._stop_watchdog:
                time.sleep(1.0)
                with self._lock:
                    if (time.monotonic() - self.last_cmd_at) > self.deadman_s:
                        self._teardown_actuators_locked()

        t = threading.Thread(target=_loop, daemon=True)
        t.start()
        return t

    def _teardown_actuators_locked(self) -> None:
        self.motor_dir = "stop"
        self.motor_speed = 0.0
        self.relay_closed = False
        self.led_brightness = 0.0

    def check_rate_limit(self, client_id: str, tool_name: str, limit_per_min: int) -> bool:
        if limit_per_min <= 0:
            return True
        now = time.time()
        key = f"{{client_id}}:{{tool_name}}"
        with self._lock:
            hits = [ts for ts in self._rate_hits.get(key, []) if now - ts < 60.0]
            if len(hits) >= limit_per_min:
                self._rate_hits[key] = hits
                return False
            hits.append(now)
            self._rate_hits[key] = hits
            return True

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        tool = TOOLS_BY_NAME.get(tool_name)
        if tool is None:
            return {{"isError": True, "content": [{{"type": "text", "text": f"Unknown tool: {{tool_name}}"}}]}}

        sec = tool["security"]
        with self._lock:
            self.last_cmd_at = time.monotonic()
            if self.estop_latched and sec["required_scope"] == "piguard:actuate":
                return {{
                    "isError": True,
                    "content": [{{"type": "text", "text": "Refused: E-stop is latched. Call reset_estop first."}}],
                }}

            if tool_name == "emergency_stop":
                self.estop_latched = True
                self._teardown_actuators_locked()
                self.lcd_lines = ["E-STOP ACTIVE", _sanitize_text(args.get("reason") or "AGENT HALT", 16)]
                return self._ok({{"estop_latched": True, "reason": self.lcd_lines[1]}})

            if tool_name == "reset_estop":
                self.estop_latched = False
                self.lcd_lines = ["PIGUARD MCP 2.0", "E-STOP CLEARED"]
                return self._ok({{"estop_latched": False}})

            if tool_name == "get_board_status":
                return self._ok({{"dry_run": self.dry_run, "execution_target": "simulation", "estop_latched": self.estop_latched, "devices": len(self._devices), "lcd": self.lcd_lines}})

            if tool_name == "get_safety_state":
                return self._ok({{"estop_latched": self.estop_latched, "deadman_s": self.deadman_s, "manifest_sha256": MCP_MANIFEST["manifest_sha256"]}})

            if tool_name == "move_servo":
                ang = float(args["angle_deg"])
                max_slew = float((self._params.get("servo_sg90") or {{}}).get("max_deg_per_s", 105.0))
                req_speed = min(float(args.get("speed_deg_per_s", 90.0)), max_slew)
                steps = max(1, int(math.ceil(abs(ang - self.servo_angle) / max(1.0, req_speed * 0.02))))
                time.sleep(min(0.4, steps * 0.002 if self.dry_run else steps * 0.02))
                self.servo_angle = max(0.0, min(180.0, ang))
                return self._ok({{"angle_deg": self.servo_angle, "clamped_speed_deg_per_s": req_speed}})

            if tool_name == "drive_motor":
                direction = str(args["direction"])
                min_dt = float((self._params.get("motor_l293d") or {{}}).get("min_deadtime_s", 0.045))
                pol = 1 if direction == "forward" else (-1 if direction == "backward" else 0)
                if pol != 0 and self.last_motor_polarity != 0 and pol != self.last_motor_polarity:
                    if (time.monotonic() - self.motor_stopped_at) < min_dt:
                        time.sleep(min_dt)
                self.motor_dir = direction
                self.motor_speed = 0.0 if pol == 0 else float(args.get("speed_pct", 50.0))
                if pol != 0:
                    self.last_motor_polarity = pol
                    dur = min(2.0, float(args.get("duration_s", 0.5)))
                    time.sleep(0.02 if self.dry_run else dur)
                    self.motor_dir = "stop"
                    self.motor_speed = 0.0
                    self.motor_stopped_at = time.monotonic()
                return self._ok({{"direction": direction, "deadtime_enforced_s": min_dt, "auto_stopped": True}})

            if tool_name == "step_motor":
                steps = int(args["steps"])
                self.stepper_pos += steps
                return self._ok({{"steps": steps, "step_position": self.stepper_pos, "coils_released": bool(args.get("release_after", True))}})

            if tool_name == "set_relay":
                closed = bool(args["closed"])
                min_tog = float((self._params.get("relay") or {{}}).get("min_toggle_interval_s", 0.06))
                if (time.monotonic() - self.relay_toggled_at) < min_tog:
                    time.sleep(min_tog)
                self.relay_closed = closed
                self.relay_toggled_at = time.monotonic()
                return self._ok({{"closed": self.relay_closed}})

            if tool_name == "lcd_print":
                self.lcd_lines = [_sanitize_text(args.get("line1"), 16), _sanitize_text(args.get("line2", ""), 16)]
                return self._ok({{"lcd_lines": self.lcd_lines}})

            if tool_name == "set_status_led":
                self.led_brightness = max(0.0, min(1.0, float(args["brightness"])))
                return self._ok({{"brightness": self.led_brightness}})

            if tool_name == "beep":
                return self._ok({{"duration_ms": int(args["duration_ms"]), "silenced": True}})

            if tool_name == "set_mood":
                mood = _sanitize_text(args.get("mood"), 16).upper()
                msg = _sanitize_text(args.get("message") or mood, 16)
                self.lcd_lines = [f"MOOD: {{mood[:10]}}", msg]
                return self._ok({{"mood": mood.lower(), "lcd_lines": self.lcd_lines}})

            if tool_name == "read_distance_cm":
                return self._ok({{"distance_cm": 48.5}})
            if tool_name == "read_motion":
                return self._ok({{"motion": False}})
            if tool_name == "read_climate":
                return self._ok({{"temp_c": 23.4, "humidity": 46.0}})
            if tool_name == "read_tilt_imu":
                return self._ok({{"tilt_deg": 2.1}})
            if tool_name == "read_rfid_badge":
                return self._ok({{"uid": _sanitize_text("BADGE-A104", 32)}})
            if tool_name == "read_analog":
                return self._ok({{"channel": int(args.get("channel", 0)), "value": 180}})
            if tool_name == "read_estop_button":
                return self._ok({{"pressed": False}})
            if tool_name == "scan_brightest_direction":
                return self._ok({{"brightest_angle_deg": 120.0, "peak_adc": 236}})
            if tool_name == "radar_sweep":
                return self._ok({{"nearest_cm": 48.5, "nearest_angle_deg": 90.0}})
            if tool_name == "trigger_security_alert":
                return self._ok({{"motion": False, "alert_pulsed": True}})

            return {{"isError": True, "content": [{{"type": "text", "text": f"Unhandled tool: {{tool_name}}"}}]}}

    def _ok(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {{
            "isError": False,
            "content": [{{"type": "text", "text": json.dumps(payload)}}],
            "structuredContent": payload,
        }}

    def close(self) -> None:
        self._stop_watchdog = True
        with self._lock:
            self._teardown_actuators_locked()


def _dispatch_rpc(
    hw: SafePiHardwareAdapter,
    req_obj: dict[str, Any],
    *,
    scopes: set[str],
    client_id: str,
    mrtr_secret: str | None,
) -> dict[str, Any]:
    rpc_id = req_obj.get("id")
    method = str(req_obj.get("method") or "")
    params = req_obj.get("params") or {{}}

    if method == "initialize":
        return {{
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {{
                "protocolVersion": "2025-11-25",
                "capabilities": {{"tools": {{"listChanged": False}}}},
                "serverInfo": {{"name": "piguard-mcp-server", "version": "2.0.0"}},
            }},
        }}
    if method == "tools/list":
        if "piguard:read" not in scopes:
            return {{"jsonrpc": "2.0", "id": rpc_id, "error": {{"code": -32003, "message": "Missing piguard:read"}}}}
        return {{
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {{
                "tools": MCP_MANIFEST["tools"],
                "_meta": {{"manifest_sha256": MCP_MANIFEST["manifest_sha256"], "protocol_version": MCP_PROTOCOL_VERSION}},
            }},
        }}
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {{}}
        tool = TOOLS_BY_NAME.get(name)
        if tool is None:
            return {{"jsonrpc": "2.0", "id": rpc_id, "result": {{"isError": True, "content": [{{"type": "text", "text": f"Unknown tool: {{name}}"}}]}}}}
        req_scope = tool["security"]["required_scope"]
        if req_scope not in scopes:
            return {{"jsonrpc": "2.0", "id": rpc_id, "error": {{"code": -32003, "message": f"insufficient_scope: {{req_scope}}"}}}}
        if not hw.check_rate_limit(client_id, name, int(tool["security"]["rate_limit_per_min"])):
            return {{"jsonrpc": "2.0", "id": rpc_id, "result": {{"isError": True, "content": [{{"type": "text", "text": f"Rate limit exceeded for {{name}}"}}]}}}}
        if mrtr_secret and tool["security"]["mrtr_approval_required"]:
            if not _verify_mrtr_token(mrtr_secret, params.get("inputResponses"), name, args):
                return {{
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {{
                        "resultType": "input_required",
                        "inputRequest": {{
                            "challenge_id": _make_mrtr_token(mrtr_secret, name, args),
                            "tool": name,
                            "required_scope": req_scope,
                            "message": f"Confirm hardware actuation {{name}} with args {{args}}",
                        }},
                    }},
                }}
        return {{"jsonrpc": "2.0", "id": rpc_id, "result": hw.execute(name, args)}}

    return {{"jsonrpc": "2.0", "id": rpc_id, "error": {{"code": -32601, "message": f"Unsupported method {{method!r}}"}}}}


def _serve_stdio(hw: SafePiHardwareAdapter) -> int:
    full_scopes = {{"piguard:read", "piguard:actuate", "piguard:estop"}}
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req_obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": None, "error": {{"code": -32700, "message": str(exc)}}}}) + "\\n")
            sys.stdout.flush()
            continue
        resp = _dispatch_rpc(hw, req_obj, scopes=full_scopes, client_id="stdio-local", mrtr_secret=None)
        if req_obj.get("id") is not None:
            sys.stdout.write(json.dumps(resp) + "\\n")
            sys.stdout.flush()
    return 0


def _serve_http(hw: SafePiHardwareAdapter, host: str, port: int) -> int:
    jwt_secret = os.environ.get("PIGUARD_MCP_JWT_SECRET") or secrets.token_urlsafe(32)
    mrtr_secret = secrets.token_urlsafe(24)
    base_url = (os.environ.get("PIGUARD_MCP_RESOURCE_URL") or f"http://{{host}}:{{port}}").rstrip("/")
    resource_aud = f"{{base_url}}/mcp"
    allowed_origins = {{o.strip() for o in os.environ.get("PIGUARD_MCP_ALLOWED_ORIGINS", "").split(",") if o.strip()}}
    allowed_origins.update({{f"http://{{host}}:{{port}}", f"http://localhost:{{port}}", f"http://127.0.0.1:{{port}}"}})

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION)
            for k, v in (headers or {{}}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/.well-known/oauth-protected-resource":
                self._send_json(
                    200,
                    {{
                        "resource": resource_aud,
                        "authorization_servers": [base_url],
                        "scopes_supported": ["piguard:read", "piguard:actuate", "piguard:estop"],
                        "bearer_methods_supported": ["header"],
                        "mcp_protocol_version": MCP_PROTOCOL_VERSION,
                        "client_registration": "cimd_only",
                    }},
                )
                return
            self._send_json(404, {{"error": "not_found"}})

        def do_POST(self) -> None:
            if self.path != "/mcp":
                self._send_json(404, {{"error": "not_found"}})
                return
            origin = self.headers.get("Origin")
            if origin and origin not in allowed_origins:
                self._send_json(403, {{"error": "invalid_origin"}})
                return
            proto_ver = (self.headers.get("MCP-Protocol-Version") or MCP_PROTOCOL_VERSION).strip()
            if proto_ver not in COMPAT_VERSIONS:
                self._send_json(400, {{"error": "unsupported_protocol_version"}})
                return
            auth = self.headers.get("Authorization") or ""
            if not auth.lower().startswith("bearer "):
                self._send_json(
                    401,
                    {{"error": "invalid_token"}},
                    {{"WWW-Authenticate": f'Bearer resource_metadata="{{base_url}}/.well-known/oauth-protected-resource"'}},
                )
                return
            try:
                claims = _verify_hs256_jwt(auth.split(" ", 1)[1].strip(), jwt_secret, resource_aud)
            except ValueError as exc:
                self._send_json(401, {{"error": "invalid_token", "detail": str(exc)}})
                return

            length = int(self.headers.get("Content-Length") or "0")
            req_obj = json.loads(self.rfile.read(length).decode("utf-8"))
            scopes = {{s for s in str(claims.get("scope") or "").split() if s}}
            resp = _dispatch_rpc(
                hw,
                req_obj,
                scopes=scopes,
                client_id=str(claims.get("client_id") or claims.get("sub") or "http-client"),
                mrtr_secret=mrtr_secret,
            )
            err = resp.get("error") or {{}}
            if err.get("code") == -32003:
                self._send_json(403, resp, {{"WWW-Authenticate": 'Bearer error="insufficient_scope"'}})
                return
            self._send_json(200, resp)

    server = ThreadingHTTPServer((host, port), Handler)
    server.serve_forever()
    return 0


def _serve_cloud_relay(hw: SafePiHardwareAdapter, studio_url: str, board_handle: str) -> int:
    worker_secret = os.environ.get("PIGUARD_WORKER_SECRET", "").strip()
    if not worker_secret:
        raise SystemExit("PIGUARD_WORKER_SECRET is required for outbound --connect cloud relay.")
    base = studio_url.rstrip("/")
    poll_url = f"{{base}}/api/mcp/worker/{{board_handle}}/poll"
    res_url = f"{{base}}/api/mcp/worker/{{board_handle}}/result"
    while True:
        req = urllib.request.Request(
            poll_url,
            data=b"{{}}",
            headers={{"Content-Type": "application/json", "X-PiGuard-Worker-Secret": worker_secret}},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                job = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError:
            time.sleep(1.0)
            continue
        cmd = job.get("command")
        if not cmd:
            time.sleep(0.35)
            continue
        outcome = hw.execute(str(cmd.get("tool_name") or ""), dict(cmd.get("arguments") or {{}}))
        post_req = urllib.request.Request(
            res_url,
            data=json.dumps({{"call_id": cmd.get("call_id"), "result": outcome}}).encode("utf-8"),
            headers={{"Content-Type": "application/json", "X-PiGuard-Worker-Secret": worker_secret}},
            method="POST",
        )
        with urllib.request.urlopen(post_req, timeout=10.0) as _:
            pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=f"PiGuard MCP simulator for {{PROJECT_TITLE}}")
    p.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--connect", default=None, help="Cloud PiGuard Studio base URL for outbound relay")
    p.add_argument("--board", default=None, help="Board handle registered in Studio for --connect")
    p.add_argument("--dry-run", action="store_true", help="Use simulated devices (the default for this worker)")
    args = p.parse_args(argv)

    hw = SafePiHardwareAdapter()
    hw.start_watchdog()
    try:
        if args.connect and args.board:
            return _serve_cloud_relay(hw, args.connect, args.board)
        if args.transport == "http":
            return _serve_http(hw, args.host, args.port)
        return _serve_stdio(hw)
    finally:
        hw.close()


if __name__ == "__main__":
    raise SystemExit(main())
'''
