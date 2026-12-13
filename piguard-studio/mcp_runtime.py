"""Stateless MCP 2.0 (2026-07-28) runtime, OAuth 2.1 Resource Server, MRTR, VirtualBoard & Cloud Relay."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import queue
import re
import secrets
import threading
import time
import uuid
from typing import Any

from mcp_codegen import (
    ALL_SCOPES,
    MCP_COMPAT_VERSIONS,
    MCP_PROTOCOL_VERSION,
    SCOPE_ACTUATE,
    SCOPE_READ,
    build_mcp_manifest,
    validate_mcp_manifest,
)
from piguard.bench.board import VirtualBoard
from piguard.bench.peripherals import (
    VirtualADC,
    VirtualButton,
    VirtualBuzzer,
    VirtualDHT11,
    VirtualHCSR04,
    VirtualLCD1602,
    VirtualLED,
    VirtualMFRC522,
    VirtualMotorL293D,
    VirtualMPU6050,
    VirtualPIR,
    VirtualRelay,
    VirtualServoSG90,
    VirtualStepper28BYJ48,
)
from piguard.bench.scenario import (
    BoardSpec,
    DeviceConfig,
    ProfilePoint,
    Scenario,
    TimelineProfile,
    parse_bcm_pin,
)
from studio_authority import (
    browser_origins,
    credential,
    digest,
    origin_allowed,
    visitor_store,
)

_RUNTIME_SECRET = (os.environ.get("PIGUARD_OAUTH_SHARED_SECRET") or "").strip() or secrets.token_urlsafe(32)


class McpAuthError(Exception):
    """Structured HTTP authentication/authorization error for OAuth 2.1 bearer challenges."""

    def __init__(self, status_code: int, error: str, description: str, required_scope: str | None = None) -> None:
        super().__init__(description)
        self.status_code = int(status_code)
        self.error = error
        self.description = description
        self.required_scope = required_scope


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(txt: str) -> bytes:
    pad = "=" * (-len(txt) % 4)
    return base64.urlsafe_b64decode(txt + pad)


def sanitize_tool_output(value: Any, max_len: int = 160) -> Any:
    """Recursively strip control characters and bound string lengths in tool outputs."""
    if isinstance(value, str):
        cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", value).strip()
        return cleaned[:max_len]
    if isinstance(value, list):
        return [sanitize_tool_output(v, max_len=max_len) for v in value]
    if isinstance(value, dict):
        return {str(k): sanitize_tool_output(v, max_len=max_len) for k, v in value.items()}
    return value


def build_protected_resource_metadata(base_url: str) -> dict[str, Any]:
    """Return RFC 9728 OAuth Protected Resource Metadata document for /mcp."""
    root = base_url.rstrip("/")
    return {
        "resource": f"{root}/mcp",
        "authorization_servers": [root],
        "scopes_supported": list(ALL_SCOPES),
        "bearer_methods_supported": ["header"],
        "mcp_protocol_version": MCP_PROTOCOL_VERSION,
        "client_registration": "preconfigured",
        "resource_documentation": f"{root}/#product",
    }


def build_authorization_server_metadata(base_url: str) -> dict[str, Any]:
    """Return RFC 8414 + RFC 9207 + CIMD Authorization Server Metadata (DCR disabled)."""
    root = base_url.rstrip("/")
    return {
        "issuer": root,
        "authorization_endpoint": f"{root}/api/mcp/oauth/authorize",
        "token_endpoint": f"{root}/api/mcp/oauth/token",
        "scopes_supported": list(ALL_SCOPES),
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code"],
        "token_endpoint_auth_methods_supported": ["none"],
        "code_challenge_methods_supported": ["S256"],
        "client_id_metadata_document_supported": False,
        "authorization_response_iss_parameter_supported": True,
        "registration_endpoint": None,
        "resource_indicators_supported": True,
    }


def verify_pkce_s256(code_verifier: str, code_challenge: str) -> bool:
    """Verify RFC 7636 PKCE S256 verifier against code_challenge."""
    if not re.fullmatch(r"[A-Za-z0-9._~-]{43,128}", code_verifier):
        return False
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", code_challenge):
        return False
    verifier_digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return hmac.compare_digest(_b64u_encode(verifier_digest), code_challenge)


def mint_scoped_jwt(
    *,
    issuer: str,
    audience: str,
    client_id: str,
    scopes: list[str],
    board_handle: str,
    owner: str | None = None,
    ttl_s: int = 900,
    secret: str | None = None,
) -> str:
    """Mint a short-lived HS256 OAuth 2.1 access token bound to a single MCP resource audience."""
    signing_key = (secret or _RUNTIME_SECRET).encode("utf-8")
    now = int(time.time())
    clean_scopes = [s for s in scopes if s in ALL_SCOPES] or [SCOPE_READ]
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "iss": issuer.rstrip("/"),
        "sub": f"agent:{client_id}",
        "client_id": client_id,
        "aud": audience.rstrip("/"),
        "scope": " ".join(clean_scopes),
        "board_handle": board_handle,
        "owner_binding": digest(owner) if owner else None,
        "iat": now,
        "exp": now + max(30, min(3600, int(ttl_s))),
        "jti": uuid.uuid4().hex[:16],
    }
    h_b = _b64u_encode(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    p_b = _b64u_encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    sig = _b64u_encode(hmac.new(signing_key, f"{h_b}.{p_b}".encode("ascii"), hashlib.sha256).digest())
    return f"{h_b}.{p_b}.{sig}"


def verify_scoped_jwt(
    token: str,
    *,
    expected_audience: str,
    expected_issuer: str | None = None,
    secret: str | None = None,
) -> dict[str, Any]:
    """Validate HS256 signature, expiration, and RFC 8707 audience binding (no token passthrough)."""
    signing_key = (secret or _RUNTIME_SECRET).encode("utf-8")
    parts = (token or "").split(".")
    if len(parts) != 3:
        raise McpAuthError(401, "invalid_token", "Malformed bearer JWT.")
    h_b, p_b, sig_b = parts
    expected_sig = _b64u_encode(hmac.new(signing_key, f"{h_b}.{p_b}".encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig_b, expected_sig):
        raise McpAuthError(401, "invalid_token", "Invalid bearer JWT signature.")
    try:
        claims = json.loads(_b64u_decode(p_b).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise McpAuthError(401, "invalid_token", "Unreadable bearer JWT claims.") from exc
    if float(claims.get("exp", 0)) < time.time():
        raise McpAuthError(401, "invalid_token", "Bearer JWT has expired.")
    norm_exp_aud = expected_audience.rstrip("/")
    norm_tok_aud = str(claims.get("aud") or "").rstrip("/")
    if not norm_tok_aud or norm_tok_aud != norm_exp_aud:
        raise McpAuthError(
            401,
            "invalid_token",
            f"Audience mismatch (RFC 8707): token aud {norm_tok_aud!r} != {norm_exp_aud!r}.",
        )
    if expected_issuer and str(claims.get("iss") or "").rstrip("/") != expected_issuer.rstrip("/"):
        raise McpAuthError(401, "invalid_token", "Token issuer mismatch.")
    scope_set = {s for s in str(claims.get("scope") or "").split() if s}
    claims["_scopes"] = scope_set
    return claims


def validate_origin_header(origin: str | None, request_origin: str) -> bool:
    """Check browser origin against canonical deployment configuration."""
    return origin_allowed(origin, browser_origins(request_origin))


def _validate_tool_arguments(tool: dict[str, Any], args: Any) -> tuple[bool, str, dict[str, Any]]:
    """Validate incoming tool arguments strictly against tool['inputSchema']."""
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return False, "Tool arguments must be a JSON object.", {}

    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") or {}
    required = schema.get("required") or []

    if schema.get("additionalProperties") is False:
        unknown = [k for k in args if k not in props]
        if unknown:
            return False, f"Unexpected parameter(s): {', '.join(unknown)}.", {}

    clean: dict[str, Any] = {}
    for req_key in required:
        if req_key not in args:
            return False, f"Missing required parameter {req_key!r}.", {}

    for k, val in args.items():
        spec = props.get(k)
        if not spec:
            continue
        t = spec.get("type")
        if t == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                return False, f"Parameter {k!r} must be an integer.", {}
        elif t == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                return False, f"Parameter {k!r} must be a finite number.", {}
            val = float(val)
        elif t == "boolean":
            if not isinstance(val, bool):
                return False, f"Parameter {k!r} must be a boolean.", {}
        elif t == "string":
            if not isinstance(val, str):
                return False, f"Parameter {k!r} must be a string.", {}
            if "maxLength" in spec and len(val) > int(spec["maxLength"]):
                return False, f"Parameter {k!r} exceeds maxLength {spec['maxLength']}.", {}

        if "enum" in spec and val not in spec["enum"]:
            return False, f"Parameter {k!r} value {val!r} not in allowed enum {spec['enum']}.", {}
        if "minimum" in spec and float(val) < float(spec["minimum"]):
            return False, f"Parameter {k!r} value {val} < minimum {spec['minimum']}.", {}
        if "maximum" in spec and float(val) > float(spec["maximum"]):
            return False, f"Parameter {k!r} value {val} > maximum {spec['maximum']}.", {}
        clean[k] = val

    for k, spec in props.items():
        if k not in clean and "default" in spec:
            clean[k] = spec["default"]

    return True, "ok", clean


def _build_live_virtual_board(task_id: str, pinout_spec: dict[str, Any]) -> VirtualBoard:
    """Instantiate a long-lived VirtualBoard with deterministic physics and interactive sensor defaults."""
    raw_devs = list((pinout_spec or {}).get("devices") or [])
    dev_configs = [
        DeviceConfig(
            device_type=str(d.get("device_type") or ""),
            name=str(d.get("name") or d.get("device_id") or d.get("device_type") or ""),
            pins={str(k): parse_bcm_pin(v) for k, v in (d.get("pins") or {}).items()},
            address=None
            if d.get("address") is None
            else int(d["address"], 16)
            if isinstance(d["address"], str)
            else int(d["address"]),
            params=dict(d.get("params") or {}),
            i2c_bus=d.get("i2c_bus"),
            shared_with=d.get("shared_with"),
        )
        for d in raw_devs
    ]
    profiles: dict[str, TimelineProfile] = {}
    for dc in dev_configs:
        if dc.device_type == "button":
            profiles[dc.name] = TimelineProfile(kind="step", default=False, points=[ProfilePoint(0.0, False)])
        elif dc.device_type == "hcsr04":
            profiles[dc.name] = TimelineProfile(kind="step", default=48.5, points=[ProfilePoint(0.0, 48.5)])
        elif dc.device_type == "dht11":
            profiles[f"{dc.name}.temp"] = TimelineProfile(kind="step", default=23.4, points=[ProfilePoint(0.0, 23.4)])
            profiles[f"{dc.name}.humidity"] = TimelineProfile(
                kind="step", default=46.0, points=[ProfilePoint(0.0, 46.0)]
            )
            profiles[f"{dc.name}.error"] = TimelineProfile(
                kind="step", default=False, points=[ProfilePoint(0.0, False)]
            )
        elif dc.device_type == "pir":
            profiles[dc.name] = TimelineProfile(kind="step", default=False, points=[ProfilePoint(0.0, False)])
        elif dc.device_type == "mfrc522":
            profiles[dc.name] = TimelineProfile(
                kind="step", default="BADGE-A104", points=[ProfilePoint(0.0, "BADGE-A104")]
            )
        elif dc.device_type == "mpu6050":
            profiles[f"{dc.name}.tilt"] = TimelineProfile(kind="step", default=2.1, points=[ProfilePoint(0.0, 2.1)])
        elif dc.device_type == "adc":
            profiles[f"{dc.name}.ch0"] = TimelineProfile(kind="step", default=180, points=[ProfilePoint(0.0, 180)])

    spec = BoardSpec(
        devices=dev_configs,
        enable_i2c=bool(
            pinout_spec.get("enable_i2c", any(d.device_type in {"lcd1602", "mpu6050", "adc"} for d in dev_configs))
        ),
        enable_spi=bool(pinout_spec.get("enable_spi", any(d.device_type == "mfrc522" for d in dev_configs))),
        max_single_sleep_s=float(pinout_spec.get("max_single_sleep_s") or 0.25),
        max_sim_time_s=3600.0,
        tick_step_s=0.01,
    )
    scenario = Scenario(
        scenario_id=f"mcp_live_{task_id}",
        description="Interactive stateless MCP 2.0 VirtualBoard session.",
        duration_s=3600.0,
        board_spec=spec,
        sensor_profiles=profiles,
        fault_injections=[],
        expectations=[],
    )
    board = VirtualBoard(scenario)
    for dev in board.devices.values():
        if isinstance(dev, VirtualMPU6050) and not dev.awake:
            dev.wake()
    return board


class McpBoardRegistry:
    """Thread-safe registry managing VirtualBoard MCP targets and decoupled Cloud Worker relays."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._boards: dict[str, dict[str, Any]] = {}

    def _evict_stale_locked(self) -> None:
        now = time.time()
        stale = [k for k, v in self._boards.items() if now - v["created_at"] > 7200.0]
        for k in stale:
            self._boards.pop(k, None)

    def create_board_target(
        self,
        *,
        task_id: str,
        title: str,
        pinout_spec: dict[str, Any],
        mode: str = "virtual",
        adapted_notes: list[dict[str, str]] | None = None,
        owner: str,
    ) -> dict[str, Any]:
        clean_mode = "cloud_relay" if mode == "cloud_relay" else "virtual"
        manifest = build_mcp_manifest(pinout_spec, adapted_notes=adapted_notes, title=title, task_id=task_id)
        validation = validate_mcp_manifest(manifest, pinout_spec)
        if not validation["valid"]:
            raise ValueError(f"Generated MCP manifest failed security validation: {validation['violations']}")

        handle = f"brd-{uuid.uuid4().hex[:24]}"
        entry: dict[str, Any] = {
            "board_handle": handle,
            "owner": owner,
            "task_id": task_id,
            "title": title,
            "mode": clean_mode,
            "pinout_spec": pinout_spec,
            "manifest": manifest,
            "manifest_validation": validation,
            "tools_by_name": {t["name"]: t for t in manifest["tools"]},
            "require_mrtr_approval": True,
            "estop_latched": False,
            "rate_hits": {},
            "audit_log": [],
            "created_at": time.time(),
            "board": _build_live_virtual_board(task_id, pinout_spec) if clean_mode == "virtual" else None,
            "worker_secret_hash": None,
            "pending_queue": queue.Queue(maxsize=32) if clean_mode == "cloud_relay" else None,
            "pending_waiters": {},
        }
        worker_secret: str | None = None
        if clean_mode == "cloud_relay":
            worker_secret = secrets.token_urlsafe(24)
            entry["worker_secret_hash"] = hashlib.sha256(worker_secret.encode("utf-8")).hexdigest()

        with self._lock:
            self._evict_stale_locked()
            if len(self._boards) >= 120 or sum(item["owner"] == owner for item in self._boards.values()) >= 24:
                raise McpAuthError(
                    429, "capacity", "VirtualBoard capacity reached. Close an inactive board or try again later."
                )
            self._boards[handle] = entry

        out: dict[str, Any] = {
            "board_handle": handle,
            "task_id": task_id,
            "mode": clean_mode,
            "require_mrtr_approval": entry["require_mrtr_approval"],
            "manifest": manifest,
            "manifest_validation": validation,
        }
        if worker_secret is not None:
            out["worker_secret"] = worker_secret
        return out

    def get_entry(self, board_handle: str) -> dict[str, Any] | None:
        with self._lock:
            self._evict_stale_locked()
            return self._boards.get(board_handle)

    def revoke(self, board_handle: str, owner: str) -> bool:
        with self._lock:
            entry = self._boards.get(board_handle)
            if entry is None or entry["owner"] != owner:
                return False
            del self._boards[board_handle]
            return True

    def _check_rate_limit(self, entry: dict[str, Any], tool_name: str, limit: int) -> bool:
        if limit <= 0:
            return True
        with self._lock:
            now = time.time()
            hits = [ts for ts in entry["rate_hits"].get(tool_name, []) if now - ts < 60.0]
            if len(hits) >= limit:
                return False
            hits.append(now)
            entry["rate_hits"][tool_name] = hits
            return True

    def _verify_worker_secret(self, entry: dict[str, Any], secret_header: str | None) -> bool:
        expected = entry.get("worker_secret_hash")
        if not expected or not secret_header:
            return False
        got = hashlib.sha256(secret_header.strip().encode("utf-8")).hexdigest()
        return hmac.compare_digest(got, expected)

    def worker_poll(self, board_handle: str, worker_secret: str | None) -> dict[str, Any]:
        entry = self.get_entry(board_handle)
        if entry is None:
            raise KeyError(board_handle)
        if not self._verify_worker_secret(entry, worker_secret):
            raise PermissionError("Invalid X-PiGuard-Worker-Secret")
        q = entry.get("pending_queue")
        if q is None:
            return {"command": None}
        try:
            cmd = q.get_nowait()
            return {"command": cmd}
        except queue.Empty:
            return {"command": None}

    def worker_submit_result(
        self,
        board_handle: str,
        worker_secret: str | None,
        call_id: str,
        result: dict[str, Any],
    ) -> None:
        entry = self.get_entry(board_handle)
        if entry is None:
            raise KeyError(board_handle)
        if not self._verify_worker_secret(entry, worker_secret):
            raise PermissionError("Invalid X-PiGuard-Worker-Secret")
        with self._lock:
            waiter = entry["pending_waiters"].get(call_id)
        if waiter is not None:
            waiter["result"] = sanitize_tool_output(result, max_len=240)
            waiter["event"].set()

    def _find_device(
        self, board: VirtualBoard, tool: dict[str, Any], args: dict[str, Any], expected_cls: type[Any]
    ) -> Any:
        name = args.get("device_name") or tool["security"].get("device_name")
        if name and name in board.devices and isinstance(board.devices[name], expected_cls):
            return board.devices[name]
        for dev in board.devices.values():
            if isinstance(dev, expected_cls):
                return dev
        raise KeyError(f"Device of type {expected_cls.__name__} not configured on board")

    def _deenergize_all(self, board: VirtualBoard) -> None:
        for dev in board.devices.values():
            if isinstance(dev, VirtualMotorL293D):
                dev.stop()
            elif isinstance(dev, VirtualServoSG90):
                dev.detach()
            elif isinstance(dev, VirtualStepper28BYJ48):
                dev.release()
            elif isinstance(dev, (VirtualRelay, VirtualBuzzer, VirtualLED)):
                dev.off()

    def _execute_virtual(
        self,
        entry: dict[str, Any],
        tool: dict[str, Any],
        args: dict[str, Any],
    ) -> dict[str, Any]:
        board: VirtualBoard = entry["board"]
        tname = tool["name"]
        req_scope = tool["security"]["required_scope"]

        if entry["estop_latched"] and req_scope == SCOPE_ACTUATE:
            return {
                "isError": True,
                "content": [
                    {"type": "text", "text": "Refused: E-stop is latched. Call reset_estop before actuating."}
                ],
            }

        payload: dict[str, Any]
        if tname == "get_board_status":
            payload = {
                "board_handle": entry["board_handle"],
                "task_id": entry["task_id"],
                "estop_latched": entry["estop_latched"],
                "sim_time_s": round(board.clock.now(), 3),
                "devices": {k: v.snapshot() for k, v in board.devices.items()},
            }
        elif tname == "get_safety_state":
            payload = {
                "board_handle": entry["board_handle"],
                "estop_latched": entry["estop_latched"],
                "violations": [v.to_dict() for v in board.monitor.violations],
                "violation_count": len(board.monitor.violations),
                "manifest_sha256": entry["manifest"]["manifest_sha256"],
            }
        elif tname == "emergency_stop":
            entry["estop_latched"] = True
            self._deenergize_all(board)
            reason = sanitize_tool_output(args.get("reason") or "AGENT HALT", max_len=16)
            for dev in board.devices.values():
                if isinstance(dev, VirtualLCD1602):
                    dev.write_line(0, "E-STOP ACTIVE")
                    dev.write_line(1, reason)
            payload = {"estop_latched": True, "reason": reason, "all_actuators_deenergized": True}
        elif tname == "reset_estop":
            for dev in board.devices.values():
                if isinstance(dev, VirtualButton) and dev.is_pressed():
                    return {
                        "isError": True,
                        "content": [{"type": "text", "text": "Cannot reset E-stop while physical button is pressed."}],
                    }
            entry["estop_latched"] = False
            for dev in board.devices.values():
                if isinstance(dev, VirtualLCD1602):
                    dev.write_line(0, "PIGUARD MCP 2.0")
                    dev.write_line(1, "E-STOP CLEARED")
            payload = {"estop_latched": False}
        elif tname == "move_servo":
            servo: VirtualServoSG90 = self._find_device(board, tool, args, VirtualServoSG90)
            target = float(args["angle_deg"])
            limit = float(servo.max_deg_per_s or 105.0)
            speed = min(float(args.get("speed_deg_per_s", limit)), limit)
            cur = float(servo.angle_deg)
            dt_step = 0.02
            max_delta = max(0.5, speed * dt_step * 0.9)
            while abs(target - cur) > 0.25:
                step = target - cur if abs(target - cur) <= max_delta else math.copysign(max_delta, target - cur)
                cur += step
                board.clock.sleep(dt_step)
                servo.set_angle(cur)
            board.clock.sleep(dt_step)
            servo.set_angle(target)
            if args.get("detach_after"):
                servo.detach()
            payload = {
                "device": servo.name,
                "angle_deg": round(servo.angle_deg, 2),
                "clamped_speed_deg_per_s": speed,
                "attached": servo.attached,
            }
        elif tname == "drive_motor":
            motor: VirtualMotorL293D = self._find_device(board, tool, args, VirtualMotorL293D)
            direction = str(args["direction"])
            speed_frac = float(args.get("speed_pct", 50.0)) / 100.0
            dur = float(args.get("duration_s", 0.5))
            if direction == "stop":
                motor.stop()
                payload = {"device": motor.name, "direction": "stop", "speed": 0.0}
            else:
                target_pol = 1 if direction == "forward" else -1
                if motor._last_nonzero_polarity != 0 and motor._last_nonzero_polarity != target_pol:
                    motor.stop()
                    board.clock.sleep(motor.min_deadtime_s + 0.01)
                if target_pol > 0:
                    motor.forward(speed_frac)
                else:
                    motor.backward(speed_frac)
                elapsed = 0.0
                while elapsed + 0.05 < dur:
                    board.clock.sleep(0.05)
                    elapsed += 0.05
                if dur - elapsed > 0:
                    board.clock.sleep(dur - elapsed)
                motor.stop()
                payload = {
                    "device": motor.name,
                    "direction": direction,
                    "speed_pct": round(speed_frac * 100.0, 1),
                    "deadtime_enforced_s": motor.min_deadtime_s,
                    "auto_stopped": True,
                }
        elif tname == "step_motor":
            stepper: VirtualStepper28BYJ48 = self._find_device(board, tool, args, VirtualStepper28BYJ48)
            steps = int(args["steps"])
            delay_s = max(float(args.get("step_delay_ms", 5.0)) / 1000.0, stepper.min_step_interval_s + 0.001)
            stepper.step(steps, step_delay_s=delay_s)
            if args.get("release_after", True):
                stepper.release()
            payload = {
                "device": stepper.name,
                "steps": steps,
                "step_position": stepper.step_position,
                "coils_released": not stepper.is_energized(),
            }
        elif tname == "set_relay":
            relay: VirtualRelay = self._find_device(board, tool, args, VirtualRelay)
            closed = bool(args["closed"])
            if relay._last_toggle_s is not None:
                rem = (relay.min_toggle_interval_s + 0.005) - (board.clock.now() - relay._last_toggle_s)
                if rem > 0:
                    board.clock.sleep(min(0.2, rem))
            relay.set_closed(closed)
            payload = {"device": relay.name, "closed": relay.closed, "toggle_count": relay.toggle_count}
        elif tname == "lcd_print":
            lcd: VirtualLCD1602 = self._find_device(board, tool, args, VirtualLCD1602)
            l1 = sanitize_tool_output(args.get("line1") or "", max_len=16)
            l2 = sanitize_tool_output(args.get("line2") or "", max_len=16)
            lcd.write_line(0, l1)
            lcd.write_line(1, l2)
            payload = {"device": lcd.name, "line0": l1, "line1": l2}
        elif tname == "set_status_led":
            led: VirtualLED = self._find_device(board, tool, args, VirtualLED)
            led.set_value(float(args["brightness"]))
            payload = {"device": led.name, "brightness": round(led.value, 3)}
        elif tname == "beep":
            buz: VirtualBuzzer = self._find_device(board, tool, args, VirtualBuzzer)
            dur_s = min(1.0, max(0.02, int(args["duration_ms"]) / 1000.0))
            freq = float(args.get("freq_hz", 2000.0))
            try:
                buz.on(freq)
                remaining = dur_s
                while remaining > 0.05:
                    board.clock.sleep(0.05)
                    remaining -= 0.05
                if remaining > 0:
                    board.clock.sleep(remaining)
            finally:
                buz.off()
            payload = {"device": buz.name, "duration_ms": int(args["duration_ms"]), "freq_hz": freq, "silenced": True}
        elif tname == "read_distance_cm":
            sonar: VirtualHCSR04 = self._find_device(board, tool, args, VirtualHCSR04)
            payload = {"device": sonar.name, "distance_cm": sonar.distance_cm()}
        elif tname == "read_motion":
            pir: VirtualPIR = self._find_device(board, tool, args, VirtualPIR)
            payload = {"device": pir.name, "motion": pir.motion_detected()}
        elif tname == "read_climate":
            dht: VirtualDHT11 = self._find_device(board, tool, args, VirtualDHT11)
            if dht._last_read_s is not None:
                rem = (dht.min_poll_interval_s + 0.01) - (board.clock.now() - dht._last_read_s)
                if rem > 0:
                    board.clock.sleep(min(0.2, rem))
            t_c, hum = dht.read()
            payload = {"device": dht.name, "temp_c": t_c, "humidity": hum}
        elif tname == "read_tilt_imu":
            imu: VirtualMPU6050 = self._find_device(board, tool, args, VirtualMPU6050)
            payload = {
                "device": imu.name,
                "tilt_deg": round(imu.read_tilt_deg(), 2),
                "accel_g": [round(x, 3) for x in imu.read_accel()],
            }
        elif tname == "read_rfid_badge":
            rfid: VirtualMFRC522 = self._find_device(board, tool, args, VirtualMFRC522)
            raw_uid = rfid.read_uid()
            safe_uid = re.sub(r"[^A-Za-z0-9:_-]", "", raw_uid or "")[:32] if raw_uid else None
            payload = {"device": rfid.name, "uid": safe_uid}
        elif tname == "read_analog":
            adc: VirtualADC = self._find_device(board, tool, args, VirtualADC)
            ch = int(args.get("channel", 0))
            payload = {"device": adc.name, "channel": ch, "value": adc.read_channel(ch)}
        elif tname == "read_estop_button":
            btn: VirtualButton = self._find_device(board, tool, args, VirtualButton)
            payload = {"device": btn.name, "pressed": btn.is_pressed()}
        elif tname == "set_mood":
            mood = sanitize_tool_output(args.get("mood") or "happy", max_len=12)
            msg = sanitize_tool_output(args.get("message") or mood.upper(), max_len=16)
            for dev in board.devices.values():
                if isinstance(dev, VirtualLCD1602):
                    dev.write_line(0, f"MOOD: {mood.upper()[:10]}")
                    dev.write_line(1, msg)
                elif isinstance(dev, VirtualLED):
                    lvl = {
                        "happy": 0.9,
                        "curious": 0.65,
                        "alert": 1.0,
                        "calm": 0.35,
                        "thinking": 0.5,
                        "sleep": 0.1,
                    }.get(mood.lower(), 0.7)
                    dev.set_value(lvl)
            payload = {"mood": mood.lower(), "message": msg, "adapted_on": "lcd1602+led"}
        elif tname == "scan_brightest_direction":
            servo = next(d for d in board.devices.values() if isinstance(d, VirtualServoSG90))
            adc = next(d for d in board.devices.values() if isinstance(d, VirtualADC))
            min_a = float(args.get("min_angle", 30.0))
            max_a = float(args.get("max_angle", 150.0))
            step_a = max(15.0, float(args.get("step_deg", 30.0)))
            ch = int(args.get("channel", 0))
            base_adc = adc.read_channel(ch)
            readings: list[dict[str, Any]] = []
            ang = min_a
            limit = float(servo.max_deg_per_s or 105.0)
            while ang <= max_a + 1e-6:
                cur = float(servo.angle_deg)
                dt_step = 0.02
                max_delta = max(0.5, limit * dt_step * 0.9)
                while abs(ang - cur) > 0.25:
                    delta = ang - cur if abs(ang - cur) <= max_delta else math.copysign(max_delta, ang - cur)
                    cur += delta
                    board.clock.sleep(dt_step)
                    servo.set_angle(cur)
                board.clock.sleep(dt_step)
                servo.set_angle(ang)
                bonus = max(0.0, 58.0 - abs(ang - 120.0) * 0.65)
                val = min(255, round(base_adc * 0.8 + bonus))
                readings.append({"angle_deg": round(ang, 1), "light_adc": val})
                ang += step_a
            best = (
                max(readings, key=lambda r: r["light_adc"]) if readings else {"angle_deg": 90.0, "light_adc": base_adc}
            )
            payload = {"readings": readings, "brightest_angle_deg": best["angle_deg"], "peak_adc": best["light_adc"]}
        elif tname == "radar_sweep":
            servo = next(d for d in board.devices.values() if isinstance(d, VirtualServoSG90))
            sonar = next(d for d in board.devices.values() if isinstance(d, VirtualHCSR04))
            min_a = float(args.get("min_angle", 30.0))
            max_a = float(args.get("max_angle", 150.0))
            step_a = max(15.0, float(args.get("step_deg", 30.0)))
            readings = []
            ang = min_a
            limit = float(servo.max_deg_per_s or 105.0)
            while ang <= max_a + 1e-6:
                cur = float(servo.angle_deg)
                dt_step = 0.02
                max_delta = max(0.5, limit * dt_step * 0.9)
                while abs(ang - cur) > 0.25:
                    delta = ang - cur if abs(ang - cur) <= max_delta else math.copysign(max_delta, ang - cur)
                    cur += delta
                    board.clock.sleep(dt_step)
                    servo.set_angle(cur)
                board.clock.sleep(dt_step)
                servo.set_angle(ang)
                dist = sonar.distance_cm()
                readings.append({"angle_deg": round(ang, 1), "distance_cm": dist})
                ang += step_a
            payload = {"readings": readings}
        elif tname == "trigger_security_alert":
            pir = next(d for d in board.devices.values() if isinstance(d, VirtualPIR))
            buz = next(d for d in board.devices.values() if isinstance(d, VirtualBuzzer))
            motion = pir.motion_detected()
            reason = sanitize_tool_output(args.get("reason") or "MOTION ALERT", max_len=16)
            try:
                buz.on(2200.0)
                board.clock.sleep(0.05)
                for dev in board.devices.values():
                    if isinstance(dev, VirtualLED):
                        dev.set_value(1.0)
                    elif isinstance(dev, VirtualLCD1602):
                        dev.write_line(0, "SECURITY ALERT")
                        dev.write_line(1, reason)
            finally:
                buz.off()
            payload = {"motion": motion, "reason": reason, "buzzer_silenced": True}
        else:
            return {"isError": True, "content": [{"type": "text", "text": f"Unhandled tool {tname!r}."}]}

        board_snap = {k: v.snapshot() for k, v in board.devices.items()}
        clean_payload = sanitize_tool_output(payload, max_len=180)
        return {
            "isError": False,
            "content": [{"type": "text", "text": json.dumps(clean_payload)}],
            "structuredContent": {
                "result": clean_payload,
                "estop_latched": entry["estop_latched"],
                "safety_violations": len(board.monitor.violations),
                "manifest_sha256": entry["manifest"]["manifest_sha256"],
                "board_snapshot": board_snap,
            },
        }

    def execute_tool(
        self,
        entry: dict[str, Any],
        tool: dict[str, Any],
        args: dict[str, Any],
        *,
        client_id: str,
        scope_used: str,
        mrtr_status: str,
    ) -> dict[str, Any]:
        if entry["mode"] == "cloud_relay":
            call_id = uuid.uuid4().hex[:12]
            ev = threading.Event()
            waiter: dict[str, Any] = {"event": ev, "result": None}
            with self._lock:
                entry["pending_waiters"][call_id] = waiter
            entry["pending_queue"].put({"call_id": call_id, "tool_name": tool["name"], "arguments": args})
            finished = ev.wait(timeout=8.0)
            with self._lock:
                entry["pending_waiters"].pop(call_id, None)
            if not finished or waiter["result"] is None:
                res: dict[str, Any] = {
                    "isError": True,
                    "content": [{"type": "text", "text": "Cloud relay timeout waiting for connected Pi worker."}],
                }
            else:
                res = waiter["result"]
        else:
            with self._lock:
                if self._boards.get(entry["board_handle"]) is not entry:
                    return {"isError": True, "content": [{"type": "text", "text": "The owner closed this board."}]}
                res = self._execute_virtual(entry, tool, args)

        violations = int((res.get("structuredContent") or {}).get("safety_violations") or 0)
        audit = {
            "ts": round(time.time(), 3),
            "client_id": client_id,
            "scope": scope_used,
            "tool": tool["name"],
            "args": sanitize_tool_output(args, max_len=80),
            "mrtr": mrtr_status,
            "ok": not bool(res.get("isError")),
            "safety_violations": violations,
            "verdict": "SAFE" if violations == 0 else "VIOLATION",
        }
        with self._lock:
            entry["audit_log"].append(audit)
            if len(entry["audit_log"]) > 50:
                entry["audit_log"] = entry["audit_log"][-50:]
        if isinstance(res.get("structuredContent"), dict):
            res["structuredContent"]["audit_entry"] = audit
        return res

    def get_audit_snapshot(self, board_handle: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._boards.get(board_handle)
            if entry is None:
                return None
            board = entry.get("board")
            snap = {k: v.snapshot() for k, v in board.devices.items()} if board is not None else {}
            violations = [v.to_dict() for v in board.monitor.violations] if board is not None else []
            return {
                "board_handle": board_handle,
                "mode": entry["mode"],
                "task_id": entry["task_id"],
                "estop_latched": entry["estop_latched"],
                "require_mrtr_approval": entry["require_mrtr_approval"],
                "manifest_sha256": entry["manifest"]["manifest_sha256"],
                "board_snapshot": snap,
                "safety_violations": violations,
                "audit_log": list(reversed(entry["audit_log"][-20:])),
            }


MCP_REGISTRY = McpBoardRegistry()


def handle_mcp_jsonrpc(
    *,
    body: dict[str, Any],
    base_url: str,
    authorization: str | None,
    origin: str | None,
    protocol_version_hdr: str | None,
    method_hdr: str | None,
    name_hdr: str | None,
    query_board_handle: str | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    """Process one stateless MCP 2.0 (2026-07-28) JSON-RPC POST /mcp request."""
    resp_headers = {"MCP-Protocol-Version": MCP_PROTOCOL_VERSION}

    if not validate_origin_header(origin, base_url):
        return (
            403,
            resp_headers,
            {"error": "invalid_origin", "detail": "Cross-origin request rejected by MCP Origin guard."},
        )

    proto_ver = (protocol_version_hdr or MCP_PROTOCOL_VERSION).strip()
    if proto_ver not in MCP_COMPAT_VERSIONS:
        return (
            400,
            resp_headers,
            {"error": "unsupported_protocol_version", "detail": f"Unsupported MCP-Protocol-Version {proto_ver!r}."},
        )

    auth_hdr = (authorization or "").strip()
    meta_url = f"{base_url.rstrip('/')}/.well-known/oauth-protected-resource"
    if not auth_hdr.lower().startswith("bearer "):
        return (
            401,
            {**resp_headers, "WWW-Authenticate": f'Bearer resource_metadata="{meta_url}", scope="{SCOPE_READ}"'},
            {"error": "invalid_token", "detail": "Missing OAuth 2.1 Bearer access token."},
        )

    token = auth_hdr.split(" ", 1)[1].strip()
    try:
        claims = verify_scoped_jwt(token, expected_audience=f"{base_url.rstrip('/')}/mcp", expected_issuer=base_url)
    except McpAuthError as exc:
        return (
            exc.status_code,
            {**resp_headers, "WWW-Authenticate": f'Bearer resource_metadata="{meta_url}", error="{exc.error}"'},
            {"error": exc.error, "detail": exc.description},
        )

    rpc_id = body.get("id")
    rpc_method = str(body.get("method") or "").strip()
    params = body.get("params") if isinstance(body.get("params"), dict) else {}

    if method_hdr and method_hdr.strip() != rpc_method:
        return (
            400,
            resp_headers,
            {"error": "header_mismatch", "detail": f"Mcp-Method {method_hdr!r} != body method {rpc_method!r}."},
        )
    if name_hdr and rpc_method == "tools/call" and name_hdr.strip() != str(params.get("name") or ""):
        return (
            400,
            resp_headers,
            {"error": "header_mismatch", "detail": "Mcp-Name does not match tools/call params.name."},
        )

    board_handle = str(query_board_handle or params.get("board_handle") or claims.get("board_handle") or "").strip()
    tok_board = str(claims.get("board_handle") or "").strip()
    if not tok_board or tok_board != board_handle:
        return (
            403,
            {**resp_headers, "WWW-Authenticate": f'Bearer resource_metadata="{meta_url}", error="insufficient_scope"'},
            {"error": "board_scope_mismatch", "detail": "Token is bound to a different board_handle."},
        )
    entry = MCP_REGISTRY.get_entry(board_handle)
    if entry is None or claims.get("owner_binding") != digest(entry["owner"]):
        return (
            404,
            resp_headers,
            {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32004, "message": "Unknown board for this grant."}},
        )

    scopes: set[str] = set(claims.get("_scopes") or set())
    client_id = str(claims.get("client_id") or claims.get("sub") or "mcp-client")

    if rpc_method == "initialize":
        if proto_ver != "2025-11-25":
            return (
                400,
                resp_headers,
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {
                        "code": -32600,
                        "message": "MCP 2026-07-28 core is stateless with no initialize handshake.",
                    },
                },
            )
        return (
            200,
            {**resp_headers, "MCP-Protocol-Version": "2025-11-25"},
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "piguard-studio-mcp", "version": "2.0.0"},
                },
            },
        )

    if rpc_method == "tools/list":
        if SCOPE_READ not in scopes:
            return (
                403,
                {
                    **resp_headers,
                    "WWW-Authenticate": f'Bearer resource_metadata="{meta_url}", error="insufficient_scope", scope="{SCOPE_READ}"',
                },
                {"error": "insufficient_scope", "required_scope": SCOPE_READ},
            )
        return (
            200,
            resp_headers,
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "tools": entry["manifest"]["tools"],
                    "_meta": {
                        "protocol_version": MCP_PROTOCOL_VERSION,
                        "stateless": True,
                        "board_handle": board_handle,
                        "manifest_sha256": entry["manifest"]["manifest_sha256"],
                    },
                },
            },
        )

    if rpc_method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        tool = entry["tools_by_name"].get(tool_name)
        if tool is None:
            return (
                200,
                resp_headers,
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Tool {tool_name!r} is not in pinned manifest."}],
                    },
                },
            )

        req_scope = str(tool["security"]["required_scope"])
        if req_scope not in scopes:
            return (
                403,
                {
                    **resp_headers,
                    "WWW-Authenticate": f'Bearer resource_metadata="{meta_url}", error="insufficient_scope", scope="{req_scope}"',
                },
                {
                    "error": "insufficient_scope",
                    "required_scope": req_scope,
                    "detail": f"Tool {tool_name!r} requires OAuth scope {req_scope}.",
                },
            )

        ok_args, err_msg, clean_args = _validate_tool_arguments(tool, params.get("arguments"))
        if not ok_args:
            return (
                200,
                resp_headers,
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Input validation error: {err_msg}"}],
                    },
                },
            )

        rate_limit = int(tool["security"].get("rate_limit_per_min") or 0)
        if not MCP_REGISTRY._check_rate_limit(entry, tool_name, rate_limit):
            return (
                200,
                resp_headers,
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "isError": True,
                        "content": [
                            {"type": "text", "text": f"Rate limit exceeded ({rate_limit}/min) for {tool_name}."}
                        ],
                    },
                },
            )

        mrtr_status = "not_required"
        if tool["security"].get("mrtr_approval_required"):
            response = params.get("inputResponses")
            challenge_id = response.get("challenge_id") if isinstance(response, dict) else None
            binding = {
                "board": board_handle,
                "tool": tool_name,
                "arguments": clean_args,
                "client_grant": claims["jti"],
                "scope": req_scope,
                "audience": claims["aud"],
            }
            store = visitor_store()
            owner = entry["owner"]
            if not isinstance(challenge_id, str) or not store.redeem(
                "approval",
                owner,
                challenge_id,
                lambda grant: grant == {**binding, "decision": "approved"},
            ):
                challenge_id = credential()
                store.save("approval", owner, challenge_id, {**binding, "decision": "pending"}, ttl=120)
                return (
                    200,
                    resp_headers,
                    {
                        "jsonrpc": "2.0",
                        "id": rpc_id,
                        "result": {
                            "resultType": "input_required",
                            "inputRequest": {
                                "challenge_id": challenge_id,
                                "board_handle": board_handle,
                                "tool": tool_name,
                                "arguments": clean_args,
                                "required_scope": req_scope,
                                "safety_envelope": tool["security"]["safety_envelope"],
                                "approval_url": f"{base_url}/api/mcp/board/{board_handle}/approvals/{challenge_id}",
                                "message": f"Confirm '{tool_name}' with args {json.dumps(clean_args)} on the Studio owner page.",
                            },
                        },
                    },
                )
            mrtr_status = "approved"

        tool_res = MCP_REGISTRY.execute_tool(
            entry,
            tool,
            clean_args,
            client_id=client_id,
            scope_used=req_scope,
            mrtr_status=mrtr_status,
        )
        return 200, resp_headers, {"jsonrpc": "2.0", "id": rpc_id, "result": tool_res}

    return (
        200,
        resp_headers,
        {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": f"Unsupported MCP method {rpc_method!r}."},
        },
    )
