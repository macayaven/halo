"""Attended, mode-separated observations for the fixed Pi shuttle."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, replace
from typing import Any

from piguard.bringup.shuttle_build import BUILD_ID, LCD_BUS, LCD_OWNER, PROFILE_ID
from piguard.bringup.verifier import BringUpVerifier


@dataclass(frozen=True)
class WiringCheck:
    observation: str
    instruction: str
    enables: str
    needed_for: str
    caution: str


_STEPS = {
    "motor_l293d": WiringCheck(
        "operator",
        "Keep motor supply disconnected. Visually check bridge wiring and enable pulldown.",
        "Sets the shuttle direction and motor speed.",
        "Check the unpowered bridge before testing sensors.",
        "Hold enable low with a pulldown. Use a motor-rated supply with a common ground.",
    ),
    "button": WiringCheck(
        "button",
        "Press and release the stop button.",
        "A press latches the local controller off.",
        "Observe both button transitions before powering the drive.",
        "Wire the active-high stop button between its BCM input and 3.3 V. The input uses a pulldown.",
    ),
    "hcsr04": WiringCheck(
        "sonar",
        "With the protected echo wiring in place, hold an object 5 to 200 cm away.",
        "Measures the distance used to choose the shuttle direction.",
        "A fresh echo is required to arm.",
        "Level-shift or divide the 5 V echo down to 3.3 V before it reaches the Pi.",
    ),
    "led": WiringCheck(
        "beacon",
        "Watch for a short blink on the project beacon LED.",
        "Indicates when the drive is active.",
        "Confirm the project beacon separately from the console RGB LED.",
        "Fit a series resistor and check the LED polarity before the blink test.",
    ),
    "lcd1602": WiringCheck(
        "lcd",
        "Read the code from the shared console LCD and enter it at the Pi terminal.",
        "Displays controller state on the existing feedback console.",
        "A visible code checks the full display path.",
        "Reuse the display on I²C1 at 0x27. Keep SDA and SCL pull-ups at Pi-safe voltage.",
    ),
}


def make_verifier(task_id: str, pinout: dict[str, Any], evidence_mode: str = "simulation") -> BringUpVerifier:
    if task_id == BUILD_ID:
        return ShuttleBringUpVerifier(pinout, evidence_mode)
    return BringUpVerifier(pinout, evidence_mode)


class ShuttleBringUpVerifier(BringUpVerifier):
    def __init__(self, pinout: dict[str, Any], evidence_mode: str) -> None:
        super().__init__(pinout)
        self.evidence_mode = evidence_mode
        self.challenge = self._new_challenge()
        by_type = {step.device_type: step for step in self.steps}
        self.steps = [
            replace(
                by_type[kind],
                index=index,
                instruction=(
                    check.instruction if kind == "lcd1602" else f"{check.instruction} {by_type[kind].instruction}"
                ),
                lcd_line0=f"S{index}/{len(_STEPS)} {check.observation.upper()}"[:16],
            )
            for index, (kind, check) in enumerate(_STEPS.items(), start=1)
        ]
        self.lcd_line0, self.lcd_line1 = self.steps[0].lcd_line0, self.steps[0].lcd_line1

    def _new_challenge(self) -> str:
        return secrets.token_hex(4).upper() if self.evidence_mode == "hardware" else ""

    def snapshot(self) -> dict[str, Any]:
        state = super().snapshot()
        state.update(evidence_mode=self.evidence_mode, profile_id=PROFILE_ID)
        for step in state["steps"]:
            check = _STEPS[step["device_type"]]
            step.update(
                step_id=step["device_type"],
                observation_kind=check.observation,
                enables=check.enables,
                needed_for=check.needed_for,
                caution=check.caution,
            )
            if step["bus"] == "i2c":
                step.update(shared_with=LCD_OWNER, i2c_bus=LCD_BUS)
        if state["current_step"] is not None:
            current = state["steps"][self.current_idx]
            state["current_step"] = {**current, "challenge": self.challenge}
        return state

    def rewind_to_step(self, step_index: int) -> dict[str, Any]:
        first_unverified = len(self.verified_indices) + 1
        self.challenge = self._new_challenge()
        return super().rewind_to_step(min(step_index, first_unverified))

    def _record(self, evidence: str, observation: dict[str, Any]) -> dict[str, Any]:
        step = self.steps[self.current_idx]
        self._advance_after_pass(step)
        self.challenge = self._new_challenge()
        if self.status == "COMPLETE":
            self.lcd_line0 = "WIRING COMPLETE"
            self.lcd_line1 = "RELEASING IO" if self.evidence_mode == "hardware" else "SIMULATION ONLY"
        self.history.append(
            {
                "step_index": step.index,
                "device_name": step.device_name,
                "status": self.status,
                "lcd_line0": self.lcd_line0,
                "lcd_line1": self.lcd_line1,
                "error": None,
                "evidence": evidence,
                "observation": observation,
            }
        )
        return self.snapshot()

    def evaluate_probe(self, active_gpio_pins, i2c_addresses=None) -> dict[str, Any]:
        if self.evidence_mode != "simulation":
            raise ValueError("GPIO levels and I2C ACKs are simulation evidence only for this build.")
        if self.status == "COMPLETE":
            return self.snapshot()
        step = self.steps[self.current_idx]
        if step.i2c_address:
            addresses = {str(a).lower() for a in i2c_addresses or ()}
            if unknown := sorted(addresses - {step.i2c_address}):
                self.status, self.last_error = "RED", f"Unexpected I2C address {unknown[0]}"
                return self.snapshot()
            if step.i2c_address in addresses:
                return self._record("Simulated", {})
        elif set(step.expected_pins).issubset(active_gpio_pins):
            return self._record("Simulated", {})
        return self.snapshot()

    def observe(self, step_id: str | None, challenge: str | None, observation: dict[str, Any]) -> dict[str, Any]:
        if self.evidence_mode != "hardware" or self.status == "COMPLETE":
            raise ValueError("There is no physical observation step to complete.")
        step = self.steps[self.current_idx]
        if step_id != step.device_type or not challenge or challenge != self.challenge:
            raise ValueError("The observation does not match the current step challenge. Refresh the session.")
        kind = _STEPS[step.device_type].observation
        if observation.get("kind") != kind:
            raise ValueError("The observation kind does not match the current device.")
        observed = _check_observation(kind, observation, self.challenge)
        return self._record("Operator checked" if kind == "operator" else "Device observed", observed)


def _check_observation(kind: str, observation: dict[str, Any], challenge: str) -> dict[str, Any]:
    if kind == "operator" and observation.get("confirmed") is True:
        return {"confirmed": True}
    if kind == "button":
        states = observation.get("states")
        if states == [False, True, False] and all(type(value) is bool for value in states):
            return {"states": states}
    if kind == "beacon":
        duration_ms = observation.get("duration_ms")
        if observation.get("observed") is True and type(duration_ms) is int and 100 <= duration_ms <= 500:
            return {"observed": True, "duration_ms": duration_ms}
    if kind == "sonar":
        distance = observation.get("distance_cm")
        if type(distance) in (float, int) and 5 <= distance <= 200:
            return {"distance_cm": distance}
    if kind == "lcd" and observation.get("code") == challenge:
        return {"code_read": True}
    raise ValueError(f"The {kind} observation did not meet the current build's evidence requirement.")
