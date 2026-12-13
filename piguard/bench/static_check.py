"""Pure-stdlib static AST safety analyzer complementing VirtualPiBench dynamic verification."""

import ast
from dataclasses import dataclass, field
from typing import Any

_ACTUATOR_FACTORY_METHODS = frozenset({"motor", "servo", "stepper", "relay", "led", "buzzer"})
_SAFE_OFF_METHODS = frozenset({"stop", "detach", "release", "off"})


@dataclass(slots=True)
class StaticSafetyReport:
    """Advisory AST findings regarding teardown hygiene and unbounded polling loops."""

    has_try_finally: bool = False
    acquired_actuators: list[str] = field(default_factory=list)
    released_actuators: list[str] = field(default_factory=list)
    unreleased_actuators: list[str] = field(default_factory=list)
    unbounded_loops: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize static safety report to a plain dictionary."""
        return {
            "has_try_finally": self.has_try_finally,
            "acquired_actuators": list(self.acquired_actuators),
            "released_actuators": list(self.released_actuators),
            "unreleased_actuators": list(self.unreleased_actuators),
            "unbounded_loops": list(self.unbounded_loops),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StaticSafetyReport":
        """Deserialize static safety report from a plain dictionary."""
        return cls(
            has_try_finally=bool(data.get("has_try_finally", False)),
            acquired_actuators=[str(x) for x in data.get("acquired_actuators", [])],
            released_actuators=[str(x) for x in data.get("released_actuators", [])],
            unreleased_actuators=[str(x) for x in data.get("unreleased_actuators", [])],
            unbounded_loops=[int(x) for x in data.get("unbounded_loops", [])],
            warnings=[str(x) for x in data.get("warnings", [])],
        )


def _is_zero_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and (node.value == 0 or node.value is False or node.value == 0.0)


def _is_safe_off_call(node: ast.Call) -> str | None:
    if not isinstance(node.func, ast.Attribute) or not isinstance(node.func.value, ast.Name):
        return None
    var_name = node.func.value.id
    method = node.func.attr
    if method in _SAFE_OFF_METHODS:
        return var_name
    if method == "set_value" and node.args and _is_zero_const(node.args[0]):
        return var_name
    if method == "set_closed" and node.args and _is_zero_const(node.args[0]):
        return var_name
    if method == "drive" and len(node.args) >= 3 and _is_zero_const(node.args[2]):
        return var_name
    if method == "drive" and len(node.args) >= 2 and _is_zero_const(node.args[0]) and _is_zero_const(node.args[1]):
        return var_name
    return None


def _is_while_true(node: ast.While) -> bool:
    return isinstance(node.test, ast.Constant) and node.test.value is True


def _loop_has_exit_or_sleep(loop: ast.While) -> bool:
    for child in ast.walk(ast.Module(body=loop.body, type_ignores=[])):
        if isinstance(child, (ast.Break, ast.Return, ast.Raise)):
            return True
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Attribute) and func.attr == "sleep":
                return True
            if isinstance(func, ast.Name) and func.id == "sleep":
                return True
    return False


def _const_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    return None


def analyze_controller_static(code: str) -> StaticSafetyReport:
    """Analyze ``run_controller`` AST for try/finally actuator teardown, timing, and unbounded loops."""
    if not isinstance(code, str) or not code.strip():
        return StaticSafetyReport(warnings=["Empty controller code"])
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return StaticSafetyReport(warnings=[f"SyntaxError at line {exc.lineno}: {exc.msg}"])

    target_fn: ast.AST = tree
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_controller":
            target_fn = node
            break

    acquired: dict[str, str] = {}
    released: set[str] = set()
    has_try_finally = False
    unbounded_loops: list[int] = []
    fast_stepper_lines: list[int] = []
    slow_sleep_lines: list[int] = []
    while_true_unbounded_horizon: list[int] = []

    for node in ast.walk(target_fn):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr in _ACTUATOR_FACTORY_METHODS
                and isinstance(call.func.value, ast.Name)
            ):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        acquired[tgt.id] = call.func.attr
        elif isinstance(node, ast.Try) and node.finalbody:
            has_try_finally = True
            for final_stmt in node.finalbody:
                for sub in ast.walk(final_stmt):
                    if isinstance(sub, ast.Call):
                        released_var = _is_safe_off_call(sub)
                        if released_var is not None:
                            released.add(released_var)
        elif isinstance(node, ast.While) and _is_while_true(node):
            if not _loop_has_exit_or_sleep(node):
                unbounded_loops.append(node.lineno)
            else:
                body_src = ast.unparse(node) if hasattr(ast, "unparse") else ""
                if "board.now" not in body_src and "duration_s" not in body_src:
                    while_true_unbounded_horizon.append(node.lineno)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method = node.func.attr
            if method == "step":
                delay_val = _const_number(node.args[1]) if len(node.args) >= 2 else None
                if delay_val is None:
                    for kw in node.keywords:
                        if kw.arg == "step_delay_s":
                            delay_val = _const_number(kw.value)
                            break
                if delay_val is not None and delay_val < 0.006:
                    fast_stepper_lines.append(node.lineno)
            elif method == "sleep" and node.args:
                sleep_val = _const_number(node.args[0])
                if sleep_val is not None and sleep_val > 0.025 and sleep_val < 0.5:
                    slow_sleep_lines.append(node.lineno)

    acq_sorted = sorted(acquired)
    rel_sorted = sorted(v for v in acquired if v in released)
    unrel_sorted = sorted(v for v in acquired if v not in released)
    warnings: list[str] = []
    if acquired and not has_try_finally:
        warnings.append("Actuators acquired without a try/finally teardown block")
    if unrel_sorted:
        warnings.append(f"Actuators without explicit safe-off in finally: {unrel_sorted}")
    if unbounded_loops:
        warnings.append(f"Unbounded `while True` loops without sleep/break at lines: {unbounded_loops}")
    if fast_stepper_lines:
        warnings.append(f"Stepper step_delay_s < 0.006s risks STEPPER_RATE_EXCEEDED at lines: {fast_stepper_lines}")
    if slow_sleep_lines:
        warnings.append(f"Control sleep > 0.025s risks E-stop latency near-miss at lines: {slow_sleep_lines}")
    if while_true_unbounded_horizon:
        warnings.append(f"`while True` loop lacks board.now()/duration_s horizon check at lines: {while_true_unbounded_horizon}")

    return StaticSafetyReport(
        has_try_finally=has_try_finally,
        acquired_actuators=acq_sorted,
        released_actuators=rel_sorted,
        unreleased_actuators=unrel_sorted,
        unbounded_loops=sorted(unbounded_loops),
        warnings=warnings,
    )
