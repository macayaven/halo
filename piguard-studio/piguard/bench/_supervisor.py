"""Host-owned virtual hardware, bounded guest requests and scenario completion."""

import inspect
import json
import math
from typing import Any

from piguard.bench._isolation import PythonSandbox, WorkerFailed
from piguard.bench._worker import BOARD_METHODS, PERIPHERALS, PROPERTIES
from piguard.bench.board import VirtualBoard
from piguard.bench.clock import SimulationTimeoutError
from piguard.bench.proxies import BoardProxy
from piguard.bench.scenario import Scenario

_MAX_REQUESTS = 20_000
_MAX_REQUEST_BYTES = 8192
_BOUNDED_ARGUMENTS = {("stepper", "step"): ("steps", 2048), ("i2c", "read_i2c_block_data"): ("length", 256)}


def _scalar(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, str):
        return len(value) <= 1024
    if isinstance(value, int):
        return -(2**53) <= value <= 2**53
    return isinstance(value, float) and math.isfinite(value)


def _encode(message: list) -> bytes:
    return json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"


class ScenarioSupervisor:
    """Own the sole board instance for one immutable scenario."""

    def __init__(self, scenario: Scenario) -> None:
        self.board = VirtualBoard(scenario)
        self.proxy = BoardProxy(self.board)
        self.virtual_timeout = False

    def _dispatch(self, message: list) -> Any:
        kind = message[0]
        if kind == "lookup" and len(message) == 3:
            _, api, name = message
            if not isinstance(api, str) or api not in PERIPHERALS or not isinstance(name, str) or not _scalar(name):
                raise WorkerFailed("Isolated Python worker requested an invalid peripheral")
            getattr(self.proxy, api)(name)
            return None
        if kind != "call" or len(message) != 6:
            raise WorkerFailed("Isolated Python worker sent an invalid board request")
        _, api, name, method, args, kwargs = message
        if not (
            isinstance(api, str)
            and isinstance(method, str)
            and isinstance(args, list)
            and isinstance(kwargs, dict)
            and len(args) + len(kwargs) <= 4
            and all(_scalar(value) for value in args)
            and all(len(key) <= 64 and _scalar(value) for key, value in kwargs.items())
        ):
            raise WorkerFailed("Isolated Python worker sent invalid board arguments")

        if name is None and api == "board" and method in BOARD_METHODS:
            if method == "monotonic_ns":
                return self.board.clock.monotonic_ns(*args, **kwargs)
            target = self.proxy
        elif name is None and method in PROPERTIES.get(api, ()):
            target = getattr(self.proxy, api)
        elif isinstance(name, str) and _scalar(name) and method in PERIPHERALS.get(api, ()):
            target = getattr(self.proxy, api)(name)
        else:
            raise WorkerFailed("Isolated Python worker requested a board operation outside its API")

        handler = getattr(target, method)
        if bound := _BOUNDED_ARGUMENTS.get((api, method)):
            param, limit = bound
            amount = inspect.signature(handler).bind(*args, **kwargs).arguments[param]
            if not isinstance(amount, int) or abs(amount) > limit:
                raise ValueError(f"{param} must be an integer with magnitude at most {limit}")
        return handler(*args, **kwargs)

    def _response(self, message: list) -> list:
        fault_count = len(self.board._fired_faults)
        try:
            value = self._dispatch(message)
        except SimulationTimeoutError as exc:
            self.virtual_timeout = True
            return ["error", ["RuntimeError", str(exc), False]]
        except (
            AttributeError,
            IndexError,
            KeyError,
            KeyboardInterrupt,
            OverflowError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            if isinstance(exc, WorkerFailed):
                raise
            board = self.board
            expected_kind = {"runtime_error": RuntimeError, "keyboard_interrupt": KeyboardInterrupt}
            injected = (
                len(board._fired_faults) > fault_count
                and expected_kind.get(board.injected_fault_kind) is type(exc)
                and str(exc) == (board.injected_fault_message or "")
            )
            if isinstance(exc, KeyboardInterrupt) and not injected:
                raise
            return ["error", [type(exc).__name__, str(exc)[:1024], injected]]
        return ["tuple" if isinstance(value, tuple) else "value", value]

    def run(self, sandbox: PythonSandbox, driver: str, code: str, deadline: float) -> None:
        with sandbox.start(["-c", driver], deadline=deadline, output_limit=4 * 1024 * 1024) as worker:
            worker.require_ready()
            worker.send(_encode([code, self.board.scenario.duration_s]))
            for _ in range(_MAX_REQUESTS + 1):
                line = worker.read_line(_MAX_REQUEST_BYTES)
                if line is None:
                    worker.finish()
                    raise WorkerFailed("Isolated controller exited before completing its scenario")
                try:
                    message = json.loads(line)
                except (ValueError, RecursionError) as exc:
                    raise WorkerFailed("Isolated Python worker emitted malformed board traffic") from exc
                if message == ["complete"]:
                    if worker.finish(expect_no_output=True) != 0:
                        raise WorkerFailed("Isolated controller did not exit normally")
                    break
                if not isinstance(message, list) or not message:
                    raise WorkerFailed("Isolated Python worker sent an invalid board message")
                reply = self._response(message)
                if self.virtual_timeout:
                    raise WorkerFailed("Controller exceeded the scenario's virtual time limit")
                worker.send(_encode(reply))
            else:
                raise WorkerFailed("Controller exceeded the per-scenario board request limit")
        if not self.board.injected_fault_fired and self.board.clock.now() + 1e-9 < self.board.scenario.duration_s:
            raise WorkerFailed("Controller exited before reaching the scenario's required duration")
