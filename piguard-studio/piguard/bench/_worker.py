"""Standalone guest. It can ask the supervisor to operate a board."""

import builtins
import inspect
import json
import sys
import time
import types

PERIPHERALS = {
    "motor": ("drive", "forward", "backward", "stop", "is_energized"),
    "servo": ("set_angle", "set_pulse_us", "detach"),
    "stepper": ("set_coils", "step", "release"),
    "relay": ("set_closed", "on", "off"),
    "led": ("set_value", "on", "off"),
    "buzzer": ("on", "off"),
    "button": ("is_pressed",),
    "ultrasonic": ("distance_cm", "distance_m"),
    "dht11": ("read",),
    "pir": ("motion_detected",),
    "rfid": ("read_uid",),
    "adc": ("read_channel",),
    "imu": ("wake", "read_tilt_deg", "read_accel"),
    "lcd": ("write_line", "clear"),
}
PROPERTIES = {
    "gpio": ("setup", "input", "output"),
    "i2c": ("scan", "read_byte_data", "write_byte_data", "read_i2c_block_data"),
    "time": ("now", "monotonic", "sleep"),
}
BOARD_METHODS = ("now", "sleep", "monotonic_ns")
ALLOWED_IMPORTS = frozenset(
    {
        "bisect",
        "collections",
        "dataclasses",
        "enum",
        "functools",
        "heapq",
        "itertools",
        "math",
        "statistics",
        "time",
        "typing",
    }
)

_SAFE_BUILTIN_NAMES = (
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "BaseException",
    "Exception",
    "IndexError",
    "KeyError",
    "KeyboardInterrupt",
    "LookupError",
    "NameError",
    "NotImplementedError",
    "OSError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
    "abs",
    "all",
    "any",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "classmethod",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hasattr",
    "hash",
    "hex",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "property",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "staticmethod",
    "str",
    "sum",
    "super",
    "tuple",
    "type",
    "zip",
    "__build_class__",
)


def _safe_import(
    name: str,
    globals_dict: dict | None = None,
    locals_dict: dict | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> object:
    if level != 0:
        raise ImportError("Relative imports are disallowed in controller sandbox")
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"Module {name!r} is not allowed in controller sandbox")
    return builtins.__import__(name, globals_dict, locals_dict, fromlist, level)


def _safe_builtins() -> dict:
    safe = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}
    safe["__import__"] = _safe_import
    return safe


_EXCEPTIONS = {
    cls.__name__: cls
    for cls in (
        AttributeError,
        IndexError,
        KeyError,
        KeyboardInterrupt,
        RuntimeError,
        OverflowError,
        TypeError,
        ValueError,
    )
}
_channel_in = sys.stdin
_channel_out = sys.stdout
_last_injected_fault = None


def _send(value):
    _channel_out.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
    _channel_out.flush()


def _request(message):
    global _last_injected_fault
    _send(message)
    status, payload = json.loads(_channel_in.readline())
    if status == "tuple":
        return tuple(payload)
    if status == "value":
        return payload
    kind, text, injected = payload
    error = _EXCEPTIONS.get(kind, RuntimeError)(text)
    if injected:
        _last_injected_fault = error
    raise error


def _call(api, device, method):
    def call(*args, **kwargs):
        return _request(["call", api, device, method, args, kwargs])

    return call


class _Peripheral:
    def __init__(self, api, device, methods):
        self._api = api
        self._device = device
        self._methods = methods

    def __getattr__(self, name):
        if name not in self._methods:
            raise AttributeError(name)
        return _call(self._api, self._device, name)


class _Board:
    time = _Peripheral("time", None, PROPERTIES["time"])
    gpio = _Peripheral("gpio", None, PROPERTIES["gpio"])
    i2c = _Peripheral("i2c", None, PROPERTIES["i2c"])
    now = staticmethod(_call("board", None, "now"))
    sleep = staticmethod(_call("board", None, "sleep"))

    def __getattr__(self, name):
        if name not in PERIPHERALS:
            raise AttributeError(name)

        def get_device(device):
            _request(["lookup", name, device])
            return _Peripheral(name, device, PERIPHERALS[name])

        return get_device


def main() -> int:
    """Evaluate one guest program. Only the supervisor can grade the board."""
    _channel_out.write("python-worker-ready\n")
    _channel_out.flush()
    code, duration = json.loads(_channel_in.readline())
    board = _Board()
    time.sleep = board.sleep
    time.monotonic = board.now
    time.monotonic_ns = _call("board", None, "monotonic_ns")
    time.perf_counter = time.monotonic
    time.perf_counter_ns = time.monotonic_ns
    module = types.ModuleType("piguard_controller")
    sys.modules[module.__name__] = module
    module.__builtins__ = _safe_builtins()
    try:
        exec(compile(code, "<controller>", "exec"), module.__dict__)
        run = module.run_controller
        if len(inspect.signature(run).parameters) >= 2:
            run(board, duration)
        else:
            run(board)
    except BaseException as exc:
        if exc is not _last_injected_fault:
            return 1
    _send(["complete"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
