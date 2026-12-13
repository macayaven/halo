"""Deterministic virtual monotonic clock for VirtualPiBench."""

import math
from bisect import bisect_right, insort
from collections.abc import Callable

_NS_PER_S = 1_000_000_000


class SimulationTimeoutError(RuntimeError):
    """Raised when virtual simulation time exceeds the configured ceiling."""


class VirtualClock:
    """Nanosecond-precision monotonic virtual clock driving deterministic tick hooks."""

    def __init__(
        self,
        max_sim_time_s: float = 30.0,
        tick_step_s: float = 0.005,
        max_single_sleep_s: float | None = None,
        on_blocking_sleep: Callable[[float, float], None] | None = None,
    ) -> None:
        """Initialize the virtual clock with step resolution and timeout bounds."""
        if not math.isfinite(max_sim_time_s) or max_sim_time_s <= 0:
            raise ValueError(f"max_sim_time_s must be positive and finite, got {max_sim_time_s!r}")
        if not math.isfinite(tick_step_s) or tick_step_s <= 0:
            raise ValueError(f"tick_step_s must be positive and finite, got {tick_step_s!r}")
        self._now_ns = 0
        self._max_sim_time_ns = round(max_sim_time_s * _NS_PER_S)
        self._tick_step_ns = max(1, round(tick_step_s * _NS_PER_S))
        self._max_single_sleep_s = max_single_sleep_s
        self._on_blocking_sleep = on_blocking_sleep
        self._tick_hooks: list[Callable[[float], None]] = []
        self._scheduled_ns: list[int] = []
        self._scheduled_set: set[int] = set()
        self.sleep_calls = 0
        self.max_sleep_s = 0.0
        self.tick_count = 0

    def now(self) -> float:
        """Return current simulation time in seconds."""
        return self._now_ns / _NS_PER_S

    def monotonic(self) -> float:
        """Return monotonic simulation time in seconds."""
        return self._now_ns / _NS_PER_S

    def monotonic_ns(self) -> int:
        """Return monotonic simulation time in integer nanoseconds."""
        return self._now_ns

    def register_tick_hook(self, hook: Callable[[float], None]) -> None:
        """Register a callback invoked at the end of every simulation micro-step."""
        self._tick_hooks.append(hook)

    def schedule_time(self, time_s: float) -> None:
        """Ensure micro-stepping lands exactly on ``time_s`` when crossed."""
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError(f"scheduled time must be non-negative and finite, got {time_s!r}")
        time_ns = round(time_s * _NS_PER_S)
        if time_ns not in self._scheduled_set:
            self._scheduled_set.add(time_ns)
            insort(self._scheduled_ns, time_ns)

    def _next_scheduled_between(self, start_ns: int, limit_ns: int) -> int | None:
        idx = bisect_right(self._scheduled_ns, start_ns)
        if idx < len(self._scheduled_ns) and self._scheduled_ns[idx] < limit_ns:
            return self._scheduled_ns[idx]
        return None

    def sleep(self, seconds: float) -> None:
        """Advance virtual time by ``seconds`` while executing scheduled micro-steps."""
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
            raise TypeError(f"sleep duration must be numeric, got {type(seconds).__name__}")
        seconds_f = float(seconds)
        if not math.isfinite(seconds_f) or seconds_f < 0:
            raise ValueError(f"sleep duration must be non-negative and finite, got {seconds!r}")
        self.sleep_calls += 1
        if seconds_f > self.max_sleep_s:
            self.max_sleep_s = seconds_f
        if (
            self._max_single_sleep_s is not None
            and seconds_f > self._max_single_sleep_s
            and self._on_blocking_sleep is not None
        ):
            self._on_blocking_sleep(self.now(), seconds_f)
        delta_ns = round(seconds_f * _NS_PER_S)
        if seconds_f > 0.0 and delta_ns == 0:
            delta_ns = 1
        target_ns = self._now_ns + delta_ns
        while self._now_ns < target_ns:
            next_ns = min(target_ns, self._now_ns + self._tick_step_ns)
            scheduled = self._next_scheduled_between(self._now_ns, next_ns)
            if scheduled is not None:
                next_ns = scheduled
            self._now_ns = next_ns
            self.tick_count += 1
            if self._now_ns > self._max_sim_time_ns:
                raise SimulationTimeoutError(
                    f"virtual simulation exceeded max_sim_time_s ({self._max_sim_time_ns / _NS_PER_S:.3f}s)"
                )
            now_s = self._now_ns / _NS_PER_S
            for hook in self._tick_hooks:
                hook(now_s)

    def advance_to(self, target_s: float) -> None:
        """Advance virtual time to ``target_s`` if it is in the future."""
        if not math.isfinite(target_s):
            raise ValueError(f"target_s must be finite, got {target_s!r}")
        target_ns = round(target_s * _NS_PER_S)
        if target_ns > self._now_ns:
            self.sleep((target_ns - self._now_ns) / _NS_PER_S)
