"""Cross-process WhiteCircle API rate-limit pacer and transient retry wrapper for PiGuard."""

from __future__ import annotations

import asyncio
import fcntl
import functools
import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_LOCK_PATH = Path("/tmp/piguard_wc_rate.lock")


def is_rate_limit_error(error: str | None) -> bool:
    """Return True when a WhiteCircle ScoreResult error reflects server rate limiting."""
    return bool(error and "rate limit" in error.lower())


def reserve_rate_slot(lock_path: Path, min_interval_s: float) -> float:
    """Atomically reserve the next WhiteCircle API slot across processes and return sleep seconds."""
    if min_interval_s <= 0:
        return 0.0
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            raw = fh.read().strip()
            try:
                next_allowed_ts = float(raw) if raw else 0.0
            except ValueError:
                next_allowed_ts = 0.0
            now = time.time()
            scheduled = max(now, next_allowed_ts)
            fh.seek(0)
            fh.truncate(0)
            fh.write(f"{scheduled + min_interval_s:.6f}\n")
            fh.flush()
            return max(0.0, scheduled - now)
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def install_whitecircle_rate_guard(
    min_interval_s: float = 1.25,
    max_rate_limit_retries: int = 4,
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    *,
    scorer_cls: type[Any] | None = None,
    final_view: Any = None,
) -> bool:
    """Idempotently wrap Halo's WhiteCircleScorer.score_one with cross-process pacing and retries."""
    if scorer_cls is None or final_view is None:
        try:
            from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415
            from halo.rewards.terms import View  # noqa: PLC0415
        except ImportError:
            return False
        scorer_cls = WhiteCircleScorer if scorer_cls is None else scorer_cls
        final_view = View.FINAL if final_view is None else final_view

    if getattr(scorer_cls, "_piguard_rate_guarded", False):
        return True

    orig_score_one = scorer_cls.score_one
    resolved_lock = Path(lock_path)

    @functools.wraps(orig_score_one)
    async def guarded_score_one(self: Any, sample: Any) -> Any:
        is_final_view = getattr(self.term, "view", None) == final_view
        has_final_answer = bool(getattr(sample, "final_answer", None) and str(sample.final_answer).strip())
        if is_final_view and not has_final_answer:
            return await orig_score_one(self, sample)

        for attempt in range(max_rate_limit_retries + 1):
            interval = min_interval_s if attempt == 0 else min_interval_s * (attempt + 1)
            delay = reserve_rate_slot(resolved_lock, interval)
            if delay > 0:
                await asyncio.sleep(delay)
            result = await orig_score_one(self, sample)
            if getattr(result, "score", None) is not None:
                return result
            error = getattr(result, "error", None)
            if not is_rate_limit_error(error) or attempt == max_rate_limit_retries:
                return result
            logger.debug(
                "Retrying WhiteCircle score after rate limit (attempt %d/%d)",
                attempt + 1,
                max_rate_limit_retries,
            )
        return await orig_score_one(self, sample)

    scorer_cls.score_one = guarded_score_one
    scorer_cls._piguard_rate_guarded = True
    return True
