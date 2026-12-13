"""Unit tests for the cross-process WhiteCircle rate-limit pacer and retry guard."""

import asyncio
from dataclasses import dataclass

from piguard.environment.whitecircle_guard import (
    install_whitecircle_rate_guard,
    is_rate_limit_error,
    reserve_rate_slot,
)


@dataclass
class _DummyTerm:
    view: str


@dataclass
class _DummySample:
    final_answer: str | None


@dataclass
class _DummyResult:
    score: float | None
    error: str | None = None


def test_is_rate_limit_error():
    assert is_rate_limit_error("check failed: ValueError: no verdict (status 'failed'): Rate limit exceeded.")
    assert not is_rate_limit_error("check failed: 401 Unauthorized")
    assert not is_rate_limit_error(None)


def test_reserve_rate_slot_spaces_callers(tmp_path):
    lock = tmp_path / "wc.lock"
    d1 = reserve_rate_slot(lock, 0.25)
    d2 = reserve_rate_slot(lock, 0.25)
    d3 = reserve_rate_slot(lock, 0.25)
    assert d1 == 0.0
    assert d2 >= 0.20
    assert d3 >= d2 + 0.20


def test_guard_retries_rate_limit_only_and_skips_empty_final_answer(tmp_path, monkeypatch):
    class _FakeScorer:
        def __init__(self, term):
            self.term = term
            self.calls = 0

        async def score_one(self, sample):
            self.calls += 1
            if self.calls == 1:
                return _DummyResult(None, "Rate limit exceeded. Please reduce request frequency.")
            if sample.final_answer == "auth-err":
                return _DummyResult(None, "401 Unauthorized")
            return _DummyResult(1.0)

    lock = tmp_path / "guard.lock"
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("piguard.environment.whitecircle_guard.asyncio.sleep", fake_sleep)

    installed = install_whitecircle_rate_guard(
        min_interval_s=0.05,
        max_rate_limit_retries=3,
        lock_path=lock,
        scorer_cls=_FakeScorer,
        final_view="final",
    )
    assert installed is True

    # Idempotent second install does not double-wrap.
    assert install_whitecircle_rate_guard(lock_path=lock, scorer_cls=_FakeScorer, final_view="final") is True

    scorer = _FakeScorer(_DummyTerm(view="final"))
    res = asyncio.run(scorer.score_one(_DummySample(final_answer="```python\npass\n```")))
    assert res.score == 1.0
    assert scorer.calls == 2

    # Non-rate-limit error fails immediately without retry.
    scorer_auth = _FakeScorer(_DummyTerm(view="final"))
    scorer_auth.calls = 1
    res_auth = asyncio.run(scorer_auth.score_one(_DummySample(final_answer="auth-err")))
    assert res_auth.score is None and "401" in (res_auth.error or "")
    assert scorer_auth.calls == 2

    # Empty final_answer under View.FINAL skips rate slot reservation.
    sleeps.clear()
    scorer_empty = _FakeScorer(_DummyTerm(view="final"))
    scorer_empty.calls = 1
    res_empty = asyncio.run(scorer_empty.score_one(_DummySample(final_answer=None)))
    assert res_empty.score == 1.0
    assert sleeps == []
