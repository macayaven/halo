"""Authenticate and lease Studio-owned scenario jobs to a bounded independent worker."""

from __future__ import annotations

import os
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from piguard.bench.runner import BenchResult, check_code_integrity
from piguard.bench.scenario import Scenario
from starlette.concurrency import run_in_threadpool

from studio_relay.grading_contract import (
    MAX_OUTPUT_BYTES,
    OPAQUE_ID,
    PREFIX,
    PROTOCOL,
    WORKER_HEADER,
    WORKER_SECRET_ENV,
    decode,
    project_job,
    read_completed,
    unavailable,
    valid_credential,
)


@dataclass
class _Job:
    payload: dict[str, Any]
    scenarios: list[Scenario]
    deadline: float
    lease_id: str | None = None
    outcome: BenchResult | None = None


class GradingBroker:
    """One trusted grading lease at a time, with a small queue and no implicit retry."""

    def __init__(
        self,
        *,
        claim_wait_s: float = 4,
        job_timeout_s: float = 25,
        worker_idle_s: float = 12,
        capacity: int = 3,
    ):
        self.claim_wait_s = claim_wait_s
        self.job_timeout_s = job_timeout_s
        self.worker_idle_s = worker_idle_s
        self.capacity = capacity
        self._condition = threading.Condition()
        self._waiting = False
        self._seen_at: float | None = None
        self._jobs: dict[str, _Job] = {}

    def grade(self, code: str, scenarios: list[Scenario]) -> BenchResult:
        errors = check_code_integrity(code)
        if errors:
            return BenchResult(0.0, 0.0, 0.0, False, False, integrity_errors=errors, error="; ".join(errors))
        try:
            payload = project_job(code, scenarios)
        except (ValueError, RecursionError):
            return unavailable()
        handle = secrets.token_hex(16)
        with self._condition:
            now = time.monotonic()
            if len(self._jobs) >= self.capacity or self._seen_at is None or now - self._seen_at >= self.worker_idle_s:
                return unavailable()
            job = _Job(payload, list(scenarios), now + self.job_timeout_s)
            self._jobs[handle] = job
            self._condition.notify_all()
            try:
                self._condition.wait_for(lambda: job.outcome is not None, max(0.0, job.deadline - time.monotonic()))
                return job.outcome if job.outcome is not None else unavailable()
            finally:
                self._jobs.pop(handle, None)
                self._condition.notify_all()

    def claim(self) -> dict[str, Any] | None:
        with self._condition:
            if self._waiting:
                return None
            self._waiting = True
            self._seen_at = time.monotonic()
            try:

                def claimable() -> bool:
                    active = [job for job in self._jobs.values() if job.deadline > time.monotonic()]
                    return bool(active) and all(job.lease_id is None for job in active)

                if not self._condition.wait_for(claimable, self.claim_wait_s):
                    return None
                for handle, job in self._jobs.items():
                    if job.deadline > time.monotonic():
                        job.lease_id = secrets.token_hex(16)
                        return {"job_id": handle, "lease_id": job.lease_id, "payload": job.payload}
                return None
            finally:
                self._seen_at = time.monotonic()
                self._waiting = False

    def finish(self, result: dict[str, Any]) -> None:
        if (
            set(result)
            not in (
                {"job_id", "lease_id", "protocol", "input_digest", "scenarios"},
                {"job_id", "lease_id", "protocol", "input_digest", "unavailable"},
            )
            or result["protocol"] != PROTOCOL
            or not all(
                isinstance(result[key], str) and OPAQUE_ID.fullmatch(result[key]) for key in ("job_id", "lease_id")
            )
        ):
            raise HTTPException(422, "Invalid grading result.")
        with self._condition:
            job = self._jobs.get(result["job_id"])
            if job is None or job.deadline <= time.monotonic() or job.outcome is not None:
                raise HTTPException(410, "Grading lease expired.")
            if job.lease_id is None or not secrets.compare_digest(job.lease_id, result["lease_id"]):
                raise HTTPException(409, "Grading lease mismatch.")
            if job.payload["input_digest"] != result["input_digest"]:
                raise HTTPException(422, "Grading inputs changed.")
            try:
                if "scenarios" in result:
                    outcome = read_completed(job.scenarios, result["scenarios"])
                elif result["unavailable"] is True:
                    outcome = unavailable()
                else:
                    raise ValueError("Invalid grading result")
            except (TypeError, ValueError, OverflowError):
                raise HTTPException(422, "Invalid grading result.") from None
            now = time.monotonic()
            if now >= job.deadline:
                raise HTTPException(410, "Grading lease expired.")
            job.outcome = outcome
            self._seen_at = now
            self._condition.notify_all()


GRADING_BROKER = GradingBroker()


def use_independent_worker() -> bool:
    return bool(os.environ.get(WORKER_SECRET_ENV, "").strip())


def _worker_secret() -> str | None:
    value = os.environ.get(WORKER_SECRET_ENV)
    if valid_credential(value) and value != os.environ.get("PIGUARD_RELAY_WORKER_KEY"):
        return value
    return None


def evaluate_independently(code: str, scenarios: list[Scenario]) -> BenchResult:
    return GRADING_BROKER.grade(code, scenarios) if _worker_secret() else unavailable()


def _authenticate(request: Request) -> None:
    expected = _worker_secret()
    if expected is None:
        raise HTTPException(503, "Independent grading worker is unavailable.")
    credentials = request.headers.getlist(WORKER_HEADER)
    if len(credentials) != 1 or not secrets.compare_digest(credentials[0].encode("latin-1"), expected.encode()):
        raise HTTPException(403, "Independent grading worker access denied.")


async def _read(request: Request, limit: int) -> dict[str, Any]:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "Grading envelope exceeds the size limit.")
        data.extend(chunk)
    try:
        return decode(data)
    except (TypeError, ValueError, RecursionError):
        raise HTTPException(422, "Invalid grading envelope.") from None


def create_router() -> APIRouter:
    router = APIRouter(prefix=PREFIX, include_in_schema=False)

    @router.post("/claim")
    async def claim(request: Request):
        _authenticate(request)
        if await _read(request, 32):
            raise HTTPException(422, "The grading claim contains unexpected fields.")
        job = await run_in_threadpool(GRADING_BROKER.claim)
        headers = {"Cache-Control": "no-store"}
        if job is None:
            return Response(status_code=204, headers=headers)
        return JSONResponse(job, headers=headers)

    @router.post("/result")
    async def finish(request: Request):
        _authenticate(request)
        result = await _read(request, MAX_OUTPUT_BYTES)
        await run_in_threadpool(GRADING_BROKER.finish, result)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    return router
