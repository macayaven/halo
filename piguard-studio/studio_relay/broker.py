"""Bounded in-process broker for Studio's outbound-polling workstation worker."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import secrets
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response

ARCHITECT_MODEL = "macayaven/piguard-architect-clean-v2"
CONTROLLER_MODEL = "macayaven/piguard-controller-clean-v2"
_MODELS = (ARCHITECT_MODEL, CONTROLLER_MODEL)
_MAX_REQUEST_BYTES = 128 * 1024
_MAX_RESULT_BYTES = 257 * 1024
_ROLES = ("system", "developer", "user", "assistant", "tool", "function")
_ID = re.compile(r"[0-9a-f]{32}")
_UNAVAILABLE = "Private inference worker unavailable"


def _invalid() -> HTTPException:
    return HTTPException(422, "Invalid private inference payload")


def _header_matches(request: Request, name: str, expected: str) -> bool:
    values = request.headers.getlist(name)
    return len(values) == 1 and secrets.compare_digest(values[0].encode("latin-1"), expected.encode())


def _authenticate(request: Request, *, studio: bool) -> None:
    studio_key = os.getenv("PIGUARD_RELAY_STUDIO_KEY", "")
    worker_key = os.getenv("PIGUARD_RELAY_WORKER_KEY", "")
    if not studio_key.strip() or not worker_key.strip() or studio_key == worker_key:
        raise HTTPException(503, _UNAVAILABLE)
    if studio:
        try:
            loopback = request.client is not None and ipaddress.ip_address(request.client.host).is_loopback
        except ValueError:
            loopback = False
        forwarded = any(name == "forwarded" or name.startswith("x-forwarded-") for name in request.headers)
        authorized = loopback and not forwarded and _header_matches(request, "Authorization", f"Bearer {studio_key}")
    else:
        authorized = _header_matches(request, "X-PiGuard-Worker", worker_key)
    if not authorized:
        raise HTTPException(403, "Private inference access denied")


def _reject_json_constant(_: str) -> None:
    raise ValueError("Non-finite JSON number")


async def _read_json(request: Request, limit: int) -> dict[str, Any]:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "Private inference payload too large")
        body.extend(chunk)
    try:
        payload = json.loads(body, parse_constant=_reject_json_constant)
        # Reject unpaired Unicode surrogates and numeric overflow such as 1e999.
        json.dumps(payload, allow_nan=False, ensure_ascii=False).encode()
    except (ValueError, RecursionError):
        raise _invalid() from None
    if not isinstance(payload, dict):
        raise _invalid()
    return payload


def _text(value: object, limit: int) -> bool:
    return isinstance(value, str) and len(value) <= limit


def _function_call(value: object) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"name", "arguments"}
        and _text(value["name"], 128)
        and _text(value["arguments"], 64_000)
    )


def _tool_calls(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) <= 16
        and all(
            isinstance(call, dict)
            and set(call) <= {"id", "type", "function", "index"}
            and call.get("type") == "function"
            and _text(call.get("id"), 256)
            and _function_call(call.get("function"))
            and ("index" not in call or type(call["index"]) is int)
            for call in value
        )
    )


def _message(value: object, *, response: bool = False) -> bool:
    if not isinstance(value, dict) or value.get("role") not in _ROLES:
        return False
    allowed = {"role", "content", "name", "tool_call_id", "tool_calls", "function_call"}
    if response:
        allowed |= {"reasoning_content", "reasoning", "refusal"}
    return (
        set(value) <= allowed
        and (value.get("content") is None or _text(value["content"], 128_000))
        and all(field not in value or _text(value[field], 256) for field in ("name", "tool_call_id"))
        and ("tool_calls" not in value or value["tool_calls"] is None or _tool_calls(value["tool_calls"]))
        and ("function_call" not in value or value["function_call"] is None or _function_call(value["function_call"]))
        and all(
            value.get(field) is None or _text(value[field], 128_000)
            for field in ("reasoning_content", "reasoning", "refusal")
        )
    )


def _function_schema(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"type", "function"} or value["type"] != "function":
        return False
    function = value["function"]
    if not isinstance(function, dict) or not set(function) <= {"name", "description", "parameters", "strict"}:
        return False
    if not _text(function.get("name"), 128) or not _text(function.get("description", ""), 16_000):
        return False
    if "strict" in function and type(function["strict"]) is not bool:
        return False
    parameters = function.get("parameters", {})
    if not isinstance(parameters, dict):
        return False
    # Tool schemas are data. Only local references are allowed during backend grammar conversion.
    pending = [parameters]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            for key, child in node.items():
                if key in {"$ref", "$dynamicRef", "$recursiveRef", "$id", "$schema"} and (
                    not isinstance(child, str) or not child.startswith("#")
                ):
                    return False
                pending.append(child)
        elif isinstance(node, list):
            pending.extend(node)
    return True


def _validate_chat(payload: dict[str, Any]) -> None:
    allowed = {"model", "messages", "max_tokens", "temperature", "tools", "tool_choice", "reasoning_effort", "stream"}
    tokens = payload.get("max_tokens")
    messages = payload.get("messages")
    temperature = payload.get("temperature", 1)
    tools = payload.get("tools", [])
    if (
        set(payload) - allowed
        or payload.get("model") not in _MODELS
        or type(tokens) is not int
        or not 1 <= tokens <= 6144
        or not isinstance(messages, list)
        or not 1 <= len(messages) <= 64
        or not all(_message(message) for message in messages)
        or type(temperature) not in (int, float)
        or not 0 <= temperature <= 2
        or payload.get("stream", False) is not False
        or payload.get("reasoning_effort", "medium") not in ("low", "medium", "high")
        or payload.get("tool_choice", "auto") not in ("none", "auto", "required")
        or not isinstance(tools, list)
        or len(tools) > 16
        or not all(_function_schema(tool) for tool in tools)
    ):
        raise _invalid()
    # The worker applies this cap to the compact ASCII-escaped form on its own boundary.
    if len(json.dumps(payload, separators=(",", ":"), ensure_ascii=True)) > _MAX_REQUEST_BYTES:
        raise HTTPException(413, "Private inference payload too large")


def _validate_result(payload: dict[str, Any]) -> tuple[str, str, dict[str, Any] | None]:
    fields = set(payload)
    job_id = payload.get("job_id")
    lease_id = payload.get("lease_id")
    if not all(isinstance(value, str) and _ID.fullmatch(value) for value in (job_id, lease_id)):
        raise _invalid()
    if fields == {"job_id", "lease_id", "error"} and payload["error"] is True:
        return job_id, lease_id, None
    if fields != {"job_id", "lease_id", "response"}:
        raise _invalid()
    completion = payload["response"]
    if not isinstance(completion, dict) or completion.get("model") not in _MODELS:
        raise _invalid()
    choices = completion.get("choices")
    usage = completion.get("usage", {})
    if (
        set(completion) - {"id", "model", "object", "created", "choices", "usage", "system_fingerprint"}
        or completion.get("object", "chat.completion") != "chat.completion"
        or not _text(completion.get("id", ""), 256)
        or not _text(completion.get("system_fingerprint", "") or "", 256)
        or type(completion.get("created", 0)) is not int
        or not isinstance(usage, dict)
        or any(type(count) is not int or count < 0 for count in usage.values())
        or not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or set(choices[0]) - {"index", "finish_reason", "message"}
        or type(choices[0].get("index", 0)) is not int
        or choices[0].get("finish_reason") not in (None, "stop", "length", "tool_calls", "content_filter")
        or not _message(choices[0].get("message"), response=True)
        or choices[0]["message"]["role"] != "assistant"
    ):
        raise _invalid()
    return job_id, lease_id, completion


@dataclass
class _Job:
    payload: dict[str, Any]
    deadline: float
    completion: asyncio.Future
    lease_id: str | None = None


class InferenceBroker:
    """Single process, single concurrent generation, and no retry of a claimed job."""

    def __init__(
        self,
        *,
        request_timeout: float = 200,
        claim_timeout: float = 10,
        capacity: int = 4,
        startup_grace: float = 20,
        worker_idle_timeout: float = 30,
    ) -> None:
        self.request_timeout = request_timeout
        self.claim_timeout = claim_timeout
        self.capacity = capacity
        self.startup_grace = startup_grace
        self.worker_idle_timeout = worker_idle_timeout
        self.condition = asyncio.Condition()
        self.jobs: dict[str, _Job] = {}
        self.started_at: float | None = None
        self.worker_seen_at: float | None = None
        self.worker_started = asyncio.Event()
        self.claim_waiting = False

    async def submit(self, payload: dict[str, Any], request: Request) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        job_id = secrets.token_hex(16)
        async with self.condition:
            now = loop.time()
            if self.started_at is None:
                self.started_at = now
            leased = any(job.lease_id and job.deadline > now for job in self.jobs.values())
            available = (
                now - self.worker_seen_at <= self.worker_idle_timeout
                if self.worker_seen_at is not None
                else now - self.started_at <= self.startup_grace
            )
            if len(self.jobs) >= self.capacity or not (leased or available):
                raise HTTPException(503, _UNAVAILABLE)
            startup_only = self.worker_seen_at is None
            job = _Job(payload, now + self.request_timeout, loop.create_future())
            self.jobs[job_id] = job
            self.condition.notify_all()

        async def watch_disconnect() -> None:
            while (await request.receive())["type"] != "http.disconnect":
                continue

        disconnect = asyncio.create_task(watch_disconnect())
        started = asyncio.create_task(self.worker_started.wait()) if startup_only else None
        try:
            if started is not None:
                # A worker's first poll can arrive after Studio's first inference request.
                startup_deadline = min(job.deadline, self.started_at + self.startup_grace)
                done, _ = await asyncio.wait(
                    (started, disconnect),
                    timeout=max(0, startup_deadline - loop.time()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if started not in done or disconnect in done:
                    raise HTTPException(503, _UNAVAILABLE)
            done, _ = await asyncio.wait(
                (job.completion, disconnect),
                timeout=max(0, job.deadline - loop.time()),
                return_when=asyncio.FIRST_COMPLETED,
            )
            completion = job.completion.result() if job.completion in done else None
            if completion is None:
                raise HTTPException(503, _UNAVAILABLE)
            return completion
        finally:
            if started is not None:
                started.cancel()
            disconnect.cancel()
            job.completion.cancel()
            async with self.condition:
                self.jobs.pop(job_id, None)
                self.condition.notify_all()

    async def claim(self) -> dict[str, Any] | None:
        loop = asyncio.get_running_loop()
        async with self.condition:
            self.worker_seen_at = loop.time()
            self.worker_started.set()
            self.condition.notify_all()
            if self.claim_waiting:
                return None
            self.claim_waiting = True
            try:

                def claimable() -> bool:
                    now = loop.time()
                    active = [job for job in self.jobs.values() if job.deadline > now]
                    return bool(active) and all(job.lease_id is None for job in active)

                try:
                    await asyncio.wait_for(self.condition.wait_for(claimable), self.claim_timeout)
                except TimeoutError:
                    return None
                for job_id, job in self.jobs.items():
                    if job.deadline > loop.time():
                        job.lease_id = secrets.token_hex(16)
                        return {"job_id": job_id, "lease_id": job.lease_id, "payload": job.payload}
                return None
            finally:
                self.claim_waiting = False

    async def finish(self, job_id: str, lease_id: str, completion: dict[str, Any] | None) -> None:
        async with self.condition:
            job = self.jobs.get(job_id)
            if job is None or job.deadline <= asyncio.get_running_loop().time() or job.completion.done():
                raise HTTPException(410, "Private inference lease expired")
            if job.lease_id != lease_id:
                raise HTTPException(409, "Private inference lease mismatch")
            if completion is not None and completion["model"] != job.payload["model"]:
                raise _invalid()
            self.worker_seen_at = asyncio.get_running_loop().time()
            job.completion.set_result(completion)


def create_router(broker: InferenceBroker | None = None) -> APIRouter:
    broker = InferenceBroker() if broker is None else broker
    router = APIRouter(prefix="/internal/inference", include_in_schema=False)

    @router.post("/v1/chat/completions")
    async def chat(request: Request):
        _authenticate(request, studio=True)
        payload = await _read_json(request, _MAX_REQUEST_BYTES)
        _validate_chat(payload)
        return await broker.submit(payload, request)

    @router.post("/worker/claim")
    async def claim(request: Request):
        _authenticate(request, studio=False)
        job = await broker.claim()
        return Response(status_code=204) if job is None else job

    @router.post("/worker/result")
    async def result(request: Request):
        _authenticate(request, studio=False)
        result = _validate_result(await _read_json(request, _MAX_RESULT_BYTES))
        await broker.finish(*result)
        return Response(status_code=204)

    return router
