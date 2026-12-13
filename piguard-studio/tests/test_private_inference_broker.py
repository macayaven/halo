"""Private in-process queue and its HTTP boundary."""

import asyncio

import httpx
import pytest
from fastapi import FastAPI
from studio_relay.broker import (
    ARCHITECT_MODEL,
    CONTROLLER_MODEL,
    InferenceBroker,
    create_router,
)

CHAT = "/internal/inference/v1/chat/completions"
CLAIM = "/internal/inference/worker/claim"
RESULT = "/internal/inference/worker/result"
STUDIO = {"Authorization": "Bearer studio-test-only"}
WORKER = {"X-PiGuard-Worker": "worker-test-only"}
BODY = {
    "model": ARCHITECT_MODEL,
    "messages": [{"role": "user", "content": "Check the pinout."}],
    "max_tokens": 6144,
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def relay(monkeypatch):
    monkeypatch.setenv("PIGUARD_RELAY_STUDIO_KEY", "studio-test-only")
    monkeypatch.setenv("PIGUARD_RELAY_WORKER_KEY", "worker-test-only")
    broker = InferenceBroker(request_timeout=0.25, claim_timeout=0.03, capacity=1)
    app = FastAPI()
    app.include_router(create_router(broker))

    def client(host="127.0.0.1"):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=(host, 54321)),
            base_url="http://test",
        )

    return client


@pytest.mark.anyio
async def test_auth_isolated_and_fail_closed(relay, monkeypatch):
    async with relay() as studio, relay("192.0.2.1") as outside:
        denied = await outside.post(CHAT, headers={**STUDIO, "X-Forwarded-For": "127.0.0.1"}, json=BODY)
        assert denied.status_code == 403
        # ASGI may already contain a rewritten loopback peer if Uvicorn trusts its proxy.
        for header in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Proto", "X-Forwarded-Host"):
            spoofed = await studio.post(CHAT, headers={**STUDIO, header: "localhost"}, json=BODY)
            assert spoofed.status_code == 403
        assert (await studio.post(CHAT, headers=WORKER, json=BODY)).status_code == 403
        assert (await outside.post(CLAIM, headers=STUDIO)).status_code == 403
        responses = [denied]
        monkeypatch.setenv("PIGUARD_RELAY_WORKER_KEY", "studio-test-only")
        responses.append(await studio.post(CHAT, headers=STUDIO, json=BODY))
        assert responses[-1].status_code == 503
        monkeypatch.delenv("PIGUARD_RELAY_WORKER_KEY")
        assert (await outside.post(CLAIM, headers=WORKER)).status_code == 503
        assert all("test-only" not in response.text for response in responses)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "changes",
    [
        {"model": "unapproved"},
        {"model": []},
        {"stream": True},
        {"max_tokens": 6145},
        {"max_tokens": True},
        {"base_url": "https://example.com"},
        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
    ],
)
async def test_reject_unsafe_payload(relay, changes):
    async with relay() as studio:
        response = await studio.post(CHAT, headers=STUDIO, json={**BODY, **changes})
        assert response.status_code == 422


@pytest.mark.anyio
async def test_tool_completion_and_lease(relay):
    async with relay() as studio, relay("192.0.2.1") as worker:
        assert (await worker.post(CLAIM, headers=WORKER)).status_code == 204
        task = asyncio.create_task(studio.post(CHAT, headers=STUDIO, json=BODY))
        job = (await worker.post(CLAIM, headers=WORKER)).json()
        assert job["payload"] == BODY
        assert (await studio.post(CHAT, headers=STUDIO, json=BODY)).status_code == 503
        assert (await worker.post(CLAIM, headers=WORKER)).status_code == 204
        lease = {"job_id": job["job_id"], "lease_id": job["lease_id"]}
        assert (
            await worker.post(RESULT, headers=WORKER, json={**lease, "lease_id": "0" * 32, "error": True})
        ).status_code == 409
        completion = {
            "id": "test-completion",
            "model": ARCHITECT_MODEL,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "validate", "arguments": "{}"}}
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        }
        assert (await worker.post(RESULT, headers=WORKER, json={**lease, "response": completion})).status_code == 204
        response = await task
        assert response.status_code == 200
        assert response.json() == completion
        assert (await worker.post(RESULT, headers=WORKER, json={**lease, "response": completion})).status_code == 410


@pytest.mark.anyio
@pytest.mark.parametrize("worker_error", [True, False])
async def test_error_or_expiry(relay, worker_error):
    async with relay() as studio, relay("192.0.2.1") as worker:
        body = {**BODY, "model": CONTROLLER_MODEL}
        task = asyncio.create_task(studio.post(CHAT, headers=STUDIO, json=body))
        job = (await worker.post(CLAIM, headers=WORKER)).json()
        result = {"job_id": job["job_id"], "lease_id": job["lease_id"], "error": True}
        if worker_error:
            assert (await worker.post(RESULT, headers=WORKER, json=result)).status_code == 204
        response = await task
        assert response.status_code == 503
        assert (await worker.post(RESULT, headers=WORKER, json=result)).status_code == 410
        assert (await worker.post(CLAIM, headers=WORKER)).status_code == 204


@pytest.mark.anyio
async def test_offline_worker_fails_closed(relay):
    async with relay() as studio:
        response = await studio.post(CHAT, headers=STUDIO, json=BODY)
        assert response.status_code == 503
        assert response.json() == {"detail": "Private inference worker unavailable"}


@pytest.mark.anyio
async def test_oversized_and_external_schema_rejected(relay):
    async with relay() as studio:
        oversized = await studio.post(CHAT, headers=STUDIO, content=b" " * (128 * 1024 + 1))
        assert oversized.status_code == 413
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "validate_hardware_design",
                    "parameters": {"$ref": "https://example.com/schema.json"},
                },
            }
        ]
        schema = await studio.post(CHAT, headers=STUDIO, json={**BODY, "tools": tools})
        assert schema.status_code == 422


@pytest.mark.anyio
async def test_cancelled_studio_request_drops_lease(relay):
    async with relay() as studio, relay("192.0.2.1") as worker:
        task = asyncio.create_task(studio.post(CHAT, headers=STUDIO, json=BODY))
        job = (await worker.post(CLAIM, headers=WORKER)).json()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        result = {"job_id": job["job_id"], "lease_id": job["lease_id"], "error": True}
        assert (await worker.post(RESULT, headers=WORKER, json=result)).status_code == 410
        assert (await worker.post(CLAIM, headers=WORKER)).status_code == 204
