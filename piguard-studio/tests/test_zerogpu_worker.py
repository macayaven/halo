"""Unit tests for Studio's outbound ZeroGPU relay worker (zero network or GPU)."""

import io
import json

import pytest
from piguard import zerogpu_client
from studio_relay.zerogpu_worker import ARCHITECT_MODEL, CLAIM_PATH, CONTROLLER_MODEL, RESULT_PATH, ZeroGPURelayWorker

STUDIO_ORIGIN = "https://macayaven-piguard-studio.hf.space"
WORKER_KEY = "worker-secret-key"
ZEROGPU_TOKEN = "hf_fixtureClassicReadToken"
SPACE_TICKET = "hf_fixtureSpaceTicket"
JOB_ID = "a" * 32
LEASE_ID = "b" * 32


class FakeHTTPResponse(io.BytesIO):
    def __init__(self, status: int, payload: bytes = b""):
        super().__init__(payload)
        self.status = status


def _env(with_ticket: bool = True):
    env = {
        "PIGUARD_RELAY_WORKER_KEY": WORKER_KEY,
        "PIGUARD_ZEROGPU_TOKEN": ZEROGPU_TOKEN,
    }
    if with_ticket:
        env["PIGUARD_SPACE_READ_TOKEN"] = SPACE_TICKET
    return env


@pytest.mark.parametrize(
    "model,expected_space",
    [
        (ARCHITECT_MODEL, "macayaven/piguard-architect-pro-review"),
        (CONTROLLER_MODEL, "macayaven/piguard-controller-pro-review"),
    ],
)
def test_worker_routes_claims_to_matching_zerogpu_space_and_posts_result(monkeypatch, model, expected_space):
    requests = []
    claim_body = json.dumps(
        {
            "job_id": JOB_ID,
            "lease_id": LEASE_ID,
            "payload": {"model": model, "messages": [{"role": "user", "content": "Design LED"}]},
        }
    ).encode()
    completion = {
        "model": model,
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
    }

    class Opener:
        def open(self, req, timeout=0):
            requests.append((req.full_url, dict(req.header_items()), json.loads(req.data.decode()), timeout))
            if req.full_url.endswith(CLAIM_PATH):
                return FakeHTTPResponse(200, claim_body)
            assert req.full_url.endswith(RESULT_PATH)
            return FakeHTTPResponse(204)

    dispatched = []

    def fake_complete_chat(space_id, token, body, timeout_s=185):
        dispatched.append((space_id, token, body["model"], timeout_s))
        return completion

    monkeypatch.setattr(zerogpu_client, "complete_chat", fake_complete_chat)
    worker = ZeroGPURelayWorker(STUDIO_ORIGIN, _env(with_ticket=True), opener=Opener())
    assert worker.step() == "completed"
    assert dispatched == [(expected_space, ZEROGPU_TOKEN, model, 185)]
    assert len(requests) == 2
    claim_url, claim_hdrs, _, _ = requests[0]
    result_url, result_hdrs, result_payload, _ = requests[1]
    assert claim_url == STUDIO_ORIGIN + CLAIM_PATH
    assert result_url == STUDIO_ORIGIN + RESULT_PATH
    assert claim_hdrs["X-piguard-worker"] == WORKER_KEY
    assert claim_hdrs["X-hf-authorization"] == f"Bearer {SPACE_TICKET}"
    assert result_hdrs["X-piguard-worker"] == WORKER_KEY
    assert result_payload == {"job_id": JOB_ID, "lease_id": LEASE_ID, "response": completion}


def test_worker_returns_idle_on_204():
    class Opener:
        def open(self, req, timeout=0):
            return FakeHTTPResponse(204)

    worker = ZeroGPURelayWorker(STUDIO_ORIGIN, _env(with_ticket=False), opener=Opener())
    assert "X-HF-Authorization" not in worker.headers
    assert worker.step() == "idle"


def test_worker_rejects_unknown_model_without_calling_zerogpu(monkeypatch):
    posted = []

    class Opener:
        def open(self, req, timeout=0):
            if req.full_url.endswith(CLAIM_PATH):
                return FakeHTTPResponse(
                    200,
                    json.dumps(
                        {
                            "job_id": JOB_ID,
                            "lease_id": LEASE_ID,
                            "payload": {"model": "untrusted/model", "messages": []},
                        }
                    ).encode(),
                )
            posted.append(json.loads(req.data.decode()))
            return FakeHTTPResponse(204)

    monkeypatch.setattr(zerogpu_client, "complete_chat", lambda *_args, **_kwargs: pytest.fail("should not dispatch"))
    worker = ZeroGPURelayWorker(STUDIO_ORIGIN, _env(), opener=Opener())
    assert worker.step() == "inference failed"
    assert posted == [{"job_id": JOB_ID, "lease_id": LEASE_ID, "error": True}]


@pytest.mark.parametrize(
    "exc_cls",
    [zerogpu_client.ZeroGPUQuotaError, zerogpu_client.ZeroGPURateLimitError],
)
def test_worker_handles_zerogpu_errors_without_leaking_secrets(monkeypatch, capsys, exc_cls):
    posted = []

    class Opener:
        def open(self, req, timeout=0):
            if req.full_url.endswith(CLAIM_PATH):
                return FakeHTTPResponse(
                    200,
                    json.dumps(
                        {"job_id": JOB_ID, "lease_id": LEASE_ID, "payload": {"model": ARCHITECT_MODEL, "messages": []}}
                    ).encode(),
                )
            posted.append(json.loads(req.data.decode()))
            return FakeHTTPResponse(204)

    def boom(*_args, **_kwargs):
        raise exc_cls(f"secret={ZEROGPU_TOKEN}")

    monkeypatch.setattr(zerogpu_client, "complete_chat", boom)
    worker = ZeroGPURelayWorker(STUDIO_ORIGIN, _env(), opener=Opener())
    assert worker.step() == "inference failed"
    assert posted == [{"job_id": JOB_ID, "lease_id": LEASE_ID, "error": True}]
    err = capsys.readouterr().err
    assert exc_cls.__name__ in err
    assert ZEROGPU_TOKEN not in err
    assert WORKER_KEY not in err
    assert SPACE_TICKET not in err


def test_worker_rejects_space_ticket_on_non_hf_origin():
    with pytest.raises(ValueError, match="Hugging Face Space"):
        ZeroGPURelayWorker("https://studio.example.com", _env(with_ticket=True))
    worker = ZeroGPURelayWorker("https://studio.example.com", _env(with_ticket=False))
    assert worker.origin == "https://studio.example.com"
