"""Private Gradio transport fixtures with no network or GPU execution."""

import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import pytest
from piguard import zerogpu_client

ARCHITECT = "macayaven/piguard-architect-pro-review"
CONTROLLER = "macayaven/piguard-controller-pro-review"
ARCHITECT_HOST = "macayaven-piguard-architect-pro-review.hf.space"
CONTROLLER_HOST = "macayaven-piguard-controller-pro-review.hf.space"
TOKEN = "fixture-token"
EVENT_ID = "c0" * 16
QUOTA_PATH = "/api/spaces/zero-gpu/quota"
CHAT_PATH = "/gradio_api/call/chat"
BODY = {"model": "fixture-specialist", "messages": [{"role": "user", "content": "Check a status LED."}]}
QUOTA = {"base": 2400, "current": 2400, "overquotaUsed": 0, "resetsAt": None}
REPLY = {"model": "fixture-specialist", "choices": [{"message": {"content": "Ready."}}]}
MODELS = {"object": "list", "data": [{"id": "fixture-specialist"}]}


@pytest.fixture
def client():
    return zerogpu_client


@pytest.fixture
def fake_api(client, monkeypatch, tmp_path):
    captured = []
    mutex = Lock()
    output = {"completion": REPLY, "models": MODELS, "quota": QUOTA.copy(), "status": {}}
    monkeypatch.setenv("PIGUARD_ZEROGPU_LEDGER", str(tmp_path / "shared-quota.sqlite"))

    class FakeResponse(io.BytesIO):
        def __init__(self, status, raw):
            super().__init__(raw)
            self.status = status

    class FakeSocket:
        def settimeout(self, value):
            assert value > 0

    class FakeConnection:
        def __init__(self, host, timeout):
            assert timeout > 0
            self.host = host
            self.sock = FakeSocket()

        def connect(self):
            pass

        def request(self, method, path, body=None, headers=None):
            self.request_data = (self.host, method, path, body, headers)
            with mutex:
                captured.append(self.request_data)

        def getresponse(self):
            host, method, path, body, headers = self.request_data
            status = output["status"].get(path)
            if status is not None:
                return FakeResponse(status, b"private provider diagnostic must not appear")
            if host == "huggingface.co" and method == "GET" and path == QUOTA_PATH:
                return FakeResponse(200, json.dumps(output["quota"]).encode())
            assert host in {ARCHITECT_HOST, CONTROLLER_HOST}
            if method == "POST":
                assert path in {CHAT_PATH, "/gradio_api/call/models"}
                return FakeResponse(200, json.dumps({"event_id": output.get("event_id", EVENT_ID)}).encode())
            if path.startswith(CHAT_PATH):
                if "raw_sse" in output:
                    return FakeResponse(200, output["raw_sse"])
                reply = output["completion"]
            else:
                reply = output["models"]
            return FakeResponse(
                200,
                (
                    ': heartbeat\r\n\r\nevent: generating\r\ndata: ["private partial"]\r\n\r\n'
                    "event: complete\r\ndata: " + json.dumps([reply]) + "\r\n\r\n"
                ).encode(),
            )

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPSConnection", FakeConnection)
    return captured, output


def test_private_chat_runs_fresh_quota_preflight_then_named_sse(fake_api, client):
    captured, _ = fake_api
    assert client.complete_chat(ARCHITECT, TOKEN, BODY) == REPLY
    assert [(host, method, path) for host, method, path, _, _ in captured] == [
        ("huggingface.co", "GET", QUOTA_PATH),
        (ARCHITECT_HOST, "POST", CHAT_PATH),
        (ARCHITECT_HOST, "GET", f"{CHAT_PATH}/{EVENT_ID}"),
    ]
    assert json.loads(captured[1][3]) == {"data": [BODY]}
    assert all(headers["Authorization"] == f"Bearer {TOKEN}" for *_, headers in captured)


def test_models_is_a_cpu_only_authenticated_gradio_call(fake_api, client):
    captured, _ = fake_api
    assert client.list_models(CONTROLLER, TOKEN) == MODELS
    assert [(host, method, path) for host, method, path, _, _ in captured] == [
        (CONTROLLER_HOST, "POST", "/gradio_api/call/models"),
        (CONTROLLER_HOST, "GET", f"/gradio_api/call/models/{EVENT_ID}"),
    ]
    assert json.loads(captured[0][3]) == {"data": []}
    assert all(headers["Authorization"] == f"Bearer {TOKEN}" for *_, headers in captured)


@pytest.mark.parametrize(
    "space,token", [(ARCHITECT, ""), ("other/unaudited-space", TOKEN), (ARCHITECT, "fixture\r\nother")]
)
def test_unapproved_or_unauthenticated_input_never_dispatches(fake_api, client, space, token):
    captured, _ = fake_api
    with pytest.raises(ValueError):
        client.complete_chat(space, token, BODY)
    assert captured == []


@pytest.mark.parametrize(
    "changes",
    [
        {"current": 239},
        {"current": None},
        {"base": 3600},
        {"base": True},
        {"current": 2500},
        {"overquotaUsed": 1},
        {"overquotaUsed": False},
        {"overquotaUsed": None},
    ],
)
def test_bad_quota_or_insufficient_included_balance_stops_before_gpu_post(fake_api, client, changes):
    captured, output = fake_api
    output["quota"].update(changes)
    with pytest.raises(ValueError):
        client.complete_chat(ARCHITECT, TOKEN, BODY)
    assert [(method, path) for _, method, path, _, _ in captured] == [("GET", QUOTA_PATH)]


def test_shared_ledger_reserves_only_one_gpu_post_under_concurrent_roles(fake_api, client):
    captured, output = fake_api
    output["quota"]["current"] = 240

    def request(space):
        try:
            client.complete_chat(space, TOKEN, BODY)
        except client.ZeroGPUQuotaError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(request, [ARCHITECT, CONTROLLER]))
    assert sorted(outcomes) == [False, True]
    assert sum(method == "POST" and path == CHAT_PATH for _, method, path, _, _ in captured) == 1
    assert sum(path == QUOTA_PATH for _, _, path, _, _ in captured) == 2


def test_stale_high_quota_and_ambiguous_dispatch_do_not_refund_reserved_time(fake_api, client):
    captured, output = fake_api
    output["quota"]["current"] = 250
    output["status"][CHAT_PATH] = 503
    with pytest.raises(ValueError) as failed:
        client.complete_chat(ARCHITECT, TOKEN, BODY)
    assert "private provider diagnostic" not in str(failed.value)
    output["status"].clear()
    output["quota"]["current"] = 2400
    with pytest.raises(client.ZeroGPUQuotaError):
        client.complete_chat(CONTROLLER, TOKEN, BODY)
    assert [(method, path) for _, method, path, _, _ in captured] == [
        ("GET", QUOTA_PATH),
        ("POST", CHAT_PATH),
        ("GET", QUOTA_PATH),
    ]


def test_private_redirects_invalid_event_ids_and_sse_errors_are_sanitized(fake_api, client):
    captured, output = fake_api
    output["status"][CHAT_PATH] = 302
    with pytest.raises(ValueError, match="Space"):
        client.complete_chat(ARCHITECT, TOKEN, BODY)
    assert captured[-1][2] == CHAT_PATH

    output["status"].clear()
    output["event_id"] = "../private"
    with pytest.raises(ValueError):
        client.complete_chat(CONTROLLER, TOKEN, BODY)
    assert captured[-1][2] == CHAT_PATH
    assert not any("../" in path for _, _, path, _, _ in captured)

    del output["event_id"]
    output["raw_sse"] = b'event: error\ndata: ["private upstream trace"]\n\n'
    with pytest.raises(ValueError) as failed:
        client.complete_chat(ARCHITECT, TOKEN, BODY)
    assert "private upstream trace" not in str(failed.value)


def test_oversized_sse_is_bounded_even_without_complete_event(fake_api, client):
    _, output = fake_api
    output["raw_sse"] = b":" + b"x" * 2_500_000
    with pytest.raises(ValueError, match="too large"):
        client.complete_chat(ARCHITECT, TOKEN, BODY)


def test_separate_studio_processes_share_the_committed_reservation(tmp_path):
    script = """
import sys
from piguard import zerogpu_client as client

client._included_remaining = lambda *args: 240
client._gradio_call = lambda *args: {"fixture": True}
try:
    client.complete_chat(sys.argv[1], "fixture-token", {"messages": []})
except client.ZeroGPUQuotaError:
    raise SystemExit(11)
"""
    environment = {
        "PIGUARD_ZEROGPU_LEDGER": str(tmp_path / "shared.sqlite"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    first = subprocess.run(
        [sys.executable, "-c", script, ARCHITECT],
        env=environment,
        capture_output=True,
        timeout=5,
        check=False,
    )
    second = subprocess.run(
        [sys.executable, "-c", script, CONTROLLER],
        env=environment,
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert first.returncode == 0, first.stderr.decode()
    assert second.returncode == 11, second.stderr.decode()


def test_user_agent_header_is_sent_on_all_requests(fake_api, client):
    captured, _ = fake_api
    assert client.complete_chat(ARCHITECT, TOKEN, BODY) == REPLY
    assert all(headers.get("User-Agent") == client._USER_AGENT for *_, headers in captured)


def test_quota_preflight_retries_429_safely_without_leaking_secret(fake_api, client, monkeypatch, capsys):
    captured, output = fake_api
    sleeps = []
    monkeypatch.setattr(client, "_sleep", lambda delay: sleeps.append(delay))

    orig_open = client._open
    quota_attempts = {"count": 0}

    class HeaderResponse:
        def __init__(self, status, headers):
            self.status = status
            self.headers = headers

    @contextmanager
    def wrapped_open(host, path, token, deadline, *, data=None, sse=False):
        if host == "huggingface.co" and path == QUOTA_PATH:
            quota_attempts["count"] += 1
            if quota_attempts["count"] == 1:
                resp = HeaderResponse(429, {"Retry-After": "1.5", "RateLimit": '"api";r=0;t=2'})
                retry_after = client._retry_after_seconds(resp)
                ratelimit = client._header_value(resp, "RateLimit")
                client._log_diag(
                    "http_error",
                    host=host,
                    method="GET",
                    path=client._safe_path(path),
                    status=429,
                    retry_after=retry_after,
                    ratelimit=ratelimit,
                )
                raise client.ZeroGPURateLimitError("temp", retry_after=retry_after)
        with orig_open(host, path, token, deadline, data=data, sse=sse) as pair:
            yield pair

    monkeypatch.setattr(client, "_open", wrapped_open)
    assert client.complete_chat(ARCHITECT, TOKEN, BODY) == REPLY
    assert quota_attempts["count"] == 2
    assert sleeps == [1.5]
    stderr = capsys.readouterr().err
    assert "[zerogpu] http_error" in stderr
    assert "status=429" in stderr
    assert "[zerogpu] quota_preflight_retry attempt=1 wait_s=1.5" in stderr
    assert TOKEN not in stderr


def test_persistent_quota_429_raises_rate_limit_and_never_posts_gpu(fake_api, client, monkeypatch):
    captured, output = fake_api
    sleeps = []
    monkeypatch.setattr(client, "_sleep", lambda delay: sleeps.append(delay))
    output["status"][QUOTA_PATH] = 429

    with pytest.raises(client.ZeroGPURateLimitError):
        client.complete_chat(ARCHITECT, TOKEN, BODY)
    assert sleeps == [1.0, 2.0]
    assert [(host, method, path) for host, method, path, _, _ in captured] == [
        ("huggingface.co", "GET", QUOTA_PATH),
        ("huggingface.co", "GET", QUOTA_PATH),
        ("huggingface.co", "GET", QUOTA_PATH),
    ]


def test_chat_dispatch_429_never_retries_and_raises_rate_limit(fake_api, client, monkeypatch):
    captured, output = fake_api
    sleeps = []
    monkeypatch.setattr(client, "_sleep", lambda delay: sleeps.append(delay))
    output["status"][CHAT_PATH] = 429

    with pytest.raises(client.ZeroGPURateLimitError):
        client.complete_chat(ARCHITECT, TOKEN, BODY)
    assert sleeps == []
    assert [(host, method, path) for host, method, path, _, _ in captured] == [
        ("huggingface.co", "GET", QUOTA_PATH),
        (ARCHITECT_HOST, "POST", CHAT_PATH),
    ]


def test_sse_quota_error_logs_safe_metadata_without_raw_text(fake_api, client, capsys):
    _, output = fake_api
    output["raw_sse"] = (
        b'event: error\ndata: ["You have exceeded your GPU quota (120s requested vs. 45s left) secret-payload"]\n\n'
    )
    with pytest.raises(client.ZeroGPUQuotaError):
        client.complete_chat(ARCHITECT, TOKEN, BODY)
    stderr = capsys.readouterr().err
    assert "[zerogpu] sse_error" in stderr
    assert "has_quota=True" in stderr
    assert "req_s=120" in stderr
    assert "left_s=45" in stderr
    assert "secret-payload" not in stderr
    assert TOKEN not in stderr
