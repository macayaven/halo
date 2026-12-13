"""Outbound-only worker relaying Studio inference jobs to private ZeroGPU Spaces."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import threading
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from piguard import zerogpu_client

ARCHITECT_MODEL = "macayaven/piguard-architect-clean-v2"
CONTROLLER_MODEL = "macayaven/piguard-controller-clean-v2"

_MODEL_TO_SPACE = {
    ARCHITECT_MODEL: "macayaven/piguard-architect-pro-review",
    CONTROLLER_MODEL: "macayaven/piguard-controller-pro-review",
}
CLAIM_PATH = "/internal/inference/worker/claim"
RESULT_PATH = "/internal/inference/worker/result"
OPAQUE_ID = re.compile(r"[0-9a-f]{32}")
MAX_CLAIM_BYTES = 132 * 1024
MAX_RESULT_BYTES = 256 * 1024
CLAIM_TIMEOUT_S = 20
RESULT_TIMEOUT_S = 15
ZEROGPU_TIMEOUT_S = 185
_WORKER_HEADER = "X-PiGuard-Worker"
_USER_AGENT = "piguard-zerogpu-worker/1.0"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _valid_credential(value: object, *, strict_token: bool = False) -> bool:
    if not isinstance(value, str) or not value or not value.isascii():
        return False
    if any(ord(ch) <= 32 or ord(ch) == 127 for ch in value):
        return False
    return not (strict_token and not re.fullmatch(r"[a-zA-Z0-9._-]+", value))


def _reject_json_constant(_: str) -> None:
    raise ValueError("Non-finite JSON number")


def _encode(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _decode(raw: bytes) -> dict[str, Any]:
    parsed = json.loads(raw, parse_constant=_reject_json_constant)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object.")
    return parsed


def _log_diag(event: str, **fields: Any) -> None:
    parts = [f"{k}={v}" for k, v in fields.items() if v is not None]
    line = f"[zerogpu-worker] {event}" + (f" {' '.join(parts)}" if parts else "")
    try:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    except OSError:
        pass


class ZeroGPURelayWorker:
    """Poll Studio outbound over HTTPS and execute claims via HF ZeroGPU."""

    def __init__(
        self,
        studio: str,
        env: dict[str, str],
        *,
        opener=None,
        zerogpu_timeout_s: float = ZEROGPU_TIMEOUT_S,
    ) -> None:
        target = urlsplit(studio)
        if (
            target.scheme != "https"
            or not target.hostname
            or target.username is not None
            or target.password is not None
            or target.path not in ("", "/")
            or target.query
            or target.fragment
            or not target.netloc.isascii()
        ):
            raise ValueError("An exact HTTPS Studio origin is required.")
        _ = target.port
        self.origin = f"https://{target.netloc}"

        worker_key = (env.get("PIGUARD_RELAY_WORKER_KEY") or "").strip()
        zerogpu_token = (env.get("PIGUARD_ZEROGPU_TOKEN") or "").strip()
        space_ticket = (env.get("PIGUARD_SPACE_READ_TOKEN") or "").strip() or None
        if not _valid_credential(worker_key) or not _valid_credential(zerogpu_token, strict_token=True):
            raise ValueError("Invalid ZeroGPU relay credential configuration.")
        if space_ticket is not None:
            if not _valid_credential(space_ticket):
                raise ValueError("Invalid Space ingress ticket.")
            if not target.hostname.endswith(".hf.space"):
                raise ValueError("A Space ingress ticket requires a direct Hugging Face Space origin.")

        self.zerogpu_token = zerogpu_token
        self.zerogpu_timeout_s = zerogpu_timeout_s
        self.headers = {
            _WORKER_HEADER: worker_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        if space_ticket is not None:
            self.headers["X-HF-Authorization"] = f"Bearer {space_ticket}"
        self.opener = opener if opener is not None else build_opener(ProxyHandler({}), _NoRedirect())

    def _post(
        self, path: str, payload: dict[str, Any], *, timeout: float, expect_json: bool = False
    ) -> dict[str, Any] | None:
        request = Request(self.origin + path, _encode(payload), headers=self.headers, method="POST")
        with self.opener.open(request, timeout=timeout) as response:
            if response.status == 204:
                return None
            if response.status != 200 or not expect_json:
                raise ValueError("Unexpected ZeroGPU relay response.")
            data = response.read(MAX_CLAIM_BYTES + 1)
            if len(data) > MAX_CLAIM_BYTES:
                raise ValueError("Inference claim exceeds size limit.")
            return _decode(data)

    def execute_claim(self, job: dict[str, Any]) -> dict[str, Any]:
        if (
            not isinstance(job, dict)
            or set(job) != {"job_id", "lease_id", "payload"}
            or not isinstance(job.get("payload"), dict)
            or not all(
                isinstance(job.get(key), str) and OPAQUE_ID.fullmatch(job[key]) for key in ("job_id", "lease_id")
            )
        ):
            raise ValueError("Invalid inference claim.")
        payload = job["payload"]
        model = payload.get("model")
        space_id = _MODEL_TO_SPACE.get(model) if isinstance(model, str) else None
        if space_id is None:
            raise ValueError("Inference claim targets an unsupported model.")
        completion = zerogpu_client.complete_chat(
            space_id,
            self.zerogpu_token,
            payload,
            timeout_s=self.zerogpu_timeout_s,
        )
        if not isinstance(completion, dict) or completion.get("model") != model:
            raise ValueError("ZeroGPU completion did not match requested model.")
        result = {"job_id": job["job_id"], "lease_id": job["lease_id"], "response": completion}
        if len(_encode(result)) > MAX_RESULT_BYTES:
            raise ValueError("Inference completion exceeds result size limit.")
        return result

    def step(self) -> str:
        try:
            claim = self._post(CLAIM_PATH, {}, timeout=CLAIM_TIMEOUT_S, expect_json=True)
        except HTTPError as error:
            error.close()
            _log_diag("claim_http_error", status=error.code)
            return "connection failed"
        except (URLError, OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError) as error:
            _log_diag("claim_error", kind=type(error).__name__)
            return "connection failed"

        if claim is None:
            return "idle"

        job_id = claim.get("job_id")
        lease_id = claim.get("lease_id")
        raw_payload = claim.get("payload")
        raw_model = raw_payload.get("model") if isinstance(raw_payload, dict) else None
        safe_model = raw_model if raw_model in _MODEL_TO_SPACE else "unknown"
        if not (
            isinstance(job_id, str)
            and OPAQUE_ID.fullmatch(job_id)
            and isinstance(lease_id, str)
            and OPAQUE_ID.fullmatch(lease_id)
        ):
            _log_diag("invalid_claim_ids")
            return "connection failed"

        failed = False
        try:
            result = self.execute_claim(claim)
        except (
            zerogpu_client.ZeroGPUQuotaError,
            zerogpu_client.ZeroGPURateLimitError,
            ValueError,
            OSError,
            TypeError,
            KeyError,
            RecursionError,
        ) as error:
            failed = True
            _log_diag("inference_error", kind=type(error).__name__, model=safe_model)
            result = {"job_id": job_id, "lease_id": lease_id, "error": True}

        try:
            self._post(RESULT_PATH, result, timeout=RESULT_TIMEOUT_S, expect_json=False)
        except HTTPError as error:
            error.close()
            _log_diag("result_http_error", status=error.code)
            return "lease expired" if error.code in (409, 410) else "connection failed"
        except (URLError, OSError, ValueError, TypeError) as error:
            _log_diag("result_error", kind=type(error).__name__)
            return "connection failed"
        return "inference failed" if failed else "completed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", default=os.environ.get("PIGUARD_SPACE_ORIGIN", ""))
    args = parser.parse_args()
    try:
        worker = ZeroGPURelayWorker(args.studio, os.environ)
    except ValueError:
        sys.stderr.write("Studio ZeroGPU worker configuration rejected.\n")
        sys.stderr.flush()
        return 2

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    retry_s = 1
    while not stop.is_set():
        status = worker.step()
        if status == "completed":
            sys.stdout.write("Studio ZeroGPU worker completed one request.\n")
            sys.stdout.flush()
            retry_s = 1
        elif status in ("idle", "inference failed", "lease expired"):
            retry_s = 1
            if status == "idle":
                stop.wait(0.25)
        else:
            sys.stderr.write(f"Studio ZeroGPU worker: {status}.\n")
            sys.stderr.flush()
            stop.wait(retry_s)
            retry_s = min(8, retry_s * 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
