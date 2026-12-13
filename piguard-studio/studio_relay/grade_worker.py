"""Outbound worker for Studio's controller-only VirtualPiBench grading."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from piguard.bench.runner import evaluate_controller

from studio_relay.grading_contract import (
    MAX_INPUT_BYTES,
    MAX_OUTPUT_BYTES,
    OPAQUE_ID,
    PREFIX,
    PROTOCOL,
    WALL_TIMEOUT_S,
    WORKER_HEADER,
    WORKER_SECRET_ENV,
    decode,
    encode,
    load_job,
    valid_credential,
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def grade_claim(job: dict) -> dict:
    if (
        set(job) != {"job_id", "lease_id", "payload"}
        or not isinstance(job["payload"], dict)
        or not all(isinstance(job[key], str) and OPAQUE_ID.fullmatch(job[key]) for key in ("job_id", "lease_id"))
    ):
        raise ValueError("Invalid grading claim")
    code, scenarios, digest = load_job(job["payload"])
    response = {
        "job_id": job["job_id"],
        "lease_id": job["lease_id"],
        "protocol": PROTOCOL,
        "input_digest": digest,
    }
    result = evaluate_controller(code, scenarios, wall_timeout_s=WALL_TIMEOUT_S)
    if (
        result.execution_unavailable
        or result.error is not None
        or not result.integrity_ok
        or [item.scenario_id for item in result.scenario_results] != [scenario.scenario_id for scenario in scenarios]
    ):
        return {**response, "unavailable": True}
    fields = ("scenario_id", "crash_safe", "sim_time_s", "expectations", "violations", "trace_preview")
    response["scenarios"] = [
        {key: value for key, value in item.to_dict().items() if key in fields} for item in result.scenario_results
    ]
    if len(encode(response)) > MAX_OUTPUT_BYTES:
        response.pop("scenarios")
        response["unavailable"] = True
    return response


class GradeWorker:
    def __init__(self, studio: str, env: dict, *, opener=None):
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
        worker_key = env.get(WORKER_SECRET_ENV)
        ticket = env.get("PIGUARD_SPACE_READ_TOKEN")
        if not valid_credential(worker_key) or (ticket is not None and not valid_credential(ticket)):
            raise ValueError("Invalid grading credential configuration.")
        self.headers = {WORKER_HEADER: worker_key, "Content-Type": "application/json", "Accept": "application/json"}
        if ticket is not None:
            if not target.hostname.endswith(".hf.space"):
                raise ValueError("A Space ingress ticket requires a direct Hugging Face Space origin.")
            self.headers["X-HF-Authorization"] = f"Bearer {ticket}"
        self.opener = opener if opener is not None else build_opener(ProxyHandler({}), _NoRedirect())

    def _post(self, path: str, payload: dict) -> dict | None:
        request = Request(self.origin + PREFIX + path, encode(payload), headers=self.headers, method="POST")
        with self.opener.open(request, timeout=8) as response:
            if response.status == 204:
                return None
            if response.status != 200 or path != "/claim":
                raise ValueError("Unexpected grading response")
            data = response.read(MAX_INPUT_BYTES + 1025)
            if len(data) > MAX_INPUT_BYTES + 1024:
                raise ValueError("Grading claim is too large")
            return decode(data)

    def step(self) -> str:
        try:
            claim = self._post("/claim", {})
            if claim is None:
                return "idle"
            result = grade_claim(claim)
            self._post("/result", result)
            return "unavailable" if result.get("unavailable") else "graded"
        except HTTPError as error:
            error.close()
            return "lease expired" if error.code in (409, 410) else "connection failed"
        except (URLError, OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError):
            return "connection failed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", default=os.environ.get("PIGUARD_SPACE_ORIGIN", ""))
    args = parser.parse_args()
    try:
        worker = GradeWorker(args.studio, os.environ)
    except ValueError:
        sys.stderr.write("Studio grading worker configuration rejected.\n")
        sys.stderr.flush()
        return 2
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    retry_s = 1
    while not stop.is_set():
        status = worker.step()
        if status in ("idle", "graded"):
            if status == "graded":
                sys.stdout.write("Studio grading job completed.\n")
                sys.stdout.flush()
            retry_s = 1
        else:
            sys.stderr.write(f"Studio grading worker: {status}.\n")
            sys.stderr.flush()
            stop.wait(retry_s)
            retry_s = min(8, retry_s * 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
