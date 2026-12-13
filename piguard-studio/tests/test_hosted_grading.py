"""Normal Studio grading lease, verifier projection, and local worker integration."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import urlsplit

import app as studio
import pytest
from fastapi.testclient import TestClient
from piguard.bringup.shuttle_build import BUILD_ID
from studio_relay import grading
from studio_relay.grade_worker import GradeWorker, grade_claim
from studio_relay.grading_contract import PROTOCOL


@pytest.fixture
def grading_clients(monkeypatch, tmp_path):
    monkeypatch.setenv("PIGUARD_GRADING_WORKER_SECRET", "fixture-grading-worker-" + "0" * 24)
    monkeypatch.setenv("PIGUARD_VISITOR_DB_PATH", str(tmp_path / "visitor.sqlite"))
    auth = {"X-PiGuard-Grading-Worker": "fixture-grading-worker-" + "0" * 24}
    with TestClient(studio.app) as owner, TestClient(studio.app) as worker:
        yield owner, worker, auth


def test_grading_worker_route_has_separate_authentication(grading_clients):
    owner, _, _ = grading_clients
    answer = owner.post("/internal/grading/worker/claim", json={})
    assert answer.status_code == 403
    _, worker, auth = grading_clients
    unexpected = worker.post("/internal/grading/worker/claim", headers=auth, json={"operation": "status"})
    assert unexpected.status_code == 422


def test_hosted_worker_completes_exact_studio_scenarios(grading_clients, monkeypatch):
    owner, worker, auth = grading_clients
    broker = grading.GradingBroker(claim_wait_s=0.02, job_timeout_s=8)
    monkeypatch.setattr(grading, "GRADING_BROKER", broker)
    assert worker.post("/internal/grading/worker/claim", headers=auth, json={}).status_code == 204
    project = owner.get(f"/api/studio/project/{BUILD_ID}").json()
    request = {
        "task_id": BUILD_ID,
        "code": project["starter_code"],
        "pinout_revision": project["pinout_revision"],
    }
    with ThreadPoolExecutor() as threads:
        pending = threads.submit(owner.post, "/api/simulate", json=request)
        response = worker.post("/internal/grading/worker/claim", headers=auth, json={})
        for _ in range(24):
            if response.status_code == 200:
                break
            response = worker.post("/internal/grading/worker/claim", headers=auth, json={})
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        job = response.json()
        assert list(job["payload"]) and set(job["payload"]) == {"protocol", "code", "scenarios", "input_digest"}
        completion = grade_claim(job)
        incomplete = {**completion, "scenarios": completion["scenarios"][:-1]}
        rejected = worker.post("/internal/grading/worker/result", headers=auth, json=incomplete)
        assert rejected.status_code == 422
        accepted = worker.post("/internal/grading/worker/result", headers=auth, json=completion)
        assert accepted.status_code == 204
        duplicate = worker.post("/internal/grading/worker/result", headers=auth, json=completion)
        assert duplicate.status_code == 410
        grading_result = pending.result(timeout=10).json()
    assert grading_result["simulation_safety"]["status"] == "passed"
    assert grading_result["simulation_safety"]["execution_source"] == "independent_worker"
    assert grading_result["requested_behavior"]["status"] == "passed"
    assert grading_result["proof_id"]


def test_disconnected_worker_leaves_run_and_proof_unavailable(grading_clients, monkeypatch):
    owner, _, _ = grading_clients
    monkeypatch.setattr(grading, "GRADING_BROKER", grading.GradingBroker())
    project = owner.get(f"/api/studio/project/{BUILD_ID}").json()
    result = owner.post(
        "/api/simulate",
        json={
            "task_id": BUILD_ID,
            "code": project["starter_code"],
        },
    ).json()
    assert result["simulation_safety"]["status"] == "unavailable"
    assert result["proof_id"] is None


def test_grading_queue_is_bounded_and_late_results_expire(grading_clients, monkeypatch):
    owner, worker, auth = grading_clients
    clock = [1000.0]
    monkeypatch.setattr(grading, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    broker = grading.GradingBroker(claim_wait_s=0.02, job_timeout_s=1.0, capacity=1)
    monkeypatch.setattr(grading, "GRADING_BROKER", broker)
    assert worker.post("/internal/grading/worker/claim", headers=auth, json={}).status_code == 204
    project = owner.get(f"/api/studio/project/{BUILD_ID}").json()
    request = {"task_id": BUILD_ID, "code": project["starter_code"]}
    with ThreadPoolExecutor() as threads:
        pending = threads.submit(owner.post, "/api/simulate", json=request)
        response = worker.post("/internal/grading/worker/claim", headers=auth, json={})
        for _ in range(12):
            if response.status_code == 200:
                break
            response = worker.post("/internal/grading/worker/claim", headers=auth, json={})
        assert response.status_code == 200
        queued = owner.post("/api/simulate", json=request).json()
        assert queued["simulation_safety"]["status"] == "unavailable"
        clock[0] += 2
        job = response.json()
        attempt = worker.post(
            "/internal/grading/worker/result",
            headers=auth,
            json={
                "job_id": job["job_id"],
                "lease_id": job["lease_id"],
                "protocol": PROTOCOL,
                "input_digest": job["payload"]["input_digest"],
                "unavailable": True,
            },
        )
        assert attempt.status_code == 410
        grading_result = pending.result(timeout=3).json()
    assert grading_result["simulation_safety"]["status"] == "unavailable"
    assert grading_result["proof_id"] is None


def test_worker_uses_space_ingress_ticket_as_separate_header():
    class NoJob:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

    class Opener:
        def open(self, request, timeout):
            assert urlsplit(request.full_url).hostname == "studio-fixture.hf.space"
            assert request.headers.keys() >= {"X-hf-authorization", "X-piguard-grading-worker"}
            assert request.data == b"{}"
            assert timeout < 10
            return NoJob()

    client = GradeWorker(
        "https://studio-fixture.hf.space",
        {
            "PIGUARD_GRADING_WORKER_SECRET": "fixture-grading-" + "0" * 24,
            "PIGUARD_SPACE_READ_TOKEN": "fixture-ticket-" + "1" * 24,
        },
        opener=Opener(),
    )
    assert client.step() == "idle"
