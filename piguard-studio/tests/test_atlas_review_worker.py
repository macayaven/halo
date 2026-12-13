import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError

SPEC = importlib.util.spec_from_file_location(
    "atlas_review_worker", Path(__file__).resolve().parents[1] / "deploy/atlas_review_worker.py"
)
worker_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker_module)

ENV = {
    "PIGUARD_SPACE_ORIGIN": "https://studio.example.test",
    "PIGUARD_RELAY_WORKER_KEY": "worker-test",
    "PIGUARD_SPACE_READ_TOKEN": "hf-test",
    "LLAMASWAP_BASE_URL": "https://gateway.example.test/v1",
    "LLAMASWAP_API_KEY": "gateway-test",
}


class Response(io.BytesIO):
    def __init__(self, status, body):
        super().__init__(body)
        self.status = status

    def getcode(self):
        return self.status


class FakeOpener:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        status, body = response
        return Response(status, body if isinstance(body, bytes) else json.dumps(body).encode())


def job(model=worker_module.CONTROLLER, **extra):
    return {
        "job_id": "job1",
        "lease_id": "lease1",
        "payload": {
            "model": model,
            "messages": [{"role": "user", "content": "test input"}],
            "max_tokens": 4096,
            **extra,
        },
    }


def completion(model=worker_module.CONTROLLER, **extra):
    return {
        "model": model,
        "choices": [
            {
                "message": {"role": "assistant", "content": "test output", "reasoning_content": "ignored"},
                "finish_reason": "stop",
            }
        ],
        "irrelevant": "ignored",
        **extra,
    }


class WorkerTests(unittest.TestCase):
    def test_gateway_must_identify_the_checkpoint(self):
        response = completion()
        del response["model"]
        network = FakeOpener((200, job()), (200, response), (204, {}))
        self.assertEqual(worker_module.Worker(ENV, network).step(), "completion failed")
        self.assertTrue(json.loads(network.requests[-1][0].data)["error"])

    def test_fixed_posts_and_credential_separation(self):
        network = FakeOpener((200, job()), (200, completion()), (204, {}))
        self.assertEqual(worker_module.Worker(ENV, network).step(), "completed")
        claim, chat, result = [request for request, _ in network.requests]
        self.assertEqual([request.get_method() for request in (claim, chat, result)], ["POST"] * 3)
        self.assertEqual(
            [request.full_url for request in (claim, chat, result)],
            [
                ENV["PIGUARD_SPACE_ORIGIN"] + worker_module.CLAIM,
                "https://gateway.example.test" + worker_module.CHAT,
                ENV["PIGUARD_SPACE_ORIGIN"] + worker_module.RESULT,
            ],
        )
        for request in (claim, result):
            headers = dict(request.header_items())
            self.assertEqual(headers["X-piguard-worker"], "worker-test")
            self.assertEqual(headers["X-hf-authorization"], "Bearer hf-test")
            self.assertNotIn("Authorization", headers)
        headers = dict(chat.header_items())
        self.assertEqual(headers["Authorization"], "Bearer gateway-test")
        self.assertNotIn("X-piguard-worker", headers)
        self.assertNotIn("X-hf-authorization", headers)
        received = json.loads(result.data)
        self.assertEqual(received["response"]["model"], worker_module.CONTROLLER)
        self.assertNotIn("irrelevant", received["response"])
        self.assertNotIn("reasoning_content", received["response"]["choices"][0]["message"])

    def test_rejects_nonapproved_jobs_without_gateway_call(self):
        cases = (
            job("another/model"),
            job(stream=True),
            job(max_tokens=8193),
            job(endpoint="https://elsewhere.example.test"),
            job(messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
            job(messages=[{"role": "user", "content": "x" * worker_module.MAX_INPUT}]),
        )
        for claimed in cases:
            with self.subTest(payload_fields=list(claimed["payload"])):
                network = FakeOpener((200, claimed), (200, {}))
                self.assertEqual(worker_module.Worker(ENV, network).step(), "completion failed")
                self.assertEqual(len(network.requests), 2)
                self.assertEqual(
                    json.loads(network.requests[1][0].data),
                    {
                        "job_id": "job1",
                        "lease_id": "lease1",
                        "error": True,
                    },
                )

    def test_architect_native_tool_call_and_history(self):
        call = {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": worker_module.VERIFIER,
                "arguments": "{}",
            },
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": worker_module.VERIFIER,
                    "parameters": {"type": "object"},
                },
            }
        ]
        claimed = job(worker_module.ARCHITECT, tools=tools, tool_choice="auto")
        claimed["payload"]["messages"].extend(
            [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "content": "{}", "name": worker_module.VERIFIER, "tool_call_id": "call_1"},
            ]
        )
        body = completion(
            worker_module.ARCHITECT,
            choices=[
                {
                    "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                    "finish_reason": "tool_calls",
                }
            ],
        )
        network = FakeOpener((200, claimed), (200, body), (202, {}))
        self.assertEqual(worker_module.Worker(ENV, network).step(), "completed")
        recorded = json.loads(network.requests[2][0].data)["response"]
        self.assertEqual(recorded["choices"][0]["message"]["tool_calls"], [call])

    def test_wrong_model_bad_response_and_oversized_response_fail_without_retry(self):
        for body in (completion("wrong"), b"{}", b"x" * (worker_module.MAX_OUTPUT + 1)):
            network = FakeOpener((200, job()), (200, body), (204, {}))
            self.assertEqual(worker_module.Worker(ENV, network).step(), "completion failed")
            self.assertEqual(len(network.requests), 3)
            self.assertEqual(json.loads(network.requests[2][0].data)["error"], True)

    def test_expired_ticket_failed_completion_and_expired_lease(self):
        network = FakeOpener((403, {}), (200, job()), URLError("hidden"), (410, {}))
        worker = worker_module.Worker(ENV, network)
        self.assertEqual(worker.step(), "claim failed")
        self.assertEqual(len(network.requests), 1)
        self.assertEqual(worker.step(), "lease expired")
        self.assertEqual(len(network.requests), 4)

    def test_reads_fresh_ticket_for_each_cloud_call_and_keeps_it_out_of_urls(self):
        class RotatingNetwork(FakeOpener):
            def open(self, request, timeout):
                response = super().open(request, timeout)
                if request.full_url.endswith(worker_module.CLAIM):
                    ticket.write_text("aaa.bbb.second", encoding="ascii")
                return response

        with tempfile.TemporaryDirectory() as directory:
            ticket = Path(directory) / "ticket"
            ticket.write_text("aaa.bbb.first", encoding="ascii")
            env = dict(ENV, PIGUARD_SPACE_JWT_FILE=str(ticket))
            del env["PIGUARD_SPACE_READ_TOKEN"]
            network = RotatingNetwork((200, job()), (200, completion()), (204, {}))
            self.assertEqual(worker_module.Worker(env, network).step(), "completed")
        claim, chat, result = [request for request, _ in network.requests]
        self.assertEqual(claim.get_header("X-hf-authorization"), "Bearer aaa.bbb.first")
        self.assertEqual(result.get_header("X-hf-authorization"), "Bearer aaa.bbb.second")
        self.assertIsNone(chat.get_header("X-hf-authorization"))
        self.assertTrue(all("?" not in request.full_url for request in (claim, chat, result)))

    def test_rejects_unsafe_operator_origins_and_refuses_redirects(self):
        for origin in (
            "http://studio.example.test",
            "https://user@studio.example.test",
            "https://studio.example.test?",
            "https://studio.example.test/#",
            "https://studio.example.test/other",
            "https://gateway.example.test",
        ):
            with self.subTest(origin=origin), self.assertRaises(worker_module.Rejected):
                worker_module.Worker(dict(ENV, PIGUARD_SPACE_ORIGIN=origin), FakeOpener())
        error = HTTPError("https://studio.example.test", 307, "hidden", {}, io.BytesIO())
        network = FakeOpener(error)
        self.assertEqual(worker_module.Worker(ENV, network).step(), "claim failed")
        self.assertEqual(len(network.requests), 1)
        self.assertIsNone(worker_module.NoRedirect().redirect_request(None, None, 307, "", {}, ""))
