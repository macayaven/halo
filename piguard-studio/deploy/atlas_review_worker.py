"""Outbound-only private Studio inference worker. Run with operator-supplied runtime env."""

import json
import math
import os
import re
import signal
import sys
import threading
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ARCHITECT = "macayaven/piguard-architect-clean-v2"
CONTROLLER = "macayaven/piguard-controller-clean-v2"
VERIFIER = "validate_hardware_design"
CLAIM = "/internal/inference/worker/claim"
RESULT = "/internal/inference/worker/result"
CHAT = "/v1/chat/completions"
MAX_INPUT = 128 * 1024
MAX_OUTPUT = 256 * 1024
OPAQUE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
JWT = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
NETWORK_FAILURE = (OSError, URLError, ValueError, RecursionError)


class Rejected(ValueError):
    """Invalid configuration or untrusted protocol data."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def require(condition):
    if not condition:
        raise Rejected()


def https_origin(value, allowed_paths):
    require(bool(value) and value.isascii() and all(32 < ord(char) < 127 for char in value))
    require(not any(char in value for char in "\\?#"))
    url = urlsplit(value)
    require(url.scheme == "https" and url.hostname and url.path.rstrip("/") in allowed_paths)
    require(url.username is None and url.password is None)
    require(re.fullmatch(r"[A-Za-z0-9.-]+", url.hostname) and url.port != 0)
    return f"https://{url.netloc}"


def credential(value):
    require(bool(value) and value.isascii() and all(32 < ord(char) < 127 for char in value))
    return value


def encode(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def reject_constant(_):
    raise Rejected()


def read_json(response, limit):
    body = response.read(limit + 1)
    require(len(body) <= limit)
    return json.loads(body, parse_constant=reject_constant)


def call_tool(call):
    require(isinstance(call, dict) and set(call) == {"id", "type", "function"})
    require(call["type"] == "function" and isinstance(call["id"], str))
    require(bool(OPAQUE_ID.fullmatch(call["id"])))
    function = call["function"]
    require(isinstance(function, dict) and set(function) == {"name", "arguments"})
    require(function["name"] == VERIFIER and isinstance(function["arguments"], str))
    return call


def validate_payload(payload):
    require(isinstance(payload, dict) and len(encode(payload)) <= MAX_INPUT)
    require(
        not (
            payload.keys()
            - {
                "model",
                "messages",
                "max_tokens",
                "temperature",
                "stream",
                "tools",
                "tool_choice",
                "reasoning_effort",
            }
        )
    )
    model = payload.get("model")
    require(model in (ARCHITECT, CONTROLLER) and payload.get("stream", False) is False)
    tokens = payload.get("max_tokens")
    require(type(tokens) is int and 0 < tokens <= 8192)
    if "temperature" in payload:
        value = payload["temperature"]
        require(type(value) in (float, int) and 0 <= value <= 2 and math.isfinite(value))
    if "reasoning_effort" in payload:
        require(payload["reasoning_effort"] in ("low", "medium", "high"))

    tools = payload.get("tools")
    if "tools" in payload:
        require(model == ARCHITECT and isinstance(tools, list) and len(tools) == 1)
        tool = tools[0]
        require(isinstance(tool, dict) and set(tool) == {"type", "function"})
        require(tool["type"] == "function" and isinstance(tool["function"], dict))
        fn = tool["function"]
        require(fn.get("name") == VERIFIER and isinstance(fn.get("parameters"), dict))
        require("description" not in fn or isinstance(fn["description"], str))
        require(not (fn.keys() - {"name", "parameters", "description"}))
    if "tool_choice" in payload:
        require(tools is not None and payload["tool_choice"] == "auto")

    messages = payload.get("messages")
    require(isinstance(messages, list) and 0 < len(messages) <= 64)
    for message in messages:
        require(isinstance(message, dict) and isinstance(message.get("content"), str))
        role = message.get("role")
        require(role in ("system", "user", "assistant", "tool"))
        fields = {"role", "content"}
        if role == "assistant" and "tool_calls" in message:
            require(model == ARCHITECT and isinstance(message["tool_calls"], list))
            require(0 < len(message["tool_calls"]) <= 8)
            for call in message["tool_calls"]:
                call_tool(call)
            fields.add("tool_calls")
        if role == "tool":
            require(model == ARCHITECT and message.get("name") == VERIFIER)
            call_id = message.get("tool_call_id")
            require(isinstance(call_id, str) and bool(OPAQUE_ID.fullmatch(call_id)))
            fields.update({"name", "tool_call_id"})
        require(set(message) == fields)
    return payload


def extract_completion(raw, model):
    require(isinstance(raw, dict) and "error" not in raw)
    require(raw.get("model") == model)
    require(raw.get("object", "chat.completion") == "chat.completion")
    choices = raw.get("choices")
    require(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict))
    choice = choices[0]
    message = choice.get("message")
    require(isinstance(message, dict) and message.get("role", "assistant") == "assistant")
    content = message.get("content")
    tool_calls = message.get("tool_calls")
    require(content is None or isinstance(content, str))
    finish_reason = choice.get("finish_reason")
    require(finish_reason in (None, "stop", "length", "tool_calls", "content_filter"))
    require(not message.get("refusal"))
    clean_message = {"role": "assistant", "content": content}
    if tool_calls or finish_reason == "tool_calls":
        require(model == ARCHITECT and isinstance(tool_calls, list) and 0 < len(tool_calls) <= 8)
        clean_message["tool_calls"] = [call_tool(call) for call in tool_calls]
    else:
        require(isinstance(content, str) or finish_reason == "length")
    completion = {
        "model": model,
        "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": clean_message}],
    }
    usage = raw.get("usage")
    if isinstance(usage, dict):
        completion["usage"] = {
            field: usage[field]
            for field in ("prompt_tokens", "completion_tokens", "total_tokens")
            if type(usage.get(field)) is int and usage[field] >= 0
        }
    require(len(encode(completion)) <= MAX_OUTPUT)
    return completion


class Worker:
    def __init__(self, env, opener=None):
        self.studio = https_origin(env.get("PIGUARD_SPACE_ORIGIN"), {""})
        self.gateway = https_origin(env.get("LLAMASWAP_BASE_URL"), {"", "/v1"})
        require(urlsplit(self.studio).hostname != urlsplit(self.gateway).hostname)
        self.worker_key = credential(env.get("PIGUARD_RELAY_WORKER_KEY"))
        self.gateway_key = credential(env.get("LLAMASWAP_API_KEY"))
        self.hf_token = env.get("PIGUARD_SPACE_READ_TOKEN")
        self.jwt_file = env.get("PIGUARD_SPACE_JWT_FILE")
        if self.hf_token:
            credential(self.hf_token)
        else:
            require(bool(self.jwt_file))
        self.opener = opener if opener is not None else build_opener(ProxyHandler({}), NoRedirect())

    def request(self, url, headers, payload, timeout, limit):
        request = Request(
            url,
            encode(payload),
            {
                **headers,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with self.opener.open(request, timeout=timeout) as response:
                status = response.getcode()
                return status, read_json(response, limit) if limit and status == 200 else None
        except HTTPError as error:
            error.close()
            return error.code, None

    def cloud(self, path, payload, limit=0):
        url = self.studio + path
        headers = {"X-PiGuard-Worker": self.worker_key}
        if self.hf_token:
            headers["X-HF-Authorization"] = f"Bearer {self.hf_token}"
        else:
            with open(self.jwt_file, encoding="ascii") as ticket:
                jwt = ticket.read(8193).strip()
            require(len(jwt) <= 8192 and bool(JWT.fullmatch(jwt)))
            headers["X-HF-Authorization"] = f"Bearer {jwt}"
        return self.request(url, headers, payload, timeout=15, limit=limit)

    def complete(self, payload):
        payload = validate_payload(payload)
        status, response = self.request(
            self.gateway + CHAT,
            {"Authorization": f"Bearer {self.gateway_key}"},
            payload,
            timeout=180,
            limit=MAX_OUTPUT,
        )
        require(status == 200)
        return extract_completion(response, payload["model"])

    def step(self):
        try:
            status, job = self.cloud(CLAIM, {}, limit=MAX_INPUT + 1024)
            if status == 204:
                return "idle"
            require(status == 200 and isinstance(job, dict))
            ids = {key: job.get(key) for key in ("job_id", "lease_id")}
            require(all(isinstance(value, str) and OPAQUE_ID.fullmatch(value) for value in ids.values()))
        except NETWORK_FAILURE:
            return "claim failed"

        try:
            result = {"response": self.complete(job.get("payload"))}
        except NETWORK_FAILURE:
            result = {"error": True}
        try:
            status, _ = self.cloud(RESULT, {**ids, **result})
        except NETWORK_FAILURE:
            return "result delivery failed"
        if status in (409, 410):
            return "lease expired"
        if status not in (200, 202, 204):
            return "result delivery failed"
        return "completion failed" if "error" in result else "completed"


def main():
    try:
        worker = Worker(os.environ)
    except NETWORK_FAILURE:
        sys.stderr.write("PiGuard worker configuration rejected.\n")
        sys.stderr.flush()
        return 2

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    backoff = 1
    while not stop.is_set():
        status = worker.step()
        if status in ("idle", "completed"):
            backoff = 1
            if status == "idle":
                stop.wait(1)
        else:
            sys.stderr.write(f"PiGuard worker: {status}.\n")
            sys.stderr.flush()
            stop.wait(backoff)
            backoff = min(30, backoff * 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
