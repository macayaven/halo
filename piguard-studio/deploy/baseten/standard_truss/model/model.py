"""A standard Baseten Truss model backed by a dedicated loopback vLLM server."""

import hashlib
import http.client
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from starlette.responses import JSONResponse

_MODEL_MOUNT = Path("/mnt/piguard")
_CHAT_TEMPLATE_SHA256 = "0f25235effdfdcd0e6ee1fd5d7e24abbe30a3dce5e3210616cc5fc22ae00f7fc"
_VLLM_PORT = 8001
_STARTUP_TIMEOUT_S = 840
_INFERENCE_TIMEOUT_S = 300
_CHAT_FIELDS = frozenset(
    {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stop",
        "stop_token_ids",
        "stream",
        "reasoning_effort",
        "response_format",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
    }
)


def _error(status: int, message: str) -> JSONResponse:
    error_type = "invalid_request_error" if status < 500 else "upstream_error"
    return JSONResponse({"error": {"message": message, "type": error_type}}, status_code=status)


class Model:
    def __init__(self, *, config: dict, data_dir: str | Path, **_kwargs) -> None:
        self._model_id = config["model_metadata"]["huggingface_model_id"]
        self._runtime = Path(data_dir).resolve() / "runtime"
        self._port = _VLLM_PORT
        self._process = None
        self._overlay = None

    def load(self) -> None:
        template = _MODEL_MOUNT / "chat_template.jinja"
        if not (_MODEL_MOUNT / "config.json").is_file() or not template.is_file():
            raise RuntimeError("The pinned BDN checkpoint or its Harmony chat template is missing.")
        if hashlib.sha256(template.read_bytes()).hexdigest() != _CHAT_TEMPLATE_SHA256:
            raise RuntimeError("The mounted Harmony chat template differs from the evaluated template.")

        overlay = tempfile.TemporaryDirectory(prefix="piguard-vllm-")
        deadline = time.monotonic() + _STARTUP_TIMEOUT_S
        environment = os.environ.copy()
        incoming_path = environment.get("PYTHONPATH")
        patch_paths = [str(self._runtime / "vllm_patches"), overlay.name]
        if incoming_path:
            patch_paths.append(incoming_path)
        environment.update(
            PYTHONPATH=os.pathsep.join(patch_paths),
            VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
            VLLM_USE_V2_MODEL_RUNNER="1",
            VLLM_SERVER_DEV_MODE="0",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            str(_MODEL_MOUNT),
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port),
            "--served-model-name",
            self._model_id,
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "0.85",
            "--dtype",
            "auto",
            "--moe-backend",
            "triton",
            "--return-tokens-as-token-ids",
            "--logprobs-mode",
            "processed_logprobs",
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--no-enable-log-requests",
            "--tool-parser-plugin",
            str(self._runtime / "gpt_oss_text_tool_parser.py"),
            "--tool-call-parser",
            "gpt_oss_text",
            "--reasoning-parser-plugin",
            str(self._runtime / "gpt_oss_reasoning_parser.py"),
            "--reasoning-parser",
            "openai_gptoss",
            "--chat-template",
            str(template),
            "--max-model-len",
            "32768",
        ]
        try:
            subprocess.run(
                [sys.executable, "-B", str(self._runtime / "prepare_vllm.py"), "--overlay", overlay.name],
                check=True,
                timeout=120,
            )
            self._process = subprocess.Popen(command, env=environment)
            self._wait_until_ready(deadline)
        except BaseException:
            self._stop_process()
            overlay.cleanup()
            raise
        self._overlay = overlay

    def _wait_until_ready(self, deadline: float) -> None:
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError("The vLLM server exited during startup.")
            try:
                status, _ = self._request("GET", "/health", timeout=2)
                if status == 200:
                    status, raw = self._request("GET", "/v1/models", timeout=2)
                    if status == 200:
                        observed = json.loads(raw)
                        if not any(item.get("id") == self._model_id for item in observed.get("data", [])):
                            raise RuntimeError("The vLLM server did not register the expected model ID.")
                        return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(2)
        raise TimeoutError("The vLLM server did not become ready in time.")

    def _stop_process(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self._process = None

    def is_healthy(self) -> bool:
        if self._process is None or self._process.poll() is not None:
            return False
        try:
            status, _ = self._request("GET", "/health", timeout=2)
            return status == 200
        except (OSError, http.client.HTTPException):
            return False

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        *,
        timeout: float = _INFERENCE_TIMEOUT_S,
    ) -> tuple[int, bytes]:
        # HTTPConnection does not consult proxy environment variables or follow redirects.
        connection = http.client.HTTPConnection("127.0.0.1", self._port, timeout=timeout)
        body = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def predict(self, model_input: Any) -> JSONResponse:
        if not isinstance(model_input, dict):
            return _error(400, "Expected a supported PiGuard operation.")
        operation = model_input.get("operation")
        payload = model_input.get("payload")
        if operation == "models" and model_input.keys() == {"operation"}:
            method, path = "GET", "/v1/models"
        elif operation == "chat.completions" and model_input.keys() == {"operation", "payload"}:
            method, path = "POST", "/v1/chat/completions"
            if not isinstance(payload, dict) or payload.keys() - _CHAT_FIELDS:
                return _error(400, "Expected a supported text chat completion request.")
            if payload.get("model") != self._model_id or payload.get("stream", False) is not False:
                return _error(400, "Use the deployed model ID with a non-streaming request.")
            messages = payload.get("messages")
            if (
                not isinstance(messages, list)
                or not messages
                or any(
                    not isinstance(message, dict) or not isinstance(message.get("content"), (str, type(None)))
                    for message in messages
                )
            ):
                return _error(400, "Chat completions accept text messages and tool calls.")
        else:
            return _error(400, "Expected a supported PiGuard operation.")

        try:
            status, body = self._request(method, path, payload)
        except TimeoutError:
            return _error(504, "The vLLM request timed out.")
        except (OSError, http.client.HTTPException):
            return _error(503, "The vLLM server is unavailable.")
        except ValueError:
            return _error(400, "The chat payload contains an invalid JSON value.")
        if not 200 <= status < 300:
            return _error(status if 400 <= status <= 599 else 502, "The vLLM request failed.")
        try:
            result = json.loads(body)
        except ValueError:
            return _error(502, "The vLLM server returned an invalid completion response.")
        if not isinstance(result, dict):
            return _error(502, "The vLLM server returned an invalid completion response.")
        return JSONResponse(result, status_code=status)
