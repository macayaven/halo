"""Standard Baseten Truss packaging and private requests against a loopback vLLM fixture."""

import hashlib
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from deploy.baseten.render_config import CHECKPOINTS

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID, REVISION = CHECKPOINTS["architect"]
MOUNT_REF = "bdn:piguard-review/architect@b3:" + "abc01234" * 8
COMPLETION = {
    "model": MODEL_ID,
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": None,
                "reasoning_content": "Internal vLLM field",
                "tool_calls": [
                    {
                        "id": "tool-1",
                        "type": "function",
                        "function": {"name": "validate_hardware_design", "arguments": '{"devices":[]}'},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
}


@pytest.fixture
def upstream():
    requests = []
    results = {
        "/health": (200, None),
        "/v1/models": (200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}),
        "/v1/chat/completions": (200, COMPLETION),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._serve(None)

        def do_POST(self):
            self._serve(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

        def _serve(self, payload):
            requests.append((self.command, self.path, payload))
            status, result = results.get(self.path, (404, {}))
            self.send_response(status)
            if result is not None:
                self.send_header("Content-Type", "application/json")
            self.end_headers()
            if result is not None:
                self.wfile.write(json.dumps(result).encode())

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.timeout = 0.1
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield server.server_port, requests, results
        finally:
            server.shutdown()
            thread.join(timeout=2)


@pytest.fixture
def truss():
    # The packaging tests run without the Starlette runtime.
    from deploy.baseten.standard_truss.model import model  # noqa: PLC0415

    return model


@pytest.fixture
def model(upstream, tmp_path, truss):
    port, _, _ = upstream
    instance = truss.Model(
        config={"model_metadata": {"huggingface_model_id": MODEL_ID}},
        data_dir=tmp_path,
    )
    instance._port = port
    return instance


@pytest.fixture
def runtime_assets(tmp_path):
    assets = tmp_path / "source-bundle"
    assets.mkdir()
    for part in ("gpt_oss_text_tool_parser.py", "gpt_oss_reasoning_parser.py", "prepare_vllm.py"):
        (assets / part).write_text("# Test fixture for asset packaging\n")
    for directory in ("halo", "vllm_patches", "halo-license"):
        (assets / directory).mkdir()
        item = assets / directory / "fixture.txt"
        item.write_text("Nested review asset\n")
        item.chmod(0o600)
        (assets / directory).chmod(0o700)
    return assets


def test_standard_package_retains_private_checkpoint_and_has_no_custom_image(runtime_assets, tmp_path):
    output = tmp_path / "architect"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.baseten.render_standard_truss",
            "architect",
            MOUNT_REF,
            "--runtime-assets",
            str(runtime_assets),
            "--truss-dir",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    config = json.loads((output / "config.yaml").read_text())
    assert config["model_metadata"] == {"huggingface_model_id": MODEL_ID, "huggingface_revision": REVISION}
    assert config["bdn"] == {"mounts": [{"source": MOUNT_REF, "path": "/mnt/piguard"}]}
    assert config["python_version"] == "py312"
    assert {
        "vllm==0.32.0",
        "torch==2.13.0+cu130",
        "transformers==5.19.0",
        "--extra-index-url https://download.pytorch.org/whl/cu130",
        "torchaudio==2.11.0+cu130",
        "torchvision==0.28.0+cu130",
        "fastapi[standard]==0.136.3",
    } <= set(config["requirements"])
    assert config["resources"] == {"accelerator": "H100", "use_gpu": True}
    assert config["runtime"]["health_checks"]["startup_threshold_seconds"] == 900
    assert {"base_image", "docker_server", "secrets", "public"}.isdisjoint(config)
    assert (output / "model" / "model.py").is_file()
    assert (output / "data" / "runtime" / "prepare_vllm.py").is_file()
    assert (output / "data" / "runtime" / "vllm_patches" / "fixture.txt").is_file()
    # Truss dynamically loads model.py without a package, including on non-root servers.
    probe = subprocess.run(
        [sys.executable, "-c", "import runpy; assert 'Model' in runpy.run_path('model/model.py')"],
        cwd=output,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert (output / "data" / "runtime" / "halo").stat().st_mode & 0o055 == 0o055
    assert (output / "data" / "runtime" / "halo" / "fixture.txt").stat().st_mode & 0o044 == 0o044
    assert result.stdout.strip() == str(output)


def test_incomplete_runtime_bundle_cannot_be_packaged(runtime_assets, tmp_path):
    (runtime_assets / "gpt_oss_reasoning_parser.py").unlink()
    output = tmp_path / "architect"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.baseten.render_standard_truss",
            "architect",
            MOUNT_REF,
            "--runtime-assets",
            str(runtime_assets),
            "--truss-dir",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == 2
    assert "gpt_oss_reasoning_parser.py" in result.stderr
    assert not output.exists()


def test_predict_preserves_vllm_tool_schema_request_and_genuine_response(model, upstream):
    _, observed, _ = upstream
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "user", "content": "Plan a status LED."},
            {"role": "assistant", "content": "", "tool_calls": COMPLETION["choices"][0]["message"]["tool_calls"]},
            {"role": "tool", "content": '{"valid":true}', "tool_call_id": "tool-1"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "validate_hardware_design",
                    "parameters": {
                        "type": "object",
                        "properties": {"devices": {"type": "array", "items": {"type": "object"}}},
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 4096,
        "stop_token_ids": [200012],
    }
    result = model.predict({"operation": "chat.completions", "payload": payload})
    assert result.status_code == 200
    assert json.loads(result.body) == COMPLETION
    assert observed == [("POST", "/v1/chat/completions", payload)]


def test_models_operation_reports_observed_vllm_identity(model, upstream):
    _, requests, results = upstream
    actual = {"object": "list", "data": [{"id": "different-observed-model", "object": "model"}]}
    results["/v1/models"] = (200, actual)
    response = model.predict({"operation": "models"})
    assert response.status_code == 200
    assert json.loads(response.body) == actual
    assert requests == [("GET", "/v1/models", None)]


@pytest.mark.parametrize(
    "invalid",
    [
        {"operation": "health"},
        {"operation": "models", "payload": {"url": "http://localhost"}},
        {"operation": "chat.completions", "payload": {"model": "unconfigured-model", "messages": []}},
        {"operation": "chat.completions", "payload": {"model": MODEL_ID, "messages": [], "stream": True}},
        {
            "operation": "chat.completions",
            "payload": {
                "model": MODEL_ID,
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file:///example"}}]}
                ],
            },
        },
        {
            "operation": "chat.completions",
            "payload": {
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": "Use the LED."}],
                "chat_template": "{{messages}}",
            },
        },
    ],
)
def test_predict_rejects_unexpected_operations_or_inputs_without_vllm_calls(model, upstream, invalid):
    _, observed, _ = upstream
    response = model.predict(invalid)
    assert response.status_code == 400
    assert observed == []


def test_upstream_errors_keep_http_status_and_hide_internal_response(model, upstream):
    _, _, results = upstream
    results["/v1/chat/completions"] = (503, {"error": "Internal path /private/fixture"})
    response = model.predict(
        {
            "operation": "chat.completions",
            "payload": {
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": "Plan an LED indicator."}],
            },
        }
    )
    assert response.status_code == 503
    assert "/private/fixture" not in response.body.decode()


def test_load_applies_source_patch_before_serve_and_checks_running_model(
    model, upstream, runtime_assets, tmp_path, monkeypatch, truss
):
    stage = tmp_path / "runtime"
    runtime_assets.rename(stage)
    mount = tmp_path / "mount"
    mount.mkdir()
    (mount / "config.json").write_text("{}")
    template = b"Pinned test template"
    (mount / "chat_template.jinja").write_bytes(template)
    monkeypatch.setattr(truss, "_MODEL_MOUNT", mount)
    monkeypatch.setattr(truss, "_CHAT_TEMPLATE_SHA256", hashlib.sha256(template).hexdigest())

    lifecycle = []

    class Child:
        def poll(self):
            return None

    def prepare(command, **kwargs):
        lifecycle.append(("prepare", command, kwargs))

    def launch(command, **kwargs):
        lifecycle.append(("launch", command, kwargs))
        return Child()

    monkeypatch.setattr(truss.subprocess, "run", prepare)
    monkeypatch.setattr(truss.subprocess, "Popen", launch)

    model.load()
    assert [action for action, _, _ in lifecycle] == ["prepare", "launch"]
    prep_command = lifecycle[0][1]
    assert prep_command[:4] == [sys.executable, "-B", str(stage / "prepare_vllm.py"), "--overlay"]
    overlay = Path(prep_command[4])
    assert overlay.is_dir()
    assert not overlay.is_relative_to(stage)
    command = lifecycle[1][1]
    launch_environment = lifecycle[1][2]["env"]
    assert command[:4] == [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
    for flag, value in {
        "--host": "127.0.0.1",
        "--port": str(model._port),
        "--served-model-name": MODEL_ID,
        "--tool-call-parser": "gpt_oss_text",
        "--reasoning-parser": "openai_gptoss",
        "--max-model-len": "32768",
        "--chat-template": str(mount / "chat_template.jinja"),
        "--moe-backend": "triton",
        "--tool-parser-plugin": str(stage / "gpt_oss_text_tool_parser.py"),
        "--reasoning-parser-plugin": str(stage / "gpt_oss_reasoning_parser.py"),
    }.items():
        assert command[command.index(flag) + 1] == value
    assert "--enable-auto-tool-choice" in command
    assert launch_environment["VLLM_ENFORCE_STRICT_TOOL_CALLING"] == "0"
    assert launch_environment["VLLM_SERVER_DEV_MODE"] == "0"
    assert launch_environment["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    assert launch_environment["PYTHONPATH"].split(":")[:2] == [str(stage / "vllm_patches"), str(overlay)]
    assert [path for _, path, _ in upstream[1]] == ["/health", "/v1/models"]


def test_load_rejects_a_mismatched_training_template_before_starting_vllm(model, tmp_path, monkeypatch, truss):
    mount = tmp_path / "mount"
    mount.mkdir()
    (mount / "config.json").write_text("{}")
    (mount / "chat_template.jinja").write_text("A different GPT-OSS chat template")
    monkeypatch.setattr(truss, "_MODEL_MOUNT", mount)

    def unexpected(*_args, **_kwargs):
        pytest.fail("A mismatched checkpoint template reached executable preparation")

    monkeypatch.setattr(truss.subprocess, "run", unexpected)
    with pytest.raises(RuntimeError, match="Harmony chat template"):
        model.load()
