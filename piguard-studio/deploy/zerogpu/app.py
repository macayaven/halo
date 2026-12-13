"""Private Gradio ZeroGPU runtime for one pinned PiGuard specialist."""

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from pathlib import Path

CHECKPOINTS = {
    "architect": ("macayaven/piguard-architect-clean-v2", "45055d389f63b728aa80cd2da724f4e97c916346"),
    "controller": ("macayaven/piguard-controller-clean-v2", "41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7"),
}
TEMPLATE = Path(__file__).with_name("chat_template.jinja")
TEMPLATE_SHA256 = "0f25235effdfdcd0e6ee1fd5d7e24abbe30a3dce5e3210616cc5fc22ae00f7fc"
MOUNT = Path("/mnt/piguard")
GPU_DURATION_SECONDS = 120
MAX_PROMPT_TOKENS = 8192
MAX_NEW_TOKENS = 4096
PREFILL_CHUNK_TOKENS = 256
CALL = 200012
RETURN = 200002
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
HARMONY_TOKEN = re.compile(r"<\|[^|]*\|>")


@dataclass(frozen=True)
class Specialist:
    role: str
    model: str
    revision: str


def specialist(role):
    if role not in CHECKPOINTS:
        raise ValueError("Select an approved specialist role.")
    return Specialist(role, *CHECKPOINTS[role])


def configured_specialist(environ):
    selected = specialist(environ.get("PIGUARD_SPECIALIST_ROLE"))
    if (environ.get("PIGUARD_MODEL_ID"), environ.get("PIGUARD_MODEL_REVISION")) != (selected.model, selected.revision):
        raise ValueError("Configured model or revision does not match the specialist.")
    return selected


def model_list(selected):
    return {
        "object": "list",
        "data": [
            {"id": selected.model, "object": "model", "role": selected.role, "revision": selected.revision},
        ],
    }


def load_template(path=TEMPLATE):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("Invalid evaluated chat template digest.")
    return raw.decode("utf-8")


def compile_template():
    # Template rendering is optional when using the request and metadata helpers.
    from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: PLC0415

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = tojson
    environment.globals["raise_exception"] = _raise_template_error
    return environment.from_string(load_template())


def tool_name(value):
    if not isinstance(value, str) or not TOOL_NAME.fullmatch(value):
        raise ValueError("Invalid function name.")
    return value


def validate_request(selected, body):
    if not isinstance(body, dict) or body.get("model") != selected.model:
        raise ValueError("Request model does not match this specialist.")
    if HARMONY_TOKEN.search(json.dumps(body, ensure_ascii=False)):
        raise ValueError("Harmony control tokens are reserved.")

    tools = body.get("tools") or []
    messages = body.get("messages")
    if not isinstance(tools, list) or not isinstance(messages, list) or not messages:
        raise ValueError("Provide a nonempty message list and optional function tools.")
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise ValueError("Only function tools are supported.")
        name = tool_name(tool["function"].get("name"))
        if name in names:
            raise ValueError("Function names must be distinct.")
        names.add(name)
    if (
        body.get("tool_choice", "auto") != "auto"
        or body.get("parallel_tool_calls", False)
        or body.get("stream", False)
    ):
        raise ValueError("Choose automatic, non-parallel, non-streaming generation.")

    pending = None
    for position, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("Each message must be an object.")
        role = message.get("role")
        allowed = {"user", "assistant", "tool"} | ({"system", "developer"} if position == 0 else set())
        if role not in allowed:
            raise ValueError("Unsupported message role or ordering.")
        if pending and role != "tool":
            raise ValueError("A function call must be followed by its result.")
        if role == "assistant" and "tool_calls" in message:
            calls = message["tool_calls"]
            if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
                raise ValueError("Provide one function call per assistant turn.")
            call = calls[0]
            function = call.get("function")
            if (
                call.get("type") != "function"
                or not isinstance(call.get("id"), str)
                or not call["id"]
                or not isinstance(function, dict)
                or tool_name(function.get("name")) not in names
                or not isinstance(function.get("arguments"), (str, dict))
            ):
                raise ValueError("Invalid assistant function call.")
            if message.get("content") is not None and not isinstance(message["content"], str):
                raise ValueError("Use text content with a function call.")
            pending = (call["id"], function["name"])
        elif not isinstance(message.get("content"), str):
            raise ValueError("Use text message content.")
        if role == "tool":
            if not pending or pending != (message.get("tool_call_id"), message.get("name", pending[1])):
                raise ValueError("Tool result does not match its function call.")
            pending = None
    if pending or messages[-1]["role"] not in {"user", "tool"}:
        raise ValueError("Finish the conversation with a user message or completed tool result.")

    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", MAX_NEW_TOKENS))
    if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"max_tokens must be between 1 and {MAX_NEW_TOKENS}.")
    temperature = body.get("temperature", 0.2)
    if type(temperature) not in {int, float} or not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2.")
    effort = body.get("reasoning_effort", "medium")
    if effort not in ("low", "medium", "high"):
        raise ValueError("Unsupported reasoning effort.")
    return messages, tools, names, max_tokens, temperature, effort


class Harmony:
    def __init__(self):
        # Harmony parsing needs the optional deployment dependency.
        from openai_harmony import HarmonyEncodingName, Role, load_harmony_encoding  # noqa: PLC0415

        self.encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        self.assistant = Role.ASSISTANT
        if set(self.encoding.stop_tokens_for_assistant_actions()) != {CALL, RETURN}:
            raise RuntimeError("Unexpected Harmony assistant stop tokens.")

    def render(self, request, template, *, now=None):
        messages, tools, _, _, _, effort = request
        now = now or date.today()
        kwargs = {"tools": tools} if tools else {}
        return template.render(
            messages=messages,
            add_generation_prompt=True,
            reasoning_effort=effort,
            strftime_now=now.strftime,
            **kwargs,
        )

    def completion(self, selected, tokens, prompt_length, tool_names):
        last_token = tokens[-1] if tokens else None
        finish_reason = "stop" if last_token == RETURN else "length"
        message = {"role": "assistant", "content": None}
        try:
            parsed = self.encoding.parse_messages_from_completion_tokens(tokens, self.assistant)
        except RuntimeError:
            if last_token in {CALL, RETURN}:
                raise ValueError("Model returned invalid Harmony output.") from None
            parsed = []
        final = []
        for item in parsed:
            if item.author.role != self.assistant:
                continue
            if item.channel == "final" and not item.recipient:
                final.extend(part.text for part in item.content)
        if final:
            message["content"] = "".join(final)
        if last_token == CALL:
            action = parsed[-1] if parsed else None
            name = action.recipient.removeprefix("functions.") if action and action.recipient else ""
            if (
                not action
                or action.author.role != self.assistant
                or action.channel != "commentary"
                or not action.recipient
                or not action.recipient.startswith("functions.")
                or name not in tool_names
            ):
                raise ValueError("Model returned an unrecognized function action.")
            arguments = "".join(part.text for part in action.content)
            message["tool_calls"] = [
                {
                    "id": "call_" + uuid.uuid4().hex[:24],
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                },
            ]
            finish_reason = "tool_calls"
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": selected.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_length,
                "completion_tokens": len(tokens),
                "total_tokens": prompt_length + len(tokens),
            },
        }


def weight_layout(path, expected):
    index = path / "model.safetensors.index.json"
    if index.is_file():
        files = json.loads(index.read_text())["weight_map"]
        if set(files) != set(expected):
            raise ValueError("Checkpoint parameters differ from the approved GPT-OSS architecture.")
    else:
        files = dict.fromkeys(expected, "model.safetensors")
    shards = sorted(set(files.values()))
    if any(not re.fullmatch(r"model(?:-\d{5}-of-\d{5})?\.safetensors", name) for name in shards):
        raise ValueError("Unexpected checkpoint shard name.")
    return index, files, shards


def stage_weights(path, expected):
    index, _, shards = weight_layout(path, expected)
    weights = [path / name for name in shards]
    required = sum(shard.stat().st_size for shard in weights)
    staging = tempfile.TemporaryDirectory(prefix="piguard-weights-")
    destination = Path(staging.name)
    try:
        if shutil.disk_usage(destination).free < required + 512 * 1024**2:
            raise RuntimeError("Insufficient ephemeral disk for one pinned checkpoint.")
        if index.is_file():
            shutil.copyfile(index, destination / index.name)
        for shard in weights:
            shutil.copyfile(shard, destination / shard.name)
    except BaseException:
        staging.cleanup()
        raise
    return staging


def load_weights(model, path, device):
    # Inspecting the weight layout does not require the optional tensor loader.
    from safetensors import safe_open  # noqa: PLC0415

    expected = model.state_dict()
    _, files, shards = weight_layout(path, expected)
    for name in shards:
        # Stream one CPU tensor at a time into the leased GPU.
        with safe_open(path / name, framework="pt", device="cpu", backend="pread") as source:
            keys = {key for key, shard in files.items() if shard == name}
            if set(source.keys()) != keys:
                raise ValueError("Checkpoint shard keys differ from its index.")
            weights = {}
            for key in keys:
                value = source.get_tensor(key)
                if value.shape != expected[key].shape or not value.is_floating_point():
                    raise ValueError("Checkpoint tensor differs from the approved BF16 architecture.")
                weights[key] = value.to(device)
            model.load_state_dict(weights, strict=False, assign=True)
    if any(value.is_meta for value in model.state_dict().values()):
        raise ValueError("Checkpoint is incomplete.")
    return model.to(device).eval()


class Runtime:
    def __init__(self, path=MOUNT, device="cuda:0"):
        # Only the model runtime needs the deployment's ML packages.
        import torch  # noqa: PLC0415
        from accelerate import init_empty_weights  # noqa: PLC0415
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.device = device
        self.harmony = Harmony()
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.template = compile_template()
        probe = '<|start|>assistant<|channel|>commentary<|message|>{"漢":1}<|call|><|return|>'
        if self.tokenizer.encode(probe, add_special_tokens=False) != self.harmony.encoding.encode(
            probe,
            allowed_special="all",
        ):
            raise ValueError("Checkpoint tokenizer does not match Harmony.")
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if config.model_type != "gpt_oss" or getattr(config, "quantization_config", None):
            raise ValueError("Expected the merged BF16 GPT-OSS checkpoint.")
        with init_empty_weights(include_buffers=False):
            self.model_template = AutoModelForCausalLM.from_config(
                config,
                dtype=torch.bfloat16,
                trust_remote_code=False,
                attn_implementation="eager",
                experts_implementation="grouped_mm",
            )
        self.staging = stage_weights(path, self.model_template.state_dict())
        self.weights_path = Path(self.staging.name)
        self.model = None

    def materialize(self):
        return load_weights(deepcopy(self.model_template), self.weights_path, self.device)

    def prepare(self, request):
        prompt = self.harmony.render(request, self.template)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"Prompt exceeds {MAX_PROMPT_TOKENS} tokens.")
        return ids

    def generate(self, ids, max_tokens, temperature):
        torch = self.torch
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        mask = torch.ones_like(input_ids)
        sampling = {"temperature": temperature} if temperature else {}
        with torch.inference_mode():
            if self.model is None:
                # This mutation is confined to the GPU worker managed by ZeroGPU.
                self.model = self.materialize()
            # Keep eager attention workspace bounded on long prompts.
            result = self.model.generate(
                input_ids=input_ids,
                attention_mask=mask,
                max_new_tokens=max_tokens,
                eos_token_id=[CALL, RETURN],
                pad_token_id=RETURN,
                do_sample=bool(temperature),
                use_cache=True,
                disable_compile=True,
                prefill_chunk_size=PREFILL_CHUNK_TOKENS,
                **sampling,
            )
        return result[0, len(ids) :].tolist()


def _raise_template_error(message):
    raise ValueError(message)


def build_demo(selected, runtime, gpu, gr, request_headers):
    def duration(body):
        if not request_headers().get("x-ip-token"):
            raise gr.Error("Hugging Face ZeroGPU authorization is required.")
        try:
            runtime.prepare(validate_request(selected, body))
        except (TypeError, ValueError):
            raise gr.Error("Invalid specialist chat request.") from None
        return GPU_DURATION_SECONDS

    @gpu(duration=duration, size="large")
    def chat(body):
        parsed = validate_request(selected, body)
        ids = runtime.prepare(parsed)
        tokens = runtime.generate(ids, parsed[3], parsed[4])
        return runtime.harmony.completion(selected, tokens, len(ids), parsed[2])

    with gr.Blocks() as demo:
        body = gr.JSON(label="Chat request")
        response = gr.JSON(label="Response")
        gr.Button("Chat").click(chat, body, response, api_name="chat", concurrency_limit=1)
        gr.Button("Model").click(lambda: model_list(selected), outputs=response, api_name="models", queue=False)
    return demo.queue(default_concurrency_limit=1, max_size=1)


def is_zero_gpu(environ):
    return environ.get("SPACES_ZERO_GPU", "").lower() in {"1", "t", "true"}


def main():
    if not is_zero_gpu(os.environ):
        raise RuntimeError("This app requires Hugging Face ZeroGPU hardware.")

    # Initialize the ZeroGPU integration before importing Gradio.
    import spaces  # noqa: PLC0415

    # isort: split
    import gradio as gr  # noqa: PLC0415
    from spaces.zero import context  # noqa: PLC0415

    selected = configured_specialist(os.environ)
    runtime = Runtime()
    demo = build_demo(selected, runtime, spaces.GPU, gr, lambda: context.get().headers)
    demo.launch(show_error=False, blocked_paths=[str(MOUNT), str(runtime.weights_path)])


if __name__ == "__main__":
    main()
