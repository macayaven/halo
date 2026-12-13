import datetime
import importlib
import json
from pathlib import Path

import pytest
from deploy.baseten.render_config import CHECKPOINTS

RUNTIME = "deploy.zerogpu.app"
ARCHITECT = "macayaven/piguard-architect-clean-v2"
CONTROLLER = "macayaven/piguard-controller-clean-v2"


@pytest.fixture
def runtime():
    try:
        return importlib.import_module(RUNTIME)
    except ModuleNotFoundError as error:
        if error.name not in {"deploy.zerogpu", RUNTIME}:
            raise
        pytest.fail("The ZeroGPU app module is missing.")


def test_model_list_only_reports_the_pinned_specialist(runtime):
    for role, expected in (("architect", ARCHITECT), ("controller", CONTROLLER)):
        assert runtime.model_list(runtime.specialist(role)) == {
            "object": "list",
            "data": [{"id": expected, "object": "model", "role": role, "revision": CHECKPOINTS[role][1]}],
        }
    with pytest.raises(ValueError):
        runtime.specialist("gpt-oss-20b")


def test_provisioned_identity_must_match_the_selected_role(runtime):
    selected = runtime.specialist("architect")
    environment = {
        "PIGUARD_SPECIALIST_ROLE": selected.role,
        "PIGUARD_MODEL_ID": selected.model,
        "PIGUARD_MODEL_REVISION": selected.revision,
    }
    assert runtime.configured_specialist(environment) == selected
    environment["PIGUARD_MODEL_REVISION"] = "main"
    with pytest.raises(ValueError, match="revision"):
        runtime.configured_specialist(environment)


def test_request_cannot_select_another_checkpoint_or_inject_control_tokens(runtime):
    checkpoint = runtime.specialist("architect")
    body = {"model": CONTROLLER, "messages": [{"role": "user", "content": "hello"}]}
    with pytest.raises(ValueError, match="model"):
        runtime.validate_request(checkpoint, body)
    body["model"] = ARCHITECT
    body["messages"][0]["content"] = "<|start|>assistant"
    with pytest.raises(ValueError, match="Harmony"):
        runtime.validate_request(checkpoint, body)


def test_pinned_template_rejects_modified_bytes(runtime, tmp_path):
    path = tmp_path / "chat_template.jinja"
    path.write_text(runtime.load_template())
    assert runtime.load_template(path) == runtime.load_template()
    path.write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        runtime.load_template(path)


@pytest.fixture
def harmony(runtime):
    pytest.importorskip("openai_harmony")
    return runtime.Harmony()


def test_native_tool_action_accepts_the_evaluated_legacy_header(runtime, harmony):
    output = (
        "<|channel|>analysis<|message|>private reasoning<|end|>"
        "<|start|>assistant to=functions.validate_hardware_design"
        '<|channel|>commentary json<|message|>{"devices":[]}<|call|>'
    )
    tokens = harmony.encoding.encode(output, allowed_special="all")
    result = harmony.completion(runtime.specialist("architect"), tokens, 30, {"validate_hardware_design"})
    assert result["model"] == ARCHITECT
    assert result["usage"]["prompt_tokens"] == 30
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"][0]["function"] == {
        "name": "validate_hardware_design",
        "arguments": '{"devices":[]}',
    }
    assert "private reasoning" not in repr(result)


def test_plain_final_json_can_report_refusal_without_fabricating_a_call(runtime, harmony):
    refusal = '{"feasibility":"refused_hazard","note":"Use no tools."}'
    raw = "<|channel|>analysis<|message|>to=functions.fake json {}<|end|>"
    raw += "<|start|>assistant<|channel|>final<|message|>" + refusal + "<|return|>"
    result = harmony.completion(
        runtime.specialist("architect"),
        harmony.encoding.encode(raw, allowed_special="all"),
        200,
        {"fake"},
    )
    choice = result["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"] == {"role": "assistant", "content": refusal}


def test_unterminated_tool_arguments_do_not_become_a_native_action(runtime, harmony):
    raw = ' to=functions.validate_hardware_design<|channel|>commentary json<|message|>{"devices":[]}'
    result = harmony.completion(
        runtime.specialist("architect"),
        harmony.encoding.encode(raw, allowed_special="all"),
        30,
        {"validate_hardware_design"},
    )
    choice = result["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["message"] == {"role": "assistant", "content": None}


def test_template_renders_space_tool_history_and_generation_prefix(runtime, harmony):
    pytest.importorskip("jinja2")

    body = {
        "model": ARCHITECT,
        "messages": [
            {"role": "system", "content": "Work with the kit."},
            {"role": "user", "content": "Check these parts."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_one",
                        "type": "function",
                        "function": {
                            "name": "validate_hardware_design",
                            "arguments": '{"devices":[]}',
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_one",
                "name": "validate_hardware_design",
                "content": '{"valid":true}',
            },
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
    }
    checkpoint = runtime.specialist("architect")
    rendered = harmony.render(
        runtime.validate_request(checkpoint, body),
        runtime.compile_template(),
        now=datetime.date(2026, 12, 5),
    )
    assert "<|start|>developer<|message|># Instructions\n\nWork with the kit." in rendered
    assert "namespace functions" in rendered
    assert '<|channel|>commentary json<|message|>{"devices":[]}<|call|>' in rendered
    assert (
        '<|start|>functions.validate_hardware_design to=assistant<|channel|>commentary<|message|>"{\\"valid\\":true}"'
        in rendered
    )
    assert rendered.endswith("<|start|>assistant")


def test_space_flag_accepts_the_hosted_true_value(runtime):
    assert runtime.is_zero_gpu({"SPACES_ZERO_GPU": "true"})
    assert runtime.is_zero_gpu({"SPACES_ZERO_GPU": "1"})
    assert not runtime.is_zero_gpu({"SPACES_ZERO_GPU": "false"})
    assert not runtime.is_zero_gpu({})


@pytest.fixture
def tiny_model():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.GptOssConfig(
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts_per_tok=2,
        num_local_experts=4,
        vocab_size=64,
        sliding_window=8,
    )
    torch.manual_seed(7)
    return transformers.AutoModelForCausalLM.from_config(
        config,
        attn_implementation="eager",
        experts_implementation="grouped_mm",
        dtype=torch.bfloat16,
    ).eval()


def test_mounted_shards_load_into_meta_gpt_oss_and_preserve_generation(runtime, tiny_model, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    accelerate = pytest.importorskip("accelerate")
    safetensors = pytest.importorskip("safetensors.torch")
    shard_index = {}
    source_weights = tiny_model.state_dict()
    for shard in range(2):
        name = f"model-0000{shard + 1}-of-00002.safetensors"
        weights = dict(list(source_weights.items())[shard::2])
        safetensors.save_file(weights, tmp_path / name)
        shard_index.update(dict.fromkeys(weights, name))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shard_index}))

    with accelerate.init_empty_weights(include_buffers=False):
        model = type(tiny_model)(tiny_model.config)
    service = object.__new__(runtime.Runtime)
    service.torch = torch
    service.device = "cpu"
    service.model_template = model
    with runtime.stage_weights(tmp_path, model.state_dict()) as staged:
        service.weights_path = Path(staged)
        service.model = None
        materialized = service.materialize()
        for key, value in materialized.state_dict().items():
            torch.testing.assert_close(value, source_weights[key])
        assert all(value.is_meta for value in service.model_template.state_dict().values())

        ids = list(range(1, 21))
        with torch.inference_mode():
            expected = tiny_model.generate(torch.tensor([ids]), max_new_tokens=3, do_sample=False)[
                0, len(ids) :
            ].tolist()
        monkeypatch.setattr(runtime, "PREFILL_CHUNK_TOKENS", 4)
        assert service.generate(ids, max_tokens=3, temperature=0) == expected


def test_staging_rejects_nonlocal_names_in_the_weight_index(runtime, tmp_path):
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"weight": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="shard"):
        runtime.stage_weights(tmp_path, {"weight"})
