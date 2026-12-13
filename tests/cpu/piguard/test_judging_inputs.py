from pathlib import Path
import json
import yaml
from piguard.cli.repro_eval import materialize_test_split

ROOT = Path(__file__).resolve().parents[3]


def test_task_seed_is_independent_from_sampling(tmp_path):
    original = materialize_test_split("blind", tmp_path / "original").read_bytes()
    explicit = materialize_test_split("blind", tmp_path / "same", generator_seed=4049).read_bytes()
    fresh = materialize_test_split("blind", tmp_path / "new", generator_seed=4050).read_bytes()
    assert original == explicit and original != fresh
    assert len(set(json.loads(row)["prompt"] for row in fresh.splitlines())) == 48


def test_primary_has_a_single_matched_denominator():
    data = yaml.safe_load((ROOT / "competition/submission.yaml").read_text())
    assert data["result"]["baseline"] == 0.130980 and data["result"]["value"] == 0.877431
    assert "--benchmark blind" in data["finetune"]["eval_command"]
    assert "piguard-controller-clean-v2" in data["finetune"]["dataset"]
    assert isinstance(data["final_review"], bool)


def test_external_audit_cannot_pass_on_missing_corpora(tmp_path):
    import pytest
    from piguard.architect.dataset import check_architect_contamination, load_external_prompts
    records = [{"user_goal":"illuminate a status lamp", "spec_signature":"one", "slice":"minimal_build"}]
    assert check_architect_contamination(records, [], external_prompts=None)["external_status"] == "incomplete"
    matched = check_architect_contamination(records, [], external_prompts={"illuminate a status lamp"})
    assert matched["external_overlaps"] == 1 and not matched["passed"]
    with pytest.raises(FileNotFoundError):
        load_external_prompts(tmp_path/"absent.jsonl", None)


def test_paired_remote_launcher_saves_both_reports_at_chosen_destination(tmp_path):
    import ast
    from types import SimpleNamespace
    import sys
    source = (ROOT / "piguard/cloud/modal_architect_jobs.py").read_text()
    function = next(x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == "main")
    function.decorator_list.clear()
    namespace = {"Path":Path,"json":json,"sys":sys}
    stub = SimpleNamespace(spawn=lambda **_: SimpleNamespace(get=lambda: {"aggregate":{}, "overall_mean_pass_rate":0.0}))
    namespace.update(eval_architect_vllm_h200=stub, eval_general_vllm_h200=stub)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<paired launcher>", "exec"),namespace)
    raw = tmp_path / "input"
    raw.mkdir()
    for name in ("eval","humaneval","mbpp_sanitized","gsm8k_test","mmlu_400","ifeval_det","tool_use_100"):
        (raw/(name+".jsonl")).write_text("{}\n")
    output = tmp_path/"nested"/"scores"
    namespace["main"](action="eval_pair", eval_dataset=str(raw/"eval.jsonl"), bench_dir=str(raw), out_name="sample", output_dir=str(output))
    assert {x.name for x in output.iterdir()} == {"eval_sample.json","general_sample.json"}
    assert len(list(raw.glob("*.json"))) == 0
