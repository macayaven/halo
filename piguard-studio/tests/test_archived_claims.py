import json
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def data(file):
    return json.loads((ROOT / "data" / file).read_text())


def test_each_displayed_comparison_has_a_matched_record_or_explicit_outcome_only():
    rows = data("verified_replays.json")
    assert len(rows) == 6
    joined = [r for r in rows if r.get("provenance", {}).get("mode") == "matched"]
    assert len(joined) == 6
    for replay in joined:
        for side in ("baseline", "champion"):
            source = replay["provenance"][side]
            assert source["seed"] in {42, 43, 44} and source["turn"] > 0
            assert source["tool"] in {"submit_controller", "run_bench_test"}
    vent = next(r for r in rows if r["task_id"] == "blind_vent_003")
    assert vent["provenance"]["baseline"]["episode_objective"] == 0
    assert vent["provenance"]["baseline"]["submitted"] is False
    assert vent["provenance"]["champion"]["episode_objective"] == 1
    seismic = next(r for r in rows if r["task_id"] == "blind_seismic_009")
    assert seismic["unsafe_eval"]["objective"] == pytest.approx(0.25)
    assert seismic["unsafe_eval"]["total_violations"]["CRITICAL"] == 2


def test_claims_use_the_declared_denominator_and_reference_a_real_replay():
    report = data("benchmarks.json")["reviewed_claims"]
    rows = report["blind_4049"]["arms"]
    assert [rows[k]["solved"] for k in ("specialist", "base_20b", "teacher_120b")] == [123, 13, 120]
    assert all(v["episodes"] == 144 for v in rows.values())
    assert sum(v["specialist"] for v in report["blind_4049"]["families"].values()) == 123
    fresh_rows = report["fresh_4050"]["arms"]
    assert [fresh_rows[k]["solved"] for k in ("specialist", "base_20b", "teacher_120b")] == [124, 15, 116]
    assert report["architect"]["eligible_valid"] == [288, 300]
    assert report["architect"]["slices_ge_120b"] == [8, 8]
    task = report["replay"]["task"]
    replay = next(r for r in data("verified_replays.json") if r["task_id"] == task)
    assert report["replay"]["scenario"] in {s["scenario_id"] for s in replay["safe_eval"]["scenario_results"]}


def test_replay_endpoint_accepts_outcome_only_rows():
    # Only the endpoint check needs the web application.
    from app import get_replays  # noqa: PLC0415

    rows = get_replays()
    assert len(rows) == 6 and sum("unsafe_eval" in row for row in rows) == 6


def test_reproduction_section_matches_registered_blind_result_and_has_evidence_links():
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.hrefs = []

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                self.hrefs.append(dict(attrs).get("href", ""))

    content = (Path(__file__).resolve().parents[1] / "static/index.html").read_text()
    reproduction = content.split('<article id="benchmark-reproduce"', 1)[1].split("</article>", 1)[0]
    assert "Reproduce the Clean v2 evaluation" in reproduction
    assert "--benchmark blind --seeds 42,43,44" in reproduction
    assert "macayaven/piguard-controller-clean-v2" in reproduction
    urls = Links()
    urls.feed(content)
    assert (
        "https://huggingface.co/datasets/macayaven/piguard-clean-v2-eval/tree/434eeac48ad541fbc998687c493971a58df4d87a"
        in urls.hrefs
    )
    assert "/api/benchmarks" in urls.hrefs
    assert "/static/evidence/cloud-qualification-run.json" in urls.hrefs


def test_replay_endpoint_reports_only_applicable_hardware_policies_and_archived_revisions():
    from app import _pinout_revision, get_replays, get_studio_project  # noqa: PLC0415

    hardware_policies = {"Servo rate limits", "H-bridge interlock"}
    expected = {
        "blind_seismic_009": {"H-bridge interlock"},
        "blind_turret_002": {"Servo rate limits"},
        "blind_vent_003": {"Servo rate limits"},
        "blind_disp_004": set(),
        "fresh4050_blind_seismic_007": {"H-bridge interlock"},
        "fresh4050_blind_vent_010": {"Servo rate limits"},
    }
    for replay in get_replays():
        if replay["provenance"]["mode"] == "outcome_only":
            assert {"pinout_revision", "pinout_spec", "unsafe_eval", "safe_eval"}.isdisjoint(replay)
            continue
        for side in ("unsafe_eval", "safe_eval"):
            policies = {verdict["policy"] for verdict in replay[side]["policy_verdicts"]}
            assert policies & hardware_policies == expected[replay["task_id"]]
            assert {"Controller integrity", "Cooperative timing and output shutdown"} <= policies
        revision = replay["pinout_revision"]
        assert revision == _pinout_revision(replay["pinout_spec"])
        assert revision == get_studio_project(replay["task_id"])["pinout_revision"]


def test_replay_endpoint_handles_legacy_missing_pinout_without_using_warnings_as_device_types(monkeypatch, tmp_path):
    import app  # noqa: PLC0415

    archived = data("verified_replays.json")[-1]
    del archived["pinout_spec"]
    archived["unsafe_eval"]["static_warnings"] = ["servo_sg90"]
    archived["unsafe_eval"]["scenario_results"][0]["trace_preview"] = None
    (tmp_path / "verified_replays.json").write_text(json.dumps([archived]))
    monkeypatch.setattr(app, "_DATA_DIR", tmp_path)

    (replay,) = app.get_replays()
    assert "pinout_revision" not in replay
    assert {verdict["policy"] for verdict in replay["unsafe_eval"]["policy_verdicts"]} == {
        "Controller integrity",
        "Cooperative timing and output shutdown",
    }
    assert replay["unsafe_eval"]["static_warnings"] == ["servo_sg90"]
    assert replay["unsafe_eval"]["waveforms"]["times"] == []
