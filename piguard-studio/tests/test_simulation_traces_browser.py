"""Simulation telemetry remains bound to one scenario and one current run."""

import app as studio
import pytest
from fastapi.testclient import TestClient
from piguard.bench.runner import BenchResult, ScenarioResult
from test_workbench_browser import playwright
from verifier_engine import build_diy_task_payload


@pytest.fixture(params=[True, False], ids=["response-fixture", "docker"])
def stub_simulation(request, studio_sandbox_image):
    if not request.param and not studio_sandbox_image:
        pytest.skip("Set PIGUARD_SANDBOX_IMAGE to an approved local Python image ID")
    return request.param


def test_simulate_exposes_all_safety_and_behavior_traces_without_shifting_sparse_samples(monkeypatch, tmp_path):
    monkeypatch.setenv("PIGUARD_VISITOR_DB_PATH", str(tmp_path / "visitor.sqlite"))
    monkeypatch.setattr(studio, "use_independent_worker", lambda: False)
    project = build_diy_task_payload(
        "PIR motion controls the LED and buzzer",
        "Test virtual motion and shutdown",
        [
            {"device_type": "pir", "name": "motion", "pins": {"pin": 24}},
            {"device_type": "led", "name": "output", "pins": {"pin": 17}},
            {"device_type": "buzzer", "name": "audible", "pins": {"pin": 27}},
        ],
        task_id="diy_trace_fixture",
        user_brief="Turn on the LED and buzzer when the PIR sees motion. Keep both off otherwise.",
    )
    monkeypatch.setattr(studio, "_studio_project", lambda _task, **_kwargs: project)

    def evaluate(_code, scenarios, **_kwargs):
        trace = [
            {"t": 0.1, "devices": {"output": {"energized": True}}},
            {"t": 0.2, "devices": {"sensor": {"motion": True}}},
            {"t": 0.7, "devices": {"output": {"energized": False}}},
        ]
        return BenchResult(
            1.0,
            1.0,
            1.0,
            True,
            True,
            scenario_results=[
                ScenarioResult(
                    scenario.scenario_id,
                    True,
                    1.0,
                    1.0,
                    1.0,
                    True,
                    scenario.duration_s,
                    trace_preview=[] if scenario.scenario_id == "diy_nominal" else trace,
                )
                for scenario in scenarios
            ],
        )

    monkeypatch.setattr(studio, "evaluate_controller", evaluate)
    with TestClient(studio.app) as client:
        response = client.post(
            "/api/simulate",
            json={
                "task_id": project[1].task_id,
                "pinout_revision": studio._pinout_revision(project[1].pinout_spec),
                "code": project[2],
            },
        )
    assert response.status_code == 200, response.text
    result = response.json()
    fixture = result["requested_behavior"]["scenario"]
    assert fixture == "studio_pir_outputs_follow_motion_v1"
    assert result["waveforms"]["series"]["output.energized"] == [1, 0]
    traces = result["scenario_waveforms"]
    assert list(traces) == ["diy_nominal", "diy_safety", fixture]
    assert traces["diy_nominal"]["times"] == []
    assert traces["diy_safety"]["times"] == [0.1, 0.2, 0.7]
    assert traces["diy_safety"]["series"]["output.energized"] == [1, None, 0]
    assert traces[fixture]["series"]["sensor.motion"] == [None, 1, None]


def trace_response(route, **extra):
    request = route.request.post_data_json
    route.fulfill(
        json={
            "task_id": request["task_id"],
            "pinout_revision": request["pinout_revision"],
            "solved": False,
            "result": {
                "objective": 0.5,
                "functional_score": 0.5,
                "safety_score": 1,
                "integrity_ok": True,
                "crash_safe": True,
                "scenario_results": [],
            },
            "simulation_safety": {"status": "passed"},
            "requested_behavior": {"status": "untested", "specification": {"summary": "Virtual test"}},
            **extra,
        }
    )


def open_shuttle_telemetry(page, studio_url):
    page.goto(f"{studio_url}/#replay?task=test_ht1_002")
    page.get_by_role("button", name="Inspect PiGuard's program").click()
    page.get_by_text("Simulation traces and log", exact=True).click()


def open_manual_greenhouse_simulation(page, studio_url, stub_simulation):
    if stub_simulation:
        page.route("**/api/simulate", trace_response, times=1)
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("button", name="Manual wiring", exact=True).click()
    page.get_by_role("button", name="Greenhouse fan").click()
    with page.expect_response("**/api/simulate") as simulated:
        page.get_by_role("button", name="Check wiring and simulate").click()
    assert simulated.value.ok
    result = simulated.value.json()
    assert result["simulation_safety"]["status"] == "passed"
    assert result["requested_behavior"]["status"] == "untested"
    if not stub_simulation:
        assert result["simulation_safety"]["execution_source"] == "local_sandbox"
        assert result["simulation_safety"]["scenarios"] == ["diy_nominal", "diy_safety"]
    playwright.expect(page.locator("#sandbox-verdict-badge")).to_have_text("Behavior untested")


def test_manual_safety_result_explains_which_checks_ran(page, studio_url, stub_simulation):
    open_manual_greenhouse_simulation(page, studio_url, stub_simulation)
    summary = page.locator("#twin-safety-summary")
    playwright.expect(summary).to_contain_text("Standard safety checks passed")
    playwright.expect(summary).to_contain_text("project-specific behavior test")


@pytest.mark.parametrize("size", [(390, 844), (1440, 900)])
def test_failed_simulation_leads_to_log_and_keeps_wiring_practice(page, studio_url, size, stub_simulation):
    page.set_viewport_size(dict(zip(("width", "height"), size, strict=True)))
    open_manual_greenhouse_simulation(page, studio_url, stub_simulation)
    page.get_by_text("View or edit the Python controller", exact=True).click()
    editor = page.get_by_role("textbox", name="Controller Python code editor")
    code = "def run_controller(board, duration_s):\n    raise RuntimeError('Controller stopped')\n"
    editor.fill(code)
    if stub_simulation:
        page.route(
            "**/api/simulate",
            lambda route: trace_response(
                route,
                simulation_safety={"status": "failed"},
                proof_id=None,
                result={
                    "objective": 0,
                    "functional_score": 0,
                    "safety_score": 0,
                    "integrity_ok": True,
                    "crash_safe": False,
                    "scenario_results": [],
                    "error": "Isolated controller exited before completing its scenario",
                },
            ),
            times=1,
        )
    with page.expect_response("**/api/simulate") as simulated:
        page.get_by_role("button", name="Simulate this code", exact=True).click()
    assert simulated.value.ok
    assert simulated.value.request.post_data_json["code"] == code
    result = simulated.value.json()
    assert result["simulation_safety"]["status"] == "failed"
    if not stub_simulation:
        assert result["simulation_safety"]["execution_source"] == "local_sandbox"
        assert not result["result"]["execution_unavailable"]
    assert result["proof_id"] is None and not result["result"]["scenario_results"]
    error = result["result"]["error"]
    assert error
    playwright.expect(page.locator("#sandbox-verdict-badge")).to_have_text("Simulation did not pass")
    page.get_by_text("View or edit the Python controller", exact=True).click()
    page.locator("#wf-step-2").click()

    open_log = page.get_by_role("button", name="Open simulation log", exact=True)
    practice = page.get_by_role("button", name="Practice guided wiring", exact=True)
    playwright.expect(open_log).to_be_in_viewport(ratio=1)
    playwright.expect(practice).to_be_enabled()
    open_log.click()
    log = page.locator("#sandbox-log")
    playwright.expect(log).to_be_focused()
    playwright.expect(log).to_be_in_viewport(ratio=1)
    playwright.expect(log).to_contain_text(f"Error: {error}")


def test_simulation_oscilloscope_selects_independent_scenarios_and_clears_stale_trace(page, studio_url):
    expect = playwright.expect
    nominal = {"times": [], "series": {}}
    safety = {"times": [0.1, 0.7], "series": {"stop.pressed": [0, 1]}}
    behavior = {"times": [0, 0.25, 0.9], "series": {"output.energized": [0, None, 1]}}
    page.route(
        "**/api/simulate",
        lambda route: trace_response(
            route,
            waveforms=nominal,
            scenario_waveforms={
                "diy_nominal": nominal,
                "diy_safety": safety,
                "studio_pir_outputs_follow_motion_v1": behavior,
            },
        ),
    )
    open_shuttle_telemetry(page, studio_url)
    select = page.get_by_role("combobox", name="Simulation scenario")
    chart = page.locator("#osc-sandbox")
    status = page.locator("#sandbox-trace-status")
    expect(select).to_have_value("diy_safety", timeout=1800)
    expect(chart).to_have_attribute("aria-label", "Fault and shutdown oscilloscope waveform")
    expect(status).to_contain_text("2 samples")
    expect(status).to_contain_text("stop.pressed")
    select.select_option("studio_pir_outputs_follow_motion_v1")
    expect(status).to_contain_text("3 samples")
    expect(status).to_contain_text("output.energized")
    expect(status).not_to_contain_text("stop.pressed")
    select.select_option("diy_nominal")
    expect(status).to_contain_text("No numeric signal samples for Standard operation")
    expect(chart).to_be_hidden()
    select.select_option("diy_safety")
    expect(chart).to_be_visible()

    pending = []
    page.route("**/api/simulate", lambda route: pending.append(route), times=1)
    rerun = page.get_by_role("button", name="Rerun safety simulation")
    with page.expect_request("**/api/simulate"):
        rerun.click()
    expect(chart).to_be_hidden()
    expect(select).to_be_hidden()
    pending[0].fulfill(status=503, json={})
    expect(page.locator("#twin-safety-summary")).to_contain_text("HTTP 503")
    expect(chart).to_be_hidden()
    expect(page.get_by_role("button", name="Practice guided wiring", exact=True)).to_be_enabled()
    expect(rerun).to_have_class("btn-primary")
    rerun.click()
    expect(chart).to_be_visible()

    page.get_by_text("View or edit the Python controller", exact=True).click()
    page.get_by_role("textbox", name="Controller Python code editor").fill("# changed")
    expect(chart).to_be_hidden()
    expect(select).to_be_hidden()
    expect(status).to_have_text("Run the simulation to see its scenario traces.")


def test_simulation_oscilloscope_accepts_a_legacy_unlabelled_trace(page, studio_url):
    expect = playwright.expect
    page.route(
        "**/api/simulate",
        lambda route: trace_response(
            route,
            waveforms={
                "times": [0, 1],
                "series": {"legacy.value": [0, 1]},
            },
        ),
    )
    open_shuttle_telemetry(page, studio_url)
    expect(page.locator("#osc-sandbox")).to_have_attribute(
        "aria-label", "Default trace from this run oscilloscope waveform"
    )
    expect(page.locator("#sandbox-trace-status")).to_contain_text("legacy.value")


def test_simulation_oscilloscope_prefers_a_recorded_failed_scenario_over_nominal_and_behavior(page, studio_url):
    expect = playwright.expect
    behavior_id = "studio_pir_outputs_follow_motion_v1"
    nominal = {"times": [0, 0.1], "series": {"output.value": [0, 1]}}
    safety = {"times": [0.1, 0.7], "series": {"stop.pressed": [0, 1]}}
    behavior = {"times": [0, 0.9], "series": {"output.energized": [0, 1]}}
    page.route(
        "**/api/simulate",
        lambda route: trace_response(
            route,
            waveforms=behavior,
            scenario_waveforms={"diy_nominal": nominal, "diy_safety": safety, behavior_id: behavior},
            simulation_safety={"status": "failed"},
            requested_behavior={"status": "failed", "scenario": behavior_id},
            result={
                "objective": 0.5,
                "functional_score": 0.5,
                "safety_score": 0,
                "integrity_ok": True,
                "crash_safe": False,
                "scenario_results": [
                    {"scenario_id": "diy_nominal", "passed": True},
                    {"scenario_id": "diy_safety", "passed": False},
                    {"scenario_id": behavior_id, "passed": True},
                ],
            },
        ),
    )
    open_shuttle_telemetry(page, studio_url)
    select = page.get_by_role("combobox", name="Simulation scenario")
    expect(select).to_have_value("diy_safety", timeout=1800)
    status = page.locator("#sandbox-trace-status")
    expect(status).to_contain_text("Failed scenario")
    expect(status).to_contain_text("stop.pressed")
    select.select_option("diy_nominal")
    expect(status).to_contain_text("Passed scenario")
    expect(status).to_contain_text("output.value")

    page.get_by_role("button", name="Edit Python controller", exact=True).click()
    expect(page.get_by_role("textbox", name="Controller Python code editor")).to_be_focused()


CONVEYOR_REPLAY = "#replay?task=blind_seismic_009&scenario=blind1_hidden_double_quake"


def open_recorded_conveyor(page, studio_url):
    page.goto(f"{studio_url}/{CONVEYOR_REPLAY}")
    page.get_by_role("button", name="Inspect PiGuard's program").click()


def test_recorded_conveyor_reports_known_pi_wiring_conflicts_separately_from_simulation(
    page, studio_url, stub_simulation
):
    expect = playwright.expect
    if stub_simulation:
        page.route(
            "**/api/simulate",
            lambda route: trace_response(
                route,
                solved=True,
                electrical_validity={"status": "unverified"},
                requested_behavior={"status": "passed"},
                physical_qualification={"status": "unverified"},
            ),
            times=1,
        )
    with page.expect_response("**/api/simulate") as simulated:
        open_recorded_conveyor(page, studio_url)
    assert simulated.value.ok
    result = simulated.value.json()
    assert result["task_id"] == "blind_seismic_009"
    assert result["simulation_safety"]["status"] == result["requested_behavior"]["status"] == "passed"
    if not stub_simulation:
        assert result["simulation_safety"]["execution_source"] == "local_sandbox"
        assert result["simulation_safety"]["scenarios"]
    states = page.locator("#twin-verification-states")
    expect(states.get_by_text("Pi wiring · Wiring changes needed", exact=True)).to_be_visible(timeout=20000)
    expect(states.get_by_text("Simulation safety · Passed", exact=True)).to_be_visible()
    expect(states.get_by_text("Requested behavior · Passed", exact=True)).to_be_visible()
    expect(states.get_by_text("Physical qualification · No hardware test recorded", exact=True)).to_be_visible()

    note = page.locator("#twin-pi-wiring-note")
    expect(note).to_contain_text("BCM 5 and 13")
    expect(note).to_contain_text("I²C 0x27")
    expect(note).to_contain_text("feedback console")

    page.get_by_text("View or edit the Python controller", exact=True).click()
    page.get_by_role("textbox", name="Controller Python code editor").fill("# changed")
    expect(note).to_be_hidden()
    expect(note).to_be_empty()
    expect(states).to_be_empty()


@pytest.mark.parametrize(
    "steps",
    [
        [],
        [{"bus": "i2c", "i2c_address": "0x48", "device_type": "adc"}],
        [{"bus": "i2c", "i2c_address": "0x27", "device_type": "lcd1602", "shared_with": "console.lcd"}],
    ],
    ids=["missing-wiring", "other-i2c-address", "shared-lcd"],
)
def test_unverified_recorded_wiring_does_not_infer_a_conflict(page, studio_url, steps):
    def replace_wiring_steps(route):
        project = route.fetch().json()
        project["bringup"]["steps"] = steps
        route.fulfill(json=project)

    page.route("**/api/studio/project/blind_seismic_009", replace_wiring_steps)
    page.route(
        "**/api/simulate",
        lambda route: trace_response(
            route,
            electrical_validity={"status": "unverified"},
            requested_behavior={"status": "passed"},
            physical_qualification={"status": "unverified"},
        ),
    )
    open_recorded_conveyor(page, studio_url)
    states = page.locator("#twin-verification-states")
    playwright.expect(states.get_by_text("Pi wiring · Not verified for this Pi", exact=True)).to_be_visible(
        timeout=2000
    )
    playwright.expect(
        states.get_by_text("Physical qualification · No hardware test recorded", exact=True)
    ).to_be_visible()
    playwright.expect(page.locator("#twin-pi-wiring-note")).to_be_hidden()
    playwright.expect(page.locator("#twin-safety-summary")).to_contain_text("This simulation passed")
