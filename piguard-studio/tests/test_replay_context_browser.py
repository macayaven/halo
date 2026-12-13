"""The replay chart explains recorded projects, signals, and outcomes in context."""

import re

import pytest
from test_workbench_browser import playwright


@pytest.mark.parametrize(
    ("task", "scenario", "goal", "parts"),
    [
        ("blind_seismic_009", "blind1_visible", r"revers", ["Seismic IMU sensor", "Conveyor motor"]),
        ("blind_turret_002", "blind3_visible", r"track|motion", ["Distance sensor", "Positioning servo"]),
        ("blind_vent_003", "blind2_visible", r"cool|temperature|vent", ["Chamber climate sensor", "Damper servo"]),
        ("blind_disp_004", "blind4_visible", r"badge|dispens", ["RFID badge reader", "Stage stepper"]),
        ("fresh4050_blind_seismic_007", "blind1_visible", r"revers", ["IMU pitch sensor", "Conveyor motor"]),
        ("fresh4050_blind_vent_010", "blind2_hidden_dht_burst", r"temperature|vent", ["Damper servo", "Blower relay"]),
    ],
)
def test_replay_chart_context_describes_the_selected_project_and_its_parts(
    page, studio_url, task, scenario, goal, parts
):
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{studio_url}/#replay?task={task}&scenario={scenario}")
    expect = playwright.expect
    expect(page.get_by_role("combobox", name="Recorded task")).to_have_value(task)
    project_name = page.locator("#arena-prompt-title").inner_text()
    expect(page.locator("#arena-chart-project-name")).to_have_text(project_name)
    project = page.locator("#arena-chart-project")
    expect(project).to_be_visible()
    expect(project).to_contain_text(re.compile(goal, re.I))
    inventory = page.locator("#arena-chart-parts")
    for device in parts:
        expect(inventory).to_contain_text(device)
    assert page.evaluate("document.documentElement.scrollWidth") == 390


def test_replay_chart_context_updates_when_the_signal_and_scenario_change(page, studio_url):
    page.goto(f"{studio_url}/#replay?task=blind_seismic_009&scenario=blind1_visible")
    expect = playwright.expect
    signals = page.get_by_role("combobox", name="Recorded signal")
    description = page.locator("#arena-signal-description")
    expect(description).to_contain_text(re.compile(r"motor.*0%.*100%", re.I))
    expect(signals).to_have_accessible_description(re.compile(r"motor.*0%.*100%", re.I))
    signals.select_option("motion_imu.tilt_deg")
    expect(description).to_contain_text(re.compile(r"tilt.*degrees", re.I))
    expect(signals).to_have_accessible_description(re.compile(r"tilt.*degrees", re.I))
    signals.select_option("siren_buzzer.active")
    expect(description).to_contain_text(re.compile(r"tilt.*alarm|alarm.*tilt", re.I))
    expect(signals).to_have_accessible_description(re.compile(r"\bOn\b.*\bOff\b|\bOff\b.*\bOn\b", re.I))

    outcomes = page.locator("#arena-chart-outcomes li")
    expect(outcomes).to_have_count(2)
    original = outcomes.filter(has_text="Original")
    piguard = outcomes.filter(has_text="PiGuard")
    expect(original).to_contain_text(re.compile(r"revers.*(?:too soon|pause|wait|dead.?time)", re.I))
    expect(piguard).to_contain_text(re.compile(r"passed", re.I))
    scenario = page.locator("#arena-chart-scenario")
    expect(scenario).to_contain_text("Tremor and stop")
    expect(page.locator("#arena-chart-gap-note")).to_contain_text(re.compile(r"no sample.*gap", re.I))
    page.get_by_role("combobox", name="Recorded scenario").select_option("blind1_hidden_estop_dwell")
    expect(scenario).to_contain_text("Stop mid-reversal")
    expect(original).to_contain_text(re.compile(r"recover|resum", re.I))
    expect(original).not_to_contain_text(re.compile(r"too soon|dead.?time", re.I))
    expect(piguard).to_contain_text(re.compile(r"passed", re.I))


def test_replay_chart_keeps_missing_samples_and_missing_results_separate_from_failures(page, studio_url):
    capture = next(
        item for item in page.request.get(f"{studio_url}/api/replays").json() if item["task_id"] == "blind_seismic_009"
    )
    original_scenarios = capture["unsafe_eval"]["scenario_results"]
    visible = next(result for result in original_scenarios if result["scenario_id"] == "blind1_visible")
    visible["trace_preview"] = []
    capture["unsafe_eval"]["scenario_results"] = [
        result for result in original_scenarios if result["scenario_id"] != "blind1_hidden_estop_dwell"
    ]
    page.route("**/api/replays", lambda route: route.fulfill(json=[capture]))
    page.goto(f"{studio_url}/#replay?task=blind_seismic_009&scenario=blind1_visible")
    expect = playwright.expect
    outcomes = page.locator("#arena-chart-outcomes li")
    original = outcomes.filter(has_text="Original")
    piguard = outcomes.filter(has_text="PiGuard")
    expect(page.locator("#arena-trace-baseline")).to_contain_text("No recorded trace samples")
    expect(original).to_contain_text(re.compile(r"revers.*(?:too soon|pause|wait|dead.?time)", re.I))
    expect(piguard).to_contain_text(re.compile(r"passed", re.I))

    page.get_by_role("combobox", name="Recorded scenario").select_option("blind1_hidden_estop_dwell")
    expect(original).to_contain_text(re.compile(r"unavailable|no .*result|no .*record", re.I))
    expect(original).not_to_contain_text(re.compile(r"passed|no (?:safety )?violations", re.I))
    expect(piguard).to_contain_text(re.compile(r"passed", re.I))


@pytest.mark.parametrize(
    ("task", "scenario", "detail"),
    [
        ("blind_vent_003", "blind2_visible", r"bench|draft|no .*submitted"),
        ("blind_turret_002", "blind3_visible", r"motion|track|respond"),
        ("blind_disp_004", "blind4_visible", r"startup error.*undefined.*initial state"),
        ("fresh4050_blind_vent_010", "blind2_hidden_dht_burst", r"missed.*damper"),
    ],
)
def test_replay_chart_explains_the_selected_scenario_outcome(page, studio_url, task, scenario, detail):
    page.goto(f"{studio_url}/#replay?task={task}&scenario={scenario}")
    expect = playwright.expect
    original = page.locator("#arena-chart-outcomes li").filter(has_text="Original")
    expect(original).to_contain_text(re.compile(detail, re.I))
    if task == "blind_disp_004":
        expect(page.locator("#arena-trace-baseline")).to_contain_text(re.compile(r"1 of 1|one .*sample", re.I))
