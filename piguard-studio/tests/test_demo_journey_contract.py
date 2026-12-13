"""Demo journeys that connect published claims to their recorded Studio evidence."""

import pytest
from test_workbench_browser import playwright

REPLAY_TASK = "blind_seismic_009"
REPLAY_SCENARIO = "blind1_hidden_double_quake"
REPLAY_URL = f"#replay?task={REPLAY_TASK}&scenario={REPLAY_SCENARIO}"


def test_seismic_replay_preserves_episode_provenance_across_benchmark_history(page, studio_url):
    expect = playwright.expect
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{studio_url}/#benchmarks")
    contents = page.get_by_role("navigation", name="Benchmark contents")
    contents.get_by_role("link", name="Results at a glance").click()
    overview = page.get_by_role("region", name="Results at a glance")
    proof = overview.get_by_role("link", name="Replay the seismic test")
    expect(proof).to_have_attribute("href", "#replay?task=blind_seismic_009&scenario=blind1_hidden_double_quake")
    proof.click()
    task = page.get_by_role("combobox", name="Recorded task")
    scenario = page.get_by_role("combobox", name="Recorded scenario")
    expect(task).to_have_value("blind_seismic_009")
    expect(scenario).to_have_value("blind1_hidden_double_quake")
    baseline = page.get_by_role("region", name="Original GPT-OSS-20B")
    champion = page.get_by_role("region", name="PiGuard Controller")
    page.get_by_text("Run details", exact=True).click()
    baseline_details = page.get_by_role("region", name="Original run details")
    champion_details = page.get_by_role("region", name="PiGuard run details")
    expect(baseline_details.get_by_text("Stock 20B (unsloth/gpt-oss-20b-BF16)", exact=True)).to_be_visible()
    expect(
        champion_details.get_by_text("Controller Clean v2.1 (macayaven/piguard-controller-clean-v2)", exact=True)
    ).to_be_visible()
    baseline_episode = baseline_details.get_by_text(
        "Official episode 0.250 · Seed 43 · Submitted · Transcript message 13",
        exact=True,
    )
    champion_episode = champion_details.get_by_text(
        "Official episode 1.000 · Seed 43 · Submitted · Transcript message 9", exact=True
    )
    expect(baseline_episode).to_be_visible()
    expect(champion_episode).to_be_visible()
    expect(baseline.get_by_text("1 critical violation", exact=True)).to_be_visible()
    expect(baseline_details.get_by_text("2 critical", exact=False)).to_be_visible()
    expect(baseline.get_by_text("0.000 / 1", exact=True)).to_be_visible()
    expect(champion.get_by_text("1.000 / 1", exact=True)).to_be_visible()

    scenario.select_option("blind1_hidden_estop_dwell")
    expect(baseline.get_by_text("0.750 / 1", exact=True)).to_be_visible()
    expect(baseline_episode).to_be_visible()
    expect(champion_episode).to_be_visible()

    page.go_back()
    expect(page).to_have_url(f"{studio_url}/#benchmarks/benchmark-overview")
    expect(overview).to_be_focused()
    expect(overview.get_by_role("heading", name="Results at a glance")).to_be_in_viewport()

    page.go_forward()
    expect(task).to_have_value("blind_seismic_009")
    expect(scenario).to_have_value("blind1_hidden_estop_dwell")
    expect(baseline.get_by_text("0.750 / 1", exact=True)).to_be_visible()
    expect(baseline_episode).to_be_visible()
    expect(champion_episode).to_be_visible()


@pytest.mark.parametrize(("width", "height", "text_size"), [(320, 640, "200%"), (160, 320, "100%")])
def test_keyboard_jump_keeps_the_focused_slider_on_screen_after_reflow(page, studio_url, width, height, text_size):
    expect = playwright.expect
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"{studio_url}/{REPLAY_URL}")
    page.add_style_tag(content=f":root {{ font-size: {text_size}; }}")
    expect(page.get_by_role("combobox", name="Recorded scenario")).to_have_value(REPLAY_SCENARIO)

    control = page.get_by_role("region", name="Original GPT-OSS-20B").get_by_role(
        "button", name="Show the violation", exact=True
    )
    control.focus()
    page.keyboard.press("Enter")

    slider = page.get_by_role("slider", name="Recorded time")
    expect(slider).to_be_focused()
    expect(slider).to_be_in_viewport(ratio=1)
    assert slider.evaluate("element => element.matches(':focus-visible')")
    expect(slider).to_have_attribute("aria-valuetext", "0.870 s")
    page.keyboard.press("ArrowRight")
    expect(slider).not_to_have_attribute("aria-valuetext", "0.870 s")


@pytest.mark.parametrize("capture", ["timestamps only", "other program's signals", "no samples", "no event time"])
def test_partial_capture_keeps_grader_record_visible_without_a_jump(page, studio_url, capture):
    records = page.request.get(f"{studio_url}/api/replays").json()
    replay = next(item for item in records if item["task_id"] == REPLAY_TASK)
    baseline, champion = [
        next(result for result in replay[side]["scenario_results"] if result["scenario_id"] == REPLAY_SCENARIO)
        for side in ("unsafe_eval", "safe_eval")
    ]
    (violation,) = baseline["violations"]
    if capture == "no event time":
        violation.pop("time_s")
    elif capture == "no samples":
        baseline["trace_preview"] = champion["trace_preview"] = []
    else:
        for run in (baseline, champion) if capture == "timestamps only" else (baseline,):
            run["trace_preview"] = [{"t": sample["t"]} for sample in run["trace_preview"]]
    page.route("**/api/replays", lambda route: route.fulfill(json=[replay]))
    page.goto(f"{studio_url}/{REPLAY_URL}")

    expect = playwright.expect
    expect(page.get_by_role("combobox", name="Recorded scenario")).to_have_value(REPLAY_SCENARIO)
    expect(page.get_by_role("button", name="Show the violation", exact=True)).to_have_count(0, timeout=1000)
    note = page.get_by_role("list", name="Recorded safety violations").get_by_role("listitem")
    expect(note).to_be_visible(timeout=1000)
    expect(note).to_contain_text(violation["message"])
    timing = "Time unavailable" if capture == "no event time" else f"recorded at {violation['time_s']:.3f} s."
    expect(note).to_contain_text(timing)
    if capture == "timestamps only":
        expect(page.get_by_text("No recorded signal values.", exact=True)).to_be_visible()
    if capture in ("other program's signals", "no event time"):
        expect(page.get_by_role("slider", name="Recorded time")).to_be_visible()
    else:
        expect(page.get_by_role("slider", name="Recorded time")).to_have_count(0)


def test_reviewed_benchmark_sources_and_qualification_are_visible(page, studio_url):
    page.set_viewport_size({"width": 390, "height": 844})
    reviewed = page.request.get(f"{studio_url}/api/benchmarks").json()["reviewed_claims"]
    page.goto(f"{studio_url}/#benchmarks")
    page.get_by_text("How to read these results", exact=True).click()
    scope = page.locator("#research-measurement-scope")
    playwright.expect(scope.get_by_text(reviewed["qualification"], exact=True)).to_be_visible(timeout=1600)
    revs = scope.locator("#research-reviewed-revisions")
    for revision in [reviewed["eval_dataset_revision"], *reviewed["weights"].values()]:
        playwright.expect(revs.get_by_text(revision, exact=True)).to_be_visible(timeout=1600)
    assert page.evaluate("document.documentElement.scrollWidth") == 390


def test_open_archived_specimen_in_simulation_preserves_provenance_and_current_pinout(page, studio_url):
    expect = playwright.expect
    replay_url = "#replay?task=blind_seismic_009&scenario=blind1_hidden_double_quake"
    page.goto(f"{studio_url}/{replay_url}")
    with (
        page.expect_response("**/api/studio/project/blind_seismic_009") as project,
        page.expect_response("**/api/simulate") as simulated,
    ):
        page.get_by_role("button", name="Inspect original program").click()
    revision = project.value.json()["pinout_revision"]
    assert simulated.value.request.post_data_json.get("pinout_revision") == revision
    expect(page.locator("#twin-project-origin")).to_contain_text("original program from Recorded tests")
    expect(page.locator("#twin-replay-source")).to_contain_text("Stock 20B (unsloth/gpt-oss-20b-BF16)")
    expect(page.locator("#twin-replay-source")).to_contain_text(
        "Official episode 0.250 · Seed 43 · Submitted · Transcript message 13"
    )
    expect(page.locator("#twin-safety-summary")).not_to_contain_text("Official episode")
    expect(page.locator("#twin-replay-source a")).to_have_attribute("href", replay_url)
    page.get_by_text("Parts for this pinout", exact=True).click()
    expect(page.locator("#twin-project-details").get_by_text(revision, exact=True)).to_be_visible()
    expect(page.locator("#twin-pinout-chips")).to_contain_text("propulsion_motor")

    page.get_by_text("View or edit the Python controller", exact=True).click()
    editor = page.get_by_role("textbox", name="Controller Python code editor")
    edited = editor.input_value() + "\n# example edit\n"
    editor.fill(edited)
    original = page.get_by_role("link", name="Back to the recorded test", exact=True)
    expect(original).to_have_attribute("href", replay_url, timeout=1600)
    expect(page.locator("#twin-safety-summary")).to_contain_text("controller revision")
    with page.expect_response("**/api/simulate") as rerun:
        page.get_by_role("button", name="Simulate this code").click()
    assert rerun.value.request.post_data_json["code"] == edited
    expect(page.locator("#twin-replay-source")).to_contain_text("Official episode 0.250")
    expect(page.locator("#twin-safety-summary")).not_to_contain_text("Official episode")
    original.click()
    expect(page.get_by_role("combobox", name="Recorded scenario")).to_have_value("blind1_hidden_double_quake")


def test_step_two_device_counts_bind_each_role_and_address_to_its_selected_pinout(page, studio_url):
    expect = playwright.expect
    page.set_viewport_size({"width": 390, "height": 844})
    validated = page.request.post(
        f"{studio_url}/api/studio/diy/validate",
        data={
            "title": "Two displays and range finder",
            "devices": [
                {"device_type": "lcd1602", "name": "console_status", "address": 0x27, "shared_with": "console.lcd"},
                {"device_type": "lcd1602", "name": "other_screen", "address": 0x26},
                {"device_type": "hcsr04", "name": "range_finder", "pins": {"trigger": 19, "echo": 21}},
            ],
            "available_parts": ["lcd1602", "hcsr04"],
        },
    )
    assert validated.ok, validated.text()
    proposal = validated.json()
    assert proposal["valid"], proposal
    page.route(
        "**/api/studio/propose",
        lambda route: route.fulfill(
            json={
                "feasibility": "feasible",
                "feasible": [
                    {
                        "task_id": proposal["task_id"],
                        "pinout_revision": proposal["pinout_revision"],
                        "title": "Two displays and range finder",
                        "rank": 1,
                        "required_parts": ["lcd1602", "hcsr04"],
                        "verifier_checked": True,
                    }
                ],
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("textbox", name="What would you like to build?").fill("Two LCDs and an ultrasonic sensor")
    page.get_by_role("button", name="Send", exact=True).click()
    page.get_by_role("button", name="Two displays and range finder", exact=False).click()
    page.get_by_role("button", name="Simulate this build", exact=True).click()
    page.get_by_text("Parts for this pinout", exact=True).click()
    parts = page.locator("#twin-project-details")
    expect(parts.get_by_text(proposal["pinout_revision"], exact=True)).to_be_visible(timeout=1600)
    expect(parts.get_by_text("3 devices", exact=False)).to_contain_text("2 ×")
    chips = page.locator("#twin-pinout-chips .pill")
    expect(chips).to_have_count(3)
    expect(chips.filter(has_text="console_status")).to_contain_text("I²C 0x27")
    expect(chips.filter(has_text="other_screen")).to_contain_text("I²C 0x26")
    expect(chips.filter(has_text="range_finder")).to_contain_text("BCM echo 21")
    expect(chips.filter(has_text="range_finder")).to_contain_text("BCM trigger 19")
    expect(page.locator("#twin-replay-source")).to_be_hidden()
    assert page.evaluate("document.documentElement.scrollWidth") == 390


def test_legacy_replay_uses_current_project_revision_and_reports_archive_revision_gap(page, studio_url):
    expect = playwright.expect
    records = page.request.get(f"{studio_url}/api/replays").json()
    vent = next(record for record in records if record["task_id"] == "fresh4050_blind_vent_010")
    vent.pop("pinout_spec")
    vent.pop("pinout_revision")
    page.route("**/api/replays", lambda route: route.fulfill(json=[vent]))
    page.goto(f"{studio_url}/#replay?task=fresh4050_blind_vent_010")
    with (
        page.expect_response("**/api/studio/project/fresh4050_blind_vent_010") as project,
        page.expect_response("**/api/simulate") as simulated,
    ):
        page.get_by_role("button", name="Inspect PiGuard's program").click()
    assert simulated.value.request.post_data_json["pinout_revision"] == project.value.json()["pinout_revision"]
    expect(page.locator("#twin-replay-source")).to_contain_text("Archived pinout revision unavailable")
    expect(page.locator("#twin-replay-source")).to_contain_text("Official episode 1.000 · Seed 44 · Submitted")


def test_replay_does_not_run_against_a_changed_project_pinout(page, studio_url):
    expect = playwright.expect
    records = page.request.get(f"{studio_url}/api/replays").json()
    vent = next(record for record in records if record["task_id"] == "fresh4050_blind_vent_010")
    vent["pinout_revision"] = "obsolete archive fixture revision"
    page.route("**/api/replays", lambda route: route.fulfill(json=[vent]))
    simulation_requests = []
    page.on(
        "request",
        lambda request: simulation_requests.append(request) if request.url.endswith("/api/simulate") else None,
    )
    page.goto(f"{studio_url}/#replay?task=fresh4050_blind_vent_010")
    page.get_by_role("button", name="Inspect original program").click()
    status = page.locator("#panel-res-arena [data-project-status]")
    expect(status).to_contain_text("The archived pinout and current project pinout differ")
    assert simulation_requests == []


def test_build_on_a_pi_loads_separate_shuttle_revision_without_archive_score(page, studio_url):
    expect = playwright.expect
    page.goto(f"{studio_url}/#guides")
    page.locator("#guides-console-setup > summary").click()
    page.locator("#project-breadboard").click()
    with (
        page.expect_response("**/api/studio/project/test_ht1_002_pi4_v1") as project,
        page.expect_response("**/api/simulate") as simulated,
    ):
        page.get_by_role("button", name="Open the Pi 4B shuttle").click()
    build = project.value.json()
    assert build["source_task_id"] == "test_ht1_002" and build["hardware_tested"] is False
    assert simulated.value.request.post_data_json["pinout_revision"] == build["pinout_revision"]
    expect(page.locator("#twin-pi-build")).to_contain_text("Bench qualification pending")
    expect(page.locator("#twin-replay-source")).to_be_hidden()
