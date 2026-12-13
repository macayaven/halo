"""Model identity, pinout handoff and Architect results in the real Studio UI."""

import re

import pytest
from test_workbench_browser import disable_webgl, open_captured_champion, playwright

expect = playwright.expect
ARCHITECT = "macayaven/piguard-architect-clean-v2"
CONTROLLER = "macayaven/piguard-controller-clean-v2"
TEACHER = "openai/gpt-oss-120b"


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"verifier_calls": 5, "native_verifier_calls": 2}, "5 wiring checks (2 requested by the planner)"),
        ({"verifier_calls": 1, "native_verifier_calls": 0}, "1 wiring check"),
        ({"verifier_calls": 3}, "3 wiring checks"),
    ],
)
def test_architect_transcript_attributes_only_observed_tool_calls(page, studio_url, counts, expected):
    page.route(
        "**/api/studio/propose",
        lambda route: route.fulfill(
            json={
                "planner_backend": "architect_vllm+verifier_tool",
                "planner_model": ARCHITECT,
                "assistant_reply": "I checked the proposed wiring.",
                "feasible": [],
                **counts,
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    page.locator("#propose-input").fill("Design a low-voltage greenhouse monitor")
    page.get_by_role("button", name="Send", exact=True).click()
    page.get_by_text("How this reply was checked", exact=True).click()
    receipt = page.get_by_role("region", name="Conversation transcript").get_by_text(
        re.compile(r"Reported model:.*" + re.escape(expected) + r"$"),
    )
    expect(receipt).to_be_visible()
    if not counts.get("native_verifier_calls"):
        expect(receipt).not_to_contain_text("requested by the planner")


@pytest.mark.parametrize("width", (320, 375, 1280))
def test_architect_results_use_eligible_counts_and_native_headers(page, studio_url, width):
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"{studio_url}/#benchmarks")
    page.get_by_text("Architect results and training", exact=True).click()
    results = page.get_by_role("region", name="PiGuard Architect results", exact=True)
    expect(results.get_by_text("288/300", exact=True)).to_be_visible(timeout=5000)
    expect(results.get_by_text("360 episodes", exact=False)).to_be_visible()
    expect(results.get_by_text("297/300", exact=True)).to_be_visible()
    general_results = results.get_by_role("region", name="General capability", exact=True)
    expect(general_results.get_by_text("90.25%", exact=True)).to_be_visible()

    comparison = results.get_by_role(
        "table", name="Held-out design and refusal results (120 tasks × 3 runs)", exact=True
    )
    hardware = comparison.get_by_role("row").filter(has_text="Verified hardware design")
    expect(hardware).to_contain_text("52/300")
    reference = hardware.get_by_role("cell").last
    expect(reference).to_contain_text("254/300")
    if width == 1280:
        expect(comparison.get_by_role("columnheader", name="GPT-OSS-120B reference")).to_have_attribute("scope", "col")
    else:
        expect(reference).to_have_accessible_name(re.compile(r"^GPT-OSS-120B reference: 254/300"))
    minimum = comparison.get_by_role("row").filter(has_text="Minimalism rubric")
    expect(minimum).to_contain_text("124/126")
    expect(minimum).to_contain_text("10/126")
    slices = results.get_by_role("table", name="Results across all 8 Architect task categories", exact=True)
    expect(slices.get_by_role("row").filter(has_text="Multiple actuators")).to_contain_text("49/54")
    general = general_results.get_by_role("table", name="Paired six-suite capability audit", exact=True)
    mmlu = general.get_by_role("row").filter(has_text="MMLU-400")
    expect(mmlu.get_by_role("cell")).to_have_text(["328/400 (82.00%)", "341/400 (85.25%)"])
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")


def prepare_architect_proposal(
    page,
    studio_url,
    *,
    controller_backend="controller_vllm",
    observed_planner=ARCHITECT,
    planner_backend="architect_vllm+verifier_tool",
    planner_fallback=False,
):
    parts = ["dht11", "button", "servo_sg90"]
    defaults = page.request.post(f"{studio_url}/api/studio/diy/defaults", data={"part_ids": parts}).json()
    validated = page.request.post(
        f"{studio_url}/api/studio/diy/validate",
        data={"devices": defaults["devices"], "available_parts": parts, "title": "Verified vent"},
    ).json()
    assert validated["valid"], validated.get("violations")
    task = validated["task_id"]
    project = page.request.get(f"{studio_url}/api/studio/project/{task}").json()
    revision = project["pinout_revision"]
    controller = {"controller_vllm": CONTROLLER, "nebius_gptoss_120b": TEACHER}.get(controller_backend)
    page.route(
        "**/api/health",
        lambda route: route.fulfill(
            json={
                "tasks_loaded": 120,
                "whitecircle_live": False,
                "planner_llm_live": True,
                "architect_live": True,
                "architect_model": ARCHITECT,
                "planner_backend": "architect_vllm",
                "planner_model": ARCHITECT,
                "controller_live": controller == CONTROLLER,
                "controller_model": CONTROLLER,
                "controller_backend": controller_backend,
                "controller_active_model": controller,
            }
        ),
    )
    page.route(
        "**/api/studio/propose",
        lambda route: route.fulfill(
            json={
                "effective_brief": "Prototype a greenhouse vent",
                "planner_backend": planner_backend,
                "planner_model": observed_planner,
                "planner_fallback_used": planner_fallback,
                "verifier_calls": 1,
                "feasible": [
                    {
                        "task_id": task,
                        "pinout_revision": revision,
                        "title": "Verified vent",
                        "required_parts": ["dht11", "servo_sg90"],
                        "verifier_checked": True,
                    }
                ],
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    page.get_by_text("Planner connection", exact=True).click()
    expect(page.get_by_text(f"Configured: {ARCHITECT}", exact=False)).to_be_visible()
    page.get_by_text("Planner connection", exact=True).click()
    page.locator("#propose-input").fill("Prototype a greenhouse vent")
    page.get_by_role("button", name="Send", exact=True).click()
    page.get_by_text("How this reply was checked", exact=True).click()
    expect(page.get_by_text(f"Reported model: {observed_planner}", exact=False)).to_be_visible()
    page.get_by_text("How this reply was checked", exact=True).click()
    page.get_by_role("button", name=re.compile(r"Verified vent.*Pinout checked")).click()
    page.get_by_role("button", name="Simulate this build", exact=True).click()
    expect(page.get_by_role("heading", name="Safety simulation")).to_be_visible()
    return project


def test_substitute_models_follow_the_selected_build_and_generated_code(page, studio_url):
    backup_planner = "example/design-backup"
    backup_controller = "example/code-backup"
    project = prepare_architect_proposal(
        page,
        studio_url,
        planner_backend="architect_openai+verifier_tool",
        observed_planner=backup_planner,
        planner_fallback=True,
    )
    expect(page.locator("#twin-plan-origin")).to_contain_text("Backup planner proposed this build.")
    revision = project["pinout_revision"]
    code = project["starter_code"]
    simulation = page.request.post(
        f"{studio_url}/api/simulate",
        data={
            "task_id": project["task_id"],
            "pinout_revision": revision,
            "code": code,
            "use_whitecircle": False,
        },
    ).json()
    page.route(
        "**/api/generate",
        lambda route: route.fulfill(
            json={
                "provider": "controller_openai",
                "model": backup_controller,
                "fallback_used": True,
                "code": code,
                "pinout_revision": revision,
                "simulation": simulation,
            }
        ),
    )
    page.get_by_role("button", name="Generate with the Controller", exact=True).click()
    expect(page.locator("#twin-project-origin")).to_contain_text("generated by Backup controller")
    page.get_by_text("Controller model and provider", exact=True).click()
    expect(page.locator("#controller-observed")).to_contain_text(backup_controller)
    expect(page.locator("#controller-observed")).to_contain_text("Backup endpoint")
    expect(page.get_by_role("button", name="Continue to guided wiring")).to_be_enabled()


def test_portable_primary_and_backup_are_visible_only_in_connection_details(page, studio_url):
    page.route(
        "**/api/health",
        lambda route: route.fulfill(
            json={
                "tasks_loaded": 120,
                "planner_llm_live": True,
                "architect_live": True,
                "planner_backend": "architect_openai",
                "planner_model": ARCHITECT,
                "planner_fallback_configured": True,
                "planner_fallback_model": "example/design-backup",
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    config = page.locator("#planner-config")
    expect(config).to_be_hidden()
    page.get_by_text("Planner connection", exact=True).click()
    expect(config).to_contain_text("System Architect")
    expect(config).to_contain_text(f"Configured: {ARCHITECT}")
    expect(config).to_contain_text("Backup: example/design-backup")


def test_selected_proposal_carries_its_actual_source_to_the_controller_page(page, studio_url):
    page.set_viewport_size({"width": 375, "height": 860})
    prepare_architect_proposal(
        page,
        studio_url,
        controller_backend=None,
        observed_planner=TEACHER,
        planner_backend="nebius_gptoss_120b+verifier_tool",
    )
    outcome = page.get_by_role("article", name="Safety simulation")
    expect(outcome.get_by_text(re.compile(r"Nebius.*Pinout checked"))).to_be_visible()
    expect(outcome.get_by_text(re.compile(r"Starter Python controller"))).to_be_visible()
    expect(outcome.get_by_role("button", name=re.compile("Generate with the Controller"))).to_have_count(0)
    expect(outcome.get_by_role("button", name="Continue to guided wiring")).to_be_enabled()
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")


def test_simulation_displays_the_scenarios_that_actually_ran(page, studio_url):
    prepare_architect_proposal(page, studio_url)
    outcome = page.get_by_role("article", name="Safety simulation")
    scenarios = outcome.locator("#twin-safety-checklist")
    expect(scenarios.get_by_role("listitem")).to_have_count(2)
    expect(scenarios.get_by_role("listitem").first).to_contain_text(re.compile(r"Standard operation.*Passed"))
    expect(scenarios.get_by_role("listitem").last).to_contain_text(re.compile(r"Fault and shutdown.*Passed"))
    expect(outcome.get_by_text("Requested behavior · Untested", exact=True)).to_be_visible()
    expect(outcome.get_by_text("Simulation safety · Passed", exact=True)).to_be_visible()

    page.get_by_text("View or edit the Python controller", exact=True).click()
    page.get_by_role("textbox", name="Controller Python code editor").fill(
        "def run_controller(board, duration_s):\n    pass\n"
    )
    page.get_by_role("button", name="Simulate this code", exact=True).click()
    expect(outcome.get_by_text("Simulation safety · Failed", exact=True)).to_be_visible()
    expect(scenarios.get_by_role("listitem")).to_have_count(0)
    expect(outcome.get_by_role("button", name="Practice guided wiring")).to_be_enabled()
    expect(page.locator("#twin-download-pdf")).to_be_enabled()
    expect(outcome.get_by_text("Requested behavior · Untested", exact=True)).to_be_visible()


def test_a_proposal_with_no_check_receipt_is_not_marked_checked(page, studio_url):
    page.route(
        "**/api/studio/propose",
        lambda route: route.fulfill(
            json={
                "feasible": [{"task_id": "test_ht1_002", "title": "Legacy build"}],
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    page.locator("#propose-input").fill("Show a legacy build")
    page.get_by_role("button", name="Send", exact=True).click()
    row = page.get_by_role("button", name=re.compile("Legacy build"))
    expect(row).to_contain_text("Pinout check unavailable")
    row.click()
    expect(page.get_by_role("button", name="Simulate this build", exact=True)).to_be_enabled()


def test_generation_is_opt_in_pins_revision_and_uses_normal_simulation_gate(page, studio_url):
    generated = []
    simulations = []
    boards = []
    page.route("**/api/generate", lambda route: generated.append(route))
    page.on("request", lambda request: simulations.append(request) if request.url.endswith("/api/simulate") else None)
    page.on("request", lambda request: boards.append(request) if request.url.endswith("/api/mcp/board") else None)
    project = prepare_architect_proposal(page, studio_url)
    generate = page.get_by_role("button", name="Generate with the Controller", exact=True)
    expect(generate).to_be_enabled()
    expect(page.get_by_text("Starter Python controller", exact=False)).to_be_visible()
    expect(page.locator("#sandbox-verdict-badge")).to_have_text("Behavior untested")
    wiring = page.locator("#twin-go-3")
    expect(wiring).to_be_enabled()
    assert generated == []
    with page.expect_request("**/api/generate") as sent:
        generate.click()
    revision = project["pinout_revision"]
    task = project["task_id"]
    assert sent.value.post_data_json == {"task_id": task, "pinout_revision": revision}
    expect(wiring).to_be_disabled()
    code = "def run_controller(board, duration_s):\n    pass\n"
    generated[0].fulfill(
        json={
            "provider": "controller_vllm",
            "model": CONTROLLER,
            "pinout_revision": revision,
            "code": code,
            "simulation": {
                "task_id": task,
                "pinout_revision": revision,
                "solved": False,
                "waveforms": {},
                "static_warnings": [],
                "policy_verdicts": [],
                "result": {
                    "objective": 0.0,
                    "functional_score": 0.0,
                    "safety_score": 1.0,
                    "integrity_ok": True,
                    "crash_safe": True,
                    "total_violations": 0,
                    "scenario_results": [],
                },
            },
        }
    )
    expect(page.locator("#twin-project-origin")).to_contain_text("generated by PiGuard Controller")
    page.get_by_text("Controller model and provider", exact=True).click()
    expect(page.get_by_text(f"Reported model: {CONTROLLER}", exact=False)).to_be_visible()
    expect(page.get_by_text("Simulation did not pass", exact=True)).to_be_visible()
    expect(page.get_by_role("list", name="Simulated scenarios")).to_be_hidden()
    assert page.locator("#sandbox-editor").input_value() == code
    expect(wiring).to_be_enabled()

    starter = project["starter_code"] + "\n# A distinct controller revision."
    safe = page.request.post(
        f"{studio_url}/api/simulate",
        data={
            "task_id": task,
            "code": starter,
            "pinout_revision": revision,
            "use_whitecircle": False,
        },
    ).json()
    assert safe["simulation_safety"]["status"] == "passed"
    assert safe["requested_behavior"]["status"] == "untested" and safe["proof_id"] is None
    with page.expect_request("**/api/generate"):
        generate.click()
    generated[1].fulfill(
        json={
            "provider": "controller_vllm",
            "model": CONTROLLER,
            "pinout_revision": revision,
            "code": starter,
            "simulation": safe,
        }
    )
    expect(wiring).to_be_enabled()
    expect(page.locator("#sandbox-editor")).to_have_value(starter)
    assert [request.post_data_json["pinout_revision"] for request in simulations] == [revision]
    assert not boards


def test_fallback_is_named_and_a_late_generation_does_not_replace_edits(page, studio_url):
    generated = []
    page.route("**/api/generate", lambda route: generated.append(route))
    project = prepare_architect_proposal(
        page,
        studio_url,
        controller_backend="nebius_gptoss_120b",
        observed_planner=TEACHER,
    )
    generate = page.get_by_role("button", name="Generate with the Controller", exact=True)
    expect(page.locator("#controller-action-hint")).to_contain_text("Nebius")
    with page.expect_request("**/api/generate"):
        generate.click()
    editor = page.locator("#sandbox-editor")
    edit = "# Keep my local edit"
    editor.evaluate("(editor, value) => { editor.value = value; editor.dispatchEvent(new Event('input')); }", edit)
    with page.expect_response("**/api/generate"):
        generated[0].fulfill(
            json={
                "provider": "nebius_gptoss_120b",
                "model": TEACHER,
                "pinout_revision": project["pinout_revision"],
                "code": "# Stale response",
                "simulation": {},
            }
        )
    expect(editor).to_have_value(edit)
    expect(page.locator("#twin-project-origin")).to_contain_text("Locally edited")
    expect(page.get_by_text("Controller changed", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Practice guided wiring")).to_be_enabled()


def test_console_pin_conflict_guides_revising_without_opening_a_project(page, studio_url):
    page.route(
        "**/api/studio/propose",
        lambda route: route.fulfill(
            json={
                "planner_backend": "modal_architect_20b+verifier_tool",
                "planner_model": ARCHITECT,
                "feasibility": "infeasible",
                "feasible": [],
                "violations": [
                    {
                        "rule": "FEEDBACK_CONSOLE_PIN_CONFLICT",
                        "owner": "console.rgb",
                        "role": "vent.signal",
                        "pin": 13,
                        "message": "BCM 13 is reserved for the feedback console RGB LED.",
                    }
                ],
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    page.locator("#propose-input").fill("Put the vent control on GPIO 13")
    page.get_by_role("button", name="Send", exact=True).click()
    expect(page.get_by_text("Feedback console conflict", exact=True)).to_be_visible()
    expect(page.get_by_text("BCM 13 is reserved for the feedback console RGB LED.", exact=False)).to_be_visible()
    expect(page.get_by_text("Ask for a different GPIO pin or I²C address.", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Simulate this build")).to_have_count(0)


def test_archived_pairing_advertises_the_cli_dry_run(page, studio_url):
    open_captured_champion(page, studio_url)
    page.get_by_role("button", name="Continue to guided wiring").click()
    expect(page.get_by_role("button", name="Pair a rehearsal companion")).to_be_visible(timeout=2000)
    with page.expect_response(re.compile(r"/api/bringup/session$")) as paired:
        page.get_by_role("button", name="Pair a rehearsal companion").click()
    session = paired.value.json()
    assert session["evidence_mode"] == "simulation"
    expect(page.locator("#bringup-pair-cmd")).to_contain_text("--dry-run")
    expect(page.get_by_text("Paired wiring rehearsal", exact=True)).to_be_visible()
    heartbeat = f"{studio_url}/api/bringup/session/{session['session_id']}/heartbeat"
    device = {"X-PiGuard-Pairing-Secret": session["pairing_secret"]}
    pins = set()
    addresses = set()
    for step in session["state"]["steps"]:
        pins.update(step["expected_pins"])
        if step["i2c_address"]:
            addresses.add(step["i2c_address"])
        observation = page.request.post(
            heartbeat,
            headers=device,
            data={
                "evidence_mode": "simulation",
                "active_gpio_pins": sorted(pins),
                "i2c_addresses": sorted(addresses),
            },
        )
        assert observation.ok
    assert observation.json()["state"]["status"] == "COMPLETE"
    expect(page.locator("#bringup-conn-badge")).to_have_text("Rehearsal companion connected")
    expect(page.locator("#bringup-status-badge")).to_have_text("REHEARSED")
    expect(page.locator("#bringup-didactic")).to_contain_text("Paired rehearsal complete")
    expect(page.locator("#bringup-steps-list li").first).to_contain_text("Rehearsed")

    regressed = page.request.post(
        heartbeat,
        headers=device,
        data={
            "evidence_mode": "simulation",
            "active_gpio_pins": [],
            "i2c_addresses": [],
        },
    )
    assert regressed.json()["state"]["regressed_step"] == 1
    expect(page.locator("#bringup-instruction")).to_have_text("Paired rehearsal paused.")
    with page.expect_response(re.compile(r"/rewind$")):
        page.get_by_role("button", name="Go back to step 1").click()
    expect(page.locator("#bringup-instruction")).to_contain_text("Rehearse substep")
    expect(page.locator("#bringup-conn-badge")).to_have_text("Rehearsal companion connected")


def test_manual_pin_fields_leave_unassigned_required_roles_editable(page, studio_url):
    page.set_viewport_size({"width": 320, "height": 740})
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("button", name="Manual wiring").click()
    picker = page.locator("#diy-parts-picker")
    summary = picker.locator("summary")
    options = page.locator("#diy-part-options")
    expect(summary).to_contain_text("Parts in this build")
    expect(options).to_be_hidden()
    summary.press("Enter")
    expect(summary).to_be_focused()
    select_all = page.locator("#diy-select-all")
    expect(select_all).to_be_enabled()
    with page.expect_response("**/api/studio/diy/defaults") as defaults:
        select_all.press("Enter")
    expect(options.get_by_role("button", pressed=True)).to_have_count(14)
    for part in defaults.value.json()["parts"]:
        expect(options.get_by_role("button", name=part["label"], pressed=True, exact=True)).to_be_visible()
    assert picker.evaluate("picker => picker.scrollWidth <= picker.clientWidth")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    summary.press("Enter")
    expect(options).to_be_hidden()
    editor = page.locator("#diy-pin-editor")
    editor.locator("summary").click()
    stepper = editor.get_by_role("group", name="28BYJ-48 Stepper").get_by_role("spinbutton", name="Input 4 (IN4)")
    expect(stepper).to_have_value("")
    stepper.fill("17")
    button = editor.get_by_role("group", name="E-Stop Pushbutton").get_by_role("spinbutton", name="Signal")
    button.fill("")
    with page.expect_request("**/api/studio/diy/validate") as request:
        page.locator("#diy-validate-btn").click()
    devices = {item["device_type"]: item for item in request.value.post_data_json["devices"]}
    assert devices["stepper_28byj48"]["pins"]["in4"] == 17
    assert devices["button"]["pins"] == {}
    assert devices["lcd1602"]["address"] == 0x27


def test_manual_editor_round_trips_new_pin_role_names_from_the_defaults_api(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("button", name="Manual wiring").click()

    def extend_defaults(route):
        response = route.fetch()
        defaults = response.json()
        button = next(part for part in defaults["devices"] if part["device_type"] == "button")
        button["pins"]["aux-enable"] = 17
        button["required_pins"].append("sensor_feedback")
        led = next(part for part in defaults["devices"] if part["device_type"] == "led")
        led.update(pins={}, required_pins=[], address=None)
        route.fulfill(response=response, json=defaults)

    page.route("**/api/studio/diy/defaults", extend_defaults, times=1)
    picker = page.locator("#diy-parts-picker")
    expect(picker.get_by_text("Parts in this build", exact=True)).to_be_visible()
    picker.locator("summary").press("Enter")
    select_all = page.locator("#diy-select-all")
    expect(select_all).to_be_enabled()
    with page.expect_response("**/api/studio/diy/defaults"):
        select_all.press("Enter")
    page.locator("#diy-pin-editor > summary").click()
    led = page.get_by_role("group", name="Status LED")
    expect(led.get_by_text("No pin assignments to edit.", exact=True)).to_be_visible()
    expect(led.get_by_role("spinbutton")).to_have_count(0)
    fields = page.get_by_role("group", name="E-Stop Pushbutton")
    expect(fields.get_by_role("spinbutton", name="Aux enable")).to_have_value("17")
    feedback = fields.get_by_role("spinbutton", name="Sensor feedback")
    expect(feedback).to_have_value("")
    feedback.fill("25")
    with page.expect_request("**/api/studio/diy/validate") as validation:
        page.locator("#diy-validate-btn").click()
    button = next(part for part in validation.value.post_data_json["devices"] if part["device_type"] == "button")
    assert button["pins"]["aux-enable"] == 17
    assert button["pins"]["sensor_feedback"] == 25


@pytest.mark.parametrize("featured", (False, True))
def test_shared_hardware_profile_keeps_shuttle_ui_exclusive(page, studio_url, featured):
    disable_webgl(page)
    catalog = page.request.get(f"{studio_url}/api/studio/catalog").json()
    shuttle = catalog["featured_pi"]
    task = shuttle["task_id"] if featured else f"blueprint_test_ht4_000_{shuttle['hardware_target']}"
    response = page.request.get(f"{studio_url}/api/studio/project/{task}")
    assert response.ok
    project = response.json()
    assert project["hardware_target"] == shuttle["hardware_target"]
    page.route(
        "**/api/studio/propose",
        lambda route: route.fulfill(
            json={
                "planner_backend": "architect_vllm+verifier_tool",
                "planner_model": ARCHITECT,
                "feasible": [
                    {
                        "task_id": task,
                        "pinout_revision": project["pinout_revision"],
                        "title": project["title"],
                        "verifier_checked": True,
                    }
                ],
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    page.locator("#propose-input").fill("Design a project with my kit")
    page.get_by_role("button", name="Send", exact=True).click()
    page.locator(".proposal-summary").click()
    page.get_by_role("button", name="Simulate this build", exact=True).click()
    expect(page.get_by_role("heading", name="Safety simulation")).to_be_visible()
    if featured:
        expect(page.get_by_text("Pi 4B shuttle · Bench qualification pending", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="Download simulator controller", exact=True)).to_be_visible()
    else:
        expect(page.get_by_text("Pi 4B shuttle · Bench qualification pending", exact=True)).to_be_hidden()
        expect(page.locator("#shuttle-wiring-notes")).to_be_hidden()
        expect(page.get_by_role("button", name="Download run_controller.py", exact=True)).to_be_visible()
    expect(page.locator("#sandbox-verdict-badge")).to_have_text("Simulation verified", timeout=10000)
    page.get_by_role("button", name="Continue to guided wiring").click()
    pair = page.get_by_role("button", name="Live Raspberry Pi")
    expect(pair).to_be_visible()
    pair.focus()
    with page.expect_response(re.compile(r"/api/bringup/session$")) as paired:
        page.keyboard.press("Enter")
    session = paired.value.json()
    assert session["evidence_mode"] == "hardware"
    assert session["evidence_kind"] == ("device_observation" if featured else "wiring_probe")
    assert session["pinout_revision"] == project["pinout_revision"]
    expect(page.locator("#bringup-pair-cmd")).to_contain_text("--session")
    expect(page.locator("#bringup-pair-cmd")).not_to_contain_text("--dry-run")
    expect(page.locator("#shuttle-handoff")).to_be_hidden()


def test_repaired_console_conflict_preserves_adaptation_explanation(page, studio_url):
    page.route(
        "**/api/studio/propose",
        lambda route: route.fulfill(
            json={
                "planner_backend": "architect_vllm+verifier_tool",
                "planner_model": ARCHITECT,
                "feasibility": "partial_adaptation",
                "feasible": [],
                "closest_safe_adaptations": [
                    {
                        "task_id": "adapted",
                        "title": "Adapted display",
                        "verifier_checked": True,
                    }
                ],
                "violations": [
                    {
                        "rule": "CONSOLE_GPIO_CONFLICT",
                        "owner": "console.rgb",
                        "pin": 13,
                        "message": "BCM 13 is reserved for the feedback console RGB LED.",
                    }
                ],
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    page.locator("#propose-input").fill("Suggest a supported display")
    page.get_by_role("button", name="Send", exact=True).click()
    expect(page.get_by_text("Adapted to available bench hardware", exact=True)).to_be_visible()
    expect(page.get_by_text("Feedback console conflict", exact=True)).to_have_count(0)
    expect(page.get_by_role("button", name=re.compile("Adapted display.*Pinout checked"))).to_be_visible()


@pytest.mark.parametrize("width", [375, 1280])
def test_proposal_discloses_pins_adaptation_and_verifier_source_by_keyboard(page, studio_url, width):
    page.set_viewport_size({"width": width, "height": 900})
    proposal = {
        "task_id": "plant_display",
        "title": "Plant display",
        "verifier_checked": True,
        "rubric_score": 95,
        "required_parts": ["lcd1602"],
        "pinout_spec": {
            "devices": [
                {"device_type": "lcd1602", "name": "second_lcd", "pins": {}, "i2c_bus": 1, "address": 63},
            ]
        },
        "requirement_checks": [
            {"device_type": "lcd1602", "count": 2, "status": "changed", "detail": "Console keeps 0x27."}
        ],
        "verifier_receipt": {"native_model_check_matches": False},
    }
    page.route(
        "**/api/studio/propose",
        lambda route: route.fulfill(
            json={
                "feasibility": "partial_adaptation",
                "mcp_enabled": False,
                "feasible": [proposal],
                "recommended_task_id": "plant_display",
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    page.locator("#propose-input").fill("Add a second display for plant readings.")
    page.get_by_role("button", name="Send", exact=True).focus()
    page.keyboard.press("Enter")
    disclosure = page.get_by_role("button", name=re.compile(r"Plant display.*Design score 95\/100.*Reduced scope"))
    expect(disclosure).to_be_visible()
    disclosure.focus()
    page.keyboard.press("Enter")
    expect(disclosure).to_have_attribute("aria-expanded", "true")
    expect(page.get_by_role("list", name="Assigned pins and bus addresses")).to_contain_text(
        "second_lcd · I²C1 · 0x3f"
    )
    expect(page.get_by_role("list", name="Hardware requirement checks")).to_contain_text("Console keeps 0x27")
    expect(page.get_by_text("No matching Architect tool check", exact=False)).to_be_visible()
    assert disclosure.bounding_box()["height"] >= 24
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")


def test_unverified_second_display_has_a_selectable_alternate_address(page, studio_url):
    url = "**/api/studio/propose"
    page.route(
        url,
        lambda route: route.fulfill(
            json={
                "effective_brief": "Use a second display and keep the console display active.",
                "feasibility": "no_feasible_match",
                "assistant_reply": "Studio could not verify the two-display design.",
                "unsupported_hardware": [
                    {
                        "severity": "adaptable",
                        "label": "Second display address",
                        "reason": "The feedback console occupies 0x27 on I²C1.",
                    }
                ],
                "suggested_revisions": [
                    {"label": "Use 0x3F for the second screen", "prompt": "Move the second display to 0x3F."}
                ],
            }
        ),
    )
    page.goto(f"{studio_url}/#workbench")
    page.locator("#propose-input").fill("Add a second display at 0x27 for plant readings.")
    page.get_by_role("button", name="Send", exact=True).click()
    expect(page.get_by_text("The feedback console occupies 0x27 on I²C1.", exact=False)).to_be_visible()
    choice = page.get_by_role("button", name="Use 0x3F for the second screen")
    choice.focus()
    with page.expect_request(url) as requested:
        page.keyboard.press("Enter")
    assert requested.value.post_data_json["prompt"] == "Move the second display to 0x3F."
    assert (
        requested.value.post_data_json["context"]["effective_brief"]
        == "Use a second display and keep the console display active."
    )


def test_selectable_lcd_addresses_follow_the_selected_kit_and_open_the_verified_option(page, studio_url):
    url = "**/api/studio/propose"
    proposal = {
        "task_id": "custom_display_option",
        "title": "Independent project display",
        "verifier_checked": True,
        "pinout_revision": "fixed-display-revision",
        "proposal_origin": "studio_i2c_allocation",
        "required_parts": ["dht11", "lcd1602"],
        "lcd_address_adaptation": {
            "console_address": 39,
            "project_address": 63,
            "i2c_bus": 1,
            "compatibility": "declared",
        },
        "pinout_spec": {
            "devices": [
                {
                    "device_type": "lcd1602",
                    "name": "console_screen",
                    "i2c_bus": 1,
                    "address": 39,
                    "shared_with": "console.lcd",
                },
                {"device_type": "lcd1602", "name": "plant_screen", "i2c_bus": 1, "address": 63},
            ]
        },
    }
    base = page.request.get(f"{studio_url}/api/studio/project/test_ht1_002").json()
    page.route(
        url,
        lambda route: route.fulfill(
            json={
                "feasibility": "partial_adaptation",
                "mcp_enabled": False,
                "feasible": [proposal],
                "planner_backend": "architect_vllm",
                "planner_model": ARCHITECT,
            }
        ),
    )
    project_url = "**/api/studio/project/custom_display_option"
    page.route(project_url, lambda route: route.fulfill(json={**base, **proposal, "tier": "custom_ai"}))
    page.goto(f"{studio_url}/#workbench")
    page.locator("#kit-toggle-btn").click()
    page.locator("#kit-clear-all").click()
    page.locator('#kit-parts-grid input[value="dht11"]').check()
    page.locator('#kit-parts-grid input[value="lcd1602"]').check()
    page.get_by_text("Project LCD address options", exact=True).click(timeout=1500)
    page.get_by_role("textbox", name="Supported LCD addresses").fill("0x27, 0x3f")
    page.locator("#propose-input").fill("Show readings on a second screen and keep the console display active.")
    with page.expect_request(url) as requested:
        page.get_by_role("button", name="Send", exact=True).click()
    assert set(requested.value.post_data_json["available_parts"]) == {"dht11", "lcd1602"}
    assert requested.value.post_data_json["lcd_address_options"] == [39, 63]
    page.get_by_role("button", name=re.compile("Independent project display.*Pinout checked")).click()
    expect(page.get_by_text("Console keeps 0x27", exact=False)).to_be_visible()
    option = page.get_by_role("button", name="Use 0x3F and simulate")
    option.focus()
    with page.expect_request(project_url):
        page.keyboard.press("Enter")
    expect(page.locator("#twin-plan-origin")).to_contain_text("Studio I²C allocation")
    expect(page.locator("#twin-feedback-console")).to_contain_text("0x3F")
