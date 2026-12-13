"""Exercise the Workbench review fixes through Studio's normal browser controls."""

import re

import pytest
from test_preset_and_pdf_browser import load_greenhouse_draft
from test_workbench_browser import disable_webgl, open_captured_champion, playwright

expect = playwright.expect


@pytest.mark.parametrize("size", [(1440, 900), (390, 844)])
def test_first_viewport_prioritizes_active_workbench_step(page, studio_url, size):
    page.set_viewport_size(dict(zip(("width", "height"), size, strict=True)))
    disable_webgl(page)
    open_captured_champion(page, studio_url)
    expect(page.locator(".product-hero-copy")).to_be_hidden()
    project = page.locator("#twin-title").inner_text()
    expect(page.get_by_role("heading", level=1, name=project, exact=True)).to_be_visible()
    expect(page.get_by_role("heading", level=2, name="Safety simulation")).to_be_focused()
    expect(page.locator("#twin-title")).to_be_in_viewport(ratio=1)
    expect(page.locator("#sandbox-verdict-badge")).to_be_in_viewport(ratio=1)
    expect(page.locator("#twin-go-3")).to_be_in_viewport(ratio=1)

    page.locator("#twin-go-3").click()
    expect(page.get_by_role("heading", level=1, name=project, exact=True)).to_be_visible()
    expect(page.get_by_role("heading", level=2, name="Guided wiring")).to_be_focused()
    for id in ("bringup-status-badge", "bringup-wire-ok", "bringup-instruction"):
        expect(page.locator(f"#{id}")).to_be_in_viewport(ratio=1)
    expect(page.locator("#bringup-3d-status")).to_be_in_viewport(ratio=1)
    expect(page.locator("#bringup-didactic")).to_be_in_viewport(ratio=0.25)


@pytest.mark.parametrize("size", [(1440, 900), (390, 844)])
def test_real_3d_wiring_bench_is_operable_on_arrival(hardware_3d_page, studio_url, size):
    page = hardware_3d_page
    page.set_viewport_size(dict(zip(("width", "height"), size, strict=True)))
    open_captured_champion(page, studio_url)
    page.locator("#twin-go-3").click()
    canvas = page.locator("#bringup-3d-canvas")
    page.wait_for_function("document.getElementById('bringup-3d-canvas').height !== 150")
    expect(canvas).to_be_in_viewport(ratio=0.5)
    zoom = page.get_by_role("button", name="Zoom in 3D view")
    expect(zoom).to_be_in_viewport(ratio=1)
    zoom.click()
    expect(canvas).to_be_visible()


def test_workbench_history_uses_gated_steps(page, studio_url):
    page.goto(f"{studio_url}/#workbench/wire")
    expect(page).to_have_url(re.compile("#workbench$"))
    expect(page.get_by_role("status").filter(has_text="Open a project to practice guided wiring.")).to_be_visible()
    expect(page.locator("#wf-step-1")).to_have_attribute("aria-current", "step")
    expect(page.locator("#wf-step-3")).to_be_disabled()
    page.goto(f"{studio_url}/#workbench/simulate")
    expect(page).to_have_url(re.compile("#workbench$"))
    expect(page.locator(".product-hero-copy")).to_be_visible()

    open_captured_champion(page, studio_url)
    expect(page).to_have_url(re.compile("#workbench/simulate$"))
    page.locator("#twin-go-3").click()
    expect(page).to_have_url(re.compile("#workbench/wire$"))
    page.go_back()
    expect(page.get_by_role("heading", level=2, name="Safety simulation")).to_be_focused()
    page.go_forward()
    expect(page.get_by_role("heading", level=2, name="Guided wiring")).to_be_focused()
    page.go_back()
    page.locator("#twin-code-details summary").click()
    page.locator("#sandbox-editor").fill("# Unverified revision")
    page.go_forward()
    expect(page).to_have_url(re.compile("#workbench/wire$"))
    expect(page.locator("#wf-step-3")).to_have_attribute("aria-current", "step")
    expect(page.get_by_role("button", name="Pair a rehearsal companion")).to_be_visible()
    expect(page.get_by_role("button", name="Live Raspberry Pi")).to_have_count(0)


def test_project_details_hash_focuses_the_project_guide(page, studio_url):
    open_captured_champion(page, studio_url)
    page.locator("#twin-back-1").click()
    details = page.locator("#project-details")
    expect(details).to_be_hidden()
    page.evaluate("location.hash = '#workbench/project-details'")
    expect(details.locator("summary")).to_be_focused()
    expect(details.get_by_role("button", name="Download Project Guide (PDF)")).to_be_enabled()
    expect(details.get_by_role("textbox")).to_have_count(0)
    expect(page.locator("#wf-step-1")).to_have_attribute("aria-current", "step")
    details.get_by_role("button", name="Download Project Guide (PDF)").click()
    expect(page.get_by_role("dialog", name="Download Project Guide")).to_be_visible()
    page.go_back()
    expect(details).to_be_hidden()
    expect(page.get_by_role("dialog", name="Download Project Guide")).to_be_hidden()


def test_project_details_bookmark_without_verification_guides_the_user(page, studio_url):
    page.goto(f"{studio_url}/#workbench/project-details")
    details = page.locator("#project-details")
    expect(details.locator("summary")).to_be_focused()
    expect(details).to_contain_text("Open a project to download its PDF guide.")
    expect(details.get_by_role("button", name="Download Project Guide (PDF)")).to_have_count(0)


@pytest.mark.parametrize("color_scheme", ["light", "dark"])
def test_real_pin_fields_read_from_part_to_label_to_input_on_narrow_phone(page, studio_url, color_scheme):
    page.set_viewport_size({"width": 320, "height": 740})
    page.emulate_media(color_scheme=color_scheme)
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("button", name="Manual wiring").click()
    page.get_by_role("button", name="Greenhouse fan").click()
    wrapper = page.locator("#diy-pin-editor")
    row = wrapper.get_by_role("group", name="I2C LCD1602 Display")
    label = row.get_by_text("I²C address", exact=True)
    field = row.get_by_role("textbox", name="I²C address")
    expect(wrapper).to_be_visible()
    expect(field).to_be_hidden()
    wrapper.get_by_text("Edit pin assignments", exact=True).press("Enter")
    expect(wrapper).to_contain_text("BCM GPIO numbers")
    expect(wrapper).to_contain_text(re.compile("physical header positions", re.I))
    field.scroll_into_view_if_needed()
    expect(label).to_be_in_viewport(ratio=1)
    expect(field).to_be_in_viewport(ratio=1)
    assert wrapper.evaluate("region => region.scrollWidth <= region.clientWidth + 1")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    assert label.bounding_box()["y"] < field.bounding_box()["y"]
    expect(field).to_have_value("0x27")
    field.fill("0x3f")
    with page.expect_request("**/api/studio/diy/validate") as validation:
        page.locator("#diy-validate-btn").click()
    devices = {part["device_type"]: part for part in validation.value.post_data_json["devices"]}
    assert devices["lcd1602"]["address"] == "0x3f"


def test_manual_part_disclosure_keeps_keyboard_focus_when_the_draft_changes(page, studio_url):
    page.set_viewport_size({"width": 320, "height": 740})
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("button", name="Choose parts").click()
    page.get_by_role("button", name="Clear hardware").click()
    page.locator('#kit-parts-grid input[value="led"]').check()
    page.get_by_role("button", name="Manual wiring").click()
    picker = page.locator("#diy-parts-picker")
    options = page.locator("#diy-part-options")
    parts_summary = picker.locator("summary")
    pins_summary = page.locator("#diy-pin-editor").get_by_text("Edit pin assignments", exact=True)
    expect(parts_summary).to_contain_text("Parts in this build")
    expect(options).to_be_hidden()
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    expect(pins_summary).to_be_hidden()

    parts_summary.press("Enter")
    expect(options.get_by_role("button", pressed=False)).to_have_count(14)
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    button = options.get_by_role("button", name="E-Stop Pushbutton")
    expect(button).to_have_attribute("aria-pressed", "false")
    button.press("Space")
    expect(button).to_have_attribute("aria-pressed", "true")
    expect(button).to_be_focused()
    expect(page.locator("#diy-draft-count")).to_have_text("1 part")
    expect(page.locator("#diy-validate-btn")).to_be_enabled()

    led = options.get_by_role("button", name="Status LED")
    led.press("Space")
    expect(page.locator("#diy-draft-count")).to_have_text("2 parts")
    expect(page.locator("#diy-validate-btn")).to_be_enabled()
    pins_summary.press("Enter")
    expect(page.locator("#diy-devices-editor").get_by_role("button")).to_have_count(0)
    button.press("Space")
    expect(button).to_be_focused()
    expect(button).to_have_attribute("aria-pressed", "false")
    led.press("Space")
    expect(led).to_be_focused()
    expect(led).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    expect(pins_summary).to_be_hidden()


def test_removing_last_prepared_part_keeps_open_editor_during_pending_addition(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("button", name="Manual wiring").click()
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").press("Enter")
    button = picker.get_by_role("button", name="E-Stop Pushbutton")
    button.press("Space")
    expect(page.locator("#diy-validate-btn")).to_be_enabled()

    url = "**/api/studio/diy/defaults"
    held = []
    page.route(url, lambda route: held.append(route))
    with page.expect_request(url):
        picker.get_by_role("button", name="Status LED").press("Space")
    editor = page.locator("#diy-pin-editor")
    summary = editor.locator("summary")
    summary.press("Enter")
    with page.expect_request(url) as replacement:
        button.press("Space")
    assert replacement.value.post_data_json["part_ids"] == ["led"]
    expect(editor.get_by_text("Preparing pin assignments…", exact=True)).to_be_visible()
    expect(button).to_be_focused()

    held[1].fulfill(response=held[1].fetch())
    expect(editor.get_by_role("group", name="Status LED")).to_be_visible()
    with page.expect_response(url) as released:
        held[0].fulfill(response=held[0].fetch())
    released.value.finished()
    expect(editor.get_by_role("group", name="E-Stop Pushbutton")).to_have_count(0)
    expect(button).to_have_attribute("aria-pressed", "false")
    expect(button).to_be_focused()


def test_pending_part_addition_preserves_focus_on_an_existing_pin_input(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("button", name="Manual wiring").click()
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").press("Enter")
    picker.get_by_role("button", name="E-Stop Pushbutton").press("Space")
    expect(page.locator("#diy-validate-btn")).to_be_enabled()

    url = "**/api/studio/diy/defaults"
    held = []
    page.route(url, lambda route: held.append(route), times=1)
    with page.expect_request(url):
        picker.get_by_role("button", name="Status LED").press("Space")
    editor = page.locator("#diy-pin-editor")
    editor.locator("summary").press("Enter")
    page.keyboard.press("Tab")
    signal = editor.get_by_role("group", name="E-Stop Pushbutton").get_by_role("spinbutton", name="Signal")
    expect(signal).to_be_focused()
    signal.fill("26")
    signal.press("ArrowDown")

    held[0].fulfill(response=held[0].fetch())
    expect(editor.get_by_role("group", name="Status LED")).to_be_visible()
    expect(signal).to_be_focused()
    expect(signal).to_have_value("25")


def test_clear_manual_parts_keeps_keyboard_focus_and_discards_pending_additions(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("button", name="Manual wiring").click()
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").press("Enter")
    picker.get_by_role("button", name="E-Stop Pushbutton").press("Space")
    expect(page.locator("#diy-validate-btn")).to_be_enabled()

    url = "**/api/studio/diy/defaults"
    held = []
    page.route(url, lambda route: held.append(route), times=1)
    with page.expect_request(url):
        picker.get_by_role("button", name="Status LED").press("Space")
    clear = picker.get_by_role("button", name="Clear parts", exact=True)
    clear.press("Enter")
    expect(clear).to_be_focused()
    expect(page.locator("#diy-pin-editor")).to_be_hidden()
    expect(page.locator("#diy-validate-btn")).to_be_disabled()
    with page.expect_response(url) as released:
        held[0].fulfill(response=held[0].fetch())
    released.value.finished()
    expect(page.locator("#diy-part-options").get_by_role("button", pressed=True)).to_have_count(0)
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    expect(clear).to_be_focused()


def open_live_session(page, studio_url):
    disable_webgl(page)
    open_captured_champion(page, studio_url)
    page.locator("#twin-go-3").click()
    with page.expect_response(re.compile(r"/api/bringup/session$")) as session:
        page.locator("#bringup-mode-live").click()
    data = session.value.json()
    command = page.locator("#bringup-pair-cmd")
    assert data["evidence_mode"] == "simulation"
    expect(command).to_have_text(
        f"python3 -m piguard.bringup.cli --connect {studio_url} --session {data['session_id']} --dry-run"
    )
    return data


def watch_alert_updates(page):
    page.evaluate("""() => {
        window.announcedWiringIssues = [];
        const alert = document.getElementById('workflow-urgent-status');
        new MutationObserver(() => window.announcedWiringIssues.push(alert.textContent))
            .observe(alert, { childList: true });
    }""")


def test_populated_live_pairing_command_keeps_copy_in_narrow_viewport(page, studio_url):
    page.set_viewport_size({"width": 341, "height": 740})
    open_live_session(page, studio_url)
    expect(page.locator("#bringup-copy-cmd")).to_be_enabled()
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    rows = page.locator("#bringup-live-panel .copy-row")
    assert rows.count() == 2
    assert rows.evaluate_all("items => items.every(row => row.scrollWidth <= row.clientWidth + 1)")
    assert page.locator("#bringup-copy-cmd").bounding_box()["x"] < 300


def test_simulate_does_not_duplicate_a_revision_and_ignores_its_late_failure(page, studio_url):
    open_captured_champion(page, studio_url)
    held = []
    url = "**/api/simulate"
    page.route(url, lambda route: held.append(route))
    run = page.locator("#sandbox-run")
    run_code = page.locator("#sandbox-run-code")
    page.locator("#twin-code-details summary").click()
    source = page.locator("#sandbox-editor").input_value()
    with page.expect_request(url):
        run.click()
    expect(run).to_be_disabled(timeout=1000)
    expect(run_code).to_be_disabled(timeout=1000)
    expect(run).to_have_attribute("aria-busy", "true")
    run_code.dispatch_event("click")
    expect(page.locator("#sandbox-verdict-badge")).to_have_text("Checking…")
    expect(page.locator("#twin-go-3")).to_be_disabled()

    page.locator("#sandbox-editor").fill(source + "\n# new revision\n")
    with page.expect_request(url) as next_request:
        run_code.click()
    assert next_request.value.post_data_json["code"] == source + "\n# new revision\n"
    assert len(held) == 2
    held[1].fulfill(response=held[1].fetch())
    expect(page.locator("#twin-go-3")).to_be_enabled(timeout=10000)
    held[0].fulfill(status=503, json={"detail": "Stale simulation failure"})
    expect(run).to_be_enabled()
    expect(page.locator("#sandbox-verdict-badge")).to_have_text("Practice simulation")
    expect(page.locator("#twin-go-3")).to_be_enabled()


def test_manual_validation_does_not_duplicate_and_recovers_after_failure(page, studio_url):
    load_greenhouse_draft(page, studio_url)
    held = []
    url = "**/api/studio/diy/validate"
    page.route(url, lambda route: held.append(route))
    validate = page.locator("#diy-validate-btn")
    with page.expect_request(url):
        validate.click()
    expect(validate).to_be_disabled(timeout=1000)
    expect(validate).to_have_attribute("aria-busy", "true")
    validate.dispatch_event("click")
    held[0].fulfill(status=503, json={"detail": "Validation unavailable"})
    expect(page.locator("#diy-status")).to_contain_text("Validation unavailable")
    expect(validate).to_be_enabled()
    with page.expect_request(url):
        validate.click()
    assert len(held) == 2
    held[1].fulfill(response=held[1].fetch())
    expect(page.get_by_role("heading", level=2, name="Safety simulation")).to_be_focused(timeout=10000)


def test_manual_validation_uses_changed_pinout_revision_while_earlier_request_is_pending(page, studio_url):
    load_greenhouse_draft(page, studio_url)
    held = []
    url = "**/api/studio/diy/validate"
    page.route(url, lambda route: held.append(route))
    validate = page.locator("#diy-validate-btn")
    with page.expect_request(url):
        validate.click()
    expect(validate).to_be_disabled(timeout=1000)
    page.locator("#diy-devices-editor input").first.fill("17")
    with page.expect_request(url) as changed:
        validate.click()
    assert any(17 in device["pins"].values() for device in changed.value.post_data_json["devices"])
    held[1].fulfill(status=503, json={"detail": "Failure for latest pinout"})
    expect(page.locator("#diy-status")).to_contain_text("Failure for latest pinout")
    held[0].fulfill(response=held[0].fetch())
    expect(page.locator("#wf-step-2")).to_be_disabled()
    expect(page.locator("#diy-status")).to_contain_text("Failure for latest pinout")


def test_proposal_deduplicates_empty_resubmit_and_attaches_each_response(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    held = []
    url = "**/api/studio/propose"
    page.route(url, lambda route: held.append(route))
    prompt = page.locator("#propose-input")
    submit = page.locator("#propose-submit")
    prompt.fill("A fan that ventilates a greenhouse")
    with page.expect_request(url):
        submit.click()
    expect(prompt).to_have_value("")
    page.locator("#propose-form").dispatch_event("submit")
    prompt.fill("A new fan plan with a fail-safe cutoff")
    with page.expect_request(url) as changed:
        submit.click()
    assert changed.value.post_data_json["prompt"] == "A new fan plan with a fail-safe cutoff"
    assert len(held) == 2
    turns = page.locator(".conversation-turn")
    held[0].fulfill(status=503, json={"detail": "Planner error for old prompt"})
    expect(turns.nth(1)).to_contain_text("Running AI planner")
    expect(turns.nth(0)).to_contain_text("Planner error for old prompt")
    held[1].fulfill(status=503, json={"detail": "Planner error for latest prompt"})
    expect(turns.nth(1)).to_contain_text("Planner error for latest prompt")
    expect(turns.nth(0)).not_to_contain_text("Planner error for latest prompt")


def test_live_poll_announces_a_regression_once_and_focuses_its_recovery(page, studio_url):
    session = open_live_session(page, studio_url)
    watch_alert_updates(page)
    url = f"{studio_url}/api/bringup/session/{session['session_id']}"

    def heartbeat(step):
        response = page.request.post(
            f"{url}/heartbeat",
            headers={"X-PiGuard-Pairing-Secret": session["pairing_secret"]},
            data={
                "active_gpio_pins": step["expected_pins"] if step["bus"] != "i2c" else [],
                "i2c_addresses": [step["i2c_address"]] if step["bus"] == "i2c" else [],
            },
        )
        assert response.ok
        return response.json()["state"]

    steps = session["state"]["steps"]
    assert heartbeat(steps[0])["status"] == "GREEN"
    with page.expect_response(url):
        expect(page.locator("#bringup-status-badge")).to_have_text("Green · Step passed")
    assert heartbeat(steps[1])["regressed_step"] == 1
    expect(page.get_by_role("heading", name=re.compile("Connection lost", re.I))).to_be_focused(timeout=3000)
    alert = page.get_by_role("alert").filter(has_text=re.compile("Step 1", re.I))
    expect(alert).to_have_count(1)
    expect(page.locator("#bringup-status-badge")).to_have_text("Red · Recheck wiring")
    page.locator("#bringup-rewind-btn").focus()
    with page.expect_response(url) as repeated:
        expect(alert).to_contain_text("Step 1")
    repeated.value.finished()
    assert len(page.evaluate("window.announcedWiringIssues")) == 1
    expect(page.locator("#bringup-rewind-btn")).to_be_focused()


def test_live_poll_focuses_a_miswire_without_reannouncing_unchanged_state(page, studio_url):
    session = open_live_session(page, studio_url)
    watch_alert_updates(page)
    url = f"{studio_url}/api/bringup/session/{session['session_id']}"
    response = page.request.post(
        f"{url}/heartbeat",
        headers={"X-PiGuard-Pairing-Secret": session["pairing_secret"]},
        data={"active_gpio_pins": [20], "i2c_addresses": []},
    )
    assert response.json()["state"]["status"] == "RED"
    expect(page.get_by_role("heading", name=re.compile("Miswire", re.I))).to_be_focused(timeout=3000)
    alert = page.get_by_role("alert").filter(has_text=re.compile("miswire", re.I))
    expect(alert).to_have_count(1)
    page.locator("#bringup-reset").focus()
    with page.expect_response(url) as repeated:
        expect(alert).to_contain_text(re.compile("miswire", re.I))
    repeated.value.finished()
    assert len(page.evaluate("window.announcedWiringIssues")) == 1
    expect(page.locator("#bringup-reset")).to_be_focused()


def test_human_approval_focuses_and_announces_the_virtualboard_decision(page, studio_url):
    open_captured_champion(page, studio_url)
    page.locator("#twin-mcp-details > summary").click()
    page.locator("#mcp-scope-select").select_option("full")
    page.locator("#mcp-tool-select").select_option("drive_motor")
    page.locator("#mcp-call-btn").click()
    expect(page.locator("#mcp-mrtr-approve-btn")).to_be_focused()
    expect(
        page.get_by_role("alert").filter(has_text=re.compile("approval required.*drive_motor", re.I))
    ).to_have_count(1)
    expect(page.locator("#mcp-mrtr-desc")).to_contain_text("Safety:")


@pytest.mark.parametrize("action", ["validation", "simulation"])
def test_restoring_inputs_reuses_an_identical_pending_request(page, studio_url, action):
    if action == "validation":
        load_greenhouse_draft(page, studio_url)
        selector, button, url = "#diy-devices-editor input", "#diy-validate-btn", "**/api/studio/diy/validate"
        status = page.locator("#diy-status")
        first, changed, expected = page.locator(selector).first.input_value(), "17", "Original request failed"
    else:
        open_captured_champion(page, studio_url)
        page.locator("#twin-code-details summary").click()
        selector, button, url = "#sandbox-editor", "#sandbox-run-code", "**/api/simulate"
        status = page.locator("#twin-safety-summary")
        first = page.locator(selector).input_value()
        changed, expected = first + "\n# another controller\n", "Original request failed"

    held = []
    page.route(url, lambda route: held.append(route))
    field = page.locator(selector).first
    submit = page.locator(button)
    field.fill(first)
    with page.expect_request(url):
        submit.click()
    field.fill(changed)
    with page.expect_request(url):
        submit.click()
    field.fill(first)
    submit.click()
    expect(submit).to_be_disabled()
    page.evaluate("new Promise(requestAnimationFrame)")
    assert len(held) == 2, "Restored inputs must reuse the pending HTTP call"
    held[1].fulfill(status=503, json={"detail": "Stale revised request failed"})
    held[0].fulfill(status=503, json={"detail": "Original request failed"})
    expect(status).to_contain_text(expected)
    expect(status).not_to_contain_text("Stale revised request failed")
    expect(submit).to_be_enabled()
    with page.expect_request(url):
        submit.click()
    assert len(held) == 3, "A completed error must allow the unchanged inputs to retry"
    held[2].fulfill(status=503, json={"detail": "Retried request failed"})


def test_automatic_manual_open_and_reopen_use_one_project_get(page, studio_url):
    load_greenhouse_draft(page, studio_url)
    url = "**/api/studio/project/diy_*"
    held = []
    page.route(url, lambda route: held.append(route))
    with page.expect_request(url):
        page.locator("#diy-validate-btn").click()
    reopen = page.locator("#diy-validation-feedback button")
    expect(reopen).to_be_disabled()
    reopen.dispatch_event("click")
    page.evaluate("new Promise(requestAnimationFrame)")
    assert len(held) == 1
    held[0].fulfill(response=held[0].fetch())
    expect(page.get_by_role("heading", level=2, name="Safety simulation")).to_be_focused()
