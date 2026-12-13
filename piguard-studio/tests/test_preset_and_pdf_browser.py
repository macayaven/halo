"""DIY draft and verified guide regressions against the real Studio server."""

import re
import subprocess

import pytest
from test_workbench_browser import (
    CONVEYOR_TASK,
    assert_bringup_controls_disabled,
    disable_webgl,
    open_captured_champion,
    playwright,
    select_replay,
    serve_rejected_relay_manifest,
)


def load_greenhouse_draft(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    page.locator("#studio-mode-diy").click()
    page.locator("#diy-preset-climate").click()
    devices = page.locator("#diy-devices-editor [data-diy-part-id]")
    playwright.expect(devices).to_have_count(5)
    assert set(devices.evaluate_all("parts => parts.map(part => part.dataset.diyPartId)")) == {
        "button",
        "dht11",
        "relay",
        "lcd1602",
        "led",
    }
    page.locator("#diy-pin-editor > summary").click()


def test_pending_preset_cannot_validate_the_previous_devices_as_a_new_build(page, studio_url):
    load_greenhouse_draft(page, studio_url)
    held = []
    page.route("**/api/studio/diy/defaults", lambda route: held.append(route), times=1)
    with page.expect_request("**/api/studio/diy/defaults"):
        page.locator("#diy-preset-sentry").click()
    validate = page.locator("#diy-validate-btn")
    playwright.expect(validate).to_be_disabled(timeout=1000)
    playwright.expect(page.locator("#diy-draft-title")).to_have_text("Motion sensor station")
    playwright.expect(page.locator('#diy-devices-editor [data-diy-part-id="relay"]')).to_have_count(0)

    with page.expect_response("**/api/studio/diy/defaults"):
        held[0].fulfill(response=held[0].fetch())
    playwright.expect(validate).to_be_enabled()
    with page.expect_request("**/api/studio/diy/validate") as validation:
        validate.click()
    payload = validation.value.post_data_json
    assert payload["title"] == "Motion sensor station"
    assert set(payload["available_parts"]) == {"button", "pir", "servo_sg90", "buzzer", "lcd1602"}


def test_failed_preset_keeps_builder_metadata_and_devices_together(page, studio_url):
    load_greenhouse_draft(page, studio_url)
    devices = page.locator("#diy-devices-editor [data-diy-part-id]")
    initial_parts = devices.evaluate_all("parts => parts.map(part => part.dataset.diyPartId)")

    page.route(
        "**/api/studio/diy/defaults",
        lambda route: route.fulfill(status=503, json={"detail": "Preset temporarily unavailable"}),
        times=1,
    )
    sentry = page.locator("#diy-preset-sentry")
    with page.expect_response("**/api/studio/diy/defaults"):
        sentry.click()
    playwright.expect(page.locator("#diy-status")).to_contain_text("Preset temporarily unavailable")
    assert devices.evaluate_all("parts => parts.map(part => part.dataset.diyPartId)") == initial_parts
    validate = page.locator("#diy-validate-btn")
    playwright.expect(validate).to_be_enabled()
    with page.expect_request("**/api/studio/diy/validate") as validation:
        validate.click()
    assert validation.value.post_data_json["title"] == "Greenhouse fan"
    assert (
        validation.value.post_data_json["summary"]
        == "Wire a temperature sensor, a fan relay and a display with an emergency stop button."
    )
    playwright.expect(page.locator("#wf-pane-2")).to_be_visible()
    page.locator("#twin-back-1").click()

    sentry.click()
    playwright.expect(devices.and_(page.locator('[data-diy-part-id="servo_sg90"]'))).to_be_visible()


def test_pending_part_addition_preserves_the_edited_pin_on_a_retained_part(page, studio_url):
    load_greenhouse_draft(page, studio_url)
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").click()
    held = []
    with page.expect_request("**/api/studio/diy/defaults") as request:
        page.route("**/api/studio/diy/defaults", lambda route: held.append(route), times=1)
        picker.get_by_role("button", name="Active Buzzer").click()
    assert set(request.value.post_data_json["part_ids"]) == {"button", "dht11", "relay", "lcd1602", "led", "buzzer"}
    playwright.expect(page.locator("#diy-draft-count")).to_have_text("6 parts")
    playwright.expect(page.locator("#diy-draft-title")).to_have_text("Wiring draft")
    pin = page.locator('#diy-devices-editor [data-diy-part-id="button"] [data-diy-pin]')
    pin.fill("5")
    with page.expect_response("**/api/studio/diy/defaults"):
        held[0].fulfill(response=held[0].fetch())
    playwright.expect(pin).to_be_focused()
    validate = page.locator("#diy-validate-btn")
    playwright.expect(validate).to_be_enabled()
    with page.expect_request("**/api/studio/diy/validate") as validation:
        validate.click()
    payload = validation.value.post_data_json
    assert payload["title"] == "Custom DIY Raspberry Pi Build"
    assert len(payload["devices"]) == 6
    assert payload["devices"][0]["pins"]["pin"] == 5
    page.locator("#diy-pin-editor > summary").click()
    feedback = page.locator("#diy-validation-feedback")
    playwright.expect(feedback).to_contain_text("Feedback console conflict")
    feedback.get_by_role("button", name="Review pin assignments").click()
    playwright.expect(page.locator("#diy-pin-editor > summary")).to_be_focused()
    playwright.expect(pin).to_be_visible()


def test_removing_a_preset_part_retires_its_name_and_uses_the_remaining_pins(page, studio_url):
    load_greenhouse_draft(page, studio_url)
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").click()
    picker.locator('[data-diy-part="relay"]').click()

    playwright.expect(page.locator("#diy-draft-title")).to_have_text("Wiring draft")
    playwright.expect(page.locator("#diy-draft-count")).to_have_text("4 parts")
    with page.expect_request("**/api/studio/diy/validate") as validation:
        page.locator("#diy-validate-btn").click()
    payload = validation.value.post_data_json
    assert payload["title"] == "Custom DIY Raspberry Pi Build"
    assert set(payload["available_parts"]) == {"button", "dht11", "lcd1602", "led"}


@pytest.mark.parametrize("operation", ["defaults", "validation", "project", "simulation"])
def test_clear_manual_parts_retires_pending_work(page, studio_url, operation):
    load_greenhouse_draft(page, studio_url)
    urls = {
        "defaults": "**/api/studio/diy/defaults",
        "validation": "**/api/studio/diy/validate",
        "project": "**/api/studio/project/diy_*",
        "simulation": "**/api/simulate",
    }
    held, requests = [], []
    endpoint = urls[operation]
    page.route(endpoint, lambda route: held.append(route), times=1)
    page.on("request", lambda request: requests.append(request.url))
    with page.expect_request(endpoint):
        page.locator("#diy-preset-sentry" if operation == "defaults" else "#diy-validate-btn").click()
    if operation == "simulation":
        page.locator("#wf-step-1").click()
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").click()
    clear = picker.get_by_role("button", name="Clear parts")
    clear.click()

    expect = playwright.expect
    expect(clear).to_be_focused()
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    expect(page.locator("#diy-draft-title")).to_have_text("Wiring draft")
    expect(page.locator("#diy-part-options [aria-pressed=true]")).to_have_count(0)
    expect(page.locator("#diy-devices-editor input")).to_have_count(0)
    expect(page.locator("#diy-validate-btn")).to_be_disabled()
    expect(page.locator("#diy-validation-feedback")).to_be_hidden()
    assert sum(url.endswith("/api/studio/diy/defaults") for url in requests) == (operation == "defaults")
    with page.expect_response(endpoint):
        held[0].fulfill(response=held[0].fetch())

    page.locator("#studio-mode-ai").click()
    page.locator("#studio-mode-diy").click()
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    expect(page.locator("#wf-step-2")).to_be_disabled()
    expect(page.get_by_role("button", name="Retry opening project")).to_be_hidden()
    assert_bringup_controls_disabled(page)
    assert sum(url.endswith("/api/simulate") for url in requests) == (operation == "simulation")


def test_clear_manual_parts_retires_the_open_replay_without_erasing_the_chat(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    page.locator("#propose-input").fill("A greenhouse fan with a safety stop")
    with page.expect_response("**/api/studio/propose"):
        page.locator("#propose-submit").click()
    links = page.get_by_role("navigation", name="Primary")
    links.get_by_role("link", name="Recorded tests").click()
    select_replay(page, CONVEYOR_TASK).click()
    expect = playwright.expect
    expect(page.locator("#twin-go-3")).to_be_enabled()
    expect(page.locator("#twin-download")).to_be_enabled()
    page.locator("#wf-step-1").click()
    page.locator("#studio-mode-diy").click()
    page.locator("#diy-parts-picker > summary").click()
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    page.get_by_role("button", name="Clear parts", exact=True).click()

    expect(page.locator("#wf-step-2")).to_be_disabled()
    expect(page.locator("#twin-download")).to_be_disabled()
    assert_bringup_controls_disabled(page)
    page.locator("#studio-mode-ai").click()
    expect(page.locator("#propose-chat-log")).to_contain_text("A greenhouse fan with a safety stop")


def test_pin_edit_during_project_load_keeps_the_current_draft(page, studio_url):
    load_greenhouse_draft(page, studio_url)
    held, simulations = [], []
    project_pattern = "**/api/studio/project/diy_*"
    page.route(project_pattern, lambda route: held.append(route), times=1)
    page.on("request", lambda req: simulations.append(req) if req.url.endswith("/api/simulate") else None)
    with page.expect_request(project_pattern):
        page.locator("#diy-validate-btn").click()

    pin = page.locator("#diy-devices-editor input").first
    pin.fill("17")
    with page.expect_response(project_pattern):
        held[0].fulfill(response=held[0].fetch())
    page.wait_for_function("""() => document.querySelector('#wf-pane-2').hidden === false
      || document.querySelector('[data-project-status]').hidden === true""")

    playwright.expect(page.locator("#wf-pane-1")).to_be_visible(timeout=1000)
    playwright.expect(pin).to_have_value("17")
    playwright.expect(page.locator("#diy-validation-feedback")).to_be_hidden()
    playwright.expect(page.locator("#wf-step-2")).to_be_disabled()
    assert_bringup_controls_disabled(page)
    assert simulations == []


@pytest.mark.parametrize("simulation_pending", [False, True])
def test_pin_edit_after_opening_diy_project_retires_its_verification(page, studio_url, simulation_pending):
    load_greenhouse_draft(page, studio_url)
    held = []
    simulation_url = "**/api/simulate"
    if simulation_pending:
        page.route(simulation_url, lambda route: held.append(route), times=1)
    with page.expect_request(simulation_url):
        page.locator("#diy-validate-btn").click()
    if not simulation_pending:
        playwright.expect(page.locator("#twin-go-3")).to_be_enabled()

    page.locator("#wf-step-1").click()
    page.locator("#diy-devices-editor input").first.fill("17")
    if simulation_pending:
        with page.expect_response(simulation_url):
            held[0].fulfill(response=held[0].fetch())
        page.wait_for_function("""() => document.querySelector('#wf-step-2').disabled
          || document.querySelector('#sandbox-verdict-badge').textContent === 'Behavior untested'""")

    assert_bringup_controls_disabled(page)
    playwright.expect(page.locator("#wf-step-2")).to_be_disabled()
    playwright.expect(page.locator("#diy-validation-feedback")).to_be_hidden()


@pytest.mark.parametrize("diy_url", ["**/api/studio/diy/validate", "**/api/studio/project/diy_*"])
def test_new_ai_proposal_supersedes_a_pending_manual_project(page, studio_url, diy_url):
    load_greenhouse_draft(page, studio_url)
    manual, planner, simulations = [], [], []
    proposal_url = "**/api/studio/propose"
    page.route(diy_url, lambda route: manual.append(route), times=1)
    page.route(proposal_url, lambda route: planner.append(route))
    page.on("request", lambda req: simulations.append(req) if req.url.endswith("/api/simulate") else None)
    with page.expect_request(diy_url):
        page.locator("#diy-validate-btn").click()

    page.locator("#studio-mode-ai").click()
    page.locator("#propose-input").fill("Explore an alternative greenhouse design")
    with page.expect_request(proposal_url):
        page.locator("#propose-submit").click()
    page.locator("#studio-mode-diy").click()
    with page.expect_response(diy_url):
        manual[0].fulfill(response=manual[0].fetch())
    page.wait_for_function("""() => document.querySelector('#wf-pane-2').hidden === false
      || (document.querySelector('[data-project-status]').hidden
          && document.querySelector('#diy-status').dataset.validating === 'false')""")

    playwright.expect(page.locator("#wf-pane-1")).to_be_visible(timeout=1000)
    playwright.expect(page.locator("#wf-step-2")).to_be_disabled()
    assert simulations == []
    page.locator("#studio-mode-ai").click()
    with page.expect_response(proposal_url):
        planner[0].fulfill(status=503, json={"detail": "Current planner request completed"})
    playwright.expect(page.locator("#propose-chat-log")).to_contain_text("Current planner request completed")


@pytest.mark.parametrize("open_action", ["retry", "reopen"])
def test_pin_edit_retires_diy_reopen_and_retry_actions(page, studio_url, open_action):
    load_greenhouse_draft(page, studio_url)
    project_pattern = "**/api/studio/project/diy_*"
    page.route(
        project_pattern, lambda route: route.fulfill(status=503, json={"detail": "Temporary project failure"}), times=1
    )
    validate = page.locator("#diy-validate-btn")
    validate.click()
    retry = page.get_by_role("button", name="Retry opening project")
    reopen = page.locator("#diy-validation-feedback button")
    playwright.expect(retry).to_be_visible()
    playwright.expect(reopen).to_be_visible()

    page.locator('#diy-devices-editor [data-diy-part-id="button"] [data-diy-pin]').fill("24")
    playwright.expect(retry).to_be_hidden(timeout=1000)
    playwright.expect(reopen).to_be_hidden()

    page.route(
        project_pattern, lambda route: route.fulfill(status=503, json={"detail": "Temporary project failure"}), times=1
    )
    validate.click()
    playwright.expect(retry).to_be_visible()
    (retry if open_action == "retry" else reopen).click()
    playwright.expect(page.locator("#twin-title")).to_have_text("Greenhouse fan")
    playwright.expect(page.locator("#twin-go-3")).to_be_enabled()


@pytest.fixture
def pdf_page(page):
    # The PDF text contract also applies to the browser's WebGL fallback.
    disable_webgl(page)
    return page


@pytest.mark.parametrize("trigger", ["twin-download-pdf", "bringup-download-pdf"])
def test_pdf_export_details_are_optional_and_belong_only_to_the_download(
    pdf_page, studio_url, pdf_text_reader, trigger
):
    page = pdf_page
    if trigger == "bringup-download-pdf":
        page.set_viewport_size({"width": 375, "height": 780})
    open_captured_champion(page, studio_url)
    project_title = page.locator("#twin-title").text_content()
    if trigger == "bringup-download-pdf":
        page.locator("#twin-go-3").click()
    button = page.locator(f"#{trigger}")
    playwright.expect(button).to_be_enabled()
    dialog = page.get_by_role("dialog", name="Download Project Guide")
    title = dialog.get_by_label("Project title")
    notes = dialog.get_by_label("Notes for the PDF guide")
    requests = []
    page.on(
        "request", lambda request: requests.append(request) if request.url.endswith("/api/studio/export-pdf") else None
    )

    button.press("Enter")
    playwright.expect(dialog).to_be_visible()
    playwright.expect(dialog).to_be_in_viewport(ratio=1)
    playwright.expect(title).to_be_focused()
    playwright.expect(title).to_have_value(project_title)
    playwright.expect(notes).to_have_value("")
    for _ in range(8):
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.closest('dialog')?.id") == "pdf-export-dialog"
    title.fill("Discard this text")
    page.keyboard.press("Escape")
    playwright.expect(dialog).to_be_hidden()
    playwright.expect(button).to_be_focused()
    assert requests == []

    button.press("Enter")
    playwright.expect(title).to_have_value(project_title)
    title.fill("Workshop Guide")
    notes.fill("Cover note for this PDF")
    with page.expect_download(timeout=45000) as downloaded:
        page.locator("#pdf-export-submit").click()
    assert downloaded.value.suggested_filename == "workshop-guide-piguard-guide.pdf"
    assert requests[0].post_data_json["title"] == "Workshop Guide"
    assert requests[0].post_data_json["summary"] == "Cover note for this PDF"
    assert page.locator("#twin-title").text_content() == project_title
    playwright.expect(button).to_be_focused()
    text = subprocess.run(
        [pdf_text_reader, str(downloaded.value.path()), "-"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    assert "Workshop Guide" in text
    assert "Cover note for this PDF" in text


@pytest.mark.parametrize("after_failure", ["retry", "cancel", "reverify"])
def test_failed_pdf_export_restores_cover_only_for_the_current_verification(pdf_page, studio_url, after_failure):
    page = pdf_page
    open_captured_champion(page, studio_url)
    project_title = page.locator("#twin-title").text_content()
    button = page.locator("#twin-download-pdf")
    title = page.locator("#pdf-export-title")
    notes = page.locator("#pdf-export-notes")
    submit = page.locator("#pdf-export-submit")
    endpoint = "**/api/studio/export-pdf"
    page.route(endpoint, lambda route: route.fulfill(status=503, json={"detail": "Temporary export outage"}), times=1)

    button.click()
    title.fill("Retry this cover")
    notes.fill("Keep these notes for the retry.")
    with page.expect_response(endpoint) as failed:
        submit.click()
    assert failed.value.status == 503
    playwright.expect(page.locator("#wf-pane-2 [data-pdf-status]")).to_contain_text("PDF export failed")
    if after_failure == "reverify":
        page.locator("#twin-code-details summary").click()
        editor = page.locator("#sandbox-editor")
        editor.fill(editor.input_value() + "\n# A new verified revision\n")
        playwright.expect(button).to_be_enabled()
        page.locator("#sandbox-run-code").click()
        playwright.expect(button).to_be_enabled()
    else:
        button.click()
        playwright.expect(title).to_have_value("Retry this cover")
        playwright.expect(notes).to_have_value("Keep these notes for the retry.")
        if after_failure == "cancel":
            page.locator("#pdf-export-cancel").click()
        else:
            with page.expect_request(endpoint) as retried, page.expect_download() as downloaded:
                submit.click()
            assert retried.value.post_data_json["title"] == "Retry this cover"
            assert retried.value.post_data_json["summary"] == "Keep these notes for the retry."
            assert downloaded.value.path().read_bytes().startswith(b"%PDF-")

    button.click()
    playwright.expect(title).to_have_value(project_title)
    playwright.expect(notes).to_have_value("")


def export_guide_text(page, pdf_text_reader):
    button = page.locator("#twin-download-pdf")
    playwright.expect(button).to_be_enabled()
    with page.expect_download(timeout=45000) as downloaded:
        button.press("Enter")
        page.locator("#pdf-export-submit").click()
    return subprocess.run(
        [pdf_text_reader, str(downloaded.value.path()), "-"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout


def test_rechecked_capture_pdf_labels_provenance_and_keeps_supported_mcp(pdf_page, studio_url, pdf_text_reader):
    open_captured_champion(pdf_page, studio_url)
    pdf = export_guide_text(pdf_page, pdf_text_reader)
    mode = next(line for line in pdf.splitlines() if line.startswith("Mode:"))
    assert "captured controller" in mode.lower()
    assert "MCP 2.0 Safe Agent Interface" in pdf
    assert "get_board_status" in pdf
    assert "piguard_mcp_server.py" in pdf


def test_dispenser_guide_exports_the_shared_i2c_breadboard_holes(pdf_page, studio_url, pdf_text_reader):
    open_captured_champion(pdf_page, studio_url, task_id="blind_disp_004")
    text = " ".join(export_guide_text(pdf_page, pdf_text_reader).split())
    # The display takes the breakout taps. The ADC branches from spare holes
    # on the display's SDA and SCL terminal strips.
    for wire in (
        "Breakout A2 to F22",
        "Breakout A3 to F24",
        "Shared breadboard strip J22 to E37",
        "Shared breadboard strip J24 to E39",
    ):
        assert wire in text


def test_rejected_mcp_manifest_is_omitted_from_the_greenhouse_pdf(pdf_page, studio_url, pdf_text_reader):
    page = pdf_page
    serve_rejected_relay_manifest(page)
    load_greenhouse_draft(page, studio_url)
    page.locator("#diy-validate-btn").click()
    playwright.expect(page.locator("#sandbox-verdict-badge")).to_have_text("Behavior untested", timeout=10000)
    page.locator("#twin-mcp-details > summary").click()
    playwright.expect(page.locator("#mcp-board-status")).to_contain_text("UNBOUNDED_ACTUATOR_TOOL")
    pdf = export_guide_text(page, pdf_text_reader)
    contains_mcp_section = "MCP 2.0 Safe Agent Interface" in pdf
    assert not contains_mcp_section, "Rejected MCP interface appears in the verified document"
    contains_mcp_instructions = "piguard_mcp_server.py" in pdf
    assert not contains_mcp_instructions, "Rejected MCP setup commands appear in the verified document"
    assert re.search(r"Mode:\s*Manual pinout \(no model\)", pdf)
