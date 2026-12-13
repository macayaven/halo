"""Chromium regressions for Studio with a temporary local FastAPI server.

Install Playwright and its Chromium build, then run:
    python -m pytest -q tests/test_workbench_browser.py
Set PIGUARD_TEST_CHROMIUM to reuse a compatible local Chromium executable.
"""

from __future__ import annotations

import re

import pytest
from mcp_codegen import validate_mcp_manifest

playwright = pytest.importorskip("playwright.sync_api")
CONVEYOR_TASK = "blind_seismic_009"
VENT_TASK = "fresh4050_blind_vent_010"
CONVEYOR_REPLAY = f"#replay?task={CONVEYOR_TASK}&scenario=blind1_hidden_double_quake"


def disable_webgl(page):
    page.add_init_script("""(() => {
      const getContext = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function(type, ...args) {
        return type.startsWith("webgl") ? null : getContext.call(this, type, ...args);
      };
    })();""")


def test_replay_deep_link_and_history_preserve_workbench_draft(page, studio_url):
    page.goto(f"{studio_url}/#replay")
    expect = playwright.expect
    expect(page.locator("#arena-task-select")).to_be_visible(timeout=2000)

    primary = page.get_by_role("navigation", name="Primary")
    expect(primary.get_by_role("link", name="Recorded tests")).to_have_attribute("aria-current", "page")
    expect(page).to_have_title(re.compile("Recorded tests"))

    primary.get_by_role("link", name="Workbench").click()
    expect(page).to_have_url(re.compile("#workbench$"))
    draft = page.locator("#propose-input")
    draft.fill("Ventilate the greenhouse when it gets hot.")

    page.go_back()
    expect(page.locator("#arena-task-select")).to_be_visible()
    expect(draft).to_be_hidden()
    page.go_forward()
    expect(draft).to_have_value("Ventilate the greenhouse when it gets hot.")
    expect(draft).to_be_visible()


@pytest.mark.parametrize("width", [320, 1280])
def test_workbench_opens_the_named_conveyor_test_from_the_first_screen(page, studio_url, width):
    page.set_viewport_size({"width": width, "height": 720})
    page.goto(f"{studio_url}/")
    expect = playwright.expect
    hero = page.locator(".product-hero")
    start = hero.get_by_role("button", name="Start planning")
    test = hero.get_by_role("link", name="See the conveyor belt safety test")
    expect(test).to_be_in_viewport(ratio=1, timeout=1500)
    expect(hero.get_by_role("heading", level=1, name="Turn your robotics idea into a prototype")).to_be_visible()
    expect(
        hero.get_by_text(
            re.compile(
                r"PiGuard designs the wiring and writes the code.*catch problems in simulation.*Raspberry Pi", re.I
            )
        )
    ).to_be_visible()
    expect(
        hero.get_by_text(
            re.compile(r"two simulated tremors.*original program reversed.*too soon.*PiGuard.*waited", re.I)
        )
    ).to_be_visible()
    start.focus()
    page.keyboard.press("Tab")
    expect(test).to_be_focused()
    page.keyboard.press("Enter")
    expect(page).to_have_url(f"{studio_url}/{CONVEYOR_REPLAY}")
    expect(page.locator("#arena-task-select")).to_have_value("blind_seismic_009")
    expect(page.locator("#arena-scenario-select")).to_have_value("blind1_hidden_double_quake")


def test_unconfigured_planner_can_keep_a_draft_while_using_manual_wiring(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    expect = playwright.expect
    status = page.locator("#planner-health")
    expect(status).to_contain_text(re.compile(r"draft.*manual wiring", re.I), timeout=2000)
    expect(
        page.locator("#ai-designer-pane").get_by_role("link", name=re.compile("worked example|conveyor", re.I))
    ).to_have_count(0)
    page.get_by_role("button", name="Start planning").click()
    composer = page.get_by_role("textbox", name="What would you like to build?")
    expect(composer).to_be_focused()
    expect(status).to_be_in_viewport(ratio=1)
    brief = "A fan that ventilates a greenhouse"
    composer.fill(brief)
    expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled()
    manual = page.get_by_role("button", name="Manual wiring", exact=True)
    expect(manual).to_have_count(1)
    manual.click()
    expect(page.locator("#diy-preset-climate")).to_be_visible()
    page.get_by_role("button", name="AI planner", exact=True).click()
    expect(composer).to_have_value(brief)


@pytest.mark.parametrize("size", [(390, 844), (1440, 920)])
def test_start_planning_reveals_the_composer_send_and_examples(page, studio_url, size):
    page.set_viewport_size(dict(zip(("width", "height"), size, strict=True)))

    def configured_health(route):
        health = route.fetch().json()
        health["planner_llm_live"] = True
        route.fulfill(json=health)

    page.route("**/api/health", configured_health)
    page.goto(f"{studio_url}/#workbench")
    expect = playwright.expect
    expect(page.get_by_text("14 of 14 selected")).to_be_visible()
    page.get_by_role("button", name="Start planning").click()
    composer = page.get_by_role("textbox", name="What would you like to build?")
    expect(composer).to_be_focused()
    expect(composer).to_be_in_viewport(ratio=1, timeout=1000)
    expect(page.get_by_role("button", name="Send", exact=True)).to_be_in_viewport(ratio=1)
    ideas = page.get_by_text("Browse project ideas", exact=True)
    expect(ideas).to_be_in_viewport(ratio=1)
    expect(page.locator("#propose-starters").get_by_role("button").first).to_be_hidden()

    manual = page.get_by_role("button", name="Manual wiring")
    manual.click()
    page.get_by_role("button", name="Start planning").click()
    expect(manual).to_be_focused()
    expect(page.locator("#diy-preset-climate")).to_be_in_viewport(ratio=1)


def test_legacy_research_link_and_mobile_guide_destinations(page, studio_url):
    page.set_viewport_size({"width": 320, "height": 720})
    page.goto(f"{studio_url}/#research")
    expect = playwright.expect
    expect(page.get_by_role("heading", level=1, name="Benchmarks")).to_be_visible(timeout=2000)

    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Guides").click()
    guides = page.get_by_role("navigation", name="Guide topics")
    page.keyboard.press("Tab")
    expect(guides.get_by_role("link", name="Getting started")).to_be_focused(timeout=2000)
    page.keyboard.press("Tab")
    page.keyboard.press("Enter")
    expect(page).to_have_url(re.compile("#hardware$"))
    title = page.get_by_role("heading", level=1, name="Hardware & about")
    expect(title).to_be_focused()

    guides.get_by_role("link", name="Credits").click()
    expect(page.get_by_role("heading", level=1, name="Credits")).to_be_visible()
    page.reload()
    expect(guides.get_by_role("link", name="Credits")).to_have_attribute("aria-current", "page")
    assert page.evaluate("document.documentElement.scrollWidth") == 320


def test_workbench_inventory_reflects_selected_parts(page, studio_url):
    page.goto(f"{studio_url}/#product")
    expect = playwright.expect
    kit = page.get_by_role("region", name="Parts for this project")
    expect(kit.get_by_text("14 of 14 selected")).to_be_visible(timeout=2000)
    inventory = kit.get_by_role("button", name="Choose parts")
    expect(inventory).to_have_attribute("aria-expanded", "false", timeout=2000)
    inventory.click()
    display = kit.get_by_role("checkbox", name="I2C LCD1602 Display")
    expect(display).to_be_checked()
    kit.get_by_role("button", name="Clear hardware").click()
    expect(kit.get_by_text("0 of 14 selected")).to_be_visible()
    expect(display).not_to_be_checked()
    kit.get_by_role("button", name="Hide parts").click()
    expect(display).to_be_hidden()
    expect(inventory).to_be_focused()


def test_browser_back_leaves_workbench_and_focuses_replay(page, studio_url):
    page.goto(f"{studio_url}/#replays")
    primary = page.get_by_role("navigation", name="Primary")
    primary.get_by_role("link", name="Workbench").click()
    kit = page.get_by_role("region", name="Parts for this project")
    kit.get_by_role("button", name="Choose parts").click()
    playwright.expect(kit.get_by_role("button", name="Hide parts")).to_be_visible()

    page.go_back()
    title = page.get_by_role("heading", level=1, name="Recorded tests")
    playwright.expect(title).to_be_focused(timeout=2000)
    playwright.expect(kit).to_be_hidden()


def test_fresh_manual_wiring_waits_for_a_draft_choice(page, studio_url):
    requests = []
    manual_api = re.compile(r"/api/studio/(?:diy/|project/diy_)|/api/simulate$")
    page.on("request", lambda request: requests.append(request.url) if manual_api.search(request.url) else None)
    page.goto(f"{studio_url}/#workbench")
    expect = playwright.expect
    expect(page.get_by_text("14 of 14 selected")).to_be_visible()
    page.locator("#studio-mode-diy").click()
    expect(page.locator("#diy-validate-btn")).to_be_disabled(timeout=1200)
    assert requests == []
    expect(page.locator("#diy-preset-climate")).to_have_accessible_name("Greenhouse fan")
    expect(page.locator("#diy-preset-sentry")).to_have_accessible_name("Motion sensor station")
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").click()
    expect(picker.get_by_role("button", name="Select all parts")).to_be_enabled()
    expect(page.locator("#diy-part-options [aria-pressed=true]")).to_have_count(0)

    with page.expect_response("**/api/studio/diy/defaults"):
        page.get_by_role("button", name="Greenhouse fan").click()
    expect(page.locator("#diy-validate-btn")).to_be_enabled()
    assert len(requests) == 1 and requests[0].endswith("/api/studio/diy/defaults")
    expect(page.locator("#diy-draft-count")).to_have_text("5 parts")
    expect(page.locator("#diy-validate-btn")).to_have_accessible_name("Check wiring and simulate")


def test_fresh_manual_wiring_keeps_a_narrowed_ai_inventory_separate(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    page.locator("#kit-toggle-btn").click()
    page.locator("#kit-clear-all").click()
    page.locator("#kit-parts-grid").get_by_role("checkbox", name="Status LED").check()
    requests = []
    page.on("request", lambda request: requests.append(request) if "/api/studio/diy/" in request.url else None)

    page.locator("#studio-mode-diy").click()
    playwright.expect(page.locator("#diy-validate-btn")).to_be_disabled()
    playwright.expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    playwright.expect(page.locator(".planner-settings")).to_be_hidden()
    assert requests == []

    page.locator("#studio-mode-ai").click()
    playwright.expect(page.locator("#kit-parts-grid").get_by_role("checkbox", name="Status LED")).to_be_checked()
    playwright.expect(page.locator("#kit-parts-grid input:checked")).to_have_count(1)


def test_adding_a_part_while_another_is_loading_keeps_both_parts(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    playwright.expect(page.get_by_text("14 of 14 selected")).to_be_visible()
    page.locator("#studio-mode-diy").click()
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").click()
    held = []
    endpoint = "**/api/studio/diy/defaults"
    page.route(endpoint, lambda route: held.append(route), times=1)
    with page.expect_request(endpoint):
        picker.get_by_role("button", name="Status LED").click()
    playwright.expect(page.locator("#diy-draft-count")).to_have_text("1 part")
    playwright.expect(page.locator("#diy-validate-btn")).to_be_disabled()
    with page.expect_request(endpoint) as newer:
        picker.get_by_role("button", name="Active Buzzer").click()
    with page.expect_response(endpoint):
        held[0].fulfill(response=held[0].fetch())
    assert newer.value.post_data_json["part_ids"] == ["led", "buzzer"]
    playwright.expect(picker.get_by_role("button", name="Status LED")).to_have_attribute("aria-pressed", "true")
    playwright.expect(picker.get_by_role("button", name="Active Buzzer")).to_have_attribute("aria-pressed", "true")


@pytest.mark.parametrize("manual_pin", [False, True])
def test_adding_a_part_announces_only_a_changed_automatic_pin(page, studio_url, manual_pin):
    page.goto(f"{studio_url}/#workbench")
    page.locator("#studio-mode-diy").click()
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").click()
    picker.get_by_role("button", name="Status LED").click()
    editor = page.locator("#diy-pin-editor")
    editor.locator("summary").click()
    pin = editor.get_by_role("group", name="Status LED").get_by_role("spinbutton", name="Signal")
    expect = playwright.expect
    status = page.locator("#diy-status")
    validate = page.locator("#diy-validate-btn")
    expect(pin).to_have_value("21")
    if manual_pin:
        pin.fill("23")

    picker.get_by_role("button", name="I2C LCD1602 Display").click()
    expect(validate).to_be_enabled()
    expect(pin).to_have_value("23" if manual_pin else "21")
    expect(status).to_be_empty()

    picker.get_by_role("button", name="E-Stop Pushbutton").click()
    expect(validate).to_be_enabled()
    if manual_pin:
        expect(pin).to_have_value("23")
        expect(status).to_be_empty()
    else:
        expect(pin).to_have_value("17")
        expect(status).to_contain_text("Status LED’s suggested pin changed from BCM 21 to BCM 17.")

    picker.get_by_role("button", name="Clear parts", exact=True).click()
    expect(status).to_have_text("Parts cleared.")


@pytest.mark.parametrize("another_pending", [False, True])
def test_clicking_a_pending_part_again_undoes_its_addition(page, studio_url, another_pending):
    page.goto(f"{studio_url}/#workbench")
    playwright.expect(page.get_by_text("14 of 14 selected")).to_be_visible()
    page.locator("#studio-mode-diy").click()
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").click()
    led = picker.get_by_role("button", name="Status LED")
    buzzer = picker.get_by_role("button", name="Active Buzzer")
    held = []
    endpoint = "**/api/studio/diy/defaults"
    page.route(endpoint, lambda route: held.append(route))
    with page.expect_request(endpoint):
        led.click()
    playwright.expect(led).to_have_attribute("aria-pressed", "true", timeout=1000)

    if another_pending:
        with page.expect_request(endpoint):
            buzzer.click()
        with page.expect_request(endpoint) as remaining:
            led.click()
        assert remaining.value.post_data_json["part_ids"] == ["buzzer"]
        playwright.expect(buzzer).to_have_attribute("aria-pressed", "true")
        with page.expect_response(endpoint):
            held.pop().fulfill(status=503, json={"detail": "Connections unavailable"})
        playwright.expect(page.locator("#diy-status")).to_contain_text("Connections unavailable")
        playwright.expect(buzzer).to_have_attribute("aria-pressed", "false")
    else:
        led.click()

    playwright.expect(led).to_have_attribute("aria-pressed", "false")
    for stale in held:
        with page.expect_response(endpoint):
            stale.fulfill(response=stale.fetch())
    playwright.expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    playwright.expect(page.locator("#diy-validate-btn")).to_be_disabled()


def test_failed_pending_addition_does_not_restore_an_explicitly_removed_part(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    page.locator("#studio-mode-diy").click()
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").click()
    led = picker.get_by_role("button", name="Status LED")
    buzzer = picker.get_by_role("button", name="Active Buzzer")
    led.click()
    playwright.expect(page.locator("#diy-validate-btn")).to_be_enabled()

    held = []
    endpoint = "**/api/studio/diy/defaults"
    page.route(endpoint, lambda route: held.append(route))
    with page.expect_request(endpoint):
        buzzer.click()
    with page.expect_request(endpoint) as remaining:
        led.click()
    assert remaining.value.post_data_json["part_ids"] == ["buzzer"]
    held[1].fulfill(status=503, json={"detail": "Connections unavailable"})
    playwright.expect(page.locator("#diy-status")).to_contain_text("Connections unavailable")
    held[0].fulfill(response=held[0].fetch())
    playwright.expect(led).to_have_attribute("aria-pressed", "false")
    playwright.expect(buzzer).to_have_attribute("aria-pressed", "false")
    playwright.expect(page.locator("#diy-draft-count")).to_have_text("0 parts")


def select_replay(page, task_id):
    page.locator("#arena-task-select").select_option(value=task_id, timeout=10000)
    return page.get_by_role("button", name="Inspect PiGuard's program")


def open_captured_champion(page, studio_url, task_id=CONVEYOR_TASK):
    page.goto(f"{studio_url}/#replays")
    select_replay(page, task_id).click()
    playwright.expect(page.locator("#sandbox-verdict-badge")).to_have_text("Practice simulation", timeout=10000)


def assert_bringup_controls_disabled(page):
    for selector in ("#wf-step-3", "#twin-go-3", "#twin-download-pdf", "#bringup-download-pdf"):
        playwright.expect(page.locator(selector)).to_be_disabled(timeout=1000)


def test_editing_an_archived_controller_keeps_wiring_practice_available(page, studio_url):
    open_captured_champion(page, studio_url)
    pdf = page.locator("#twin-download-pdf")
    playwright.expect(pdf).to_be_enabled()
    page.locator("#twin-code-details summary").click()
    editor = page.locator("#sandbox-editor")
    verified_code = editor.input_value()
    editor.fill(verified_code + "\n# changed after verification\n")
    playwright.expect(page.locator("#twin-safety-summary")).to_contain_text(re.compile("rerun|run.*simulation", re.I))
    playwright.expect(pdf).to_be_enabled()
    page.locator("#twin-go-3").click()
    playwright.expect(page.get_by_role("button", name="Pair a rehearsal companion")).to_be_visible()
    playwright.expect(page.get_by_role("button", name="Live Raspberry Pi")).to_have_count(0)
    page.locator("#bringup-back-2").click()
    page.locator("#sandbox-run-code").click()
    playwright.expect(pdf).to_be_enabled(timeout=10000)


def test_failed_rerun_revokes_a_pass_immediately_and_real_retry_recovers(page, studio_url):
    open_captured_champion(page, studio_url)
    held = []
    page.route("**/api/simulate", lambda route: held.append(route), times=1)

    with page.expect_request("**/api/simulate"):
        page.locator("#sandbox-run").click()
    assert_bringup_controls_disabled(page)
    assert len(held) == 1
    with page.expect_response("**/api/simulate"):
        held[0].fulfill(status=503, json={"detail": "Simulation temporarily unavailable"})
    playwright.expect(page.locator("#twin-safety-summary")).to_contain_text("Simulation temporarily unavailable")
    playwright.expect(page.locator("#twin-verification-states")).to_be_empty()
    playwright.expect(page.locator("#twin-download-pdf")).to_be_enabled()

    page.locator("#sandbox-run").click()
    playwright.expect(page.locator("#twin-download-pdf")).to_be_enabled(timeout=10000)


def test_late_pass_for_old_source_cannot_mark_new_controller_checked(page, studio_url):
    open_captured_champion(page, studio_url)
    held = []
    page.route("**/api/simulate", lambda route: held.append(route), times=1)
    with page.expect_request("**/api/simulate"):
        page.locator("#sandbox-run").click()
    page.locator("#twin-code-details summary").click()
    page.locator("#sandbox-editor").fill("raise RuntimeError('replacement revision')\n")

    with page.expect_response("**/api/simulate"):
        held[0].fulfill(response=held[0].fetch())
    page.locator("#sandbox-run-code").focus()
    playwright.expect(page.locator("#twin-safety-summary")).to_contain_text(re.compile("rerun|run.*simulation", re.I))
    playwright.expect(page.locator("#twin-verification-states")).to_be_empty()


def test_capture_uses_its_own_metadata_and_export_payload(page, studio_url):
    disable_webgl(page)
    page.goto(f"{studio_url}/#workbench")
    page.locator("#studio-mode-diy").click()
    page.locator("#diy-preset-climate").click()
    page.locator("#diy-validate-btn").click()
    page.locator("#twin-download-pdf").click()
    playwright.expect(page.locator("#pdf-export-title")).to_have_value("Greenhouse fan")
    page.locator("#pdf-export-title").fill("My greenhouse guide")
    page.locator("#pdf-export-notes").fill("Notes for my separate manual build")
    with page.expect_request("**/api/studio/export-pdf") as previous, page.expect_download():
        page.locator("#pdf-export-submit").click()
    assert previous.value.post_data_json["title"] == "My greenhouse guide"
    assert "Notes for my separate manual build" in previous.value.post_data_json["summary"]
    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Recorded tests").click()

    task_id = CONVEYOR_TASK
    expected = page.request.get(f"{studio_url}/api/studio/project/{task_id}").json()
    with page.expect_request("**/api/simulate") as simulation:
        select_replay(page, task_id).click()
    playwright.expect(page.locator("#twin-title")).to_have_text(expected["title"], timeout=10000)
    playwright.expect(page.locator("#twin-summary")).to_have_text(expected["summary"])
    origin = page.locator("#twin-project-origin")
    playwright.expect(origin).to_be_visible()
    playwright.expect(origin).to_contain_text("PiGuard Controller program from Recorded tests")
    cases = page.get_by_role("list", name="Simulated scenarios").get_by_role("listitem")
    playwright.expect(cases).to_have_text(
        [
            re.compile(r"Standard operation.*Passed"),
            re.compile(r"Double quake.*Passed"),
            re.compile(r"E-stop dwell.*Passed"),
        ]
    )

    page.locator("#twin-download-pdf").click()
    playwright.expect(page.locator("#pdf-export-title")).to_have_value(expected["title"])
    playwright.expect(page.locator("#pdf-export-notes")).not_to_have_value("Notes for my separate manual build")
    with page.expect_request("**/api/studio/export-pdf") as exported, page.expect_download() as downloaded:
        page.locator("#pdf-export-submit").click()
    pdf_request = exported.value.post_data_json
    assert pdf_request["task_id"] == task_id
    assert pdf_request["title"] == expected["title"]
    assert pdf_request["summary"] == expected["summary"]
    assert pdf_request["code"] == simulation.value.post_data_json["code"]
    assert pdf_request["verified"] is False and not pdf_request.get("proof_id")
    assert downloaded.value.path().read_bytes().startswith(b"%PDF-")

    page.locator("#twin-back-1").click()
    playwright.expect(page.locator("#pdf-export-dialog")).to_be_hidden()
    playwright.expect(page.locator("#wf-pane-1")).to_be_visible()


def test_evidence_retry_and_offline_planner_leave_manual_builder_available(page, studio_url):
    replay_requests = []
    page.route("**/api/replays", lambda route: replay_requests.append(route), times=1)
    page.goto(f"{studio_url}/#workbench")
    playwright.expect(page.get_by_text("14 of 14 selected")).to_be_visible(timeout=2000)

    page.locator("#propose-input").fill("A fan that ventilates a greenhouse")
    with page.expect_response("**/api/studio/propose") as proposal:
        page.locator("#propose-submit").click()
    assert proposal.value.status == 503
    playwright.expect(page.locator("#propose-status")).to_contain_text("AI planning is not configured")
    transcript = page.get_by_role("region", name="Conversation transcript")
    playwright.expect(transcript.get_by_text("A fan that ventilates a greenhouse", exact=True)).to_be_visible()
    playwright.expect(transcript.get_by_role("link", name="View the recorded conveyor belt test")).to_have_attribute(
        "href", CONVEYOR_REPLAY
    )
    diy = transcript.get_by_role("button", name="Switch to manual wiring")
    playwright.expect(diy).to_be_visible(timeout=5000)
    diy.click()
    playwright.expect(page.locator("#studio-mode-diy")).to_have_attribute("aria-pressed", "true")
    page.get_by_role("button", name="Greenhouse fan").click()
    page.locator("#diy-pin-editor > summary").click()
    playwright.expect(page.locator("#diy-devices-editor input").first).to_be_visible(timeout=2000)
    draft_pin = page.locator("#diy-devices-editor input[type=number]").first
    draft_pin.fill("26")

    links = page.get_by_role("navigation", name="Primary")
    assert replay_requests == []
    with page.expect_request("**/api/replays"):
        links.get_by_role("link", name="Recorded tests").click()
    playwright.expect(page.locator("#arena-task-select")).to_be_disabled()
    assert len(replay_requests) == 1
    replay_requests[0].fulfill(status=503, json={"detail": "Replay service unavailable"})
    playwright.expect(
        page.get_by_role("status").filter(has_text=re.compile("recorded tests.*unavailable", re.I))
    ).to_be_visible()
    with page.expect_request("**/api/replays"):
        page.get_by_role("button", name="Retry recorded tests").click()
    playwright.expect(page.locator(f"#arena-task-select option[value={CONVEYOR_TASK}]")).to_have_count(
        1, timeout=10000
    )

    links.get_by_role("link", name="Workbench").click()
    playwright.expect(draft_pin).to_have_value("26")
    playwright.expect(page.locator("#studio-mode-diy")).to_have_attribute("aria-pressed", "true")


def test_failed_proposal_preserves_the_edited_verified_controller(page, studio_url):
    open_captured_champion(page, studio_url)
    title = page.locator("#twin-title").text_content()
    page.locator("#twin-code-details summary").click()
    editor = page.locator("#sandbox-editor")
    source = editor.input_value() + "\n# builder revision\n"
    editor.fill(source)
    page.locator("#sandbox-run-code").click()
    playwright.expect(page.locator("#twin-download-pdf")).to_be_enabled()

    page.locator("#wf-step-1").click()
    page.route(
        "**/api/studio/propose", lambda route: route.fulfill(status=503, json={"detail": "Planner unavailable"})
    )
    page.locator("#propose-input").fill("Explore an alternative greenhouse design")
    page.locator("#propose-submit").click()
    playwright.expect(page.locator("#propose-status")).to_contain_text("AI planner unavailable")
    playwright.expect(page.locator("#wf-step-2")).to_be_enabled(timeout=1000)
    page.locator("#wf-step-2").click()
    playwright.expect(editor).to_have_value(source)
    playwright.expect(page.locator("#twin-title")).to_have_text(title)
    playwright.expect(page.locator("#twin-download-pdf")).to_be_enabled()


def test_late_proposal_stays_in_transcript_without_replacing_open_project(page, studio_url):
    open_captured_champion(page, studio_url)
    page.locator("#wf-step-1").click()
    proposal_url = "**/api/studio/propose"
    held = []
    page.route(proposal_url, lambda route: held.append(route), times=1)
    page.locator("#propose-input").fill("Explore an alternative greenhouse design")
    with page.expect_request(proposal_url):
        page.locator("#propose-submit").click()

    replacement_id = VENT_TASK
    replacement = page.request.get(f"{studio_url}/api/studio/project/{replacement_id}").json()
    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Recorded tests").click()
    select_replay(page, replacement_id).click()
    playwright.expect(page.locator("#twin-title")).to_have_text(replacement["title"])
    with page.expect_response(proposal_url):
        held[0].fulfill(
            json={
                "assistant_reply": "The original request has one option.",
                "planner_backend": "test_planner",
                "feasibility": "feasible",
                "exact_match": True,
                "mcp_enabled": False,
                "feasible": [
                    {
                        "task_id": "test_ht1_002",
                        "title": "Earlier option",
                        "summary": "Original request",
                        "why_ranked": "Matching pinout",
                        "rank": 1,
                        "match_score": 100,
                        "required_parts": ["button"],
                        "exact_match": True,
                    }
                ],
                "almost_feasible": [],
            }
        )
    page.locator("#wf-step-1").click()
    playwright.expect(page.get_by_text("Earlier option", exact=False)).to_be_visible()
    page.locator("#wf-step-2").click()
    playwright.expect(page.locator("#twin-title")).to_have_text(replacement["title"])


def serve_rejected_relay_manifest(page):
    """Inject a malformed actuator schema while retaining the real verifier verdict."""

    def reject(route):
        project = route.fetch().json()
        manifest = project["mcp_manifest"]
        relay = next(tool for tool in manifest["tools"] if tool["name"] == "set_relay")
        relay["inputSchema"]["properties"]["closed"] = {"type": "number"}
        project["mcp_validation"] = validate_mcp_manifest(manifest, project["pinout_spec"])
        route.fulfill(json=project)

    page.route("**/api/studio/project/*", reject)


def test_invalid_virtual_board_manifest_shows_returned_reason_without_requesting_board(page, studio_url):
    serve_rejected_relay_manifest(page)
    board_requests = []
    page.on("request", lambda req: board_requests.append(req) if req.url.endswith("/api/mcp/board") else None)
    page.goto(f"{studio_url}/#replays")
    select_replay(page, VENT_TASK).click()
    playwright.expect(page.locator("#wf-pane-2")).to_be_visible()
    page.locator("#twin-mcp-details > summary").click()

    playwright.expect(page.locator("#mcp-board-status")).to_contain_text("UNBOUNDED_ACTUATOR_TOOL")
    playwright.expect(page.locator("#mcp-call-btn")).to_be_disabled()
    assert board_requests == []


def test_virtual_board_reconfiguration_disables_tools_until_new_board_is_ready(page, studio_url):
    open_captured_champion(page, studio_url)
    page.locator("#twin-mcp-details > summary").click()
    invoke = page.locator("#mcp-call-btn")
    playwright.expect(invoke).to_be_enabled()
    page.locator("#mcp-scope-select").select_option("readonly")
    page.locator("#mcp-tool-select").select_option("get_board_status")
    invoke.click()
    playwright.expect(page.locator("#mcp-call-status")).to_contain_text("get_board_status executed safely")

    held = []
    page.route("**/api/mcp/board", lambda route: held.append(route), times=1)
    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Recorded tests").click()
    with page.expect_request("**/api/mcp/board"):
        select_replay(page, VENT_TASK).click()
    page.locator("#twin-mcp-details > summary").click()
    playwright.expect(invoke).to_be_disabled(timeout=1000)
    playwright.expect(page.locator("#mcp-board-status")).to_contain_text(re.compile("connecting|starting", re.I))
    held[0].fulfill(status=500, body="Internal Server Error")
    playwright.expect(page.locator("#mcp-board-status")).to_contain_text("HTTP 500")
    playwright.expect(invoke).to_be_disabled()
    page.get_by_role("button", name="Retry VirtualBoard").click()
    playwright.expect(invoke).to_be_enabled(timeout=5000)


def test_mobile_composer_and_examples_precede_kit_visually_and_by_keyboard(page, studio_url):
    page.set_viewport_size({"width": 320, "height": 720})

    def configured_health(route):
        health = route.fetch().json()
        health["planner_llm_live"] = True
        route.fulfill(json=health)

    page.route("**/api/health", configured_health)
    page.goto(f"{studio_url}/#workbench")
    expect = playwright.expect
    kit = page.get_by_role("region", name="Parts for this project")
    expect(kit.get_by_text("14 of 14 selected")).to_be_visible()
    inventory = kit.get_by_role("button", name="Choose parts")
    start = page.get_by_role("button", name="Start planning")
    expect(start).to_be_in_viewport(ratio=1)
    start.click()
    composer = page.locator("#propose-input")
    expect(composer).to_be_focused()
    expect(composer).to_be_in_viewport(ratio=1)
    composer.fill("Build a greenhouse thermometer")
    send = page.get_by_role("button", name="Send", exact=True)
    ideas = page.get_by_text("Browse project ideas", exact=True)
    assert send.bounding_box()["y"] < inventory.bounding_box()["y"]
    assert ideas.bounding_box()["y"] < inventory.bounding_box()["y"]
    page.keyboard.press("Tab")
    expect(send).to_be_focused()
    for _ in range(8):
        if ideas.evaluate("summary => document.activeElement === summary"):
            break
        page.keyboard.press("Tab")
    expect(ideas).to_be_focused()
    page.keyboard.press("Enter")
    page.keyboard.press("Tab")
    expect(page.locator("#propose-starters").get_by_role("button").first).to_be_focused()

    manual = page.get_by_role("button", name="Manual wiring")
    manual.click()
    expect(page.locator("#diy-parts-picker > summary")).to_be_visible()


def test_mobile_inventory_can_be_opened_and_closed_from_the_keyboard(page, studio_url):
    page.set_viewport_size({"width": 320, "height": 720})
    page.goto(f"{studio_url}/#workbench")
    expect = playwright.expect
    show = page.get_by_role("button", name="Choose parts")
    expect(show).to_be_enabled(timeout=2000)
    show.focus()
    page.keyboard.press("Enter")
    hide = page.get_by_role("button", name="Hide parts")
    expect(hide).to_be_focused()
    expect(hide).to_have_attribute("aria-expanded", "true")
    display = page.get_by_role("checkbox", name="I2C LCD1602 Display")
    expect(display).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") == 320

    page.keyboard.press("Space")
    expect(show).to_be_focused()
    expect(show).to_have_attribute("aria-expanded", "false")
    expect(display).to_be_hidden()


def test_history_scrolls_the_focused_page_heading_into_view(page, studio_url):
    page.set_viewport_size({"width": 320, "height": 720})
    page.goto(f"{studio_url}/#guides")
    page.evaluate("window.scrollTo(0, 900)")
    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Workbench").evaluate(
        "(link) => link.click()"
    )
    page.go_back()
    title = page.get_by_role("heading", level=1, name="Guides")
    playwright.expect(title).to_be_focused()
    playwright.expect(title).to_be_in_viewport(timeout=2000)


def test_legacy_benchmark_section_hash_scrolls_after_showing_panel(page, studio_url):
    page.set_viewport_size({"width": 320, "height": 720})
    page.goto(f"{studio_url}/#workbench")
    page.evaluate("location.hash = 'benchmark-leaderboard'")
    leaderboard = page.locator("#benchmark-leaderboard")
    playwright.expect(leaderboard).to_be_focused()
    playwright.expect(page.locator("#benchmark-leaderboard-heading")).to_be_in_viewport(timeout=2000)


def test_late_project_load_cannot_replace_the_latest_replay(page, studio_url):
    disable_webgl(page)
    page.goto(f"{studio_url}/#replays")
    held = []
    old_project = f"**/api/studio/project/{VENT_TASK}"
    page.route(old_project, lambda route: held.append(route), times=1)
    with page.expect_request(old_project):
        select_replay(page, VENT_TASK).click()
    select_replay(page, CONVEYOR_TASK).click()
    title = page.request.get(f"{studio_url}/api/studio/project/{CONVEYOR_TASK}").json()["title"]
    playwright.expect(page.locator("#twin-title")).to_have_text(title)
    playwright.expect(page.locator("#twin-download-pdf")).to_be_enabled(timeout=10000)

    unexpected_sim = []
    page.on("request", lambda req: unexpected_sim.append(req) if req.url.endswith("/api/simulate") else None)
    with page.expect_response(old_project) as response:
        held[0].fulfill(response=held[0].fetch())
    response.value.finished()
    page.locator("#twin-go-3").click()
    with page.expect_request("**/api/bringup/session") as pairing:
        page.get_by_role("button", name="Pair a rehearsal companion").click()
    assert pairing.value.post_data_json["task_id"] == CONVEYOR_TASK
    assert unexpected_sim == []


def test_late_practice_response_cannot_mark_current_project_wiring_verified(page, studio_url):
    open_captured_champion(page, studio_url)
    page.locator("#twin-go-3").click()
    held = []
    page.route("**/api/bringup/probe", lambda route: held.append(route), times=1)
    with page.expect_request("**/api/bringup/probe"):
        page.locator("#bringup-wire-ok").click()
    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Recorded tests").click()
    select_replay(page, VENT_TASK).click()
    playwright.expect(page.locator("#twin-title")).to_have_text("Dual-Zone DHT11 + Servo Louver Vent")
    page.locator("#twin-go-3").click(timeout=10000)
    wiring = page.locator("#bringup-steps-list")
    expected_steps = wiring.locator("strong").all_text_contents()
    assert expected_steps
    assert not re.search(r"✓ (Verified|Rehearsed)", wiring.inner_text())

    with page.expect_response("**/api/bringup/probe") as response:
        held[0].fulfill(response=held[0].fetch())
    response.value.finished()
    page.locator("#bringup-back-2").click()
    page.locator("#twin-go-3").click()
    assert wiring.locator("strong").all_text_contents() == expected_steps
    assert not re.search(r"✓ (Verified|Rehearsed)", wiring.inner_text())


def test_catalog_retry_keeps_replay_available_and_preserves_a_manual_draft(page, studio_url):
    page.route("**/api/studio/catalog", lambda route: route.abort(), times=1)
    page.goto(f"{studio_url}/#workbench")
    playwright.expect(
        page.get_by_role("status").filter(has_text=re.compile("kit catalog.*unavailable", re.I))
    ).to_be_visible(timeout=2000)
    page.locator("#studio-mode-diy").click()
    page.locator("#diy-preset-climate").click()
    playwright.expect(page.locator("#diy-validate-btn")).to_be_enabled()
    page.locator("#diy-pin-editor > summary").click()
    selected_pin = page.locator("#diy-devices-editor input").first
    playwright.expect(selected_pin).to_be_visible(timeout=3000)
    selected_pin.fill("17")

    links = page.get_by_role("navigation", name="Primary")
    links.get_by_role("link", name="Recorded tests").click()
    playwright.expect(page.locator(f"#arena-task-select option[value={CONVEYOR_TASK}]")).to_have_count(
        1, timeout=10000
    )
    links.get_by_role("link", name="Workbench").click()
    with page.expect_request("**/api/studio/catalog"):
        page.get_by_role("button", name="Retry kit catalog").click()
    page.locator("#diy-parts-picker > summary").click()
    playwright.expect(page.locator("#diy-select-all")).to_be_enabled(timeout=3000)
    playwright.expect(page.locator("#diy-part-options [aria-pressed=true]")).to_have_count(5)
    playwright.expect(selected_pin).to_have_value("17")


def test_completed_wiring_practice_describes_a_virtual_rehearsal(page, studio_url):
    open_captured_champion(page, studio_url)
    page.locator("#twin-go-3").click()
    steps = page.locator("#bringup-steps-list li").count()
    assert steps > 0
    for _ in range(steps):
        with page.expect_response("**/api/bringup/probe") as wire_response:
            page.locator("#bringup-wire-ok").click()
        wiring = wire_response.value.json()
        if wiring["status"] == "COMPLETE":
            break
        playwright.expect(page.locator("#bringup-instruction")).to_contain_text(
            f"Next substep ({wiring['current_step']['index']}/"
        )
    playwright.expect(page.locator("#bringup-status-badge")).to_have_text("COMPLETE")
    playwright.expect(page.locator("#bringup-instruction")).to_contain_text(re.compile("practice complete", re.I))
    playwright.expect(page.locator("#bringup-didactic")).to_contain_text(re.compile("virtual|simulated", re.I))
