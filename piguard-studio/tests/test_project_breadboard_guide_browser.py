"""The setup reference leads from each piece of hardware to its wiring instructions."""

import re
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

import pytest
from test_workbench_browser import disable_webgl, open_captured_champion, playwright, select_replay

SETUP_STEPS = (
    ("setup-lcd", "1. LCD1602", "level shifter"),
    ("setup-rgb", "2. RGB status LED", "220 Ω"),
    ("project-breadboard", "3. Project breadboard", "center channel"),
)


def expect_open_setup_step(page, active_id):
    expect = playwright.expect
    group = page.get_by_role("group", name="Setup instructions")
    expect(group.locator("details[open]")).to_have_count(1 if active_id else 0)
    for id_, label, instruction in SETUP_STEPS:
        row = group.locator("summary", has_text=label)
        expect(row).to_be_visible()
        assert row.bounding_box()["height"] >= 44
        content = row.locator("..").get_by_text(instruction, exact=False).first
        if id_ == active_id:
            expect(content).to_be_visible()
        else:
            expect(content).to_be_hidden()


@pytest.mark.parametrize("width", [390, 1440])
def test_setup_accordion_opens_one_instruction_with_keyboard_or_click(page, studio_url, width):
    disable_webgl(page)
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"{studio_url}/#guides/setup-reference")
    expect = playwright.expect
    expect(page.get_by_role("navigation", name="Setup instructions")).to_have_count(0)
    expect_open_setup_step(page, "setup-lcd")

    page.locator("#setup-lcd").focus()
    page.keyboard.press("Tab")
    expect(page.locator("#setup-rgb")).to_be_focused()
    page.keyboard.press("Space")
    expect(page).to_have_url(f"{studio_url}/#guides/setup-rgb")
    expect_open_setup_step(page, "setup-rgb")
    page.keyboard.press("Enter")
    expect(page).to_have_url(f"{studio_url}/#guides/setup-instructions")
    expect_open_setup_step(page, None)

    outer = page.locator("#guides-console-setup > summary")
    outer.click()
    outer.click()
    expect_open_setup_step(page, None)

    page.locator("#project-breadboard").click()
    expect(page).to_have_url(f"{studio_url}/#guides/project-breadboard")
    expect_open_setup_step(page, "project-breadboard")
    assert page.evaluate("document.documentElement.scrollWidth") == width
    page.get_by_role("link", name="Open Workbench").click()
    expect(page.locator("#wf-pane-1")).to_be_visible()
    expect(page.locator("#wf-step-3")).to_be_disabled()
    page.go_back()
    expect_open_setup_step(page, "project-breadboard")


def test_setup_accordion_deep_links_reopen_and_focus_rows_through_history(page, studio_url):
    disable_webgl(page)
    expect = playwright.expect
    for id_, _, _ in SETUP_STEPS:
        page.goto(f"{studio_url}/#guides/{id_}")
        expect(page.locator("#guides-console-setup")).to_have_attribute("open", "")
        row = page.locator(f"#{id_}")
        expect(row).to_be_focused()
        expect(row).to_be_in_viewport(ratio=1)
        expect_open_setup_step(page, id_)

    page.go_back()
    expect(page.locator("#setup-rgb")).to_be_focused()
    expect_open_setup_step(page, "setup-rgb")
    page.go_forward()
    expect(page.locator("#project-breadboard")).to_be_focused()
    expect_open_setup_step(page, "project-breadboard")
    page.locator("#setup-rgb").press("Space")
    expect(page).to_have_url(f"{studio_url}/#guides/setup-rgb")
    page.reload()
    expect(page.locator("#setup-rgb")).to_be_focused()
    expect_open_setup_step(page, "setup-rgb")

    page.keyboard.press("Enter")
    expect(page).to_have_url(f"{studio_url}/#guides/setup-instructions")
    expect_open_setup_step(page, None)
    page.go_back()
    expect(page.locator("#setup-rgb")).to_be_focused()
    expect_open_setup_step(page, "setup-rgb")
    page.go_forward()
    expect(page.locator("#setup-instructions")).to_be_focused()
    expect_open_setup_step(page, None)


def test_reference_breadboard_remains_visible_without_webgl(page, studio_url):
    disable_webgl(page)
    page.set_viewport_size({"width": 390, "height": 844})
    page.emulate_media(color_scheme="dark")
    page.goto(f"{studio_url}/#guides/setup-reference")
    diagram = page.get_by_role("figure", name="Feedback console wiring diagram")
    board = diagram.get_by_role("region", name="Project breadboard", exact=True)
    playwright.expect(board).to_be_visible(timeout=3500)
    image = board.get_by_role("img", name=re.compile("breadboard", re.I))
    image.scroll_into_view_if_needed()
    image.evaluate("el => el.decode()")
    assert image.evaluate("""el => el.naturalWidth > 200 &&
        el.getBoundingClientRect().width <= el.parentElement.clientWidth""")
    playwright.expect(board).to_contain_text("830")
    assert page.evaluate("document.documentElement.scrollWidth") == 390


def test_project_breadboard_step_resumes_a_verified_build(page, studio_url):
    open_captured_champion(page, studio_url, "blind_seismic_009")
    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Guides").click()
    console_setup = page.locator("#guides-console-setup")
    assert not console_setup.evaluate("el => el.open")
    console_setup.locator("> summary").click()
    row = page.locator("#project-breadboard")
    row.click()
    card = row.locator("..")
    card.get_by_role("link", name="Open Workbench").click()
    playwright.expect(page.locator("#wf-pane-3")).to_be_visible()
    playwright.expect(page.locator("#bringup-mode-practice")).to_have_attribute("aria-pressed", "true")
    playwright.expect(page.locator("#bringup-instruction")).to_contain_text("on the breadboard", timeout=2000)
    playwright.expect(page.locator("#bringup-3d-banner")).to_contain_text("breakout")
    note = page.locator("#bringup-console-pinout")
    playwright.expect(note).to_be_hidden()
    page.get_by_role("button", name="Pair a rehearsal companion").click()
    playwright.expect(note).to_be_visible()
    playwright.expect(note).to_contain_text("BCM 5 and 13")
    playwright.expect(note).to_contain_text("0x27")
    page.get_by_role("button", name="Interactive practice").click()
    playwright.expect(note).to_be_hidden()


def test_breakout_instructions_follow_the_kit_wiring_path(page, studio_url):
    disable_webgl(page)
    page.goto(f"{studio_url}/#guides/setup-reference")
    reference = page.get_by_role("region", name="Feedback console setup reference")
    connection = reference.get_by_text("Connect the GPIO breakout first.", exact=True).locator("..")
    expect = playwright.expect
    for detail in ("power off", "40-pin ribbon", "pin 1", "center channel"):
        expect(connection).to_contain_text(re.compile(detail, re.I), timeout=2000)
    diagram = reference.get_by_role("figure", name="Feedback console wiring diagram")
    expect(diagram).to_contain_text(re.compile("labeled breakout", re.I))
    expect(diagram.get_by_role("img")).to_have_accessible_name(re.compile(r"Pi.*ribbon.*breakout.*breadboard", re.I))
    lcd = page.locator("#setup-lcd").locator("..")
    expect(lcd).to_contain_text("breakout")
    expect(lcd).to_contain_text("level shifter")
    led_row = page.locator("#setup-rgb")
    led_row.click()
    led = led_row.locator("..")
    expect(led).to_contain_text("breakout")
    expect(led).to_contain_text("common-cathode")
    expect(led).to_contain_text("GND (physical pin 9)")
    third_row = page.locator("#project-breadboard")
    third_row.click()
    third = third_row.locator("..")
    for detail in ("breakout", "BCM 5, 6 and 13", "0x27", "C22"):
        expect(third).to_contain_text(detail)


def test_practice_binds_probes_and_reset_to_the_open_pinout(page, studio_url):
    disable_webgl(page)
    task_id = "blind_seismic_009"
    page.goto(f"{studio_url}/#replays")
    select_replay(page, task_id).click()
    project = page.request.get(f"{studio_url}/api/studio/project/{task_id}").json()
    revision = project["pinout_revision"]
    page.locator("#wf-step-3").click()
    expect = playwright.expect
    checklist = page.locator("#bringup-steps-list")
    for step in project["bringup"]["steps"]:
        if step["device_type"] in {"hcsr04", "motor_l293d"}:
            row = checklist.locator("li").nth(step["index"] - 1)
            for signal in step["signals"]:
                expect(row).to_contain_text(
                    f"{signal['name']} (physical pin {signal['physPin']}, BCM {signal['bcm']})"
                )

    def change_probe_revision(route):
        request = route.request.post_data_json
        assert request["pinout_revision"] == revision
        response = route.fetch(post_data={**request, "pinout_revision": "stale"})
        assert response.status == 409
        route.fulfill(response=response)

    page.route("**/api/bringup/probe", change_probe_revision, times=1)
    page.locator("#bringup-wire-ok").click()
    expect(page.locator("#bringup-error")).to_contain_text("This pinout has changed")
    expect(checklist.locator("li").first).to_contain_text("Pending")

    with page.expect_response("**/api/bringup/probe") as probe:
        page.locator("#bringup-wire-ok").click()
    assert probe.value.request.post_data_json["pinout_revision"] == revision
    assert probe.value.ok
    expect(checklist.locator("li").first).to_contain_text("Rehearsed")

    def change_reset_revision(route):
        url = urlsplit(route.request.url)
        assert parse_qs(url.query) == {"pinout_revision": [revision]}
        stale_url = urlunsplit(url._replace(query=urlencode({"pinout_revision": "stale"})))
        response = route.fetch(url=stale_url)
        assert response.status == 409
        route.fulfill(response=response)

    page.route(f"**/api/bringup/{task_id}**", change_reset_revision, times=1)
    page.locator("#bringup-reset").click()
    expect(page.locator("#bringup-error")).to_contain_text("This pinout has changed")
    expect(checklist.locator("li").first).to_contain_text("Rehearsed")
    with page.expect_response(f"**/api/bringup/{task_id}**") as reset:
        page.locator("#bringup-reset").click()
    assert parse_qs(urlsplit(reset.value.url).query) == {"pinout_revision": [revision]}
    assert reset.value.ok
    expect(checklist.locator("li").first).to_contain_text("Pending")
