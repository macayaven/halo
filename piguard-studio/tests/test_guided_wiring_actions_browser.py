"""Keep project actions available throughout the guided wiring flow."""

import re

import pytest
from test_workbench_browser import disable_webgl, playwright

expect = playwright.expect


def open_greenhouse_wiring(page, studio_url):
    disable_webgl(page)
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("button", name="Manual wiring", exact=True).click()
    page.get_by_role("button", name="Greenhouse fan").click()
    page.locator("#diy-validate-btn").click()
    page.locator("#twin-go-3").click()


@pytest.mark.parametrize("size", [(1440, 900), (320, 740), (667, 375)])
def test_wiring_actions_stay_at_the_top_through_practice(page, studio_url, size):
    page.set_viewport_size(dict(zip(("width", "height"), size, strict=True)))
    open_greenhouse_wiring(page, studio_url)

    heading = page.get_by_role("heading", name="Guided wiring", exact=True)
    back = page.get_by_role("button", name="Back to safety simulation", exact=True)
    download = page.get_by_role("button", name="Download Project Guide (PDF)", exact=True)
    expect(heading).to_be_focused()
    for action in (back, download):
        expect(action).to_have_count(1)
        expect(action).to_be_enabled()
        expect(action).to_be_in_viewport(ratio=1)
    page.keyboard.press("Tab")
    expect(back).to_be_focused()
    page.keyboard.press("Tab")
    expect(download).to_be_focused()

    def check_at_bottom():
        page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
        assert page.evaluate("scrollY > innerHeight / 2")
        for action in (back, download):
            expect(action).to_be_enabled()
            expect(action).to_be_in_viewport(ratio=1)
            assert action.evaluate("""button => {
                const { top, bottom, left, right } = button.getBoundingClientRect();
                return top >= 0 && top <= 12 &&
                    button.contains(document.elementFromPoint((left + right) / 2, (top + bottom) / 2));
            }""")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")

    check_at_bottom()
    confirm = page.get_by_role("button", name="Confirm current step", exact=True)
    steps = page.locator("#bringup-steps-list")
    for completed in range(1, steps.get_by_role("listitem").count() + 1):
        confirm.click()
        expect(steps.get_by_text("✓ Rehearsed", exact=True)).to_have_count(completed)
    expect(page.locator("#bringup-instruction")).to_have_text("Interactive practice complete.")
    expect(confirm).to_be_disabled()
    check_at_bottom()

    back.focus()
    page.keyboard.press("Tab")
    expect(download).to_be_focused()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name="Download Project Guide")
    expect(dialog.get_by_role("textbox", name="Project title")).to_be_focused()
    expect(dialog.get_by_role("textbox", name="Project title")).to_have_value(page.locator("#twin-title").inner_text())
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()
    expect(download).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(back).to_be_focused()
    page.keyboard.press("Enter")
    expect(page).to_have_url(re.compile("#workbench/simulate$"))
    expect(page.get_by_role("heading", name="Safety simulation", exact=True)).to_be_focused()


@pytest.mark.parametrize("width", [320, 390])
def test_wiring_step_instructions_use_the_row_width_on_phones(page, studio_url, width):
    page.set_viewport_size({"width": width, "height": 844})
    open_greenhouse_wiring(page, studio_url)
    step = page.locator("#bringup-steps-list").get_by_role("listitem").first
    expect(step.get_by_text("● Pending", exact=True)).to_be_visible()
    # Measure both boxes in the same frame so scrolling during route focus cannot skew their positions.
    layout = step.evaluate("""row => {
      const instruction = row.querySelector(".step-didactic-note").getBoundingClientRect();
      const status = row.querySelector(".step-status-badge").getBoundingClientRect();
      return {
        rowWidth: row.getBoundingClientRect().width,
        instructionWidth: instruction.width,
        instructionBottom: instruction.bottom,
        statusTop: status.top,
      };
    }""")
    assert layout["instructionWidth"] >= 0.85 * layout["rowWidth"]
    assert layout["statusTop"] >= layout["instructionBottom"]
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
