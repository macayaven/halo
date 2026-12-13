"""The interactive comparison must use the recorded counts and name what changed."""

import pytest
from test_workbench_browser import playwright

expect = playwright.expect


@pytest.mark.parametrize(("width", "theme"), [(320, "dark"), (1440, "light")])
def test_handoff_separates_model_and_prompt_comparisons(page, studio_url, width, theme):
    page.set_viewport_size({"width": width, "height": 850})
    page.emulate_media(color_scheme=theme, reduced_motion="reduce")
    page.goto(f"{studio_url}/#benchmarks/benchmark-overview")
    page.get_by_role("link", name="Compare both steps").click(timeout=4000)
    panel = page.get_by_role("region", name="End-to-end simulation", exact=True)
    expect(panel).to_be_focused()
    expect(panel).to_contain_text("100 briefs × 3 seeds")
    expect(panel).to_contain_text("36/300")
    expect(panel).to_contain_text("202/300")
    expect(panel).to_contain_text("44 compiled")
    expect(panel).to_contain_text("295 compiled")
    switch = panel.get_by_role("button", name="Stop instruction")
    switch.focus()
    page.keyboard.press("Space")
    expect(switch).to_have_attribute("aria-pressed", "true")
    expect(switch).to_be_focused()
    expect(panel).to_contain_text("111/300")
    expect(panel).to_contain_text("202/300")
    expect(panel).not_to_contain_text("36/300")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    panel.get_by_role("button", name="Model pair").click()
    expect(panel).to_contain_text("36/300")
    expect(switch).to_have_attribute("aria-pressed", "false")
    panel.get_by_role("link", name="See all pairs and critical faults").click()
    expect(page.locator("#clean-v2-e2e-caption")).to_be_visible()


@pytest.mark.parametrize("missing", ["pre-fix", "count", "rate", "seeds"])
def test_handoff_never_fills_in_missing_or_inconsistent_evidence(page, studio_url, missing):
    payload = page.request.get(f"{studio_url}/api/benchmarks").json()
    record = payload["clean_v2_retrain"]["e2e_handoff"]
    if missing == "pre-fix":
        record["pairs"] = [row for row in record["pairs"] if not row["name"].startswith("Pre-fix")]
    elif missing == "count":
        record["episodes"] += 1
    elif missing == "seeds":
        record["seeds"] = [42, 42, 44]
    else:
        record["pairs"][1]["e2e_solve"] = 1.1
    page.route("**/api/benchmarks", lambda route: route.fulfill(json=payload))
    page.goto(f"{studio_url}/#benchmarks")
    expect(page.locator("#specialist-controller-score")).to_contain_text("123/144")
    panel = page.locator("#benchmark-handoff")
    if missing == "pre-fix":
        expect(panel).to_contain_text("202/300")
        expect(panel.get_by_role("button", name="Stop instruction")).to_be_hidden()
    else:
        expect(panel).to_be_hidden()
        expect(page.get_by_role("link", name="Compare both steps")).to_be_hidden()
