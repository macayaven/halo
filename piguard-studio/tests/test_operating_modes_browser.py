"""Both ways to host Studio share the same live wiring workflow."""

import re

import pytest
from test_workbench_browser import playwright


@pytest.mark.parametrize("width", [390, 1440])
def test_cloud_vs_self_hosted_guide_moved_to_readme_and_omitted_from_ui(page, studio_url, width):
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"{studio_url}/#guides")
    expect = playwright.expect
    expect(page.locator("#operating-modes")).to_have_count(0)
    guide = page.locator("#how-it-works")
    expect(guide).not_to_contain_text("Choose how to run Studio")
    expect(guide).not_to_contain_text("Self-hosted Studio")
    guide.get_by_text("What Studio checks before wiring", exact=True).click()
    link = guide.get_by_role("link", name=re.compile(r"Cloud vs\. Self-Hosted", re.I))
    expect(link).to_be_visible(timeout=2500)
    assert "README.md#running-studio-cloud-vs-self-hosted" in (link.get_attribute("href") or "")
    assert page.evaluate("document.documentElement.scrollWidth") == width


def test_standalone_disclosures_and_replay_slider_have_a_touch_target(page, studio_url):
    page.set_viewport_size({"width": 390, "height": 844})
    page.route(
        "**/api/health",
        lambda route: route.fulfill(
            json={
                "status": "ok",
                "planner_llm_live": True,
                "planner_backend": "architect_llamacpp",
                "planner_model": "macayaven/piguard-architect-clean-v2",
            }
        ),
    )
    for route, selector in [
        ("workbench", "#planner-provider-details > summary"),
        ("guides", "#how-it-works .advanced-disclosure > summary"),
        ("benchmarks/benchmark-white-circle", ".white-circle-evidence dd > a"),
        ("replay", "#arena-trace-time"),
    ]:
        page.goto(f"{studio_url}/#{route}")
        control = page.locator(selector).first
        playwright.expect(control).to_be_visible(timeout=3000)
        assert control.bounding_box()["height"] >= 24
