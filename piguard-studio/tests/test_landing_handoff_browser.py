"""The first screen names who does each part of the work between a brief and a tested program."""

import re

import pytest
from test_workbench_browser import playwright

HANDOFF = re.compile(
    r"PiGuard Architect\b.*\bwiring\b.*\bverifier\b.*PiGuard Controller\b.*\bPython\b.*\bsimulat.*GPT-OSS-20B",
    re.I | re.S,
)


@pytest.mark.parametrize(("width", "height"), [(1280, 720), (390, 844), (320, 720)])
def test_first_screen_names_the_specialists_and_the_checks_between_them(page, studio_url, width, height):
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"{studio_url}/")
    expect = playwright.expect
    hero = page.locator(".product-hero")
    handoff = hero.locator(".product-hero-copy p").filter(has_text=HANDOFF)
    expect(handoff).to_have_count(1)
    expect(handoff).to_be_visible()
    # The line states roles and order. Measured results stay on Benchmarks with their denominators.
    assert not re.search(r"\d", handoff.inner_text().replace("GPT-OSS-20B", ""))

    # The first actions keep their place above it.
    start = hero.get_by_role("button", name="Start planning")
    test = hero.get_by_role("link", name="See the conveyor belt safety test")
    expect(start).to_be_in_viewport(ratio=1)
    expect(test).to_be_in_viewport(ratio=1)
    assert test.bounding_box()["y"] < handoff.bounding_box()["y"]
    assert page.evaluate("document.documentElement.scrollWidth") == width
    if (width, height) == (1280, 720):
        # A short desktop window still shows the three steps under the hero.
        expect(page.locator(".workflow-stepper")).to_be_in_viewport(ratio=1)


def test_handoff_line_leaves_with_the_landing_copy_when_a_project_opens(page, studio_url):
    page.set_viewport_size({"width": 1280, "height": 900})
    page.goto(f"{studio_url}/#workbench")
    expect = playwright.expect
    handoff = page.locator(".product-hero p").filter(has_text=HANDOFF)
    expect(handoff).to_be_visible()

    page.get_by_role("button", name="Manual wiring").click()
    page.get_by_role("button", name="Greenhouse fan").click()
    page.get_by_role("button", name="Check wiring and simulate").click()
    expect(page.locator("#step2-heading")).to_be_visible(timeout=60000)
    expect(handoff).to_be_hidden()
