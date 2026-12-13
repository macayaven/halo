"""Studio contracts for responsive navigation and live wiring status."""

from colorsys import rgb_to_hls

import pytest
from test_workbench_browser import playwright

_RESOLVED_COLORS = """(label) => {
  const context = document.createElement("canvas").getContext("2d");
  function rgb(cssColor) {
    context.clearRect(0, 0, 1, 1);
    context.fillStyle = cssColor;
    context.fillRect(0, 0, 1, 1);
    return Array.from(context.getImageData(0, 0, 1, 1).data, value => value / 255);
  }
  for (let surface = label; surface; surface = surface.parentElement) {
    const background = rgb(getComputedStyle(surface).backgroundColor);
    if (background[3] === 1) {
      return [rgb(getComputedStyle(label).color).slice(0, 3), background.slice(0, 3)];
    }
  }
  throw new Error("Status text has no opaque surface to measure");
}"""


def _luminance(rgb):
    red, green, blue = (value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in rgb)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_live_wiring_status_labels_keep_their_hue_and_text_contrast(page, studio_url, theme):
    page.emulate_media(color_scheme=theme)
    page.goto(f"{studio_url}/#guides")
    page.get_by_text("What Studio checks before wiring", exact=True).click()
    guide = page.locator("#how-it-works")

    for label, hue_range in [
        ("YELLOW", (25, 70)),
        ("GREEN", (85, 165)),
        ("RED", (-24, 24)),
    ]:
        ink = guide.get_by_text(label, exact=True).first
        assert ink.is_visible()
        foreground, background = ink.evaluate(_RESOLVED_COLORS)
        hue, _, saturation = rgb_to_hls(*foreground)
        degrees = hue * 360
        if label == "RED" and degrees >= 180:
            degrees -= 360
        low, high = hue_range
        assert saturation >= 0.25 and low <= degrees <= high, f"{label} is indistinct in {theme}: {foreground}"
        darker, lighter = sorted((_luminance(foreground), _luminance(background)))
        assert (lighter + 0.05) / (darker + 0.05) >= 4.5, f"{label} has low contrast in {theme}"


def test_primary_navigation_reflows_with_larger_text_on_a_narrow_phone(page, studio_url):
    page.set_viewport_size({"width": 320, "height": 900})
    page.goto(f"{studio_url}/#benchmarks")
    page.add_style_tag(content=".primary-nav a { font-size: 1.0625rem; }")

    navigation = page.get_by_role("navigation", name="Primary")
    available, required = navigation.evaluate("element => [element.clientWidth, element.scrollWidth]")
    assert required <= available, f"Primary navigation needs {required}px but has {available}px"

    page.get_by_role("link", name="PiGuard Studio home").focus()
    for label in ("Workbench", "Recorded tests", "Benchmarks", "Guides"):
        page.keyboard.press("Tab")
        link = navigation.get_by_role("link", name=label, exact=True)
        playwright.expect(link).to_be_focused()
        playwright.expect(link).to_be_in_viewport(ratio=1)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


@pytest.mark.parametrize("route", ["workbench", "replay", "benchmarks", "guides", "hardware", "credits"])
def test_route_headings_honor_the_reader_text_size(page, studio_url, route):
    page.set_viewport_size({"width": 320, "height": 640})
    page.goto(f"{studio_url}/#{route}")
    heading = page.locator("[data-studio-view]:not([hidden]) h1")
    playwright.expect(heading).to_be_visible()

    size_in_pixels = "element => parseFloat(getComputedStyle(element).fontSize)"
    original_size = heading.evaluate(size_in_pixels)
    page.evaluate("document.documentElement.style.fontSize = '200%'")
    assert heading.evaluate(size_in_pixels) == pytest.approx(original_size * 2, abs=0.1)
