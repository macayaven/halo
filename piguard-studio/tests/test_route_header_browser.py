"""The hardware photo stays visible without crowding the routed titles."""

import pytest
from test_design_system_contract import _RESOLVED_COLORS, _luminance
from test_workbench_browser import CONVEYOR_REPLAY, CONVEYOR_TASK, disable_webgl, playwright

PHOTO = "/static/workbench-hero.webp"


def assert_photo_column(header, *text_blocks, inset=True):
    photo = header.evaluate("""element => {
      const image = getComputedStyle(element, '::after');
      const card = getComputedStyle(element);
      const pixels = (value) => parseFloat(value) || 0;
      const outer = element.getBoundingClientRect();
      const content = element.firstElementChild.getBoundingClientRect();
      const width = pixels(image.width);
      const right = pixels(card.paddingRight);
      const left = outer.right - pixels(card.borderRightWidth) - right - width;
      return {
        url: image.backgroundImage, width, right, left, textGap: left - content.right,
        paddingTop: pixels(card.paddingTop), paddingBottom: pixels(card.paddingBottom),
        radii: [image.borderTopLeftRadius, image.borderTopRightRadius,
                image.borderBottomLeftRadius, image.borderBottomRightRadius].map(pixels),
      };
    }""")
    assert PHOTO in photo["url"]
    assert photo["width"] >= 55
    assert header.bounding_box()["height"] <= 190
    if inset:
        assert photo["right"] >= 6
        assert all(radius >= 6 for radius in photo["radii"])
        assert photo["textGap"] == pytest.approx(photo["right"], abs=1)
        assert photo["paddingTop"] == pytest.approx(photo["right"], abs=1)
        assert photo["paddingBottom"] == pytest.approx(photo["right"], abs=1)
    else:
        assert photo["right"] == 0
        assert photo["radii"] == [0, 0, 0, 0]
    for text in text_blocks:
        playwright.expect(text).to_be_in_viewport(ratio=1)
        ink_right = text.evaluate("""element => {
          const range = document.createRange();
          range.selectNodeContents(element);
          return range.getBoundingClientRect().right;
        }""")
        assert ink_right < photo["left"]
        foreground, background = text.evaluate(_RESOLVED_COLORS)
        darker, lighter = sorted((_luminance(foreground), _luminance(background)))
        assert (lighter + 0.05) / (darker + 0.05) >= 4.5


@pytest.mark.parametrize("width", [320, 390, 1280])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_secondary_routes_use_the_same_photo_without_covering_text(page, studio_url, width, theme):
    page.set_viewport_size({"width": width, "height": 844})
    page.emulate_media(color_scheme=theme)
    assert page.request.get(f"{studio_url}{PHOTO}").ok
    for route, title in [
        ("replay", "Recorded tests"),
        ("benchmarks", "Benchmarks"),
        ("guides", "Guides"),
        ("hardware", "Hardware & about"),
        ("credits", "Credits"),
    ]:
        page.goto(f"{studio_url}/#{route}")
        section = page.locator(f'[data-studio-view="{route}"]')
        header = section.locator(".page-intro")
        heading = header.get_by_role("heading", level=1, name=title)
        assert_photo_column(header, heading, header.locator("p"), inset=route != "guides")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("width", [390, 1280])
def test_secondary_photo_crop_is_independent_of_route_text_and_text_zoom(page, studio_url, width, theme):
    page.set_viewport_size({"width": width, "height": 844})
    page.emulate_media(color_scheme=theme)
    geometries = {}
    for route in ["guides", "replay", "benchmarks", "hardware", "credits"]:
        page.goto(f"{studio_url}/#{route}")
        header = page.locator(f'[data-studio-view="{route}"] .route-header')
        playwright.expect(header).to_be_visible()
        for zoom in (100, 200):
            page.evaluate("zoom => document.documentElement.style.fontSize = `${zoom}%`", zoom)
            geometries[route, zoom] = header.evaluate("""element => {
              const photo = getComputedStyle(element, '::after');
              return [photo.width, photo.height, photo.backgroundSize, photo.backgroundPosition];
            }""")

    assert all(geometry == geometries["guides", 100] for geometry in geometries.values()), geometries


@pytest.mark.parametrize(("width", "height", "theme"), [(320, 720, "dark"), (390, 844, "light"), (1280, 900, "dark")])
def test_workbench_uses_the_project_heading_in_active_steps_and_restores_the_landing_heading(
    page, studio_url, width, height, theme
):
    disable_webgl(page)
    page.set_viewport_size({"width": width, "height": height})
    page.emulate_media(color_scheme=theme)
    project = page.request.get(f"{studio_url}/api/studio/project/{CONVEYOR_TASK}").json()["title"]
    page.goto(f"{studio_url}/#workbench")
    header = page.locator(".product-hero")
    landing = header.get_by_role("heading", level=1, name="Turn your robotics idea into a prototype", exact=True)
    active = header.get_by_role("heading", level=1, name=project, exact=True)
    playwright.expect(landing).to_be_visible()
    assert PHOTO in header.evaluate("element => getComputedStyle(element).backgroundImage")
    assert header.bounding_box()["height"] >= 250

    page.goto(f"{studio_url}/{CONVEYOR_REPLAY}")
    page.get_by_role("button", name="Inspect PiGuard's program").click()
    playwright.expect(page.locator("#step2-heading")).to_be_visible()
    playwright.expect(page).to_have_title(f"{project} | PiGuard Studio")
    page.evaluate("window.scrollTo(0, 0)")
    assert_photo_column(header, active)
    page.locator("#twin-go-3").click()
    playwright.expect(page.locator("#step3-heading")).to_be_visible()
    page.evaluate("window.scrollTo(0, 0)")
    assert_photo_column(header, active)
    page.locator("#wf-step-1").click()
    playwright.expect(landing).to_be_visible()
    playwright.expect(page).to_have_title("Turn your robotics idea into a prototype | PiGuard Studio")
    page.go_back()
    playwright.expect(page.locator("#step3-heading")).to_be_focused()
    playwright.expect(active).to_be_visible()
    page.go_forward()
    playwright.expect(landing).to_be_visible()
