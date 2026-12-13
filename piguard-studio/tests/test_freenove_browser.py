"""The kit is opt-in. The assembly cursor is separate from simulator and device evidence."""

import re
import subprocess

import pytest
from test_workbench_browser import disable_webgl, playwright


@pytest.fixture(scope="module")
def studio_kit():
    return "fnk0025"


@pytest.mark.parametrize("studio_sandbox_image", [True], indirect=True)
def test_resume_at_package_without_submitting_evidence(page, studio_url, pdf_text_reader, tmp_path):
    expect = playwright.expect
    disable_webgl(page)
    writes = []
    page.on("request", lambda r: writes.append(r.method) if "/api/bringup/" in r.url and r.method == "POST" else None)
    page.goto(f"{studio_url}/?assembly=9")
    expect(page.locator("#kit-counter")).to_have_text("9 / 53", timeout=60000)
    expect(page.locator("#kit-title")).to_contain_text("L293D")
    expect(page.locator("#kit-diagram svg")).to_be_visible()
    expect(page.locator("#bringup-wire-ok")).to_be_hidden()
    page.locator("#kit-prev").click()
    expect(page.locator("#kit-points")).to_contain_text("B9 → A48")
    page.locator("#kit-chapter").select_option("lcd1602")
    expect(page.locator("#kit-note")).to_contain_text("3.3 V")
    expect(page.locator("#kit-counter")).to_have_text("50 / 53")
    expect(page.locator("#kit-points")).to_contain_text("J3 → LCD.GND")
    expect(page.locator("#kit-diagram svg")).to_contain_text("1602IIC")
    for endpoint in ("J1 → LCD.VCC", "A2 → LCD.SDA", "A3 → LCD.SCL"):
        page.locator("#kit-next").click()
        expect(page.locator("#kit-points")).to_contain_text(endpoint)
    expect(page.locator("#kit-next")).to_have_text("Review checks")
    page.locator("#bringup-download-pdf").click()
    with page.expect_download() as downloaded:
        page.locator("#pdf-export-submit").click()
    pdf = tmp_path / "guide.pdf"
    downloaded.value.save_as(pdf)
    text = subprocess.check_output([pdf_text_reader, "-raw", str(pdf), "-"], text=True)
    assert "common-cathode" not in text and "FNK0025-830-r2" in text
    assert "translator" not in text and "SHIFT." not in text and "F41 F40 F39" in text
    for pair in ("J3 / LCD.GND", "J1 / LCD.VCC", "A2 / LCD.SDA", "A3 / LCD.SCL"):
        assert pair in text
    assert re.search(r"D63\s*/\s*D60", text)
    assert not writes
    page.locator("#kit-checks").click()
    expect(page.locator("#bringup-wire-ok")).to_be_visible()
    page.locator("#bringup-wire-ok").click()
    expect(page.locator("#bringup-instruction")).to_contain_text(re.compile("stop button", re.I))
    page.locator("#kit-build").click()
    expect(page.locator("#kit-counter")).to_have_text("53 / 53")
    page.locator("#kit-checks").click()
    page.locator("#bringup-mode-live").click()
    expect(page.locator("#bringup-pair-cmd")).to_contain_text("PIGUARD_KIT=fnk0025 python3")
    expect(page.locator("#kit-build")).to_be_disabled()
    expect(page.locator("#shuttle-handoff")).to_be_hidden()
    expect(page.locator("#shuttle-handoff p")).to_contain_text("Drive qualification is pending")


def test_kit_setup_has_integrated_display(page, studio_url):
    disable_webgl(page)
    page.goto(f"{studio_url}/#guides")
    page.locator("#guides-console-setup > summary").click()
    setup = page.locator("#guides-console-setup")
    playwright.expect(setup).to_contain_text("A2 → LCD.SDA")
    playwright.expect(setup).to_contain_text("A3 → LCD.SCL")
    playwright.expect(setup).not_to_contain_text("SHIFT.")
    playwright.expect(setup).to_contain_text("Common-anode RGB")
    playwright.expect(setup).not_to_contain_text("common-cathode")
    playwright.expect(setup).not_to_contain_text("C22")


@pytest.mark.parametrize("studio_sandbox_image", [True], indirect=True)
def test_mobile_assembly_keeps_step_and_hole_view_on_theme_change(page, studio_url):
    disable_webgl(page)
    page.set_viewport_size({"width": 390, "height": 850})
    page.emulate_media(color_scheme="light")
    page.goto(f"{studio_url}/?assembly=50")
    counter = page.locator("#kit-counter")
    playwright.expect(counter).to_have_text("50 / 53", timeout=60000)
    card = page.locator("#kit-card")
    light = card.evaluate("el => getComputedStyle(el).backgroundColor")
    page.locator("#theme-toggle").click()
    assert card.evaluate("el => getComputedStyle(el).backgroundColor") != light
    playwright.expect(counter).to_have_text("50 / 53")
    playwright.expect(card.locator("svg")).to_be_visible()
    assert card.evaluate("el => el.scrollWidth <= el.clientWidth")
    page.locator("#kit-next").click()
    playwright.expect(counter).to_have_text("51 / 53")
