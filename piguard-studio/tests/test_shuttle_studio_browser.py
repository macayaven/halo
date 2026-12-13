import re

from test_preset_and_pdf_browser import export_guide_text
from test_workbench_browser import disable_webgl, playwright


def test_guides_open_the_separate_pi_shuttle_and_pdf(page, studio_url, pdf_text_reader):
    expect = playwright.expect
    disable_webgl(page)
    page.goto(f"{studio_url}/#guides")
    page.locator("#guides-console-setup > summary").click()
    page.locator("#project-breadboard").click()
    open_pi = page.get_by_role("button", name="Open the Pi 4B shuttle", exact=True)
    expect(open_pi).to_be_visible(timeout=2500)
    open_pi.click()
    expect(page.locator("#wf-pane-2")).to_be_visible()
    expect(page.locator("#twin-title")).to_contain_text(re.compile("shuttle", re.IGNORECASE))
    expect(page.locator("#twin-pi-build")).to_contain_text("Bench qualification pending")
    expect(page.locator("#twin-download")).to_have_text("Download simulator controller")
    expect(page.get_by_role("link", name="See a related conveyor safety test", exact=True)).to_have_attribute(
        "href", "#replay?task=blind_seismic_009&scenario=blind1_hidden_double_quake"
    )
    pdf = " ".join(export_guide_text(page, pdf_text_reader).split())
    assert "test_ht1_002_pi4_v1" in pdf
    assert "BCM 17" in pdf and "BCM 22" in pdf and "BCM 27" in pdf
    assert "shared console LCD" in pdf
    verified_simulation = "VERIFIED SIMULATION" in pdf
    assert ("shuttle_runner --hardware" in pdf) == verified_simulation
    assert "PI 4B BENCH BUILD" in pdf and "VERIFIED HARDWARE GUIDE" not in pdf
    assert "exact BCM input pin and GND" not in pdf
    assert "press and release" in pdf.lower() and "3.3 V" in pdf
    assert "Breakout" in pdf and "E22" in pdf
    page.locator("#twin-go-3").click()
    expect(page.locator("#bringup-cli-cmd")).to_contain_text("test_ht1_002_pi4_v1")
    page.get_by_role("button", name="Confirm current step").click()
    expect(page.locator("#bringup-didactic")).to_contain_text("3.3 V")
    expect(page.locator("#bringup-didactic")).not_to_contain_text("input pin and GND")
    page.locator("#bringup-mode-live").click()
    expect(page.locator("#bringup-pair-cmd")).to_contain_text("--session")
    expect(page.locator("#bringup-console-pinout")).to_be_hidden()
    expect(page.locator("#shuttle-handoff")).to_be_hidden()
    expect(page.locator("#bringup-live-panel")).to_contain_text(
        "SSH tunnel" if verified_simulation else "Run the command in a terminal to pair a simulated companion."
    )


def test_other_replay_does_not_offer_the_shuttle_hardware(page, studio_url):
    page.goto(f"{studio_url}/#replay?task=fresh4050_blind_vent_010")
    playwright.expect(page.locator("#arena-task-select")).to_have_value("fresh4050_blind_vent_010")
    playwright.expect(page.get_by_role("button", name="Build on a Pi", exact=True)).to_have_count(0)
