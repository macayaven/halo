"""Optional 3D loads through the real Studio entry points."""

import re
import subprocess
from urllib.parse import urlsplit

import pytest
from test_workbench_browser import disable_webgl, open_captured_champion, playwright

MODULE = "/static/workbench3d.js"


def renderer_requests(page):
    paths = []

    def record(request):
        path = urlsplit(request.url).path
        if path == MODULE or path.startswith("/static/vendor/") and path.endswith(".js"):
            paths.append(path)

    page.on("request", record)
    return paths


def open_console_setup(page, studio_url):
    page.goto(f"{studio_url}/#guides")
    page.locator("#guides-console-setup > summary").click()


@pytest.mark.parametrize(
    "route, heading", [("workbench", "Turn your robotics idea into a prototype"), ("replay", "Recorded tests")]
)
def test_ordinary_studio_views_do_not_request_3d(page, studio_url, route, heading):
    page.set_viewport_size({"width": 390, "height": 844})
    paths = renderer_requests(page)
    page.goto(f"{studio_url}/#{route}")
    playwright.expect(page.get_by_role("heading", level=1, name=heading, exact=True)).to_be_visible()
    assert paths == []


def test_leaving_guides_before_the_module_resolves_keeps_other_views_inert(page, studio_url):
    page.add_init_script("""(() => {
      window.studioWebGLCanvases = [];
      const getContext = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function(type, ...args) {
        if (type.startsWith('webgl')) window.studioWebGLCanvases.push(this.id);
        return getContext.call(this, type, ...args);
      };
    })();""")
    page.goto(f"{studio_url}/#workbench")
    held = []
    page.route(f"**{MODULE}", lambda route: held.append(route), times=1)
    errors = []
    page.on("pageerror", lambda error: errors.append(error))
    physical_requests = []
    page.on("request", lambda req: physical_requests.append(req.url) if "/api/bringup/session" in req.url else None)
    links = page.get_by_role("navigation", name="Primary")
    with page.expect_request(f"**{MODULE}", timeout=2500):
        links.get_by_role("link", name="Guides").click()
    links.get_by_role("link", name="Workbench").click()
    with page.expect_response(f"**{MODULE}"):
        held[0].fulfill(response=held[0].fetch())
    page.wait_for_function("Boolean(window.PiGuard3D)")
    assert page.evaluate("window.studioWebGLCanvases") == []
    assert physical_requests == []
    assert errors == []
    playwright.expect(page.locator("#wf-pane-1")).to_be_visible()


def test_practice_step_two_exports_without_webgl(page, studio_url):
    disable_webgl(page)
    paths = renderer_requests(page)
    open_captured_champion(page, studio_url)
    assert paths == []
    with page.expect_request("**/api/studio/export-pdf") as exported, page.expect_download() as downloaded:
        page.locator("#twin-download-pdf").click()
        page.locator("#pdf-export-submit").click()
    payload = exported.value.post_data_json
    assert payload["verified"] is False and not payload.get("proof_id")
    assert payload["render_png_b64"] is None
    assert payload["steps_didactic"]
    pdf_content = downloaded.value.path().read_bytes()
    assert pdf_content.startswith(b"%PDF-")
    assert not re.search(rb"/Subtype\s*/Image\b", pdf_content)
    assert paths.count(MODULE) == 1
    playwright.expect(page.locator("#wf-pane-2")).to_be_visible()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_guides_keeps_a_keyboard_operable_wiring_reference_when_3d_fails(page, studio_url, theme):
    page.set_viewport_size({"width": 390, "height": 844})
    page.emulate_media(color_scheme=theme)
    page.route(f"**{MODULE}", lambda route: route.abort(), times=1)
    errors = []
    hardware_requests = []
    page.on("pageerror", lambda error: errors.append(error))
    page.on(
        "request",
        lambda req: hardware_requests.append(req.url)
        if re.search(r"/api/(bringup/session|studio/propose)", req.url)
        else None,
    )
    page.goto(f"{studio_url}/#guides/setup-reference")
    reference = page.get_by_role("region", name="Feedback console setup reference")
    playwright.expect(reference).to_be_focused(timeout=2500)
    playwright.expect(page.locator("#setup-3d-status")).to_contain_text("3D setup reference unavailable")
    playwright.expect(
        page.locator("#setup-lcd").locator("..").get_by_text("level shifter", exact=False)
    ).to_be_visible()
    diagram = page.get_by_role("figure", name="Feedback console wiring diagram")
    playwright.expect(diagram).to_be_visible(timeout=2500)
    for label in (
        "Pin 2 or 4",
        "Pin 3",
        "BCM 2",
        "Pin 5",
        "BCM 3",
        "Pin 6",
        "Pin 9",
        "Pin 29",
        "BCM 5",
        "Pin 31",
        "BCM 6",
        "Pin 33",
        "BCM 13",
    ):
        playwright.expect(diagram).to_contain_text(label)
    assert diagram.get_by_text("220 Ω", exact=True).count() == 3
    blue = page.get_by_role("button", name="BLUE: Connected")
    yellow = page.get_by_role("button", name="YELLOW: Wire")
    playwright.expect(blue).to_have_attribute("aria-pressed", "true")
    lcd = diagram.locator(".lcd-screen")
    backlight = lcd.evaluate("el => getComputedStyle(el).background")
    lamp = page.locator("#setup-rgb-lamp")
    initial_lamp_color = lamp.evaluate("el => getComputedStyle(el).backgroundColor")
    yellow.press("Enter")
    playwright.expect(yellow).to_have_attribute("aria-pressed", "true")
    playwright.expect(blue).to_have_attribute("aria-pressed", "false")
    playwright.expect(page.locator("#setup-status-label")).to_have_text("YELLOW: Wire")
    playwright.expect(lcd).to_contain_text("STEP 1: WIRE PIN")
    assert lcd.evaluate("el => getComputedStyle(el).background") == backlight
    assert initial_lamp_color == "rgb(59, 130, 246)"
    assert lamp.evaluate("el => getComputedStyle(el).backgroundColor") == "rgb(245, 158, 11)"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert hardware_requests == []
    assert errors == []


def test_editing_while_the_pdf_renderer_loads_cancels_the_export(page, studio_url):
    open_captured_champion(page, studio_url)
    held = []
    page.route(f"**{MODULE}", lambda route: held.append(route), times=1)
    exports = []
    page.on("request", lambda req: exports.append(req) if req.url.endswith("/api/studio/export-pdf") else None)
    with page.expect_request(f"**{MODULE}", timeout=2500):
        page.locator("#twin-download-pdf").click()
        page.locator("#pdf-export-submit").click()
    page.locator("#twin-code-details summary").click()
    page.locator("#sandbox-editor").fill("# changed before the renderer loaded\n")
    with page.expect_response(f"**{MODULE}"):
        held[0].fulfill(response=held[0].fetch())
    page.wait_for_function("Boolean(window.PiGuard3D)")
    playwright.expect(page.locator("#twin-download-pdf")).to_be_enabled()
    assert exports == []


def assert_stalled_illustration_exports_once(page, asset, pdf_text_reader):
    held, exports, downloads = [], [], []
    page.route(asset, lambda route: held.append(route), times=1)
    page.on("request", lambda req: exports.append(req) if req.url.endswith("/api/studio/export-pdf") else None)
    page.on("download", lambda download: downloads.append(download))
    button = page.locator("#twin-download-pdf")
    verified_source = page.locator("#sandbox-editor").input_value()
    with page.expect_download(timeout=7000) as downloaded, page.expect_request(asset):
        button.click()
        page.locator("#pdf-export-submit").click()
    assert len(held) == 1
    assert len(exports) == 1
    payload = exports[0].post_data_json
    assert payload["render_png_b64"] is None
    assert payload["code"] == verified_source
    assert payload["verified"] is False and not payload.get("proof_id")
    pdf = downloaded.value.path()
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert not re.search(rb"/Subtype\s*/Image\b", pdf.read_bytes())
    pdf_text = subprocess.run(
        [pdf_text_reader, str(pdf), "-"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    assert "Step-by-Step Guided Wiring Instructions" in pdf_text
    assert "Python Controller for Practice (run_controller.py)" in pdf_text
    assert f"Step 1/{len(payload['steps_didactic'])}:" in pdf_text
    playwright.expect(button).to_be_enabled()

    with page.expect_response(asset) as response:
        held[0].fulfill(response=held[0].fetch())
    response.value.finished()
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    assert len(exports) == len(downloads) == 1
    playwright.expect(page.locator("#wf-pane-2")).to_be_visible()
    assert page.locator("#bringup-3d-canvas").evaluate("canvas => canvas.width") == 300


def test_stalled_renderer_import_still_downloads_practice_wiring(page, studio_url, pdf_text_reader):
    open_captured_champion(page, studio_url)
    assert_stalled_illustration_exports_once(page, f"**{MODULE}", pdf_text_reader)


def test_stalled_texture_still_downloads_practice_wiring(hardware_3d_page, studio_url, pdf_text_reader):
    open_captured_champion(hardware_3d_page, studio_url)
    assert_stalled_illustration_exports_once(
        hardware_3d_page,
        "**/static/textures/oak_desk.jpg",
        pdf_text_reader,
    )


def test_step_two_pdf_waits_for_local_assembly_texture_before_posting(hardware_3d_page, studio_url, pdf_text_reader):
    page = hardware_3d_page
    paths = renderer_requests(page)
    open_captured_champion(page, studio_url)
    assert paths == []
    texture = "**/static/textures/oak_desk.jpg"
    held = []
    page.route(texture, lambda route: held.append(route), times=1)
    exports = []
    page.on("request", lambda req: exports.append(req) if req.url.endswith("/api/studio/export-pdf") else None)
    with page.expect_request(texture):
        page.locator("#twin-download-pdf").click()
        page.locator("#pdf-export-submit").click()
    # Wait for the initiating render task to release the browser, while the texture remains pending.
    page.evaluate("() => new Promise(requestAnimationFrame)")
    assert exports == []
    with page.expect_request("**/api/studio/export-pdf") as exported, page.expect_download() as downloaded:
        held[0].fulfill(response=held[0].fetch())
    assert exported.value.post_data_json["render_png_b64"].startswith("data:image/png;base64,")
    assert re.search(rb"/Subtype\s*/Image\b", downloaded.value.path().read_bytes())
    pdf_text = subprocess.run(
        [pdf_text_reader, str(downloaded.value.path()), "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "Expected breadboard assembly" in pdf_text
    assert "Final Verified Breadboard Assembly" not in pdf_text
    assert paths.count(MODULE) == 1
    playwright.expect(page.locator("#wf-pane-2")).to_be_visible()


def test_guides_builds_the_preview_on_viewport_entry_and_paints_status_controls(hardware_3d_page, studio_url):
    page = hardware_3d_page
    paths = renderer_requests(page)
    open_console_setup(page, studio_url)
    page.wait_for_function("Boolean(window.PiGuard3D)")
    canvas = page.locator("#setup-3d-canvas")
    assert canvas.evaluate("node => node.width") == 300
    canvas.scroll_into_view_if_needed()
    playwright.expect(page.locator("#setup-3d-status")).to_be_hidden()
    before = canvas.screenshot()
    page.locator("#setup-led-red").click()
    alert = canvas.screenshot()
    assert alert != before
    page.locator("#setup-3d-reset").click()
    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Workbench").click()
    page.go_back()
    canvas.scroll_into_view_if_needed()
    assert canvas.screenshot() == alert
    assert paths.count(MODULE) == 1


@pytest.mark.parametrize("asset", [MODULE, "/static/vendor/three.module.min.js"])
def test_guides_retries_a_failed_module_graph_and_restores_selected_state(hardware_3d_page, studio_url, asset):
    page = hardware_3d_page
    page.route(f"**{asset}", lambda route: route.abort(), times=1)
    open_console_setup(page, studio_url)
    status = page.locator("#setup-3d-status")
    playwright.expect(status).to_contain_text("3D setup reference unavailable")
    yellow = page.get_by_role("button", name="YELLOW: Wire")
    yellow.press("Space")
    page.get_by_role("button", name="Retry 3D").press("Enter", timeout=2500)
    canvas = page.locator("#setup-3d-canvas")
    canvas.scroll_into_view_if_needed()
    playwright.expect(status).to_be_hidden()
    playwright.expect(yellow).to_have_attribute("aria-pressed", "true")
    assert canvas.evaluate("el => el.width") > 300


def test_guides_recovers_from_a_partial_renderer_initialization(hardware_3d_page, studio_url):
    page = hardware_3d_page
    page.add_init_script("""(() => {
      const getContext = HTMLCanvasElement.prototype.getContext;
      let armed = false;
      HTMLCanvasElement.prototype.getContext = function(type, ...args) {
        if (type === '2d' && armed) {
          armed = false;
          throw new Error('one-time canvas failure during scene construction');
        }
        if (type === 'webgl2' && this.id === 'setup-3d-canvas' && !window.setupTouched) {
          window.setupTouched = true;
          armed = true;
        }
        return getContext.call(this, type, ...args);
      };
    })();""")
    open_console_setup(page, studio_url)
    canvas = page.locator("#setup-3d-canvas")
    canvas.scroll_into_view_if_needed()
    status = page.locator("#setup-3d-status")
    playwright.expect(status).to_contain_text("3D setup reference unavailable")
    page.get_by_role("button", name="Retry 3D").press("Enter", timeout=2500)
    playwright.expect(status).to_be_hidden()
    initial = canvas.screenshot()
    page.get_by_role("button", name="RED: Alert").click()
    assert canvas.screenshot() != initial


def test_guides_recovers_after_real_webgl_context_loss(hardware_3d_page, studio_url):
    page = hardware_3d_page
    open_console_setup(page, studio_url)
    canvas = page.locator("#setup-3d-canvas")
    status = page.locator("#setup-3d-status")
    canvas.scroll_into_view_if_needed()
    playwright.expect(status).to_be_hidden()
    # The rebuilt scene reuses decoded textures. Wait for the original scene
    # to load its textures and paint before recording the comparison image.
    page.wait_for_load_state("networkidle")
    next_paint = "new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
    page.evaluate(next_paint)
    appearance = canvas.screenshot()
    assert canvas.evaluate("""el => {
      const extension = el.getContext('webgl2').getExtension('WEBGL_lose_context');
      if (!extension) return false;
      extension.loseContext();
      return true;
    }""")
    playwright.expect(status).to_contain_text("3D setup reference unavailable", timeout=2500)
    page.get_by_role("button", name="Retry 3D").press("Enter")
    playwright.expect(status).to_be_hidden()
    canvas.scroll_into_view_if_needed()
    page.evaluate(next_paint)
    same_rendering = canvas.screenshot() == appearance
    assert same_rendering, "The recovered canvas differs from the original render"


def test_step_three_lcd_and_led_report_wiring_separately(page, studio_url):
    disable_webgl(page)
    open_captured_champion(page, studio_url)
    page.locator("#twin-go-3").click()
    yellow = page.get_by_role("img", name="Bring-up RGB LED: YELLOW")
    playwright.expect(yellow).to_be_visible(timeout=2500)
    playwright.expect(yellow).to_have_accessible_description("Yellow · Wire this step", timeout=1500)
    assert yellow.evaluate("el => getComputedStyle(el).backgroundColor") == "rgb(245, 158, 11)"
    lcd = page.locator(".bringup-bezel .lcd-screen")
    initial_text = lcd.inner_text()
    assert lcd.evaluate("el => getComputedStyle(el).backgroundColor") == "rgb(30, 58, 138)"
    page.get_by_role("button", name="Confirm current step").click()
    green = page.get_by_role("img", name="Bring-up RGB LED: GREEN")
    playwright.expect(green).to_be_visible()
    playwright.expect(green).to_have_accessible_description("Green · Step passed")
    assert green.evaluate("el => getComputedStyle(el).backgroundColor") == "rgb(34, 197, 94)"
    assert lcd.inner_text() != initial_text
    assert lcd.evaluate("el => getComputedStyle(el).backgroundColor") == "rgb(30, 58, 138)"


def test_3d_guide_lcd_changes_text_and_keeps_blue_backlight(hardware_3d_page, studio_url):
    page = hardware_3d_page
    page.add_init_script("""(() => {
      const proto = CanvasRenderingContext2D.prototype;
      const { fillRect, fillText } = proto;
      window.guideLcd = [];
      proto.fillRect = function(x, y, w, h) {
        if (w === 512 && h === 160 && this.canvas.width === w && this.canvas.height === h) {
          window.guideLcd.push({ background: this.fillStyle, text: '' });
        }
        return fillRect.call(this, x, y, w, h);
      };
      proto.fillText = function(text, ...args) {
        if (this.canvas.width === 512 && this.canvas.height === 160 && window.guideLcd.length) {
          window.guideLcd.at(-1).text += text;
        }
        return fillText.call(this, text, ...args);
      };
    })();""")
    open_console_setup(page, studio_url)
    canvas = page.locator("#setup-3d-canvas")
    canvas.scroll_into_view_if_needed()
    page.wait_for_function("window.guideLcd.some(entry => entry.text.includes('PIGUARD LINKED'))")
    initial = page.evaluate("window.guideLcd.at(-1)")
    for button, text in [
        ("YELLOW: Wire", "STEP 1: WIRE PIN"),
        ("GREEN: Pass", "OK: STEP PASS"),
        ("RED: Alert", "ALERT: REWIRE"),
    ]:
        page.get_by_role("button", name=button).click()
        paint = page.evaluate("window.guideLcd.at(-1)")
        assert text in paint["text"]
        assert paint["background"] == initial["background"]


def test_wiring_does_no_webgl_draws_after_scrolling_away_or_leaving(hardware_3d_page, studio_url):
    page = hardware_3d_page
    # Leave enough scroll range to move the entire canvas above the viewport.
    page.set_viewport_size({"width": 1440, "height": 900})
    page.add_init_script("""(() => {
      window.wiringDraws = 0;
      const proto = WebGL2RenderingContext.prototype;
      const clear = proto.clear;
      proto.clear = function(...args) {
        if (this.canvas.id === 'bringup-3d-canvas') window.wiringDraws++;
        return clear.apply(this, args);
      };
    })();""")
    open_captured_champion(page, studio_url)
    page.locator("#twin-go-3").click()
    canvas = page.locator("#bringup-3d-canvas")
    playwright.expect(page.locator("#bringup-steps-list li").first).to_be_visible()
    canvas.scroll_into_view_if_needed()
    page.wait_for_function("window.wiringDraws > 0")
    page.evaluate("() => window.scrollTo(0, document.documentElement.scrollHeight)")
    playwright.expect(canvas).not_to_be_in_viewport()
    wait_for_frames = """() => new Promise(resolve => {
      let frames = 0;
      function tick() {
        if (++frames === 6) resolve(window.wiringDraws);
        else requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    })"""
    paused = page.evaluate(wait_for_frames)
    assert paused == page.evaluate(wait_for_frames)
    canvas.scroll_into_view_if_needed()
    page.wait_for_function("paused => window.wiringDraws > paused", arg=paused)
    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Recorded tests").click()
    playwright.expect(canvas).to_be_hidden()
    paused = page.evaluate(wait_for_frames)
    assert paused == page.evaluate(wait_for_frames)


def test_pending_guide_retry_survives_leaving_and_returning(hardware_3d_page, studio_url):
    page = hardware_3d_page
    held = []

    def fail_first_then_hold(route):
        if "?retry=" in route.request.url:
            held.append(route)
        else:
            route.abort()

    page.route("**/workbench3d.js*", fail_first_then_hold)
    page.goto(f"{studio_url}/#guides/setup-reference")
    status = page.locator("#setup-3d-status")
    playwright.expect(status).to_contain_text("unavailable")
    page.get_by_role("button", name="YELLOW: Wire").click()
    with page.expect_request("**/workbench3d.js?retry=*"):
        page.get_by_role("button", name="Retry 3D").click()
    nav = page.get_by_role("navigation", name="Primary")
    nav.get_by_role("link", name="Workbench").click()
    held[0].fulfill(response=held[0].fetch())
    page.wait_for_function("Boolean(window.PiGuard3D)")
    assert page.locator("#setup-3d-canvas").evaluate("c => c.width") == 300
    nav.get_by_role("link", name="Guides").click()
    page.locator("#setup-reference").scroll_into_view_if_needed()
    playwright.expect(status).to_be_hidden(timeout=2500)
    playwright.expect(page.locator("#setup-3d-canvas")).to_be_visible()
    playwright.expect(page.get_by_role("button", name="YELLOW: Wire")).to_have_attribute("aria-pressed", "true")
