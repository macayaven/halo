"""Live wiring session and polling behavior against the private Studio fixture."""

import re

from test_workbench_browser import disable_webgl, open_captured_champion, playwright

LIVE_CREATE = re.compile(r"/api/bringup/session$")
expect = playwright.expect


def open_verified_wiring(page, studio_url):
    disable_webgl(page)
    open_captured_champion(page, studio_url)
    page.get_by_role("button", name="Continue to guided wiring").click()
    expect(page.locator("#bringup-steps-list li").first).to_be_visible()


def assert_pairing_command(page, response):
    session = response.json()
    expect(page.locator("#bringup-pair-cmd")).to_contain_text(f"--session {session['session_id']}")
    expect(page.locator("#bringup-copy-cmd")).to_be_enabled()
    return session


def test_selected_live_and_pending_reset_do_not_create_more_sessions(page, studio_url):
    open_verified_wiring(page, studio_url)
    held = []
    page.route(LIVE_CREATE, lambda route: held.append(route))
    live = page.get_by_role("button", name="Pair a rehearsal companion")
    reset = page.locator("#bringup-reset")

    with page.expect_request(LIVE_CREATE):
        live.click()
    expect(reset).to_be_disabled(timeout=1500)
    live.click(click_count=2)
    reset.evaluate("button => button.click()")
    expect(page.locator("#bringup-copy-cmd")).to_be_disabled()
    assert len(held) == 1

    with page.expect_response(LIVE_CREATE) as created:
        held[0].fulfill(response=held[0].fetch())
    first = assert_pairing_command(page, created.value)
    live.click()
    assert len(held) == 1
    expect(page.locator("#bringup-pair-cmd")).to_contain_text(first["session_id"])

    page.unroute(LIVE_CREATE)
    with page.expect_response(LIVE_CREATE) as restarted:
        reset.click()
    assert assert_pairing_command(page, restarted.value)["session_id"] != first["session_id"]


def test_explicit_reset_retries_a_failed_live_create(page, studio_url):
    open_verified_wiring(page, studio_url)
    held = []
    page.route(LIVE_CREATE, lambda route: held.append(route))
    live = page.get_by_role("button", name="Pair a rehearsal companion")
    reset = page.locator("#bringup-reset")
    connection = page.locator("#bringup-conn-badge")
    with page.expect_request(LIVE_CREATE):
        live.click()
    held[0].fulfill(status=503, json={"detail": "Temporary pairing issue"})
    expect(connection).to_contain_text("Use Reset to retry")
    expect(reset).to_be_enabled()

    live.click()
    expect(connection).to_contain_text("Use Reset to retry", timeout=1500)
    assert len(held) == 1
    page.unroute(LIVE_CREATE)
    with page.expect_response(LIVE_CREATE) as retried:
        reset.click()
    assert_pairing_command(page, retried.value)


def test_abandoned_live_create_cannot_change_the_new_live_attempt(page, studio_url):
    open_verified_wiring(page, studio_url)
    held = []
    page.route(LIVE_CREATE, lambda route: held.append(route))
    live = page.get_by_role("button", name="Pair a rehearsal companion")
    reset = page.locator("#bringup-reset")
    connection = page.locator("#bringup-conn-badge")
    with page.expect_request(LIVE_CREATE):
        live.click()
    page.get_by_role("button", name="Interactive practice").click()
    expect(page.locator("#bringup-live-panel")).to_be_hidden()
    expect(reset).to_be_enabled()

    with page.expect_request(LIVE_CREATE):
        live.click()
    expect(reset).to_be_disabled(timeout=1500)
    held[0].fulfill(status=503, json={"detail": "Abandoned pairing"})
    expect(connection).to_contain_text("Starting paired rehearsal")
    expect(reset).to_be_disabled()
    with page.expect_response(LIVE_CREATE) as current:
        held[1].fulfill(response=held[1].fetch())
    assert_pairing_command(page, current.value)
    expect(reset).to_be_enabled()


def test_failed_live_poll_clears_connected_appearance_and_next_poll_recovers(page, studio_url):
    open_verified_wiring(page, studio_url)
    with page.expect_response(LIVE_CREATE) as created:
        page.get_by_role("button", name="Pair a rehearsal companion").click()
    session = assert_pairing_command(page, created.value)
    poll_url = f"{studio_url}/api/bringup/session/{session['session_id']}"
    first_step = session["state"]["steps"][0]
    heartbeat = page.request.post(
        f"{poll_url}/heartbeat",
        headers={"X-PiGuard-Pairing-Secret": session["pairing_secret"]},
        data={
            "active_gpio_pins": first_step["expected_pins"],
            "i2c_addresses": [],
        },
    )
    assert heartbeat.ok
    connection = page.locator("#bringup-conn-badge")
    expect(connection).to_have_text("Rehearsal companion connected", timeout=3000)
    expect(connection).to_have_class("badge badge-info")
    steps = page.locator("#bringup-steps-list")
    expect(steps.locator("li").first).to_contain_text("Rehearsed")
    verified_steps = steps.inner_text()

    page.route(poll_url, lambda route: route.abort(), times=1)
    expect(connection).to_have_text("Rehearsal companion connection unavailable. Retrying…")
    assert "badge-info" not in connection.get_attribute("class").split()
    assert steps.inner_text() == verified_steps

    expect(connection).to_have_text("Rehearsal companion connected")
    expect(connection).to_have_class("badge badge-info")
    assert steps.inner_text() == verified_steps
