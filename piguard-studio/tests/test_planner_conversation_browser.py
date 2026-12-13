import re

import pytest
from test_workbench_browser import CONVEYOR_REPLAY

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect


def proposal(task_id, title, rank):
    return {
        "task_id": task_id,
        "pinout_revision": f"pinout-{task_id}",
        "title": title,
        "rank": rank,
        "verifier_checked": True,
        "rubric_score": 93 - rank,
        "summary": f"Rationale for {task_id}",
        "required_parts": ["dht11", "servo_sg90"],
    }


def reply(title="Climate cell"):
    return {
        "effective_brief": "Greenhouse ventilation using my DHT11 and servo",
        "planner_backend": "architect_vllm+verifier_tool",
        "planner_model": "macayaven/piguard-architect-clean-v2",
        "feasible": [
            proposal("candidate_climate", title, 1),
            proposal("candidate_vent", "Dual-zone vent", 2),
            proposal("candidate_vault", "Environmental vault", 3),
        ],
    }


@pytest.mark.parametrize("width", [375, 1280])
def test_ranked_conversation_and_named_revision(page, studio_url, width):
    page.set_viewport_size({"width": width, "height": 900})
    url = "**/api/studio/propose"
    calls = []

    def respond(route):
        calls.append(route.request.post_data_json)
        route.fulfill(json=reply())

    page.route(url, respond)
    page.goto(f"{studio_url}/#workbench")
    composer = page.get_by_role("textbox", name="What would you like to build?")
    composer.fill("Ventilate the greenhouse")
    composer.press("Enter")
    assert composer.input_value() == "Ventilate the greenhouse\n"
    composer.press("Control+Enter")
    composer = page.get_by_role("textbox", name="Message the System Architect", exact=True)
    expect(composer).to_have_value("")
    expect(composer).to_be_focused()
    expect(composer).to_have_attribute("placeholder", re.compile("refinement"))
    expect(page.get_by_text("Ventilate the greenhouse", exact=True)).to_have_count(1)
    transcript = page.get_by_role("region", name="Conversation transcript")
    expect(transcript.get_by_text("You", exact=True)).to_be_visible()
    expect(transcript.get_by_text("System Architect", exact=True)).to_be_visible()
    rows = page.locator(".proposal-summary")
    expect(rows).to_have_count(3)
    assert rows.evaluate_all("rows => rows.every(el => el.getAttribute('aria-expanded') === 'false')")
    rows.nth(1).focus()
    rows.nth(1).press("Space")
    expect(rows.nth(1)).to_be_focused()
    expect(page.get_by_text("Rationale for candidate_vent", exact=True)).to_be_visible()
    rows.nth(0).press("Enter")
    expect(rows.nth(1)).to_have_attribute("aria-expanded", "false")
    rows.nth(0).press("Enter")
    expect(rows.nth(0)).to_have_attribute("aria-expanded", "false")
    rows.nth(1).click()
    page.get_by_role("button", name="Revise this proposal").click()
    expect(page.get_by_text("Revising Dual-zone vent", exact=True)).to_be_visible()
    composer.fill("Use a smaller servo")
    with page.expect_response(url):
        page.get_by_role("button", name="Send", exact=True).click()
    assert calls[1]["context"] == {
        "turn_id": calls[1]["context"]["turn_id"],
        "effective_brief": reply()["effective_brief"],
        "task_id": "candidate_vent",
        "pinout_revision": "pinout-candidate_vent",
    }
    assert calls[1]["available_parts"] == calls[0]["available_parts"]
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")


def test_out_of_order_results_retry_navigation_and_reset_keep_turns_and_drafts(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    url = "**/api/studio/propose"
    held = []
    page.route(url, lambda route: held.append(route))
    composer = page.locator("#propose-input")
    send = page.get_by_role("button", name="Send", exact=True)
    for prompt in ("Greenhouse fan", "Keep a temperature log"):
        composer.fill(prompt)
        with page.expect_request(url):
            send.click()
    assert held[1].request.post_data_json["context"]["effective_brief"] == "Greenhouse fan"
    composer.fill("Another draft")
    nav = page.get_by_role("navigation", name="Primary")
    nav.get_by_role("link", name="Recorded tests").click()
    held[1].fulfill(json=reply(title="Newer design"))
    held[0].fulfill(status=503, json={"detail": "Temporary Studio outage"})
    nav.get_by_role("link", name="Workbench").click()
    expect(composer).to_have_value("Another draft")
    expect(page.get_by_role("button", name=re.compile("Newer design"))).to_be_visible()
    with page.expect_request(url) as retry:
        page.get_by_role("button", name="Retry", exact=True).click()
    assert retry.value.post_data_json == held[0].request.post_data_json
    held[2].fulfill(json=reply(title="Older design"))
    expect(page.get_by_role("button", name=re.compile("Older design"))).to_be_visible()
    expect(composer).to_have_value("Another draft")
    page.get_by_role("button", name="Clear conversation").click()
    expect(page.locator("#propose-chat-log")).to_be_empty()
    expect(composer).to_have_value("")


@pytest.mark.parametrize(
    ("status", "detail", "headline"),
    [
        (429, "The Hugging Face ZeroGPU quota is insufficient. Retry after it resets.", "AI planner quota reached"),
        (503, "Hugging Face temporarily rate-limited Studio's upstream check.", "AI planner rate limited"),
    ],
)
def test_failed_planning_can_open_the_recorded_conveyor_belt_test_then_retry(
    page, studio_url, status, detail, headline
):
    url = "**/api/studio/propose"
    calls = []

    def respond(route):
        calls.append(route.request.post_data_json)
        if len(calls) == 1:
            route.fulfill(status=status, json={"detail": detail})
        else:
            route.fulfill(json=reply(title="Recovered design"))

    def configured_health(route):
        response = route.fetch()
        route.fulfill(response=response, json={**response.json(), "planner_llm_live": True})

    page.route("**/api/health", configured_health)
    page.route(url, respond)
    page.goto(f"{studio_url}/#workbench")
    expect(page.get_by_text("Planner connection", exact=True)).to_be_visible()
    expect(page.locator("#planner-offline")).to_be_hidden()
    composer = page.locator("#propose-input")
    composer.fill("Ventilate the greenhouse")
    page.get_by_role("button", name="Send", exact=True).click()
    composer.fill("Keep this second draft, too")

    transcript = page.get_by_role("region", name="Conversation transcript")
    retry = transcript.get_by_role("button", name="Retry", exact=True)
    expect(transcript.get_by_text(headline, exact=True)).to_be_visible(timeout=2000)
    manual = transcript.get_by_role("button", name="Switch to manual wiring")
    expect(manual).to_be_visible()
    expect(transcript.get_by_text(re.compile(r"recorded.*two.*programs.*tremors", re.I))).to_be_visible()
    retry.focus()
    page.keyboard.press("Tab")
    example = transcript.get_by_role("link", name="View the recorded conveyor belt test", exact=True)
    expect(example).to_have_count(1)
    expect(example).to_be_focused()
    page.keyboard.press("Enter")
    expect(page).to_have_url(f"{studio_url}/{CONVEYOR_REPLAY}")
    expect(page.locator("#arena-scenario-select")).to_have_value("blind1_hidden_double_quake")

    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Workbench").click()
    expect(composer).to_have_value("Keep this second draft, too")
    expect(transcript.get_by_text("Ventilate the greenhouse", exact=True)).to_be_visible()
    manual.click()
    expect(page.get_by_role("button", name="Manual wiring", exact=True)).to_be_focused()
    page.get_by_role("button", name="AI planner", exact=True).click()
    expect(composer).to_have_value("Keep this second draft, too")
    retry.click()
    expect(transcript.get_by_role("button", name=re.compile("Recovered design"))).to_be_visible()
    assert len(calls) == 2 and calls[1] == calls[0]


def test_truncated_plan_announces_incompletion_and_retries_the_same_request(page, studio_url):
    path = "**/api/studio/propose"
    detail = "The local Architect reached its output limit. Shorten the brief or select only the required kit parts, then retry."
    calls = []

    def respond(route):
        calls.append(route.request.post_data_json)
        if len(calls) == 1:
            route.fulfill(
                status=503, headers={"X-PiGuard-Error": "architect_output_truncated"}, json={"detail": detail}
            )
        else:
            route.fulfill(json=reply(title="Recovered design"))

    page.route(path, respond)
    page.goto(f"{studio_url}/#workbench")
    page.locator("#propose-input").fill("Ventilate the greenhouse")
    page.get_by_role("button", name="Send", exact=True).click()

    transcript = page.get_by_role("region", name="Conversation transcript")
    expect(transcript.get_by_text("Design incomplete", exact=True)).to_be_visible(timeout=2500)
    expect(transcript.get_by_text(detail, exact=True)).to_be_visible()
    expect(page.locator("#propose-status")).to_contain_text(f"Design incomplete. {detail}")
    expect(transcript.get_by_text("AI planner unavailable", exact=True)).to_have_count(0)
    with page.expect_response(path):
        transcript.get_by_role("button", name="Retry", exact=True).click()
    expect(transcript.get_by_role("button", name=re.compile("Recovered design"))).to_be_visible()
    assert len(calls) == 2 and calls[1] == calls[0]


def test_stale_named_revision_regenerates_without_touching_a_newer_draft(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    url = "**/api/studio/propose"
    calls = []

    def respond(route):
        calls.append(route.request.post_data_json)
        if len(calls) == 2:
            route.fulfill(status=409, json={"detail": {"code": "stale_proposal", "message": "Proposal expired."}})
        else:
            route.fulfill(json=reply())

    page.route(url, respond)
    composer = page.locator("#propose-input")
    send = page.get_by_role("button", name="Send", exact=True)
    composer.fill("Ventilate the greenhouse")
    send.click()
    page.locator(".proposal-summary").nth(1).click()
    page.get_by_role("button", name="Revise this proposal").click()
    composer.fill("Use a smaller servo")
    send.click()
    composer.fill("Keep this draft")
    with page.expect_response(url):
        page.get_by_role("button", name="Regenerate from brief").click()
    assert calls[2]["prompt"] == calls[1]["prompt"]
    assert calls[2]["context"] == {
        "turn_id": calls[1]["context"]["turn_id"],
        "effective_brief": calls[1]["context"]["effective_brief"],
    }
    expect(composer).to_have_value("Keep this draft")


def test_adding_missing_parts_reranks_with_updated_inventory(page, studio_url):
    url = "**/api/studio/propose"
    calls = []

    def respond(route):
        calls.append(route.request.post_data_json)
        if len(calls) == 1:
            route.fulfill(
                json={
                    "effective_brief": "Show greenhouse temperature on the LCD",
                    "almost_feasible": [{"title": "Climate display", "missing_parts": ["lcd1602"]}],
                }
            )
        else:
            route.fulfill(json=reply(title="Climate display"))

    page.route(url, respond)
    page.goto(f"{studio_url}/#workbench")
    kit = page.get_by_role("region", name="Parts for this project")
    expect(kit.get_by_text("14 of 14 selected")).to_be_visible(timeout=2000)
    kit.get_by_role("button", name="Choose parts").click()
    display = kit.get_by_role("checkbox", name="I2C LCD1602 Display")
    display.uncheck()
    kit.get_by_role("button", name="Hide parts").click()
    expect(kit.get_by_text("13 of 14 selected")).to_be_visible()

    page.get_by_role("textbox", name="What would you like to build?").fill("Show greenhouse temperature on the LCD")
    page.get_by_role("button", name="Send", exact=True).click()
    page.get_by_role("button", name="Add Missing Parts & Re-Rank", exact=True).click()
    expect(page.get_by_role("button", name=re.compile("Climate display"))).to_be_visible()
    assert "lcd1602" not in calls[0]["available_parts"]
    assert set(calls[1]["available_parts"]) == set(calls[0]["available_parts"]) | {"lcd1602"}
    expect(kit.get_by_text("14 of 14 selected")).to_be_visible()
    kit.get_by_role("button", name="Choose parts").click()
    expect(display).to_be_checked()


@pytest.mark.parametrize("show", [False, True])
def test_agent_tools_preview_uses_verified_manifest_and_is_inert_until_run(page, studio_url, show):
    page.set_viewport_size({"width": 375, "height": 900})
    parts = ["button", "dht11", "servo_sg90"]
    defaults = page.request.post(f"{studio_url}/api/studio/diy/defaults", data={"part_ids": parts}).json()
    project = page.request.post(
        f"{studio_url}/api/studio/diy/validate",
        data={"devices": defaults["devices"], "available_parts": parts, "title": "Climate cell"},
    ).json()
    assert project["valid"], project.get("violations")
    assert project["mcp_validation"]["valid"], project["mcp_validation"]["violations"]
    task_id = project["task_id"]
    item = {
        **proposal(task_id, "Climate cell", 1),
        "pinout_revision": project["pinout_revision"],
        "mcp_manifest": project["mcp_manifest"],
        "mcp_validation": project["mcp_validation"],
    }
    tools = len(project["mcp_manifest"]["tools"])
    calls = []
    mcp_calls = []
    page.on("request", lambda request: mcp_calls.append(request) if "/api/mcp/" in request.url else None)

    def respond(route):
        calls.append(route.request.post_data_json)
        route.fulfill(json={"feasible": [item], "mcp_enabled": True})

    page.route("**/api/studio/propose", respond)
    page.goto(f"{studio_url}/#workbench")
    kit = page.get_by_role("region", name="Parts for this project")
    inventory = kit.get_by_role("button", name="Choose parts")
    expect(inventory).to_have_attribute("aria-expanded", "false", timeout=2000)
    assistant = page.locator("#kit-agent-guide")
    assistant.locator("summary").click()
    toggle = assistant.locator("#mcp-enable-toggle")
    expect(toggle).to_have_role("checkbox")
    expect(toggle).to_be_visible()
    expect(toggle).not_to_be_checked()
    if show:
        toggle.check()
    page.locator("#propose-input").fill("Read greenhouse temperatures with an MCP client")
    page.get_by_role("button", name="Send", exact=True).click()
    transcript = page.get_by_role("region", name="Conversation transcript")
    row = transcript.locator(".proposal-summary")
    row.click()
    expect(row.get_by_text(f"{tools} agent tools")).to_have_count(int(show))
    label = f"View agent tools ({tools})" if show else "View agent tools"
    transcript.get_by_text(label, exact=True).click()
    expect(page.get_by_role("combobox", name="Agent tool")).to_have_value("read_climate")
    expect(page.get_by_text("read_climate · Read only · piguard:read · No approval required")).to_be_visible()
    expect(transcript.get_by_text("Model Context Protocol (MCP)", exact=False)).to_be_visible()
    expect(page.get_by_role("link", name="Download MCP server")).to_have_attribute(
        "href",
        f"/api/mcp/server-code/{task_id}?pinout_revision={project['pinout_revision']}",
    )
    expect(page.get_by_text("Client configuration (simulator)", exact=True)).to_be_visible()
    assert mcp_calls == []
    assert calls[0]["include_mcp"] is show
    page.get_by_role("button", name="Run in simulator").click()
    expect(page.get_by_text("Simulated call complete.", exact=True)).to_be_visible()
    expect(page.locator(".proposal-tool-result").first).to_contain_text("temp_c")
    assert len(mcp_calls) == 3
    assert mcp_calls[0].post_data_json["mode"] == "virtual"
    assert mcp_calls[1].post_data_json["scopes"] == ["piguard:read"]
    assert mcp_calls[1].post_data_json["code_challenge_method"] == "S256"
    assert mcp_calls[2].post_data_json["grant_type"] == "authorization_code"
    selector = page.get_by_role("combobox", name="Agent tool")
    selector.select_option(label="Adjust vent angle")
    expect(
        page.get_by_text("move_servo · Changes simulated state · piguard:actuate · Approval required")
    ).to_be_visible()
    servo = next(tool for tool in project["mcp_manifest"]["tools"] if tool["name"] == "move_servo")
    limits = servo["inputSchema"]["properties"]["angle_deg"]
    expect(page.get_by_text(f"angle_deg: {limits['minimum']:g}–{limits['maximum']:g}", exact=False)).to_be_visible()
    page.get_by_role("button", name="Run in simulator").click()
    approve = page.get_by_role("button", name="Approve simulated call")
    expect(approve).to_be_visible()
    approve.click()
    expect(page.get_by_text("Simulated call complete.", exact=True)).to_be_visible()
    assert len(mcp_calls) == 6
    assert [request.post_data_json["scopes"] for request in mcp_calls if request.url.endswith("/oauth/authorize")] == [
        ["piguard:read"],
        ["piguard:actuate"],
    ]
    assert [request.post_data_json for request in mcp_calls if "/approvals/" in request.url] == [{"approved": True}]
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")


def test_idea_waits_for_send_and_only_opening_the_proposal_navigates(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    url = "**/api/studio/propose"
    data = reply()
    canonical = page.request.get(f"{studio_url}/api/studio/project/test_ht4_000").json()
    data["feasible"][1].update(task_id="test_ht4_000", pinout_revision=canonical["pinout_revision"])
    data["recommended_task_id"] = "test_ht4_000"
    data["assistant_reply"] = "The dual-zone vent meets the brief."
    proposals = []

    def respond(route):
        proposals.append(route.request.post_data_json)
        route.fulfill(json=data)

    page.route(url, respond)
    project_gets = []
    page.on("request", lambda request: project_gets.append(request) if "/api/studio/project/" in request.url else None)
    page.get_by_text("Browse project ideas", exact=True).click()
    page.get_by_role("button", name="Automatic greenhouse vent", exact=True).click()
    composer = page.locator("#propose-input")
    expect(composer).to_be_focused()
    expect(composer).to_have_value(re.compile("opens when it gets too hot and closes as it cools"))
    expect(page.locator("#propose-chat-log")).to_be_empty()
    assert proposals == []

    draft = composer.input_value()
    with page.expect_request(url) as sent:
        page.get_by_role("button", name="Send", exact=True).click()
    expect(composer).to_be_focused()
    expect(page.get_by_text(draft, exact=True)).to_have_count(1)
    assert sent.value.post_data_json["prompt"] == draft
    recommendation = page.get_by_role("link", name="View recommendation: Dual-zone vent")
    recommendation.click()
    row = page.get_by_role("button", name=re.compile("Dual-zone vent .*Pinout checked"))
    expect(row).to_have_attribute("aria-expanded", "true")
    expect(row).to_be_focused()
    expect(page.locator("#wf-pane-1")).to_be_visible()
    assert project_gets == []
    page.get_by_role("button", name="Simulate this build", exact=True).click()
    expect(page.locator("#wf-pane-2")).to_be_visible()
    expect(page.locator("#twin-title")).to_have_text(canonical["title"])
    assert len(proposals) == 1
    assert [request.url.rsplit("/", 1)[1] for request in project_gets] == ["test_ht4_000"]


def test_full_length_context_is_preserved_and_an_overflowing_pending_turn_keeps_the_draft(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    url = "**/api/studio/propose"
    held = []
    page.route(url, lambda route: held.append(route))
    composer = page.locator("#propose-input")
    send = page.get_by_role("button", name="Send", exact=True)
    suffix = "Keep the original fail-safe cutoff."
    brief = "🌱" * (8000 - len(suffix)) + suffix
    composer.fill("Ventilate the greenhouse")
    with page.expect_request(url):
        send.click()
    held[0].fulfill(json={**reply(), "effective_brief": brief})
    expect(page.locator(".proposal-summary")).to_have_count(3)

    composer.fill("Add a temperature log")
    with page.expect_request(url) as second:
        send.click()
    assert second.value.post_data_json["context"]["effective_brief"] == brief

    composer.fill("Add a fan schedule")
    send.click()
    notice = page.locator("#propose-brief-notice")
    expect(notice).to_be_visible()
    expect(notice).to_contain_text("Wait for the previous reply")
    expect(composer).to_have_attribute("aria-describedby", "propose-brief-notice")
    expect(composer).to_have_value("Add a fan schedule")
    expect(composer).to_be_focused()
    assert len(held) == 2

    held[1].fulfill(json={**reply(), "effective_brief": "Keep the fail-safe cutoff and log temperature."})
    expect(page.locator(".proposal-summary")).to_have_count(6)
    expect(notice).to_be_hidden()
    with page.expect_request(url) as third:
        send.click()
    assert third.value.post_data_json["context"]["effective_brief"].endswith("log temperature.")
    expect(composer).to_have_value("")
    held[2].fulfill(json=reply())


def test_retry_retains_keyboard_position_without_stealing_the_next_draft(page, studio_url):
    page.set_viewport_size({"width": 375, "height": 900})
    page.goto(f"{studio_url}/#workbench")
    url = "**/api/studio/propose"
    held = []
    page.route(url, lambda route: held.append(route))
    composer = page.locator("#propose-input")
    composer.fill("Ventilate the greenhouse")
    with page.expect_request(url):
        composer.press("Control+Enter")
    held[0].fulfill(status=503, json={"detail": "Temporary Studio outage"})
    expect(page.locator("#propose-chat-log").get_by_text("AI planner unavailable", exact=True)).to_be_visible()
    expect(page.locator("#propose-status")).to_contain_text("AI planner unavailable. Temporary Studio outage")
    retry = page.get_by_role("button", name="Retry", exact=True)
    retry.focus()
    with page.expect_request(url):
        retry.press("Enter")
    expect(page.get_by_text("Running AI planner and hardware verifier…", exact=True)).to_be_focused()
    composer.fill("Keep the emergency stop")
    composer.focus()
    held[1].fulfill(status=503, json={"detail": "Planner is still offline"})
    expect(page.get_by_text("Planner is still offline", exact=True)).to_be_visible()
    expect(page.locator("#propose-status")).to_contain_text("Planner is still offline")
    expect(composer).to_have_value("Keep the emergency stop")
    expect(composer).to_be_focused()


@pytest.mark.parametrize("finish_while_cleared", [False, True])
def test_clear_and_undo_restore_conversation_with_pending_turn(page, studio_url, finish_while_cleared):
    page.set_viewport_size({"width": 375, "height": 900})
    page.emulate_media(color_scheme="dark" if finish_while_cleared else "light")
    url = "**/api/studio/propose"
    held = []
    page.route(url, lambda route: held.append(route))
    page.goto(f"{studio_url}/#workbench")
    composer = page.locator("#propose-input")
    send = page.get_by_role("button", name="Send", exact=True)
    clear = page.get_by_role("button", name="Clear conversation", exact=True)
    undo = page.get_by_role("button", name="Undo clear", exact=True)
    expect(clear).to_be_disabled()
    assert clear.evaluate("el => el.previousElementSibling.id === 'propose-submit'")
    assistant = page.locator("#kit-agent-guide")
    assistant.locator("summary").click()
    mcp = assistant.locator("#mcp-enable-toggle")
    mcp.check()
    page.get_by_role("button", name="Choose parts").click()
    page.get_by_role("button", name="Basic 4-Part Kit").click()
    page.get_by_role("button", name="Hide parts").click()
    kit_count = page.locator("#kit-preview-count")
    expect(kit_count).to_have_text("4 of 14 selected")
    for prompt in ("Greenhouse fan", "Keep a temperature log"):
        composer.fill(prompt)
        with page.expect_request(url):
            send.click()
    held[0].fulfill(json=reply())
    first_turn = page.locator(".conversation-turn").filter(has_text="Greenhouse fan")
    row = first_turn.get_by_role("button", name=re.compile("Dual-zone vent .*Pinout checked"))
    row.click()
    page.get_by_role("button", name="Revise this proposal", exact=True).click()
    composer.fill("Only adjust the vent during the day")

    expected_color = "rgb(255, 155, 148)" if finish_while_cleared else "rgb(161, 38, 43)"
    expect(clear).to_have_css("color", expected_color)
    expect(clear.locator(".composer-clear-icon")).to_have_attribute("aria-hidden", "true")
    composer.evaluate("input => input.setSelectionRange(5, 11)")
    clear.click()
    expect(page.locator("#propose-chat-log")).to_be_empty()
    expect(composer).to_have_value("")
    expect(composer).to_be_focused()
    expect(composer).to_have_accessible_name("What would you like to build?")
    expect(page.get_by_text("Revising Dual-zone vent", exact=True)).to_be_hidden()
    expect(mcp).to_be_checked()
    expect(kit_count).to_have_text("4 of 14 selected")
    if finish_while_cleared:
        with page.expect_response(url):
            held[1].fulfill(json=reply(title="Temperature logger"))
        expect(page.locator("#propose-chat-log")).to_be_empty()

    undo.click()
    expect(composer).to_be_focused()
    expect(composer).to_have_accessible_name("Message the System Architect")
    expect(composer).to_have_value("Only adjust the vent during the day")
    assert composer.evaluate("input => [input.selectionStart, input.selectionEnd]") == [5, 11]
    expect(page.get_by_text("Revising Dual-zone vent", exact=True)).to_be_visible()
    expect(undo).to_be_hidden()
    transcript = page.get_by_role("region", name="Conversation transcript")
    expect(transcript.get_by_text("Greenhouse fan", exact=True)).to_be_visible()
    expect(transcript.get_by_text("Keep a temperature log", exact=True)).to_be_visible()
    expect(row).to_have_attribute("aria-expanded", "true")
    if not finish_while_cleared:
        expect(page.get_by_text("Running AI planner", exact=False)).to_be_visible()
        held[1].fulfill(json=reply(title="Temperature logger"))
    expect(page.get_by_role("button", name=re.compile("Temperature logger .*Pinout checked"))).to_be_visible()
    assert len(held) == 2
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")


def test_sending_after_clear_starts_fresh_and_expires_undo(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    url = "**/api/studio/propose"
    submitted = []

    def answer(route):
        submitted.append(route.request.post_data_json)
        route.fulfill(json=reply())

    page.route(url, answer)
    composer = page.locator("#propose-input")
    composer.fill("An unsent project")
    page.get_by_role("button", name="Clear conversation").click()
    expect(page.get_by_role("button", name="Undo clear")).to_be_visible()
    composer.fill("A new project")
    with page.expect_response(url):
        page.get_by_role("button", name="Send", exact=True).click()
    assert len(submitted) == 1 and "context" not in submitted[0]
    expect(page.get_by_role("button", name="Undo clear")).to_be_hidden()
    expect(page.get_by_text("An unsent project", exact=True)).to_have_count(0)


def test_undo_clear_keeps_new_draft_and_recovers_old_draft_separately(page, studio_url):
    page.goto(f"{studio_url}/#workbench")
    url = "**/api/studio/propose"
    calls = []

    def respond(route):
        calls.append(route.request.post_data_json)
        route.fulfill(json=reply())

    page.route(url, respond)
    composer = page.locator("#propose-input")
    send = page.get_by_role("button", name="Send", exact=True)
    composer.fill("Ventilate the greenhouse")
    with page.expect_response(url):
        send.click()
    page.get_by_role("button", name=re.compile("Dual-zone vent .*Pinout checked")).click()
    page.get_by_role("button", name="Revise this proposal", exact=True).click()
    composer.fill("Adjust the vent during the day")

    page.get_by_role("button", name="Clear conversation").click()
    composer.fill("Add a new safety cutoff")
    composer.evaluate("input => input.setSelectionRange(4, 9)")
    page.get_by_role("button", name="Undo clear").click()

    expect(composer).to_have_value("Add a new safety cutoff")
    expect(composer).to_be_focused()
    assert composer.evaluate("input => [input.selectionStart, input.selectionEnd]") == [4, 9]
    expect(page.get_by_text("Ventilate the greenhouse", exact=True)).to_be_visible()
    expect(page.get_by_text("Revising Dual-zone vent", exact=True)).to_be_hidden()
    expect(page.get_by_text("Adjust the vent during the day", exact=True)).to_be_hidden()
    previous = page.get_by_text("Previous draft", exact=True)
    previous.click()
    expect(page.get_by_text("Adjust the vent during the day", exact=True)).to_be_visible()
    assert len(calls) == 1

    with page.expect_response(url):
        send.click()
    expect(previous).to_be_hidden()
    assert calls[1]["prompt"] == "Add a new safety cutoff"
    assert "task_id" not in calls[1]["context"]
