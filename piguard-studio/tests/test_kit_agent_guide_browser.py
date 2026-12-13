"""Browser coverage for project ideas and agent controls in the planner."""

import pytest
from test_planner_conversation_browser import reply
from test_workbench_browser import playwright

PROPOSE_URL = "**/api/studio/propose"
CATALOG_URL = "**/api/studio/catalog"


@pytest.mark.parametrize(
    ("project", "request_text", "start_in_manual"),
    [
        (
            "Greenhouse assistant",
            "Design a greenhouse that reports temperature and humidity and asks before adjusting the vent.",
            False,
        ),
        (
            "Desk obstacle mapper",
            "Design a desk scanner that measures the nearest obstacle and asks before sweeping side to side.",
            True,
        ),
    ],
)
def test_assistant_ideas_load_editable_drafts_without_sending(
    page, studio_url, project, request_text, start_in_manual
):
    expect = playwright.expect
    page.route(PROPOSE_URL, lambda route: route.fulfill(json={"feasible": []}))
    with page.expect_response(CATALOG_URL) as catalog:
        page.goto(f"{studio_url}/#workbench")
    kit = page.locator("#kit-parts-grid")
    removed_part, *remaining = catalog.value.json()["parts"]
    page.locator("#kit-toggle-btn").click()
    removed_checkbox = kit.get_by_role("checkbox", name=removed_part["label"], exact=True)
    removed_checkbox.uncheck()
    page.locator("#kit-toggle-btn").click()
    assistant = page.locator("#mcp-enable-toggle")
    expect(assistant).not_to_be_checked()
    assistant.evaluate("""input => {
        input.dataset.changes = "0";
        document.addEventListener("change", event => {
            if (event.target === input) input.dataset.changes = Number(input.dataset.changes) + 1;
        });
    }""")

    if start_in_manual:
        page.locator("#studio-mode-diy").click()
        expect(page.locator(".planner-settings")).to_be_hidden()
        with page.expect_response("**/api/studio/diy/defaults"):
            page.get_by_role("button", name="Greenhouse fan").click()
        page.get_by_text("Edit pin assignments", exact=True).click()
        draft_pin = page.locator("#diy-devices-editor").get_by_role("spinbutton").first
        expect(draft_pin).not_to_have_value("13")
        draft_pin.fill("13")

    page.wait_for_load_state("networkidle")
    requests = []
    page.on("request", lambda request: requests.append(request.url) if "/api/" in request.url else None)
    chooser = page.locator("#propose-project-ideas")
    chooser_label = "Browse AI planner ideas" if start_in_manual else "Browse project ideas"
    summary = chooser.get_by_text(chooser_label, exact=True)
    expect(summary).to_be_visible(timeout=1500)
    summary.press("Enter")
    expect(chooser.get_by_role("listitem")).to_have_count(7)
    if start_in_manual:
        expect(chooser.get_by_text("You’ll keep your manual wiring draft.")).to_be_visible()
    idea = chooser.get_by_role("listitem").filter(has_text=project)
    expect(idea).to_contain_text("Includes assistant controls")
    idea.get_by_role("button").press("Enter")

    expect(assistant).to_be_checked()
    expect(assistant).to_have_attribute("data-changes", "1")
    expect(page.locator("#mcp-preview-state")).to_have_text("On")
    expect(page.locator("#studio-mode-ai")).to_have_attribute("aria-pressed", "true")
    composer = page.locator("#propose-input")
    expect(composer).to_have_value(request_text)
    expect(composer).to_be_focused()
    expect(composer).to_be_editable()
    expect(page.locator("#propose-chat-log")).to_be_empty()
    if start_in_manual:
        page.get_by_role("button", name="Manual wiring").click()
        expect(draft_pin).to_have_value("13")
        page.get_by_role("button", name="AI planner").click()
        expect(composer).to_have_value(request_text)
    assert requests == []

    edited_request = f"{request_text} Keep the build on a breadboard."
    composer.fill(edited_request)
    with page.expect_request(PROPOSE_URL) as request:
        composer.press("Control+Enter")
    assert request.value.post_data_json["prompt"] == edited_request
    assert request.value.post_data_json["include_mcp"] is True
    assert request.value.post_data_json["available_parts"] == [part["id"] for part in remaining]


def test_catalog_ideas_preserve_software_choice_and_use_catalog_text(page, studio_url):
    expect = playwright.expect
    custom_label = "<b>Balcony light monitor</b>"
    custom_prompt = "Show how much light reaches the balcony."
    existing_prompt = "Report the room humidity to my display."

    def custom_catalog(route):
        catalog = route.fetch().json()
        catalog["starter_prompts"].extend(
            [
                {"label": custom_label, "prompt": custom_prompt},
                {"label": "AI Agent MCP Body", "prompt": existing_prompt},
            ]
        )
        route.fulfill(json=catalog)

    page.route(CATALOG_URL, custom_catalog)
    page.route(PROPOSE_URL, lambda route: route.fulfill(json={"feasible": []}))
    page.goto(f"{studio_url}/#workbench")
    chooser = page.locator("#propose-project-ideas")
    chooser.get_by_text("Browse project ideas", exact=True).click(timeout=1500)
    expect(chooser.get_by_role("listitem")).to_have_count(9)
    expect(chooser.get_by_text("Includes assistant controls", exact=True)).to_have_count(3)
    for stock_idea in (
        "Automatic greenhouse vent",
        "Conveyor belt that pauses before reversing",
        "Badge-operated dispenser",
        "Motion alarm",
        "Desk station for an AI assistant",
    ):
        expect(chooser.get_by_role("button", name=stock_idea, exact=True)).to_be_visible(timeout=1500)

    composer = page.locator("#propose-input")
    assistant = page.locator("#mcp-enable-toggle")
    chooser.get_by_role("button", name=custom_label, exact=True).click()
    expect(composer).to_have_value(custom_prompt)
    expect(assistant).not_to_be_checked()

    page.locator("#kit-agent-guide summary").click()
    assistant.check()
    chooser.get_by_text("Browse project ideas", exact=True).click()
    chooser.get_by_role("button", name="AI Agent MCP Body", exact=True).click()
    expect(composer).to_have_value(existing_prompt)
    expect(assistant).to_be_checked()
    expect(page.locator("#propose-chat-log")).to_be_empty()

    chooser.get_by_text("Browse project ideas", exact=True).click()
    chooser.get_by_role("button", name="Desk station for an AI assistant", exact=True).click()
    expect(composer).to_have_value(
        "Build a desk station that lets an AI assistant read the distance to the nearest object, "
        "show a message on the LCD, and ask for approval before swiveling the sensor with a servo."
    )


def test_ideas_preserve_active_revision_and_let_the_visitor_restore_the_previous_draft(page, studio_url):
    expect = playwright.expect
    page.route(PROPOSE_URL, lambda route: route.fulfill(json=reply()))
    with page.expect_response(CATALOG_URL):
        page.goto(f"{studio_url}/#workbench")
    composer = page.locator("#propose-input")
    send = page.get_by_role("button", name="Send", exact=True)
    transcript = page.locator("#propose-chat-log")
    original_message = "Design a window sensor for my desk."
    composer.fill(original_message)
    with page.expect_response(PROPOSE_URL):
        send.click()
    transcript.get_by_role("button", name="Dual-zone vent", exact=False).click()
    page.get_by_role("button", name="Revise this proposal").click()

    unsent_draft = "Try the LCD module in my original design."
    composer.fill(unsent_draft)
    chooser = page.locator("#propose-project-ideas")
    summary = chooser.get_by_text("Browse project ideas", exact=True)
    expect(summary).to_be_visible(timeout=1500)
    for project in ("Greenhouse assistant", "Motion alarm", "Desk obstacle mapper"):
        summary.click()
        chooser.get_by_role("button", name=project, exact=True).click()
        expect(chooser.get_by_role("list")).to_be_hidden()
        expect(composer).to_be_focused()
        expect(page.get_by_text("Revising Dual-zone vent", exact=True)).to_be_visible()

    expect(transcript.get_by_text(original_message, exact=True)).to_be_visible()
    previous = page.locator("#propose-input-backup")
    previous.get_by_text("Previous draft", exact=True).click()
    expect(previous.get_by_text(unsent_draft, exact=True)).to_be_visible()
    previous.get_by_role("button", name="Restore draft", exact=True).click()
    expect(composer).to_have_value(unsent_draft)
    expect(composer).to_be_focused()
    with page.expect_request(PROPOSE_URL) as request:
        send.click()
    assert request.value.post_data_json["context"]["task_id"] == "candidate_vent"
    assert request.value.post_data_json["prompt"] == unsent_draft
