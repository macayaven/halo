"""The outbound relay reference leaves the working in-page simulator connected."""

from test_workbench_browser import CONVEYOR_REPLAY, open_captured_champion, playwright


def test_agent_tools_open_on_the_simulator_before_connection_details(page, studio_url):
    expect = playwright.expect
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{studio_url}/{CONVEYOR_REPLAY}")
    page.locator("#arena-load-safe").click()
    tools = page.locator("#twin-mcp-details")
    tools.locator(":scope > summary").click()
    expect(tools.get_by_text("Try an agent tool on the simulated board")).to_be_visible()
    expect(tools.get_by_text("MCP connection and security")).to_be_visible()
    expect(page.locator("#mcp-download-server")).to_be_hidden()

    tools.get_by_role("combobox", name="Agent permissions").select_option("readonly")
    tools.get_by_role("combobox", name="Tool to try").select_option("get_board_status")
    tools.get_by_role("button", name="Run in simulator").click()
    expect(page.locator("#mcp-call-status")).to_contain_text("get_board_status executed safely")

    tools.get_by_text("MCP connection and security").click()
    expect(page.locator("#mcp-download-server")).to_be_visible()


def test_outbound_relay_reference_uses_no_virtual_board_handle_or_credentials(page, studio_url):
    expect = playwright.expect
    boards = []
    page.on("request", lambda request: boards.append(request) if request.url.endswith("/api/mcp/board") else None)
    open_captured_champion(page, studio_url)
    page.locator("#twin-mcp-details > summary").click()
    expect(page.locator("#mcp-board-status")).to_contain_text("VirtualBoard connected")
    assert [request.post_data_json["mode"] for request in boards] == ["virtual"]

    page.locator("#mcp-connection-details > summary").click()
    configuration = page.locator("#mcp-config-pre")
    copy = page.locator("#mcp-copy-config-btn")
    expect(configuration).to_contain_text("--transport stdio --dry-run")
    expect(copy).to_be_visible()
    page.locator("#mcp-deploy-cloud").click()
    expect(page.locator("#mcp-deploy-cloud")).to_have_text("Cloud Outbound Relay setup")
    expect(page.get_by_text("Setup reference for a simulated relay.")).to_be_visible()
    expect(page.get_by_role("link", name="Relay board API reference")).to_have_attribute(
        "href",
        "/docs#/default/create_mcp_board_api_mcp_board_post",
    )
    expect(page.locator("#mcp-download-server")).to_be_visible()
    expect(configuration).to_be_hidden()
    expect(copy).to_be_hidden()
    assert [request.post_data_json["mode"] for request in boards] == ["virtual"]

    page.locator("#mcp-scope-select").select_option("readonly")
    page.locator("#mcp-tool-select").select_option("get_board_status")
    page.locator("#mcp-call-btn").click()
    expect(page.locator("#mcp-call-status")).to_contain_text("get_board_status executed safely")
    page.locator("#mcp-scope-select").select_option("full")
    page.locator("#mcp-tool-select").select_option("drive_motor")
    page.locator("#mcp-call-btn").click()
    expect(page.locator("#mcp-mrtr-approve-btn")).to_be_focused()
    page.locator("#mcp-mrtr-approve-btn").click()
    expect(page.locator("#mcp-call-status")).to_contain_text("drive_motor executed safely")
    assert [request.post_data_json["mode"] for request in boards] == ["virtual"]

    page.locator("#mcp-deploy-sandbox").click()
    expect(page.get_by_role("link", name="Relay board API reference")).to_be_hidden()
    expect(configuration).to_contain_text("board_handle=")
    expect(copy).to_be_visible()
