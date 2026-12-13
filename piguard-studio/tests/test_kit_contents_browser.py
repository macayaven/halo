import re

import pytest
from test_workbench_browser import playwright


@pytest.mark.parametrize("width", [375, 1280])
def test_inline_kit_edits_every_catalog_part(page, studio_url, width):
    expect = playwright.expect
    page.set_viewport_size({"width": width, "height": 900})
    with page.expect_response("**/api/studio/catalog") as catalog:
        page.goto(f"{studio_url}/#workbench")
    parts = catalog.value.json()["parts"]
    kit = page.get_by_role("region", name="Parts for this project")
    toggle = kit.locator("#kit-toggle-btn")
    inventory = kit.locator("#kit-inventory")
    count = kit.locator("#kit-preview-count")
    expect(count).to_have_text("14 of 14 selected")
    expect(toggle).to_have_attribute("aria-expanded", "false", timeout=1500)
    expect(toggle).to_have_attribute("aria-controls", "kit-inventory")
    expect(inventory).to_be_hidden()
    expect(kit.get_by_text(re.compile("planner can use any selected part"))).to_be_visible()
    expect(kit.get_by_text(re.compile("Try them all in simulation"))).to_be_visible()
    expect(kit.get_by_text(re.compile("choose the ones you own"))).to_be_visible()

    kit.get_by_text("Parts for this project", exact=True).click()
    expect(toggle).to_have_attribute("aria-expanded", "true")
    checks = inventory.get_by_role("checkbox")
    expect(checks).to_have_count(len(parts))
    for part in parts:
        checkbox = inventory.get_by_role("checkbox", name=part["label"], exact=True)
        expect(checkbox).to_be_checked()
        expect(checkbox).to_have_value(part["id"])
    humidity = inventory.get_by_text("DHT11 Temp/Humidity", exact=True)
    assert humidity.evaluate("""label => {
        const range = document.createRange();
        const start = label.textContent.indexOf('Humidity');
        range.setStart(label.firstChild, start);
        range.setEnd(label.firstChild, start + 'Humidity'.length);
        return range.getClientRects().length === 1;
    }""")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")

    sensor = inventory.get_by_role("checkbox", name="DHT11 Temp/Humidity", exact=True)
    tile = inventory.locator("label").filter(has_text="DHT11 Temp/Humidity")
    selected_background = tile.evaluate("el => getComputedStyle(el).backgroundColor")
    humidity.click()
    expect(sensor).not_to_be_checked()
    expect(count).to_have_text("13 of 14 selected")
    expect(tile).not_to_have_css("background-color", selected_background)
    sensor.focus()
    page.keyboard.press("Space")
    expect(sensor).to_be_checked()
    expect(count).to_have_text("14 of 14 selected")

    inventory.get_by_role("button", name="Basic 4-Part Kit").click()
    expect(count).to_have_text("4 of 14 selected")
    selected = inventory.locator("input:checked").evaluate_all("items => items.map(el => el.value)")
    assert set(selected) == {"button", "led", "buzzer", "lcd1602"}
    toggle.click()
    expect(inventory).to_be_hidden()
    expect(toggle).to_be_focused()
    count.click()
    expect(inventory).to_be_visible()
    expect(checks).to_have_count(len(parts))
    expect(sensor).not_to_be_checked()
    inventory.get_by_role("button", name="Clear hardware").click()
    expect(count).to_have_text("0 of 14 selected")
    expect(inventory.locator("input:checked")).to_have_count(0)
    expect(checks).to_have_count(len(parts))
    expect(sensor).to_be_visible()
    inventory.get_by_role("button", name="Full 14-Part Kit").click()
    expect(count).to_have_text("14 of 14 selected")
    expect(inventory.locator("input:checked")).to_have_count(len(parts))


def test_agent_tools_and_inline_hardware_reach_the_planner_independently(page, studio_url):
    expect = playwright.expect
    page.route("**/api/studio/propose", lambda route: route.fulfill(json={"feasible": []}))
    with page.expect_response("**/api/studio/catalog") as catalog:
        page.goto(f"{studio_url}/#workbench")
    hardware_ids = [part["id"] for part in catalog.value.json()["parts"] if part["id"] != "dht11"]
    kit = page.get_by_role("region", name="Parts for this project")
    guide = page.locator("#kit-agent-guide")
    guide.locator("summary").click()
    agent_tools = guide.get_by_role("checkbox", name="Include assistant controls in my plan", exact=True)
    expect(agent_tools).not_to_be_checked()
    agent_tools.check()
    kit.get_by_role("button", name="Choose parts").click()
    kit.get_by_role("checkbox", name="DHT11 Temp/Humidity").uncheck()
    kit.get_by_role("button", name="Hide parts").click()
    expect(agent_tools).to_be_checked()

    kit.get_by_role("button", name="Choose parts").click()
    lcd_settings = kit.locator("#kit-lcd-options")
    lcd_settings.get_by_text("Project LCD address options", exact=True).click()
    planner_address = lcd_settings.get_by_role("textbox", name="Supported LCD addresses")
    planner_address.fill("0x26")

    page.get_by_role("button", name="Manual wiring").click()
    expect(guide).to_be_hidden()
    expect(kit).to_be_hidden()
    expect(lcd_settings).to_be_hidden()
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    picker = page.locator("#diy-parts-picker")
    picker.locator("summary").press("Enter")
    with page.expect_response("**/api/studio/diy/defaults"):
        picker.get_by_role("button", name="I2C LCD1602 Display", exact=True).click()
    page.get_by_text("Edit pin assignments", exact=True).click()
    lcd = page.locator("#diy-devices-editor").get_by_role("group", name="I2C LCD1602 Display")
    manual_address = lcd.get_by_role("textbox", name="I²C address")
    expect(manual_address).to_have_value("0x27")
    manual_address.fill("0x25")

    page.get_by_role("button", name="AI planner").click()
    expect(guide).to_be_visible()
    expect(agent_tools).to_be_visible()
    expect(agent_tools).to_be_checked()
    expect(kit.get_by_text("13 of 14 selected")).to_be_visible()
    expect(planner_address).to_be_visible()
    expect(planner_address).to_have_value("0x26")
    expect(kit.get_by_role("checkbox", name="DHT11 Temp/Humidity")).not_to_be_checked()
    expect(kit.get_by_role("checkbox", name="Status LED", exact=True)).to_be_checked()
    kit.get_by_role("button", name="Hide parts").click()
    page.get_by_role("button", name="Manual wiring").click()
    expect(manual_address).to_have_value("0x25")
    page.get_by_role("button", name="AI planner").click()
    for enabled in (True, False):
        agent_tools.set_checked(enabled)
        expect(kit.get_by_text("13 of 14 selected")).to_be_visible()
        page.locator("#propose-input").fill("Build a greenhouse with tools for an AI agent")
        with page.expect_request("**/api/studio/propose") as request:
            page.get_by_role("button", name="Send", exact=True).click()
        assert request.value.post_data_json["include_mcp"] is enabled
        assert request.value.post_data_json["available_parts"] == hardware_ids
        assert request.value.post_data_json["lcd_address_options"] == [0x26]


@pytest.mark.parametrize(("width", "theme"), [(320, "light"), (375, "dark"), (1280, "light")])
def test_assistant_setting_starts_collapsed_and_shows_changes(page, studio_url, width, theme):
    expect = playwright.expect
    page.set_viewport_size({"width": width, "height": 900})
    page.emulate_media(color_scheme=theme)
    page.goto(f"{studio_url}/#workbench")
    settings = page.get_by_role("complementary", name="Project settings")
    guide = settings.locator("#kit-agent-guide")
    summary = guide.locator("summary")
    state = summary.locator("#mcp-preview-state")
    checkbox = guide.locator("#mcp-enable-toggle")
    expect(summary).to_contain_text("Let an AI assistant use your finished project")
    expect(state).to_have_text("Off")
    expect(state).to_be_visible()
    expect(checkbox).to_be_hidden()
    expect(checkbox).not_to_be_checked()

    actions = []
    page.on("request", lambda request: actions.append(request.url) if request.method == "POST" else None)
    summary.press("Enter")
    expect(checkbox).to_be_visible()
    expect(checkbox).to_have_accessible_name("Include assistant controls in my plan")
    expect(checkbox).to_have_accessible_description(re.compile("read sensors.*display.*ask.*motor"))
    expect(guide.get_by_text(re.compile(r"Model Context Protocol \(MCP\).*standard.*call.*tools"))).to_be_visible()
    examples = guide.get_by_role("listitem")
    expect(examples.filter(has_text=re.compile("Greenhouse.*temperature.*humidity.*vent"))).to_be_visible()
    expect(examples.filter(has_text=re.compile("Desk scanner.*nearest object.*LCD.*swivel"))).to_be_visible()
    expect(
        guide.get_by_text(re.compile("Agent tools and simulator.*Safety simulation.*simulated board"))
    ).to_be_visible()
    expect(
        guide.get_by_text(re.compile("Guided wiring.*passing simulation.*Live Raspberry Pi.*connections"))
    ).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    checkbox.press("Space")
    expect(checkbox).to_be_checked()
    expect(state).to_have_text("On")
    summary.press("Space")
    expect(checkbox).to_be_hidden()
    expect(state).to_be_visible()
    expect(state).to_have_text("On")
    assert actions == []


def test_collapsed_assistant_setting_reflects_bubbling_change(page, studio_url):
    expect = playwright.expect
    page.goto(f"{studio_url}/#workbench")
    guide = page.locator("#kit-agent-guide")
    checkbox = guide.locator("#mcp-enable-toggle")
    state = guide.locator("#mcp-preview-state")
    expect(state).to_have_text("Off")
    checkbox.evaluate("""input => {
        input.checked = true;
        input.dispatchEvent(new Event('change', { bubbles: true }));
    }""")
    expect(state).to_have_text("On")
    expect(state).to_be_visible()
    expect(checkbox).to_be_hidden()


@pytest.mark.parametrize(
    ("width", "theme", "example", "example_parts"),
    [
        (320, "dark", "Greenhouse fan", ("DHT11 Temp/Humidity", "Status LED", "5V Relay Switch")),
        (390, "light", "Motion sensor station", ("PIR Motion Sensor", "SG90 Servo Motor", "Active Buzzer")),
        (1440, "dark", "Motion sensor station", ("PIR Motion Sensor", "SG90 Servo Motor", "Active Buzzer")),
    ],
)
def test_manual_clear_empties_the_five_part_example_and_keeps_planner_inventory(
    page, studio_url, width, theme, example, example_parts
):
    expect = playwright.expect
    page.set_viewport_size({"width": width, "height": 900})
    page.emulate_media(color_scheme=theme)
    page.goto(f"{studio_url}/#workbench")
    kit = page.get_by_role("region", name="Parts for this project")
    kit.get_by_role("button", name="Choose parts").click(timeout=1500)
    kit.get_by_role("button", name="Basic 4-Part Kit").click()
    expect(kit.get_by_text("4 of 14 selected")).to_be_visible()

    page.get_by_role("button", name="Manual wiring").click()
    expect(page.get_by_role("complementary", name="Project settings")).to_be_hidden()
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    with page.expect_response("**/api/studio/diy/defaults"):
        page.get_by_role("button", name=example, exact=True).click()
    title = page.locator("#diy-draft-title")
    expect(title).to_have_text(example)
    expect(page.locator("#diy-draft-count")).to_have_text("5 parts")

    picker = page.locator("#diy-parts-picker")
    expect(picker.locator("summary")).to_contain_text("Parts in this build")
    picker.locator("summary").press("Enter")
    options = picker.get_by_role("group", name="Parts in this build")
    selected = options.get_by_role("button", pressed=True)
    expect(selected).to_have_count(5)
    for name in ("E-Stop Pushbutton", "I2C LCD1602 Display", *example_parts):
        expect(options.get_by_role("button", name=name, exact=True)).to_have_attribute("aria-pressed", "true")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    shell = page.locator("#wf-pane-1").bounding_box()
    planner = page.locator(".planner-card").bounding_box()
    assert abs(shell["width"] - planner["width"]) <= 1

    pins = page.locator("#diy-pin-editor")
    pins.locator("summary").press("Enter")
    expect(pins.get_by_role("button")).to_have_count(0)
    values = pins.get_by_role("spinbutton")
    values.nth(0).fill(values.nth(1).input_value())
    check = page.get_by_role("button", name="Check wiring and simulate")
    with page.expect_response("**/api/studio/diy/validate"):
        check.click()
    feedback = page.locator("#diy-validation-feedback")
    expect(feedback).to_contain_text("Fix these connections before simulating")

    clear = picker.get_by_role("button", name="Clear parts", exact=True)
    clear.press("Enter")
    expect(clear).to_be_focused()
    expect(title).to_have_text("Wiring draft")
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    expect(selected).to_have_count(0)
    expect(pins).to_be_hidden()
    expect(pins.get_by_role("spinbutton", include_hidden=True)).to_have_count(0)
    expect(check).to_be_disabled()
    expect(feedback).to_be_hidden()

    page.get_by_role("button", name="AI planner", exact=True).click()
    expect(kit.get_by_text("4 of 14 selected")).to_be_visible()
    expect(kit.get_by_role("checkbox", name="Status LED", exact=True)).to_be_checked()
    expect(kit.get_by_role("checkbox", name="DHT11 Temp/Humidity")).not_to_be_checked()
    page.get_by_role("button", name="Manual wiring", exact=True).click()
    expect(title).to_have_text("Wiring draft")
    expect(page.locator("#diy-draft-count")).to_have_text("0 parts")
    expect(selected).to_have_count(0)
    expect(check).to_be_disabled()


def test_manual_bulk_and_keyboard_controls_change_the_same_parts(page, studio_url):
    expect = playwright.expect
    page.goto(f"{studio_url}/#workbench")
    expect(page.get_by_text("14 of 14 selected")).to_be_visible()
    page.get_by_role("button", name="Manual wiring").click()
    picker = page.locator("#diy-parts-picker")
    expect(picker.locator("summary")).to_contain_text("Parts in this build")
    picker.locator("summary").press("Space")
    options = picker.get_by_role("group", name="Parts in this build")
    pressed = options.get_by_role("button", pressed=True)
    count = page.locator("#diy-draft-count")

    with page.expect_response("**/api/studio/diy/defaults"):
        picker.get_by_role("button", name="Select all parts", exact=True).press("Enter")
    expect(count).to_have_text("14 parts")
    expect(pressed).to_have_count(14)
    expect(options.get_by_role("button", name="DHT11 Temp/Humidity").locator("img, svg")).to_be_visible()
    picker.get_by_role("button", name="Basic 4-part kit", exact=True).press("Space")
    expect(count).to_have_text("4 parts")
    expect(pressed).to_have_count(4)
    for name in ("E-Stop Pushbutton", "Status LED", "Active Buzzer", "I2C LCD1602 Display"):
        expect(pressed.and_(options.get_by_role("button", name=name, exact=True))).to_be_visible()
    led = options.get_by_role("button", name="Status LED", exact=True)
    led.press("Space")
    expect(led).to_be_focused()
    expect(led).to_have_attribute("aria-pressed", "false")
    expect(count).to_have_text("3 parts")
