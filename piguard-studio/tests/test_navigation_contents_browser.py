"""Section navigation should complement the primary Studio navigation."""

from test_workbench_browser import playwright

expect = playwright.expect


def test_benchmark_contents_links_to_sections_inside_benchmarks(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    primary = page.get_by_role("navigation", name="Primary")
    contents = page.get_by_role("navigation", name="Benchmark contents")
    expect(primary.get_by_role("link", name="Recorded tests", exact=True)).to_be_visible()
    targets = contents.get_by_role("link").evaluate_all("""links => links.map(link =>
        document.getElementById(link.hash.split("/")[1])?.closest("[data-studio-view]")?.dataset.studioView
    )""")
    assert targets and set(targets) == {"benchmarks"}


def test_guide_topic_deep_link_tracks_location_and_keyboard_history(page, studio_url):
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{studio_url}/#benchmarks")
    guides = page.get_by_role("navigation", name="Primary").get_by_role("link", name="Guides", exact=True)
    guides.press("Enter")
    expect(page).to_have_url(f"{studio_url}/#guides")
    guide_heading = page.get_by_role("heading", level=1, name="Guides", exact=True)
    expect(guide_heading).to_be_focused()
    expect(guides).to_have_attribute("aria-current", "page")

    topics = page.get_by_role("navigation", name="Guide topics")
    getting_started = topics.get_by_role("link", name="Getting started", exact=True)
    hardware = topics.get_by_role("link", name="Hardware & about", exact=True)
    credits = topics.get_by_role("link", name="Credits", exact=True)
    expect(getting_started).to_have_attribute("aria-current", "location")
    expect(topics.locator("[aria-current]")).to_have_count(1)
    page.keyboard.press("Tab")
    expect(getting_started).to_be_focused()
    page.keyboard.press("Enter")
    expect(page).to_have_url(f"{studio_url}/#guides/how-it-works")
    intro = page.get_by_role("article", name="Plan, test and wire your Pi project")
    expect(intro).to_be_focused()
    expect(getting_started).to_have_attribute("aria-current", "location")

    hardware.press("Enter")
    expect(page.get_by_role("heading", level=1, name="Hardware & about")).to_be_focused()
    expect(hardware).to_have_attribute("aria-current", "page")
    expect(guides).to_have_attribute("aria-current", "location")
    expect(topics.locator("[aria-current]")).to_have_count(1)
    credits.press("Enter")
    expect(page.get_by_role("heading", level=1, name="Credits")).to_be_focused()
    expect(credits).to_have_attribute("aria-current", "page")
    expect(topics.locator("[aria-current]")).to_have_count(1)
    page.go_back()
    expect(hardware).to_have_attribute("aria-current", "page")
    page.go_back()
    expect(intro).to_be_focused()
    expect(getting_started).to_have_attribute("aria-current", "location")
    page.go_back()
    expect(guide_heading).to_be_focused()
    expect(getting_started).to_have_attribute("aria-current", "location")


def test_hardware_about_links_to_its_simulator_reference(page, studio_url):
    page.goto(f"{studio_url}/#hardware")
    hardware = page.get_by_role("heading", level=1, name="Hardware & about").locator("xpath=ancestor::section")
    expect(hardware.locator('a[href="#workbench"], a[href="#benchmarks"]')).to_have_count(0)
    hardware.get_by_role("link", name="How the simulator checks and scores these parts", exact=True).click()
    expect(page).to_have_url(f"{studio_url}/#benchmarks/benchmark-architecture")
    expect(page.locator("#benchmark-architecture")).to_be_focused()
