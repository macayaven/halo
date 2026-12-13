"""Chromium navigation and reflow for Studio's two-specialist workflow."""

import re

import pytest
from test_workbench_browser import playwright

expect = playwright.expect


STORY_ROUTES = [
    ("Guides", "how-it-works"),
]


def test_local_build_record_matches_the_result_shown_in_research(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    assert page.locator("#benchmark-story").count() == 0
    assert page.locator("#benchmark-contracts").count() == 0
    summary = page.get_by_text("Recorded cloud qualification (HF ZeroGPU + Docker)", exact=True)
    expect(summary).to_be_visible(timeout=2500)
    summary.click()
    detail = page.locator("#benchmark-local-run")
    link = detail.get_by_role("link", name="Inspect the qualification receipt (JSON)")
    response = page.request.get(studio_url + link.get_attribute("href"))
    assert response.ok
    run = response.json()
    assert run["status"] == "passed"
    assert run["architect"]["provider"] == "architect_zerogpu"
    assert run["controller"]["provider"] == "controller_zerogpu"
    assert run["architect"]["configured_model"] != run["controller"]["configured_model"]
    assert run["studio_proof"]["safety"] == "passed" and run["independent_motion_replay"] == "passed"
    expect(detail).to_contain_text(f"{run['architect_native_verifier_calls']} native verifier call")
    expect(detail).to_contain_text("5/5 checks")
    assert run["architect"]["weight_format"] is None and run["controller"]["weight_format"] is None
    expect(detail).to_contain_text("did not report their serving precision")


GUIDE_STEP_TERMS = [
    [r"Architect", r"kit|parts", r"goal|idea|what you want to build|project brief"],
    [r"wiring|pinout", r"verif|check|validat|approv"],
    [r"Controller", r"Python|program"],
    [r"simulat|before.*wire", r"fault|test|check"],
]

BENCHMARK_STEP_TERMS = [
    [r"Model #2", r"Architect", r"trained|tuned", r"kit", r"goal|idea|project brief"],
    [r"pinout", r"verif|check|validat"],
    [r"Model #1", r"Controller", r"trained|tuned", r"Python"],
    [r"simulat", r"fault"],
]


def open_story(page, studio_url, nav_name, anchor):
    page.goto(studio_url)
    page.get_by_role("navigation", name="Primary").get_by_role("link", name=nav_name).click()
    if nav_name == "Benchmarks":
        page.get_by_role("navigation", name="Benchmark contents").get_by_role("link", name="Story", exact=True).click()
    return page.locator(f"#{anchor}")


@pytest.mark.parametrize(("nav_name", "anchor"), STORY_ROUTES)
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_studio_explains_the_two_specialist_handoff_on_mobile(page, studio_url, nav_name, anchor, theme):
    page.set_viewport_size({"width": 320, "height": 800})
    page.emulate_media(color_scheme=theme)
    section = open_story(page, studio_url, nav_name, anchor)
    expect(page.get_by_role("button", name="Dark theme")).to_have_attribute(
        "aria-pressed", str(theme == "dark").lower()
    )
    steps = section.locator("[data-workflow-step]")
    order = steps.evaluate_all("elements => elements.map(step => step.dataset.workflowStep)")
    assert order == ["architect", "pinout", "controller", "verification"]

    required_terms = GUIDE_STEP_TERMS if nav_name == "Guides" else BENCHMARK_STEP_TERMS
    for step, terms in zip(steps.all(), required_terms, strict=True):
        expect(step).to_be_visible()
        for term in terms:
            expect(step).to_contain_text(re.compile(term, re.IGNORECASE))
        assert step.evaluate("element => element.scrollWidth <= element.clientWidth + 1")

    expect(section).to_contain_text(re.compile(r"manual wiring", re.IGNORECASE))
    assert section.evaluate("element => element.scrollWidth <= element.clientWidth + 1")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


@pytest.mark.parametrize(("nav_name", "anchor"), STORY_ROUTES)
def test_each_specialist_story_link_opens_its_benchmark_evidence(page, studio_url, nav_name, anchor):
    section = open_story(page, studio_url, nav_name, anchor)
    story_url = page.url

    section.locator("a[href='#benchmarks/benchmark-architect']").first.click()
    expect(page).to_have_url(f"{studio_url}/#benchmarks/benchmark-architect")
    architect = page.locator("#benchmark-architect")
    expect(architect).to_be_focused()
    expect(architect.get_by_role("heading", name="PiGuard Architect results")).to_be_in_viewport()
    expect(architect.locator("#architect-protocol")).to_contain_text("360 episodes per model")
    expect(architect.locator("#architect-scorecard")).to_contain_text("288/300")

    page.go_back()
    expect(page).to_have_url(story_url)
    section.locator("a[href='#benchmarks/benchmark-blind-results']").first.click()
    expect(page).to_have_url(f"{studio_url}/#benchmarks/benchmark-blind-results")
    blind = page.get_by_role("region", name=re.compile(r"Blind 4049.*144 episodes"))
    expect(blind).to_be_focused()
    expect(blind).to_be_in_viewport()
    controller = blind.get_by_role("row").filter(
        has=page.get_by_role("rowheader", name="PiGuard Controller", exact=True)
    )
    expect(controller.get_by_role("cell")).to_have_text(["0.9096", "85.42%", "0.9190", "92.36%", "0/144"])


def test_architect_evidence_loading_preserves_focus_if_the_reader_moves_it(page, studio_url):
    pending = []

    def hold(route):
        pending.append(route)
        page.evaluate("window.benchmarkResponseHeld = true")

    page.route("**/api/benchmarks", hold, times=1)
    guides = open_story(page, studio_url, "Guides", "how-it-works")
    guides.locator("a[href='#benchmarks/benchmark-architect']").click()
    page.wait_for_function("window.benchmarkResponseHeld")
    expect(page.get_by_role("heading", level=1, name="Benchmarks")).to_be_focused()

    theme_control = page.get_by_role("button", name="Dark theme")
    scroll_before = page.evaluate("window.scrollY")
    # Move focus without scrolling or firing the input events that also cancel realignment.
    theme_control.evaluate("button => button.focus({ preventScroll: true })")
    expect(theme_control).to_be_focused()
    assert page.evaluate("window.scrollY") == scroll_before

    pending[0].continue_()
    expect(page.locator("#architect-scorecard")).to_contain_text("288/300")
    expect(theme_control).to_be_focused()
    expect(page).to_have_url(f"{studio_url}/#benchmarks/benchmark-architect")


def test_benchmarks_link_to_white_circle_contribution_for_both_roles(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    contents = page.get_by_role("navigation", name="Benchmark contents")
    link = contents.locator("a[href='#benchmarks/benchmark-white-circle']")
    assert link.count() == 1
    link.click()

    expect(page).to_have_url(f"{studio_url}/#benchmarks/benchmark-white-circle")
    contribution = page.locator("#benchmark-white-circle")
    expect(contribution.get_by_role("heading", name=re.compile("White Circle")).first).to_be_in_viewport()
    expect(contribution).to_contain_text(re.compile(r"Architect.*50/50.*0/50", re.S))
    expect(contribution).to_contain_text(re.compile(r"Controller.*39/64.*14/16.*14%", re.S))

    contribution.locator("a[href='#benchmarks/benchmark-architect-method']").click()
    expect(page).to_have_url(f"{studio_url}/#benchmarks/benchmark-architect-method")
    method = page.locator("#benchmark-architect-method")
    expect(method).to_be_focused()
    training = method.get_by_role("table", name=re.compile("Architect Clean v2 WARP selection", re.IGNORECASE))
    expect(training).to_be_visible()
    expect(training.get_by_role("row", name=re.compile(r"WARP \(a90\) \[Champion\]"))).to_contain_text("288/300")

    # Reload must reopen both the method itself and its parent reference disclosure.
    page.reload()
    expect(training).to_be_visible()
    page.go_back()
    expect(contribution).to_be_focused()
    contribution.locator("a[href='#benchmarks/benchmark-controller-policy']").click()
    expect(page).to_have_url(f"{studio_url}/#benchmarks/benchmark-controller-policy")
    policy = page.locator("#benchmark-controller-policy")
    expect(policy).to_be_focused()
    expect(
        policy.get_by_role("heading", name="Controller policy calibration and non-inverting rewards")
    ).to_be_in_viewport()


def test_benchmark_landing_exposes_both_held_out_results_early_on_a_phone(page, studio_url):
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{studio_url}/#benchmarks")
    overview = page.locator("#benchmark-overview")
    design = overview.locator("#specialist-architect-score")
    control = overview.locator("#specialist-controller-score")
    expect(design).to_have_text(re.compile(r"PiGuard Architect.*288/300.*Original GPT-OSS-20B.*52/300", re.DOTALL))
    expect(control).to_have_text(re.compile(r"123/144.+13/144"))

    for score in [design, control]:
        expect(score).to_be_visible()
        assert score.evaluate("element => element.getBoundingClientRect().bottom + scrollY <= 2 * innerHeight")


def test_benchmark_shortcuts_fit_on_a_phone_without_horizontal_scrolling(page, studio_url):
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{studio_url}/#benchmarks")
    contents = page.get_by_role("navigation", name="Benchmark contents")
    for label in ["Results at a glance", "White Circle", "Methods & architecture"]:
        expect(contents.get_by_role("link", name=label, exact=True)).to_be_visible()
    assert contents.evaluate("element => element.scrollWidth <= element.clientWidth + 1")


def test_benchmark_overview_opens_the_recorded_conveyor_fault_comparison(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    replay = "#replay?task=blind_seismic_009&scenario=blind1_hidden_double_quake"
    proof = page.locator(f"#benchmark-overview a[href='{replay}']")
    assert proof.count() == 1
    proof.click()

    expect(page).to_have_url(f"{studio_url}/{replay}")
    expect(page.get_by_role("combobox", name="Recorded scenario")).to_have_value("blind1_hidden_double_quake")
    baseline = page.get_by_role("region", name="Original GPT-OSS-20B")
    champion = page.get_by_role("region", name="PiGuard Controller")
    expect(baseline).to_contain_text("Safety verdict 1 critical violation")
    expect(champion).to_contain_text("Safety verdict No violations recorded")


def test_controller_training_deep_link_reveals_its_technical_details(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    training = page.locator("#benchmark-training")
    assert not training.is_visible()

    deep_link = f"{studio_url}/#benchmarks/benchmark-training"
    page.goto(deep_link)
    expect(page).to_have_url(deep_link)
    expect(training).to_be_focused()
    heading = training.get_by_role("heading", name="Controller Clean v2.1 pipeline", exact=False)
    expect(heading).to_be_in_viewport()

    page.reload()
    expect(page).to_have_url(deep_link)
    expect(heading).to_be_in_viewport()
    expect(training).to_contain_text("White Circle")
