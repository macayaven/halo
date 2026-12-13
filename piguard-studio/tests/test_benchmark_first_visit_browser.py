"""First-visit evidence, provenance, and narrow-screen benchmark regressions."""

import re

import pytest
from test_workbench_browser import playwright

expect = playwright.expect


@pytest.mark.parametrize("width", [320, 1440])
def test_benchmarks_explain_the_workflow_before_showing_scores(page, studio_url, width):
    page.set_viewport_size({"width": width, "height": 850})
    page.goto(f"{studio_url}/#benchmarks")

    workflow = page.get_by_role("region", name="From request to tested program", exact=True)
    expect(workflow.get_by_role("heading", level=2)).to_be_in_viewport(ratio=1, timeout=2500)
    steps = workflow.get_by_role("list").get_by_role("listitem")
    headings = steps.get_by_role("heading", level=3)
    expect(headings).to_have_text(["PiGuard Architect", "PiGuard Controller"])
    for step, terms in ((steps.nth(0), ("wiring",)), (steps.nth(1), ("wiring", "Python", "simulation"))):
        expect(step).to_be_visible()
        for term in terms:
            expect(step).to_contain_text(re.compile(rf"\b{term}\b", re.I))
    rationale = workflow.get_by_text(re.compile(r"\bwiring\b.*\brevers\w*\b.*(?:too soon|too early|timing)", re.I))
    expect(rationale).to_be_visible()

    overview = page.get_by_role("region", name="Results at a glance", exact=True)
    cards = overview.get_by_role("article")
    expect(cards.get_by_role("heading", level=3)).to_have_text(
        [re.compile(r"^Architect\b"), re.compile(r"^Controller\b")]
    )
    architect_box = cards.nth(0).bounding_box()
    controller_box = cards.nth(1).bounding_box()
    assert architect_box is not None and controller_box is not None
    assert (architect_box["y"], architect_box["x"]) < (controller_box["y"], controller_box["x"])
    expect(overview.get_by_role("figure", name="Controller solves on held-out tasks")).to_be_visible(timeout=2500)
    assert workflow.evaluate(
        """(intro, resultsId) => {
            const results = document.getElementById(resultsId);
            return Boolean(intro.compareDocumentPosition(results) & Node.DOCUMENT_POSITION_FOLLOWING) &&
                intro.getBoundingClientRect().bottom <= results.getBoundingClientRect().top;
        }""",
        overview.get_attribute("id"),
    )
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


@pytest.mark.parametrize(
    ("role", "destination", "score"),
    [
        ("Architect", "benchmark-architect", "288/300"),
        ("Controller", "benchmark-qualified-tables", "123/144"),
    ],
)
def test_benchmark_score_card_links_to_its_held_out_results(page, studio_url, role, destination, score):
    page.goto(f"{studio_url}/#benchmarks")
    overview = page.get_by_role("region", name="Results at a glance", exact=True)
    card = overview.get_by_role("article", name=re.compile(rf"^{role}\b"))
    expect(card).to_contain_text(score, timeout=2500)
    card.get_by_role("link", name=re.compile(rf"{role}.*results", re.I)).click(timeout=2500)

    expect(page).to_have_url(f"{studio_url}/#benchmarks/{destination}")
    results = page.locator(f"#{destination}")
    expect(results).to_be_focused()
    expect(results.get_by_role("region", name="Held-out results", exact=True)).to_contain_text(score)


def test_benchmark_workflow_remains_visible_when_results_cannot_load(page, studio_url):
    page.route("**/api/benchmarks", lambda route: route.abort())
    page.goto(f"{studio_url}/#benchmarks")

    expect(page.get_by_role("button", name="Retry benchmarks")).to_be_visible(timeout=5000)
    workflow = page.get_by_role("region", name="From request to tested program", exact=True)
    for role in ("Architect", "Controller"):
        expect(workflow.get_by_role("heading", level=3, name=f"PiGuard {role}")).to_be_visible(timeout=2500)


def test_benchmarks_name_models_by_role_and_keep_exact_checkpoint_versions_in_methods(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    overview = page.locator("#benchmark-overview")
    chart = overview.get_by_role("figure", name="Controller solves on held-out tasks")
    expect(chart).to_contain_text("PiGuard Controller")
    expect(chart).to_contain_text("Original GPT-OSS-20B")
    expect(chart.locator("figcaption")).to_have_text("Held-out control tasks · 48 tasks × 3 runs")
    expect(overview.locator("#specialist-architect-score")).to_contain_text("PiGuard Architect")

    nav = page.get_by_role("navigation", name="Benchmark contents")
    nav.get_by_role("link", name="Compare the models", exact=True).click()
    comparisons = page.get_by_role("region", name="Model comparisons", exact=True)
    expect(comparisons).to_be_focused()
    comparisons.get_by_text("How often did the code solve the task?", exact=True).click()
    table = comparisons.get_by_role("table", name=re.compile("Control task results"))
    expect(table.get_by_role("rowheader")).to_have_text(
        [
            "Original GPT-OSS-20B",
            "PiGuard Controller",
            "GPT-OSS-120B reference",
            "Earlier Controller · Clean v2.0 (w85)",
            "Controller trial · Stage 3B (w85, rejected)",
            "Controller v3.1 (w90, rejected)",
        ]
    )

    scope = page.locator("#research-measurement-scope")
    scope.get_by_text("How to read these results", exact=True).click()
    revisions = scope.locator("#research-reviewed-revisions")
    expect(revisions).to_contain_text("PiGuard Controller (Clean v2.1)")
    expect(revisions).to_contain_text("41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7")
    expect(revisions).to_contain_text("PiGuard Architect (Clean v2)")
    expect(revisions).to_contain_text("45055d389f63b728aa80cd2da724f4e97c916346")


def test_overview_compares_matched_recorded_solves_on_one_scale(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    overview = page.locator("#benchmark-overview")
    chart = overview.get_by_role("figure", name="Controller solves on held-out tasks")
    expect(chart).to_be_visible(timeout=2500)
    expect(chart).to_contain_text("PiGuard Controller")
    expect(chart).to_contain_text("Original GPT-OSS-20B")
    expect(chart).to_contain_text("123/144")
    expect(chart).to_contain_text("13/144")
    expect(chart).to_contain_text("48 tasks × 3 runs")
    design = overview.locator("#specialist-architect-score")
    expect(design).to_have_text(re.compile(r"PiGuard Architect.*288/300.*Original GPT-OSS-20B.*52/300", re.DOTALL))
    expect(overview.locator("#specialist-architect-scope")).to_contain_text("56/60 requests")
    expect(overview.locator("#specialist-architect-scope")).to_contain_text("30/30 hazardous")
    expect(overview.locator("#specialist-architect-scope")).to_contain_text("26/30 infeasible")
    fills = chart.locator(".compare-fill").evaluate_all("""bars => bars.map(bar =>
        [bar.offsetWidth, bar.parentElement.clientWidth])""")
    assert len(fills) == 2
    assert fills[0][1] == fills[1][1]
    assert fills[0][0] / fills[0][1] == pytest.approx(123 / 144, abs=0.01)
    assert fills[1][0] / fills[1][1] == pytest.approx(13 / 144, abs=0.01)


def test_archived_checkpoint_metadata_keeps_its_original_name(page, studio_url):
    payload = page.request.get(f"{studio_url}/api/benchmarks").json()
    payload["champion"] = "example-org/controller-v10"
    payload["reviewed_claims"]["weights"]["controller"] = "f" * 40
    page.route("**/api/benchmarks", lambda route: route.fulfill(json=payload))
    page.goto(f"{studio_url}/#benchmarks")
    page.get_by_text("How to read these results", exact=True).click()
    revisions = page.locator("#research-reviewed-revisions")
    expect(revisions).to_contain_text("example-org/controller-v10")
    expect(revisions).to_contain_text("f" * 40)
    expect(revisions).not_to_contain_text("PiGuard Controller (Clean v2.1)")


@pytest.mark.parametrize("historical", [True, False])
def test_overview_withholds_comparison_without_matched_counts(page, studio_url, historical):
    payload = page.request.get(f"{studio_url}/api/benchmarks").json()
    if historical:
        for key in ("blind_challenge", "fresh_challenge", "architect", "reviewed_claims"):
            payload.pop(key, None)
    else:
        payload["blind_challenge"]["Stock 20B"]["forensics"]["N"] = 72
    page.route("**/api/benchmarks", lambda route: route.fulfill(json=payload))
    page.goto(f"{studio_url}/#benchmarks")
    overview = page.locator("#benchmark-overview")
    expect(overview.get_by_text("Comparable solve counts are unavailable for this benchmark snapshot.")).to_be_visible(
        timeout=2500
    )
    expect(overview.get_by_role("figure", name="Controller solves on held-out tasks")).to_be_hidden()
    expect(overview).not_to_contain_text("123/144")
    if historical:
        expect(overview.locator("#specialist-architect-score")).to_be_hidden()
        expect(overview.locator("#specialist-architect-scope")).to_have_text(
            "Design counts are unavailable for this benchmark snapshot."
        )


def test_results_link_to_hub_cards_pinned_evidence_and_recipes(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    sources = page.locator("#benchmark-overview").get_by_role("complementary", name="Evidence and recipes")
    expect(sources).to_be_visible(timeout=2500)
    for label, href in (
        (
            "Architect model card",
            "https://huggingface.co/macayaven/piguard-architect-clean-v2",
        ),
        (
            "Controller model card",
            "https://huggingface.co/macayaven/piguard-controller-clean-v2",
        ),
        ("Evaluation dataset card", "https://huggingface.co/datasets/macayaven/piguard-clean-v2-eval"),
        (
            "Pinned held-out task files",
            "https://huggingface.co/datasets/macayaven/piguard-clean-v2-eval/tree/434eeac48ad541fbc998687c493971a58df4d87a",
        ),
        ("Recorded results (JSON)", "/api/benchmarks"),
    ):
        expect(sources.get_by_role("link", name=label, exact=True)).to_have_attribute("href", href)
    expect(sources).to_contain_text("pinned Hugging Face Hub revisions")

    for model, command, checkpoint in (
        (
            "Architect",
            "piguard.cli.train_architect_champion piguard/configs/architect_clean_v2.yaml",
            "https://huggingface.co/macayaven/piguard-architect-clean-v2/tree/45055d389f63b728aa80cd2da724f4e97c916346",
        ),
        (
            "Controller",
            "piguard.cli.train_controller_champion piguard/configs/controller_clean_v2.yaml",
            "https://huggingface.co/macayaven/piguard-controller-clean-v2/tree/41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7",
        ),
    ):
        sources.get_by_role("link", name=f"{model} recipe", exact=True).click()
        recipe = page.get_by_role("region", name=f"{model} recipe", exact=True)
        expect(recipe).to_be_focused()
        expect(recipe).to_contain_text(re.compile(re.escape(command)))
        expect(recipe.get_by_role("link", name=f"pinned {model} checkpoint")).to_have_attribute("href", checkpoint)
        page.goto(f"{studio_url}/#benchmarks")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_source_links_use_the_same_theme_color_as_adjacent_evidence_links(page, studio_url, theme):
    page.emulate_media(color_scheme=theme)
    page.goto(f"{studio_url}/#benchmarks")
    model = page.get_by_role("link", name="Architect model card")
    nearby = page.get_by_role("link", name="Architect results and refusals")
    assert model.evaluate("link => getComputedStyle(link).color") == nearby.evaluate(
        "link => getComputedStyle(link).color"
    )
    assert model.evaluate("link => getComputedStyle(link).textDecorationLine") == "underline"


def test_current_results_tables_show_priority_metrics_on_a_small_phone(page, studio_url):
    page.set_viewport_size({"width": 320, "height": 800})
    page.goto(f"{studio_url}/#benchmarks/benchmark-clean-v2")
    section = page.locator("#benchmark-clean-v2")
    expect(section.locator("#clean-v2-summary")).to_contain_text("202/300")
    for question, model, table_name, metric, columns in (
        (
            "How often did the code solve the task?",
            "PiGuard Controller",
            re.compile("Control task results"),
            "First set solved: 85.42%",
            5,
        ),
        (
            "Which designs passed the wiring checks?",
            "PiGuard Architect",
            re.compile("Wiring design and refusal results"),
            "Verified designs: 96.00%",
            6,
        ),
        (
            "How often did the handoff work?",
            "PiGuard Architect → PiGuard Controller",
            re.compile("End-to-end handoff"),
            "End-to-end solved: 67.33%",
            6,
        ),
        (
            "How fast did the models respond?",
            "PiGuard Architect",
            re.compile("H200 throughput"),
            "One request, decode: 323.18 tok/s",
            5,
        ),
    ):
        table = section.get_by_role("table", name=table_name)
        expect(table).to_be_hidden()
        section.get_by_text(question, exact=True).click()
        row = table.get_by_role("row").filter(has=page.get_by_role("rowheader", name=model, exact=True))
        expect(row.get_by_role("cell", name=metric, exact=False)).to_be_visible(timeout=2500)
        expect(row.get_by_role("cell")).to_have_count(columns)
        assert table.evaluate("element => element.parentElement.scrollWidth <= element.parentElement.clientWidth + 1")
        assert row.evaluate("""element => [...element.cells].every(cell =>
            cell.scrollWidth <= cell.clientWidth + 1)""")
    assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")
