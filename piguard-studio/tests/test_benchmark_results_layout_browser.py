"""Chromium reflow and table semantics for the qualified benchmark results."""

import pytest
from test_workbench_browser import playwright

expect = playwright.expect


@pytest.mark.parametrize(
    ("width", "zoom", "stacked"),
    [
        (320, 1, True),
        (700, 1, True),
        (751, 1.25, True),
        (751, 1, False),
        (1280, 1, False),
    ],
)
def test_qualified_benchmark_labels_and_table_headers_stay_readable(page, studio_url, width, zoom, stacked):
    page.set_viewport_size({"width": width, "height": 900})
    with page.expect_response("**/api/benchmarks") as response:
        page.goto(f"{studio_url}/#benchmarks/benchmark-qualified-tables")
    published = response.value.json()
    if zoom != 1:
        page.evaluate("zoom => { document.documentElement.style.zoom = zoom; }", zoom)

    for result, title_prefix, runs in (
        ("blind", "First held-out set (Blind 4049", published["blind_challenge"]),
        ("fresh", "Second held-out set (Fresh 4050", published["fresh_challenge"]),
    ):
        model = "Original GPT-OSS-20B"
        run = runs["Stock 20B"]
        label = f"{title_prefix}, {run['forensics']['N']} episodes per model)"
        objective = f"{run['metrics']['objective']:.4f}"
        region = page.get_by_role("region", name=label, exact=True)
        expect(region).to_be_visible(timeout=5000)
        title = page.locator(f"#benchmark-{result}-caption")
        fragments = title.evaluate("""element => {
            const range = document.createRange();
            range.selectNodeContents(element);
            return [...range.getClientRects()].filter(rect => rect.width > 0).length;
        }""")
        assert 1 <= fragments <= 3

        table = region.get_by_role("table", name=label, exact=True)
        headers = table.get_by_role("columnheader")
        row = table.get_by_role("row").filter(has=page.get_by_role("rowheader", name=model, exact=True))
        expect(row.get_by_role("rowheader", name=model)).to_have_attribute("scope", "row")
        values = row.get_by_role("cell")
        expect(values).to_have_count(5)
        expect(values.first).to_have_text(objective)
        if stacked:
            expect(values.first).to_have_accessible_name(f"Objective: {objective}")
            assert region.evaluate("element => element.scrollWidth === element.clientWidth")
        else:
            expect(headers).to_have_text(
                [
                    "Model",
                    "Objective",
                    "Solved",
                    "Safety score",
                    "Crash-safe",
                    "Final critical",
                ]
            )
            expect(headers.nth(1)).to_have_attribute("scope", "col")

    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def hold_benchmark_response(page, studio_url, anchor):
    payload = page.request.get(f"{studio_url}/api/benchmarks").json()
    requests = []

    def hold(route):
        requests.append(route)
        page.evaluate("window.benchmarkResponseHeld = true")

    page.route("**/api/benchmarks", hold, times=1)
    page.set_viewport_size({"width": 751, "height": 850})
    page.add_init_script("""document.addEventListener("DOMContentLoaded", () => {
        document.documentElement.style.zoom = "125%";
    }, { once: true });""")
    page.goto(f"{studio_url}/#benchmarks" + (f"/{anchor}" if anchor else ""))
    page.wait_for_function("window.benchmarkResponseHeld")
    return lambda status=200: requests[0].fulfill(json=payload, status=status)


def wait_for_benchmark_evidence(page):
    expect(page.locator("#specialist-controller-score")).not_to_have_attribute("hidden", "", timeout=5000)


@pytest.mark.parametrize("width", [320, 1440])
def test_model_methods_share_a_reading_order_and_preserve_distinct_evidence(page, studio_url, width):
    page.set_viewport_size({"width": width, "height": 850})
    page.goto(f"{studio_url}/#benchmarks")
    wait_for_benchmark_evidence(page)
    for role, section_id, result, task, paired, training in (
        ("Architect", "benchmark-architect", "288/300", "Minimal build", "90.25%", "64.38 minutes"),
        ("Controller", "benchmark-qualified-tables", "123/144", "Badge dispenser", "91.54%", "89.33 min"),
    ):
        page.get_by_text(f"{role} results and training", exact=True).click()
        methods = page.locator(f"#{section_id}")
        expect(methods.locator(":scope > section > h3")).to_have_text(
            [
                "Held-out results",
                "Task breakdown",
                "General capability",
                "Training and selection",
                "Evidence and reproduction",
            ],
            timeout=1800,
        )
        expect(methods.get_by_role("region", name="Held-out results", exact=True)).to_contain_text(result)
        expect(methods.get_by_role("region", name="Task breakdown", exact=True)).to_contain_text(task)
        expect(methods.get_by_role("region", name="General capability", exact=True)).to_contain_text(paired)
        selection = methods.get_by_role("region", name="Training and selection", exact=True)
        expect(selection.get_by_text(training, exact=False).first).to_be_hidden()
        selection.get_by_text("Checkpoint training and selection", exact=True).click()
        expect(selection.get_by_text(training, exact=False).first).to_be_visible()
        for label, suffix in (("SFT dataset", "sft"), ("Offline GRPO dataset", "grpo")):
            expect(selection.get_by_role("link", name=label, exact=True)).to_have_attribute(
                "href", f"https://huggingface.co/datasets/macayaven/piguard-{role.lower()}-clean-v2-{suffix}"
            )
        expect(selection.get_by_role("link", name="E2E co-training dataset", exact=True)).to_have_attribute(
            "href", "https://huggingface.co/datasets/macayaven/piguard-handoff-cotrain-v3"
        )
        evidence = methods.get_by_role("region", name="Evidence and reproduction", exact=True)
        expect(evidence.get_by_role("link", name=f"{role} model card")).to_have_attribute(
            "href", f"https://huggingface.co/macayaven/piguard-{role.lower()}-clean-v2"
        )
        expect(evidence.get_by_role("link", name="Evaluation dataset card")).to_have_attribute(
            "href", "https://huggingface.co/datasets/macayaven/piguard-clean-v2-eval"
        )
        expect(evidence.get_by_role("link", name="Pinned held-out task files")).to_have_attribute(
            "href",
            "https://huggingface.co/datasets/macayaven/piguard-clean-v2-eval/tree/434eeac48ad541fbc998687c493971a58df4d87a",
        )
        expect(evidence.get_by_role("link", name=f"{role} recipe")).to_be_visible()
        if width == 320:
            caption = methods.get_by_role("region", name="Held-out results", exact=True).locator("caption").first
            assert caption.evaluate(
                "element => element.clientWidth >= element.closest('.table-wrapper').clientWidth - 1"
            )
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_training_chart_paints_when_the_reference_is_opened_after_loading(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    wait_for_benchmark_evidence(page)
    page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    chart = page.get_by_role("img", name="Clean v2 Controller progression chart")
    expect(chart).to_be_hidden()

    page.get_by_text(
        "Controller results and training",
        exact=True,
    ).click()
    expect(chart).to_be_hidden()
    page.get_by_role("region", name="Training and selection", exact=True).get_by_text(
        "Checkpoint training and selection", exact=True
    ).click()
    expect(chart).to_be_visible()
    expect(page.locator("#chart-legend")).not_to_be_empty(timeout=2500)
    assert chart.evaluate("""canvas => {
        const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
        return pixels.some((channel, index) => index % 4 === 3 && channel !== 0);
    }""")


@pytest.mark.parametrize(
    ("anchor", "heading"),
    [
        ("benchmark-white-circle", "benchmark-white-circle-heading"),
        ("benchmark-qualified-tables", "benchmark-qualified-heading"),
    ],
)
def test_benchmark_deep_link_stays_visible_when_evidence_loads(page, studio_url, anchor, heading):
    finish = hold_benchmark_response(page, studio_url, anchor)
    assert page.evaluate("document.activeElement === document.body")
    finish()
    wait_for_benchmark_evidence(page)
    title = page.locator(f"#{heading}")
    expect(title).to_be_in_viewport(ratio=1, timeout=2500)
    assert title.evaluate("""element => element.getBoundingClientRect().top >=
        document.querySelector("#panel-res-writeup .route-contents").getBoundingClientRect().bottom""")
    assert page.evaluate("document.activeElement === document.body")
    if anchor == "benchmark-qualified-tables":
        expect(page.locator("#benchmark-blind-caption")).to_be_in_viewport(ratio=1)


def test_benchmark_deep_link_respects_scrolling_while_evidence_loads(page, studio_url):
    finish = hold_benchmark_response(page, studio_url, "benchmark-white-circle")
    page.evaluate("window.scrollTo(0, 0)")
    finish()
    wait_for_benchmark_evidence(page)
    expect(page.locator("#benchmarks-title")).to_be_in_viewport(ratio=1)
    assert page.evaluate("window.scrollY") == 0


def test_benchmark_deep_link_respects_keyboard_interaction_before_evidence_loads(page, studio_url):
    finish = hold_benchmark_response(page, studio_url, "benchmark-white-circle")
    page.evaluate('document.documentElement.style.overflowAnchor = "none"')
    page.keyboard.press("a")
    scroll_before = page.evaluate("window.scrollY")
    assert scroll_before > 0

    finish()
    wait_for_benchmark_evidence(page)
    assert page.evaluate("window.scrollY") == scroll_before


@pytest.mark.parametrize(
    ("initial_anchor", "link", "target"),
    [
        (None, "White Circle", "benchmark-white-circle"),
        ("benchmark-white-circle", "Compare the models", "benchmark-clean-v2"),
    ],
)
def test_benchmark_anchor_tracks_the_latest_selected_section(page, studio_url, initial_anchor, link, target):
    finish = hold_benchmark_response(page, studio_url, initial_anchor)
    page.evaluate('document.documentElement.style.overflowAnchor = "none"')
    page.get_by_role("link", name=link, exact=True).click()
    section = page.locator(f"#{target}")
    expect(section).to_be_focused()

    finish()
    wait_for_benchmark_evidence(page)
    expect(section.get_by_role("heading", level=2).first).to_be_in_viewport(ratio=1, timeout=2500)
    expect(section).to_be_focused()
    expect(page).to_have_url(f"{studio_url}/#benchmarks/{target}")


def test_benchmark_retry_does_not_restore_initial_deep_link_scroll(page, studio_url):
    finish = hold_benchmark_response(page, studio_url, "benchmark-white-circle")
    finish(status=503)
    retry = page.get_by_role("button", name="Retry benchmarks")
    expect(retry).to_be_visible(timeout=5000)
    page.evaluate("window.scrollTo(0, 0)")
    retry.click()
    wait_for_benchmark_evidence(page)
    expect(page.locator("#benchmarks-title")).to_be_in_viewport(ratio=1)
    assert page.evaluate("window.scrollY") == 0


def test_leaving_benchmarks_discards_the_pending_scroll(page, studio_url):
    finish = hold_benchmark_response(page, studio_url, "benchmark-white-circle")
    page.get_by_role("navigation", name="Primary").get_by_role("link", name="Guides").click()
    title = page.get_by_role("heading", level=1, name="Guides")
    expect(title).to_be_focused()

    finish()
    wait_for_benchmark_evidence(page)
    expect(title).to_be_in_viewport(ratio=1)
    expect(title).to_be_focused()
    expect(page).to_have_url(f"{studio_url}/#guides")
