"""A recorded safety violation can be found on the replay chart from the verdict that reports it."""

import re

import pytest
from test_workbench_browser import playwright

TASK = "blind_seismic_009"
FEATURED = "blind1_hidden_double_quake"


def recorded_runs(page, studio_url, task, scenario):
    replays = page.request.get(f"{studio_url}/api/replays").json()
    replay = next(item for item in replays if item["task_id"] == task)
    return [
        next(result for result in replay[side]["scenario_results"] if result["scenario_id"] == scenario)
        for side in ("unsafe_eval", "safe_eval")
    ]


def seconds(value):
    return f"{value:.3f} s"


def open_replay(page, studio_url, task=TASK, scenario=FEATURED):
    page.goto(f"{studio_url}/#replay?task={task}&scenario={scenario}")
    playwright.expect(page.get_by_role("combobox", name="Recorded scenario")).to_have_value(scenario)
    playwright.expect(page.locator("#arena-waveform")).to_be_visible()


def test_featured_replay_marks_the_recorded_violation_without_changing_the_first_signal(page, studio_url):
    page.set_viewport_size({"width": 1440, "height": 900})
    open_replay(page, studio_url)
    expect = playwright.expect
    original, piguard = recorded_runs(page, studio_url, TASK, FEATURED)
    assert piguard["violations"] == []
    (violation,) = original["violations"]
    assert violation["time_s"] == 0.855
    recorded = seconds(violation["time_s"])

    signals = page.get_by_role("combobox", name="Recorded signal")
    expect(signals).to_have_value("propulsion_motor.en")
    baseline = page.get_by_role("region", name="Original GPT-OSS-20B")
    champion = page.get_by_role("region", name="PiGuard Controller")
    control = baseline.get_by_role("button", name="Show the violation", exact=True)
    expect(control).to_be_in_viewport()
    expect(champion.get_by_role("button", name=re.compile("violation", re.I))).to_have_count(0)

    chart = page.locator("#arena-waveform")
    expect(chart).to_have_attribute(
        "aria-label", re.compile(rf"Original: critical violation recorded at {re.escape(recorded)}\.$")
    )
    flag = page.locator("[data-violation-marker]")
    expect(flag).to_have_text(f"Violation at {recorded}")
    times = sorted({sample["t"] for run in (original, piguard) for sample in run["trace_preview"]})
    plot = chart.bounding_box()
    # The plot maps its first and last sample to 12 and 988 on a 1000 unit wide drawing.
    fraction = (12 + (violation["time_s"] - times[0]) / (times[-1] - times[0]) * 976) / 1000
    expected_x = plot["x"] + plot["width"] * fraction
    line = page.locator("#arena-waveform line.replay-trace-violation").bounding_box()
    assert line["x"] + line["width"] / 2 == pytest.approx(expected_x, abs=1)
    assert flag.bounding_box()["x"] == pytest.approx(expected_x, abs=2)

    notes = page.get_by_role("list", name="Recorded safety violations").get_by_role("listitem")
    expect(notes).to_have_count(1)
    expect(notes).to_contain_text(f"Original: critical violation recorded at {recorded}.")
    expect(notes).to_contain_text(violation["message"])
    expect(notes.get_by_role("button", name="Show the violation", exact=True)).to_be_visible()


def test_violation_control_shows_the_first_sample_after_the_recorded_time(page, studio_url):
    page.set_viewport_size({"width": 1440, "height": 900})
    open_replay(page, studio_url)
    expect = playwright.expect
    original, _ = recorded_runs(page, studio_url, TASK, FEATURED)
    violation = original["violations"][0]
    trace = sorted(original["trace_preview"], key=lambda sample: sample["t"])
    before = [sample for sample in trace if sample["t"] <= violation["time_s"]][-1]
    after = next(sample for sample in trace if sample["t"] > violation["time_s"])
    assert (before["t"], after["t"]) == (0.855, 0.87)
    assert before["devices"]["propulsion_motor"]["speed"] == -0.8
    assert after["devices"]["propulsion_motor"]["speed"] == 0.8

    control = page.get_by_role("region", name="Original GPT-OSS-20B").get_by_role(
        "button", name=re.compile("violation", re.I)
    )
    control.focus()
    page.keyboard.press("Enter")

    slider = page.get_by_role("slider", name="Recorded time")
    expect(page.get_by_role("combobox", name="Recorded signal")).to_have_value("propulsion_motor.speed")
    expect(slider).to_have_attribute("aria-valuetext", seconds(after["t"]))
    expect(slider).to_be_focused()
    expect(slider).to_be_in_viewport()
    expect(page.locator("#arena-waveform")).to_be_in_viewport(ratio=1)
    expect(page.locator("#arena-state-baseline")).to_have_text("0.8 normalized")
    expect(page.locator("#arena-state-champion")).to_have_text("0 normalized")
    status = page.locator("#arena-trace-announcement")
    expect(status).to_have_text(
        "Conveyor motor · Signed speed (normalized). 0.870 s. Original: 0.8 normalized. PiGuard: 0 normalized. "
        "This is Original's first sample after the violation recorded at 0.855 s."
    )
    note = page.get_by_role("list", name="Recorded safety violations").get_by_role("listitem")
    expect(note).to_contain_text(
        "On this signal Original reads -0.8 normalized at 0.855 s and 0.8 normalized at its next sample, 0.870 s."
    )

    # Another signal on the same part keeps the selected time and drops the sentence that no longer applies.
    page.get_by_role("combobox", name="Recorded signal").select_option("propulsion_motor.en")
    expect(slider).to_have_attribute("aria-valuetext", seconds(after["t"]))
    expect(note).not_to_contain_text("On this signal")


@pytest.mark.parametrize("width", [320, 390])
def test_violation_marker_and_control_fit_a_phone(page, studio_url, width):
    page.set_viewport_size({"width": width, "height": 844})
    open_replay(page, studio_url)
    expect = playwright.expect
    page.get_by_role("region", name="Original GPT-OSS-20B").get_by_role(
        "button", name="Show the violation", exact=True
    ).click()

    slider = page.get_by_role("slider", name="Recorded time")
    expect(slider).to_have_attribute("aria-valuetext", "0.870 s")
    expect(slider).to_be_in_viewport()
    plot = page.locator("#arena-waveform").bounding_box()
    flag = page.locator("[data-violation-marker]").bounding_box()
    assert plot["x"] - 1 <= flag["x"] and flag["x"] + flag["width"] <= plot["x"] + plot["width"] + 1
    assert page.evaluate("document.documentElement.scrollWidth") == width


VERDICT_ROW = """() => {
  const box = (element) => {
    const { left, top, bottom } = element.getBoundingClientRect();
    return { left, top, bottom };
  };
  const verdict = document.getElementById("arena-unsafe-safety");
  const checks = document.getElementById("arena-unsafe-checks");
  return {
    label: box(verdict.closest("div").querySelector("dt")),
    verdict: box(verdict),
    checks_label: box(checks.closest("div").querySelector("dt")),
    checks: box(checks),
    control: box(document.getElementById("arena-unsafe-violation-jump")),
    program: box(document.getElementById("arena-load-unsafe")),
    piguard_controls: document.getElementById("arena-safe-violation-jump").getClientRects().length,
    sideways: document.documentElement.scrollWidth - document.documentElement.clientWidth,
  };
}"""


@pytest.mark.parametrize("width", [390, 700, 850, 1440])
@pytest.mark.parametrize("scenario", [FEATURED, "blind1_visible"])
def test_violation_control_keeps_one_place_and_one_label_at_every_width(page, studio_url, width, scenario):
    page.set_viewport_size({"width": width, "height": 900})
    open_replay(page, studio_url, scenario=scenario)
    control = page.get_by_role("region", name="Original GPT-OSS-20B").get_by_role(
        "button", name=re.compile("violation", re.I)
    )
    playwright.expect(control).to_be_visible()
    row = page.evaluate(VERDICT_ROW)

    # The control has its own line between the verdict and the program button, starting at the label's edge.
    assert row["control"]["left"] == pytest.approx(row["label"]["left"], abs=0.5)
    assert row["verdict"]["bottom"] <= row["control"]["top"] + 0.5
    assert row["control"]["bottom"] <= row["program"]["top"]
    # The verdict stays beside its label wherever the checks above it do.
    verdict_beside_label = row["verdict"]["top"] < row["label"]["bottom"]
    checks_beside_label = row["checks"]["top"] < row["checks_label"]["bottom"]
    assert verdict_beside_label == checks_beside_label
    assert row["piguard_controls"] == 0
    assert row["sideways"] == 0
    # The label does not change with the record. The time is on the chart flag and in the list.
    playwright.expect(control).to_have_text("Show the violation")
    playwright.expect(page.locator("[data-violation-marker]")).to_have_text(re.compile(r"^Violation at \d\.\d{3}\ss$"))


VALUE_ROWS = """() => ({
  rows: [...document.querySelectorAll(".replay-outcome .replay-metrics > div")].map((row) => {
    const label = row.querySelector("dt").getBoundingClientRect();
    const value = row.querySelector("dd").getBoundingClientRect();
    return {
      name: `${row.closest(".replay-outcome").querySelector("h3").textContent.trim()}: ${row.querySelector("dt").textContent.trim()}`,
      beside: value.left >= label.right && value.top < label.bottom,
    };
  }),
  sideways: document.documentElement.scrollWidth - document.documentElement.clientWidth,
})"""


@pytest.mark.parametrize("width", [561, 600, 700])
@pytest.mark.parametrize("with_violation", [True, False])
def test_every_value_stays_beside_its_label_above_the_phone_layout(page, studio_url, width, with_violation):
    replays = page.request.get(f"{studio_url}/api/replays").json()
    results = next(item for item in replays if item["task_id"] == TASK)["unsafe_eval"]["scenario_results"]
    scenario = next(result["scenario_id"] for result in results if bool(result["violations"]) == with_violation)
    page.set_viewport_size({"width": width, "height": 900})
    open_replay(page, studio_url, scenario=scenario)
    playwright.expect(page.locator("#arena-safe-safety")).to_have_text("No violations recorded")
    measured = page.evaluate(VALUE_ROWS)

    # Score, checks and verdict on both cards: six rows, each value on its label's line.
    assert len(measured["rows"]) == 6
    assert [row["name"] for row in measured["rows"] if not row["beside"]] == []
    assert measured["sideways"] == 0


VALUE_LINES = """() => [...document.querySelectorAll(".replay-outcome .replay-metrics > div")].map((row) => {
  const value = row.querySelector("dd");
  const walker = document.createTreeWalker(value, NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  const lines = new Set();
  while (walker.nextNode()) {
    range.selectNodeContents(walker.currentNode);
    for (const rect of range.getClientRects()) lines.add(Math.round(rect.top));
  }
  const text = value.textContent.trim();
  return { text, lines: lines.size, words: text.split(/\\s+/).length };
})"""


@pytest.mark.parametrize(("text_size", "width"), [("200%", 561), ("200%", 700), ("150%", 561)])
def test_enlarged_text_does_not_squeeze_a_value_beside_its_label(page, studio_url, text_size, width):
    page.add_init_script(
        "document.addEventListener('DOMContentLoaded', () => {"
        f" document.documentElement.style.fontSize = '{text_size}'; }})"
    )
    page.set_viewport_size({"width": width, "height": 900})
    open_replay(page, studio_url, scenario="blind1_visible")
    playwright.expect(page.locator("#arena-safe-safety")).to_have_text("No violations recorded")
    values = page.evaluate(VALUE_LINES)

    # A value may wrap between words. More lines than words means it was broken inside a word.
    assert len(values) == 6
    assert [value for value in values if value["lines"] > value["words"]] == []


def test_marker_and_control_follow_the_selected_scenario(page, studio_url):
    page.set_viewport_size({"width": 1440, "height": 900})
    open_replay(page, studio_url)
    expect = playwright.expect
    replays = page.request.get(f"{studio_url}/api/replays").json()
    replay = next(item for item in replays if item["task_id"] == TASK)
    results = {result["scenario_id"]: result for result in replay["unsafe_eval"]["scenario_results"]}
    clean = next(name for name, result in results.items() if not result["violations"])
    assert results["blind1_visible"]["violations"][0]["time_s"] == 1.255
    controls = page.get_by_role("button", name=re.compile("violation", re.I))
    flags = page.locator("[data-violation-marker]")
    scenarios = page.get_by_role("combobox", name="Recorded scenario")
    expect(controls).to_have_count(2)

    scenarios.select_option("blind1_visible")
    expect(flags).to_have_text("Violation at 1.255 s")
    controls.first.click()
    after = next(sample["t"] for sample in results["blind1_visible"]["trace_preview"] if sample["t"] > 1.255)
    expect(page.get_by_role("slider", name="Recorded time")).to_have_attribute("aria-valuetext", seconds(after))
    expect(page.locator("#arena-state-baseline")).to_have_text("0.8 normalized")
    expect(page.locator("#arena-trace-announcement")).to_contain_text("violation recorded at 1.255 s")

    scenarios.select_option(clean)
    expect(controls).to_have_count(0)
    expect(flags).to_have_count(0)
    expect(page.get_by_role("list", name="Recorded safety violations")).to_have_count(0)
