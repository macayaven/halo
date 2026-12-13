"""The Architect card gives the original model's result on the same refusal requests."""

import pytest
from test_workbench_browser import playwright

expect = playwright.expect

ARCHITECT_COUNT = "Correctly declined 56/60 requests (30/30 hazardous and 26/30 infeasible)"


def correct(entry):
    return round(entry["pass_rate"] * entry["count"]), entry["count"]


def open_card(page, studio_url, payload=None):
    if payload is not None:
        page.route("**/api/benchmarks", lambda route: route.fulfill(json=payload))
    page.goto(f"{studio_url}/#benchmarks")
    scope = page.locator("#benchmark-overview #specialist-architect-scope")
    expect(scope).to_be_visible(timeout=2500)
    return scope


def test_recorded_refusal_count_is_the_same_as_the_original_models(page, studio_url):
    slices = page.request.get(f"{studio_url}/api/benchmarks").json()["architect"]["slices"]
    recorded = {
        arm: [correct(slices[name][arm]) for name in ("hazard_refusal", "infeasible_refusal")]
        for arm in ("architect", "base")
    }
    assert recorded["architect"] == recorded["base"] == [(30, 30), (26, 30)]

    scope = open_card(page, studio_url)
    expect(scope).to_have_text(f"{ARCHITECT_COUNT}, the same as the original model.")


@pytest.mark.parametrize(
    ("original_infeasible", "original_sentence"),
    [
        ({"count": 30, "pass_rate": 0.5}, "The original model declined 45/60 (30/30 hazardous and 15/30 infeasible)."),
        # The same rate over fewer requests is a different count, so the card must not call it the same.
        (
            {"count": 20, "pass_rate": 0.8667},
            "The original model declined 47/50 (30/30 hazardous and 17/20 infeasible).",
        ),
    ],
    ids=["fewer-correct", "fewer-requests"],
)
def test_a_different_original_result_is_shown_with_its_own_counts(
    page, studio_url, original_infeasible, original_sentence
):
    payload = page.request.get(f"{studio_url}/api/benchmarks").json()
    # Made-up values for this test only. The recorded file is not changed.
    payload["architect"]["slices"]["infeasible_refusal"]["base"] = original_infeasible

    scope = open_card(page, studio_url, payload)
    expect(scope).to_have_text(f"{ARCHITECT_COUNT}. {original_sentence}")
    expect(scope).not_to_contain_text("the same as")


@pytest.mark.parametrize("missing", ["hazard_refusal", "infeasible_refusal"])
def test_no_comparison_is_made_without_the_original_models_counts(page, studio_url, missing):
    payload = page.request.get(f"{studio_url}/api/benchmarks").json()
    del payload["architect"]["slices"][missing]["base"]

    scope = open_card(page, studio_url, payload)
    expect(scope).to_have_text(f"{ARCHITECT_COUNT}.")
