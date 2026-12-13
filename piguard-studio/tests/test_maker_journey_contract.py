"""Browser contract for taking a chosen Architect proposal through wiring practice."""

import re

import pytest
from test_workbench_browser import disable_webgl, playwright


def checked_kit_proposal(page, studio_url, *, title, part, rank):
    defaults = page.request.post(f"{studio_url}/api/studio/diy/defaults", data={"part_ids": [part]})
    assert defaults.ok
    validated = page.request.post(
        f"{studio_url}/api/studio/diy/validate",
        data={"title": title, "devices": defaults.json()["devices"], "available_parts": [part]},
    )
    assert validated.ok
    design = validated.json()
    assert design["valid"] and design["pinout_revision"]
    return {
        "task_id": design["task_id"],
        "pinout_revision": design["pinout_revision"],
        "title": title,
        "rank": rank,
        "required_parts": [part],
        "verifier_checked": True,
    }


@pytest.mark.parametrize("studio_sandbox_image", [False, True], ids=["unavailable", "docker"], indirect=True)
def test_selected_architect_proposal_keeps_its_pinout_through_practice_guide(page, studio_url, studio_sandbox_image):
    expect = playwright.expect
    first = checked_kit_proposal(page, studio_url, title="Desk status light", part="led", rank=1)
    selected = checked_kit_proposal(page, studio_url, title="Desk climate monitor", part="dht11", rank=2)
    assert selected["task_id"] != first["task_id"]
    assert selected["pinout_revision"] != first["pinout_revision"]
    # The hosted Architect is optional. Its two choices reference real designs from the hardware verifier.
    page.route(
        "**/api/studio/propose",
        lambda route: route.fulfill(json={"feasibility": "feasible", "feasible": [first, selected]}),
    )
    disable_webgl(page)
    page.goto(f"{studio_url}/#workbench")
    page.get_by_role("textbox", name="What would you like to build?").fill("Suggest a small project for my desk")
    page.get_by_role("button", name="Send", exact=True).click()
    expect(page.get_by_role("button", name=re.compile(r"Desk status light.*Pinout checked"))).to_be_visible()
    page.get_by_role("button", name=re.compile(r"Desk climate monitor.*Pinout checked")).click()

    project_url = re.compile(r"/api/studio/project/[^/?]+$")
    with page.expect_response(project_url) as opened, page.expect_response("**/api/simulate") as simulated:
        page.get_by_role("button", name="Simulate this build", exact=True).click()
    assert opened.value.ok
    project = opened.value.json()
    identity = {key: selected[key] for key in ("task_id", "pinout_revision")}
    assert {key: project[key] for key in identity} == identity
    assert simulated.value.request.post_data_json == {
        **identity,
        "code": project["starter_code"],
        "use_whitecircle": False,
    }
    assert simulated.value.ok
    simulation = simulated.value.json()
    assert {key: simulation[key] for key in identity} == identity
    assert simulation["proof_id"] is None
    has_simulator = bool(studio_sandbox_image)
    safety_status = "passed" if has_simulator else "unavailable"
    assert simulation["simulation_safety"]["status"] == safety_status
    assert simulation["simulation_safety"]["execution_source"] == "local_sandbox"
    assert simulation["result"]["execution_unavailable"] is not has_simulator
    assert bool(simulation["result"]["scenario_results"]) is has_simulator
    safety = page.get_by_role("article", name="Safety simulation")
    expect(safety.get_by_text(f"Simulation safety · {safety_status.title()}", exact=True)).to_be_visible()
    expect(safety.get_by_text("Requested behavior · Untested", exact=True)).to_be_visible()

    wiring_action = "Continue to guided wiring" if has_simulator else "Practice guided wiring"
    if not has_simulator:
        assert not simulation["solved"]
        expect(safety.get_by_text("The isolated simulator could not run. Try the simulation again.")).to_be_visible()
        expect(safety.get_by_role("button", name="Continue to guided wiring", exact=True)).to_be_hidden()
    safety.get_by_role("button", name=wiring_action, exact=True).click()
    practice = project["bringup"]["current_step"]
    assert practice["device_type"] == "dht11"
    with page.expect_response("**/api/bringup/probe") as probed:
        page.get_by_role("button", name="Confirm current step", exact=True).click()
    assert probed.value.request.post_data_json["task_id"] == selected["task_id"]
    assert probed.value.request.post_data_json["active_gpio_pins"] == practice["expected_pins"]
    assert probed.value.ok and probed.value.json()["verified_indices"] == [practice["index"]]
    expect(page.locator("#bringup-steps-list").get_by_text("✓ Rehearsed", exact=True)).to_have_count(1)

    page.get_by_role("button", name="Download Project Guide (PDF)", exact=True).click()
    dialog = page.get_by_role("dialog", name="Download Project Guide")
    expect(dialog.get_by_role("textbox", name="Project title")).to_have_value(selected["title"])
    with page.expect_response("**/api/studio/export-pdf") as exported, page.expect_download() as downloaded:
        dialog.get_by_role("button", name="Download PDF", exact=True).click()
    export = exported.value.request.post_data_json
    assert {key: export[key] for key in identity} == identity
    assert export["code"] == project["starter_code"]
    assert export["verified"] is False and export.get("proof_id") is None
    assert exported.value.ok and exported.value.headers["x-piguard-guide-evidence"] == "practice"
    assert downloaded.value.suggested_filename == "desk-climate-monitor-piguard-guide.pdf"
    assert downloaded.value.path().read_bytes().startswith(b"%PDF-")
