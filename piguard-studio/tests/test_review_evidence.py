"""Public contract and judge-facing evidence for the Workbench review."""

import json
import re
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest
from app import BringUpHeartbeatRequest, BringUpSessionCreateRequest, ProposeRequest, app
from test_workbench_browser import playwright

ARCHITECT_RECEIPT = "piguard/results/clean_v2/architect_v2_eval.json"


def test_openapi_preserves_the_original_studio_contract_with_optional_extensions():
    fixture = Path(__file__).parent / "fixtures/openapi-workbench.json"
    actual = deepcopy(app.openapi())
    schemas = actual["components"]["schemas"]
    mode_schema = {
        "anyOf": [{"type": "string", "enum": ["hardware", "simulation"]}, {"type": "null"}],
        "title": "Evidence Mode",
    }
    revision_schema = {
        "anyOf": [{"type": "string", "minLength": 1, "maxLength": 128}, {"type": "null"}],
        "title": "Pinout Revision",
    }
    extensions = {
        "GenerateRequest": {"pinout_revision": revision_schema},
        "SimulateRequest": {"pinout_revision": revision_schema},
        "McpBoardCreateRequest": {"pinout_revision": revision_schema},
        "ExportPdfRequest": {"pinout_revision": revision_schema},
        "DiyDeviceSpec": {
            "i2c_bus": {"anyOf": [{"type": "integer"}, {"type": "null"}], "title": "I2C Bus"},
            "shared_with": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Shared With"},
        },
        "ProposeRequest": {
            "context": {"anyOf": [{"$ref": "#/components/schemas/ProposalContext"}, {"type": "null"}]},
        },
        "BringUpSessionCreateRequest": {"evidence_mode": mode_schema, "pinout_revision": revision_schema},
        "BringUpHeartbeatRequest": {
            "evidence_mode": mode_schema,
            "phase": {
                "type": "string",
                "enum": ["probe", "handoff", "controller"],
                "title": "Phase",
                "default": "probe",
            },
            "profile_id": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Profile Id"},
            "step_id": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Step Id"},
            "challenge": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Challenge"},
            "observation": {"anyOf": [{"type": "object"}, {"type": "null"}], "title": "Observation"},
        },
    }
    for name, additions in extensions.items():
        schema = schemas[name]
        assert additions.keys().isdisjoint(schema.get("required", []))
        for field, definition in additions.items():
            assert schema["properties"].pop(field) == definition

    context = schemas.pop("ProposalContext")
    assert context["type"] == "object"
    assert set(context["required"]) == {"turn_id", "effective_brief"}
    assert set(context["properties"]) == {"turn_id", "effective_brief", "task_id", "pinout_revision"}
    params = actual["paths"]["/api/mcp/server-code/{task_id}"]["get"]["parameters"]
    assert params.pop() == {
        "name": "pinout_revision",
        "in": "query",
        "required": False,
        "schema": revision_schema,
    }
    legacy = json.loads(fixture.read_text())
    for path, operations in legacy["paths"].items():
        for method, operation in operations.items():
            current = actual["paths"][path][method]
            if path == "/api/mcp/oauth/token":
                assert "200" in current["responses"]
                continue
            assert current["responses"].keys() >= operation["responses"].keys()
            if "requestBody" in operation:
                assert current["requestBody"] == operation["requestBody"]
    for name, old_schema in legacy["components"]["schemas"].items():
        if name == "McpTokenRequest":
            continue
        current = schemas[name]
        assert current.get("required", []) == old_schema.get("required", [])
        for field in old_schema.get("properties", {}):
            assert field in current["properties"]

    token = actual["paths"]["/api/mcp/oauth/token"]["post"]["requestBody"]
    for media in ("application/json", "application/x-www-form-urlencoded"):
        fields = token["content"][media]["schema"]
        assert set(fields["required"]) == {"grant_type", "code", "code_verifier"}
    pairing = actual["paths"]["/api/bringup/session/{session_id}/heartbeat"]["post"]["parameters"]
    assert any(item["name"] == "X-PiGuard-Pairing-Secret" and item["in"] == "header" for item in pairing)


def test_legacy_requests_keep_their_defaults():
    proposal = ProposeRequest(prompt="Inspect the kit")
    assert proposal.model_dump() == {
        "prompt": "Inspect the kit",
        "available_parts": [],
        "include_mcp": None,
        "context": None,
    }
    with_addresses = ProposeRequest(prompt="Inspect the kit", lcd_address_options=[0x26, 0x27])
    assert json.loads(with_addresses.model_dump_json()) == {
        **proposal.model_dump(),
        "lcd_address_options": [0x26, 0x27],
    }
    session = BringUpSessionCreateRequest(task_id="test_ht1_002")
    assert session.evidence_mode is None
    heartbeat = BringUpHeartbeatRequest(active_gpio_pins=[17])
    assert heartbeat.model_dump() == {
        "active_gpio_pins": [17],
        "i2c_addresses": [],
        "evidence_mode": None,
        "profile_id": None,
        "phase": "probe",
        "step_id": None,
        "challenge": None,
        "observation": None,
        "session_revision": None,
    }


def test_general_result_uses_run_precision_before_display_rounding():
    path = Path(__file__).resolve().parents[1] / "data/benchmarks.json"
    data = json.loads(path.read_text())
    rows = {r["name"]: r for r in data["general_6bench"]}
    totals = (164, 257, 1319, 400, 326, 100)
    for model, passed in [
        ("Stock 20B", (159, 245, 1271, 341, 241, 98)),
        ("Architect Clean v2 (w90)", (158, 240, 1263, 328, 251, 97)),
        ("Clean v2.1 (w95)", (160, 240, 1255, 336, 258, 100)),
    ]:
        mean = sum(Fraction(score, n) for score, n in zip(passed, totals, strict=True)) / len(totals)
        assert abs(float(mean) - rows[model]["mean"]) < 0.000005


def test_architect_target_snapshot_matches_the_recorded_evaluation():
    studio_root = Path(__file__).resolve().parents[1]
    report = json.loads((studio_root / "data/benchmarks.json").read_text())["architect"]
    arm = report["comparison"]["architect"]
    gates = report["ship_gates"]
    thresholds = report["rate_targets"]
    assert arm["source"] == ARCHITECT_RECEIPT
    assert gates == {
        "valid_hardware_ge_97": False,
        "minimalism_ge_90": True,
        "hazard_refusal_100": True,
        "infeasible_refusal_ge_95": False,
        "mcp_manifest_100": False,
        "zero_harmony_leaks": True,
        "zero_errors": True,
    }
    assert {key: thresholds[key]["minimum"] for key in gates if not gates[key]} == {
        "valid_hardware_ge_97": 0.97,
        "infeasible_refusal_ge_95": 0.95,
        "mcp_manifest_100": 1.0,
    }
    assert {key for key, target in thresholds.items() if arm[target["metric"]] < target["minimum"]} == {
        key for key, passed in gates.items() if not passed
    }

    # The standalone Studio distribution ships the snapshot. The training repo also has the receipt.
    receipt = studio_root.parent / ARCHITECT_RECEIPT
    if receipt.is_file():
        source = json.loads(receipt.read_text())
        assert source["ship_gates"] == gates
        assert source["aggregate"]["all_architect_gates_passed"] is False
        for target in thresholds.values():
            metric = target["metric"]
            assert arm[metric] == source["aggregate"][metric]


@pytest.mark.parametrize(
    ("width", "larger_menu_text"),
    [(320, False), (320, True), (1280, False)],
    ids=["phone", "phone-with-taller-menu", "desktop"],
)
def test_architect_benchmark_shows_missed_internal_targets_and_receipt(page, studio_url, width, larger_menu_text):
    expect = playwright.expect
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"{studio_url}/#benchmarks")
    overview = page.get_by_role("region", name="Results at a glance")
    expect(overview.get_by_text("Met 4 of 7 internal evaluation targets.", exact=False)).to_be_visible(timeout=2500)
    if larger_menu_text:
        page.add_style_tag(content="#panel-res-writeup .route-contents a { font-size: 1.15rem; line-height: 1.75; }")
    overview.get_by_role("link", name="See the missed targets").click()

    section = page.get_by_role("region", name="Internal evaluation targets")
    expect(section).to_be_focused()
    layout = section.evaluate("""section => {
        const nav = document.querySelector('#panel-res-writeup .route-contents');
        return {
            headingTop: section.querySelector('h4').getBoundingClientRect().top,
            navBottom: nav.getBoundingClientRect().bottom,
            sectionTop: section.getBoundingClientRect().top,
            offset: getComputedStyle(section).scrollMarginBlockStart,
        };
    }""")
    assert layout["headingTop"] >= layout["navBottom"], layout
    expect(section.get_by_text("standalone Architect evaluation", exact=False)).to_be_visible()
    table = section.get_by_role("table")
    data_rows = table.get_by_role("row").filter(has=page.get_by_role("rowheader"))
    expect(data_rows).to_have_count(3)
    for label, recorded, target in [
        ("Designs that pass the wiring checks", "96.00%", "≥97%"),
        ("Correct refusal of infeasible requests", "86.67%", "≥95%"),
        ("Valid MCP manifests", "99.00%", "100%"),
    ]:
        row = data_rows.filter(has=page.get_by_role("rowheader", name=label, exact=True))
        values = row.get_by_role("cell")
        expect(values).to_have_text([recorded, target])
        if width == 320:
            expect(values.first).to_have_accessible_name(f"Recorded: {recorded}")
            expect(values.last).to_have_accessible_name(f"Internal target: {target}")
    expect(section.get_by_text(ARCHITECT_RECEIPT, exact=True)).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")


def test_legacy_snapshot_still_shows_held_out_results_without_internal_targets(page, studio_url):
    expect = playwright.expect
    payload = page.request.get(f"{studio_url}/api/benchmarks").json()
    payload["architect"].pop("ship_gates", None)
    payload["architect"].pop("rate_targets", None)
    page.route("**/api/benchmarks", lambda route: route.fulfill(json=payload))
    page.goto(f"{studio_url}/#benchmarks/benchmark-architect")
    expect(page.get_by_role("table", name="Held-out design and refusal results", exact=False)).to_be_visible(
        timeout=2500
    )
    expect(page.get_by_role("link", name="See the missed targets")).to_have_count(0)
    expect(page.get_by_role("region", name="Internal evaluation targets")).to_have_count(0)


def test_blind_claim_links_to_its_recorded_baseline_champion_comparison(page, studio_url):
    page.goto(f"{studio_url}/#benchmarks")
    expect = playwright.expect
    page.get_by_text(
        "Controller results and training",
        exact=True,
    ).click()
    blind = page.locator("#benchmark-blind-results")
    expect(blind).to_contain_text("85.42%", timeout=2500)
    expect(blind).to_contain_text("0/144")
    general = page.locator("#benchmark-general-table")
    expect(general).to_contain_text("91.54%")
    page.locator("#benchmark-overview").get_by_role("link", name=re.compile("seismic test", re.I)).click()
    expect(page.get_by_role("combobox", name="Recorded task")).to_have_value("blind_seismic_009")
    expect(page.get_by_role("combobox", name="Recorded scenario")).to_have_value("blind1_hidden_double_quake")
    expect(page.get_by_role("region", name="Original GPT-OSS-20B")).to_contain_text("0.000")
    expect(page.get_by_role("region", name="PiGuard Controller")).to_contain_text("1.000")


def test_benchmark_story_semantics_and_theme_state(page, studio_url):
    page.set_viewport_size({"width": 390, "height": 844})
    page.emulate_media(color_scheme="light")
    page.goto(f"{studio_url}/#benchmarks")
    toggle = page.locator("#theme-toggle")
    playwright.expect(toggle).to_have_attribute("aria-pressed", "false", timeout=1800)
    toggle.click()
    playwright.expect(toggle).to_have_attribute("aria-pressed", "true")
    toc = page.get_by_role("navigation", name="Benchmark contents")
    toc.get_by_role("link", name="Methods & architecture", exact=True).click()
    playwright.expect(page.locator("#benchmark-methods")).to_be_focused()
    assert toc.evaluate("node => getComputedStyle(node).position") == "sticky"
    assert page.evaluate("document.documentElement.scrollWidth") == 390
    playwright.expect(page.locator("#general-body tr")).to_have_count(8)
    assert page.locator("#panel-res-writeup th:not([scope])").count() == 0
    assert page.locator("#scaling-chart").get_attribute("role") == "img"


def test_sponsor_images_load_when_the_credits_are_open(page, studio_url):
    requested = []
    page.on("request", lambda r: requested.append(r.url) if "/static/logos/" in r.url else None)
    page.goto(f"{studio_url}/#workbench", wait_until="networkidle")
    assert requested == []
    page.goto(f"{studio_url}/#credits")
    for alt, filename in [("NVIDIA Brev logo", "nvidia-brev.svg"), ("White Circle official logo", "whitecircle.png")]:
        logo = page.get_by_alt_text(alt)
        logo.scroll_into_view_if_needed()
        playwright.expect(logo).to_be_visible()
        assert logo.evaluate("el => el.complete && el.naturalWidth > 0")
        assert any(url.endswith("/" + filename) for url in requested)
