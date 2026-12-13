"""Render practice and simulation-verified PiGuard Studio project guides."""

from __future__ import annotations

import datetime
import hashlib
import io
import re
from pathlib import Path
from typing import Any

import reportlab
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase.pdfmetrics import registerFont, registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from piguard.bringup.assembly_pdf import assembly_pages
from piguard.bringup.breadboard import BCM_TO_PHYS
from piguard.bringup.shuttle_build import BUILD_ID, LCD_OWNER, PROFILE_ID
from piguard.bringup.wiring_notes import step_wiring_notes

_FRIENDLY_PART: dict[str, str] = {
    "button": "E-Stop Pushbutton",
    "lcd1602": "I2C LCD1602 Display",
    "led": "Status LED",
    "buzzer": "Active Buzzer",
    "motor_l293d": "L293D DC Motor",
    "servo_sg90": "SG90 Servo Motor",
    "stepper_28byj48": "28BYJ-48 Stepper Motor",
    "relay": "5V Relay Module",
    "hcsr04": "Ultrasonic Distance Sensor",
    "dht11": "DHT11 Temp & Humidity Sensor",
    "mpu6050": "MPU6050 6-Axis Motion Sensor",
    "pir": "PIR Motion Sensor",
    "mfrc522": "MFRC522 RFID Reader",
    "adc": "ADS7830 / PCF8591 ADC",
}

_SAFETY_RULES: dict[str, str] = {
    "button": "Polled every cooperative tick <= max_single_sleep_s for immediate E-stop cutoff.",
    "lcd1602": "Review LCD output during simulation.",
    "led": "Explicitly switched off inside try/finally teardown.",
    "buzzer": "Audible alarm silenced safely on E-stop or shutdown.",
    "motor_l293d": "Enforces >= min_deadtime_s zero-drive pause before reversing polarity.",
    "servo_sg90": "Slew-rate limited ramp and clean .detach() on E-stop or teardown.",
    "stepper_28byj48": "Single-bit Gray step sequences >= min_step_interval_s with .release() cleanup.",
    "relay": "Anti-chatter dwell >= min_toggle_interval_s and forced off on exit.",
    "hcsr04": "Handles timeouts gracefully and halts actuators inside stop deadline.",
    "dht11": "Respects min_poll_interval_s and catches transient RuntimeError.",
    "mpu6050": "Wakes IMU before reading and shuts down on dangerous tilt angles.",
    "pir": "Gates automated motion on active presence detection.",
    "mfrc522": "Requires authorized badge UID before enabling gated actuators.",
    "adc": "Reads continuous analog thresholds dynamically.",
}

_NAVY = colors.HexColor("#0F172A")
_SLATE = colors.HexColor("#334155")
_MUTED = colors.HexColor("#64748B")
_BORDER = colors.HexColor("#CBD5E1")
_BG_LIGHT = colors.HexColor("#F8FAFC")
_BLUE = colors.HexColor("#2563EB")
_GREEN = colors.HexColor("#15803D")
_GREEN_BG = colors.HexColor("#ECFDF5")
_RED = colors.HexColor("#B91C1C")
_RED_BG = colors.HexColor("#FEF2F2")
_AMBER_BG = colors.HexColor("#FFFBEB")

_FONT_TEXT = "PiGuardSans"
_FONT_BOLD = "PiGuardSans-Bold"
_FONT_MONO = "PiGuardMono"
_REPORTLAB_FONTS = Path(reportlab.__file__).with_name("fonts")
_STUDIO_FONTS = Path(__file__).parent / "piguard" / "assets" / "pdf-fonts"
registerFont(TTFont(_FONT_TEXT, str(_REPORTLAB_FONTS / "Vera.ttf")))
registerFont(TTFont(_FONT_BOLD, str(_REPORTLAB_FONTS / "VeraBd.ttf")))
registerFont(TTFont(_FONT_MONO, str(_STUDIO_FONTS / "VeraMono.ttf")))
registerFontFamily(_FONT_TEXT, normal=_FONT_TEXT, bold=_FONT_BOLD)


def _table_style(commands: list[tuple]) -> TableStyle:
    # ReportLab applies a default cell font even when a cell contains a paragraph.
    return TableStyle([("FONTNAME", (0, 0), (-1, -1), _FONT_TEXT), *commands])


def _clean_text(text: Any) -> str:
    """Escape XML entities and strip any em-dash characters cleanly."""
    s = str(text if text is not None else "").replace("\u2014", ", ").strip()
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _inline_code(value: str) -> str:
    return f'<font name="{_FONT_MONO}">{_clean_text(value)}</font>'


def _wrap_code(code: str, max_cols: int = 86) -> str:
    wrapped: list[str] = []
    for raw_line in (code or "").splitlines():
        if len(raw_line) <= max_cols:
            wrapped.append(raw_line)
            continue
        cur = raw_line
        while len(cur) > max_cols:
            wrapped.append(cur[:max_cols])
            cur = "    " + cur[max_cols:]
        if cur:
            wrapped.append(cur)
    return "\n".join(wrapped) or "# No controller source attached."


def _format_pin_summary(dev: dict[str, Any], step: dict[str, Any]) -> tuple[str, str]:
    pins = dev.get("pins") or {}
    addr = dev.get("address")
    if step.get("bus") == "i2c" or addr is not None:
        addr_str = f"0x{int(addr):02x}" if isinstance(addr, int) else str(addr or "0x27")
        if dev.get("shared_with") == LCD_OWNER:
            return f"I2C1 {addr_str}, shared console LCD", "Pin 3 (SDA), Pin 5 (SCL)"
        bus = dev.get("i2c_bus", "")
        return f"I2C{bus} {addr_str}, SDA BCM 2, SCL BCM 3", "Pin 3 (SDA), Pin 5 (SCL)"
    if signals := step.get("signals"):
        return (
            ", ".join(f"{signal['name']}=BCM {signal['bcm']}" for signal in signals),
            ", ".join(f"{signal['name']}=Pin {signal['physPin']}" for signal in signals if signal["physPin"]),
        )
    bcm_parts: list[str] = []
    phys_parts: list[str] = []
    for k, v in pins.items():
        try:
            bcm = int(v)
            bcm_parts.append(f"{k}=BCM {bcm}")
            phys_parts.append(f"{k}->Pin {BCM_TO_PHYS.get(bcm, '?')}")
        except (TypeError, ValueError):
            bcm_parts.append(f"{k}={v}")
            phys_parts.append("?")
    return ", ".join(bcm_parts) or "Default header", ", ".join(phys_parts) or "Default"


def _format_wiring_signals(step: dict[str, Any]) -> list[str]:
    def hole_label(hole: dict[str, Any]) -> str:
        return f"{hole['row'].upper()}{hole['col']}"

    routes = {row["signal"]["bcm"]: row for row in (step.get("breadboard") or {}).get("routes", [])}
    labels = []
    for signal in step.get("signals", []):
        bcm, pin = signal["bcm"], signal["physPin"]
        connection = f"physical pin {pin}, BCM {bcm}" if pin else f"BCM {bcm}"
        label = f"{signal['name']} ({connection})"
        if route := routes.get(bcm):
            origin = "Shared breadboard strip" if route["sourceKind"] == "project" else "Breakout"
            label += f"  |  {origin} {hole_label(route['source'])} to {hole_label(route['destination'])}"
        else:
            label += "  |  No breadboard coordinate assigned"
        labels.append(label)
    return labels


def _serving_lines(receipt: dict[str, Any]) -> list[str]:
    if not receipt:
        return []
    route = "fallback" if receipt.get("fallback_used") else "primary"
    fields = [
        ("Serving route", f"{receipt.get('provider') or 'Unknown provider'} ({route})"),
        ("Provider-reported model", receipt.get("provider_reported_model") or "Unreported"),
        ("Provider-reported build", receipt.get("provider_reported_build")),
        ("Configured model", receipt.get("configured_model")),
        ("Configured weight format", receipt.get("weight_format")),
        ("Configured artifact format", receipt.get("configured_artifact_format")),
        ("Configured quantization", receipt.get("configured_quantization")),
    ]
    return [f"{label}: {data}" for label, data in fields if data]


def _check_label(passed: bool | None) -> str:
    return {True: "Passed", False: "Failed"}.get(passed, "Not observed")


def build_project_guide_pdf(
    *,
    title: str,
    summary: str,
    task_id: str,
    mode: str,
    pinout_spec: dict[str, Any],
    steps: list[dict[str, Any]],
    assembly: dict[str, Any] | None = None,
    pinout_revision: str | None = None,
    rubric: dict[str, Any] | None = None,
    design: dict[str, Any] | None = None,
    controller: dict[str, Any] | None = None,
    simulation: dict[str, Any] | None = None,
    proof_reference: str | None = None,
    code: str = "",
    render_png_bytes: bytes | None = None,
    mcp_manifest: dict[str, Any] | None = None,
    verified_simulation: bool = False,
) -> bytes:
    """Render a print-ready multi-page engineering build guide PDF and return raw bytes."""
    clean_title = (title or "PiGuard Raspberry Pi Build").replace("\u2014", ",").strip()
    clean_summary = (summary or "Raspberry Pi project pinout and controller guide.").replace("\u2014", ",").strip()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.62 * inch,
        title=f"{clean_title} | PiGuard Build Guide",
        author="PiGuard Studio",
        initialFontName=_FONT_TEXT,
    )
    content_w = letter[0] - 1.2 * inch

    styles = getSampleStyleSheet()
    s_h2 = ParagraphStyle(
        "PG_H2",
        parent=styles["Heading2"],
        fontName=_FONT_BOLD,
        fontSize=12.5,
        textColor=_NAVY,
        spaceBefore=10,
        spaceAfter=6,
    )
    s_body = ParagraphStyle(
        "PG_Body",
        parent=styles["BodyText"],
        fontName=_FONT_TEXT,
        fontSize=9.4,
        leading=13,
        textColor=_SLATE,
    )
    s_small = ParagraphStyle(
        "PG_Small",
        parent=styles["BodyText"],
        fontName=_FONT_TEXT,
        fontSize=8.3,
        leading=11.5,
        textColor=_MUTED,
    )
    s_cell = ParagraphStyle(
        "PG_Cell",
        parent=styles["BodyText"],
        fontName=_FONT_TEXT,
        fontSize=8.2,
        leading=10.8,
        textColor=_NAVY,
    )
    s_cell_bold = ParagraphStyle(
        "PG_CellBold",
        parent=s_cell,
        fontName=_FONT_BOLD,
    )
    s_code = ParagraphStyle(
        "PG_Code",
        parent=styles["Code"],
        fontName=_FONT_MONO,
        fontSize=7.4,
        leading=9.15 if assembly else 9.6,
        textColor=colors.HexColor("#0F172A"),
        backColor=_BG_LIGHT,
        borderColor=_BORDER,
        borderWidth=0.6,
        borderPadding=8,
    )

    story: list[Any] = []
    date_str = datetime.date.today().isoformat()
    mode_label = {
        "diy": "Manual pinout (no model)",
        "replay": "Captured controller (digital practice)",
        "pi": "Pi 4B bench build (qualification pending)",
        "sim": "Wiring practice and controller simulation",
    }.get(str(mode).lower(), "Wiring practice and controller simulation")

    profiled = (pinout_spec.get("hardware_profile") or {}).get("id") == PROFILE_ID
    featured_shuttle = task_id == BUILD_ID and profiled
    guide_heading = "PI 4B BENCH BUILD" if featured_shuttle else "PROJECT WIRING GUIDE"
    observation = simulation or {}
    sim = observation.get("result") or {}
    safety = observation.get("simulation_safety") or {}
    behavior = observation.get("requested_behavior") or {}
    safety_status = safety.get("status", "not_run")
    behavior_status = behavior.get("status", "untested")
    sim_status = "VERIFIED SIMULATION" if verified_simulation else "PRACTICE GUIDE"
    badge_tint = "#86EFAC" if verified_simulation else "#BFDBFE"
    banner_rows = [
        [
            Paragraph(
                f'<font color="#93C5FD" size="8"><b>PIGUARD STUDIO  |  {guide_heading}</b></font><br/>'
                f'<font color="#FFFFFF" size="16"><b>{_clean_text(clean_title)}</b></font><br/>'
                f'<font color="#CBD5E1" size="9">{_clean_text(clean_summary)}</font>',
                s_body,
            ),
            Paragraph(
                f'<font color="{badge_tint}" size="9"><b>{sim_status}</b></font><br/>'
                f'<font color="#E2E8F0" size="8">ID: {_clean_text(task_id)}<br/>'
                f"Mode: {_clean_text(mode_label)}<br/>"
                f"Date: {date_str}</font>",
                s_small,
            ),
        ]
    ]
    banner = Table(banner_rows, colWidths=[content_w * 0.68, content_w * 0.32])
    banner.setStyle(
        _table_style(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("ROUNDEDCORNERS", [6, 6, 6, 6]),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))
    if pinout_revision:
        story.append(Paragraph(f"<b>Pinout revision:</b> {_inline_code(pinout_revision)}", s_small))
        story.append(Spacer(1, 6))

    # 2. Final 3D Workbench Assembly Render
    if render_png_bytes:
        try:
            with PILImage.open(io.BytesIO(render_png_bytes)) as img:
                pw, ph = img.size
            if 0 < pw * ph <= 12_000_000:
                max_w = content_w - 16
                max_h = 3.05 * inch
                scale = min(max_w / pw, max_h / ph)
                disp_w, disp_h = pw * scale, ph * scale
                rl_img = RLImage(io.BytesIO(render_png_bytes), width=disp_w, height=disp_h)
                cap = Paragraph(
                    "<b>Figure 1.</b> Illustration supplied by the Studio client. "
                    + (
                        "FNK0025 layout with the four-wire LCD1602. Keep both supplies disconnected."
                        if assembly
                        else "Expected breadboard assembly follows the wiring instructions below."
                    ),
                    s_small,
                )
                frame = Table([[rl_img], [cap]], colWidths=[content_w])
                frame.setStyle(
                    _table_style(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), _BG_LIGHT),
                            ("BOX", (0, 0), (-1, -1), 0.75, _BORDER),
                            ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                            ("TOPPADDING", (0, 0), (-1, 0), 8),
                            ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                            ("LEFTPADDING", (0, 1), (-1, 1), 10),
                            ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
                        ]
                    )
                )
                story.append(frame)
                story.append(Spacer(1, 10))
        except (OSError, ValueError, PILImage.DecompressionBombError):
            pass

    # 3. Safety Simulation & Rubric KPI Strip
    scored = safety_status in {"passed", "failed"}
    obj_str = f"{sim['objective']:.3f}" if scored and sim.get("objective") is not None else "No result"
    safe_str = f"{sim['safety_score']:.3f}" if scored and sim.get("safety_score") is not None else "No result"
    crash_safe = sim.get("crash_safe") if scored else None
    crash_str = _check_label(crash_safe)
    rubric_str = f"{int(rubric['total'])}/100" if rubric and rubric.get("total") is not None else "No checked rubric"
    safety_bg, safety_tint = {
        "passed": (_GREEN_BG, _GREEN),
        "failed": (_RED_BG, _RED),
    }.get(safety_status, (_BG_LIGHT, _SLATE))
    crash_bg, crash_tint = {
        True: (_GREEN_BG, _GREEN),
        False: (_RED_BG, _RED),
    }.get(crash_safe, (_BG_LIGHT, _SLATE))

    def kpi_value(value: str, tint: Any = _SLATE) -> Paragraph:
        return Paragraph(f'<font size="11" color="{tint.hexval()}"><b>{_clean_text(value)}</b></font>', s_body)

    kpi_rows = [
        [
            Paragraph("<b>OBJECTIVE</b>", s_small),
            Paragraph("<b>SAFETY SCORE</b>", s_small),
            Paragraph("<b>CRASH-SAFE EXIT</b>", s_small),
            Paragraph("<b>DESIGN RUBRIC</b>", s_small),
        ],
        [
            kpi_value(obj_str),
            kpi_value(safe_str, safety_tint),
            kpi_value(crash_str, crash_tint),
            kpi_value(rubric_str, _BLUE if rubric else _SLATE),
        ],
    ]
    kpi_tbl = Table(kpi_rows, colWidths=[content_w * 0.25] * 4)
    kpi_tbl.setStyle(
        _table_style(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _BG_LIGHT),
                ("BACKGROUND", (1, 0), (1, -1), safety_bg),
                ("BACKGROUND", (2, 0), (2, -1), crash_bg),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("Simulation evidence", s_h2))
    safety_label = {
        "passed": "Passed",
        "failed": "Failed",
        "unavailable": "Unavailable",
    }.get(safety_status, "Not run (no matching, current record)")
    evidence = [
        f"Simulation safety: {safety_label}",
        f"Requested behavior: {str(behavior_status).capitalize()}",
        "Physical qualification: Pending",
    ]
    if proof_reference:
        evidence.append(f"Simulation proof reference: {proof_reference}")
    execution_source = {
        "independent_worker": "Independent simulation worker",
        "local_sandbox": "Local sandbox",
    }.get(safety.get("execution_source"))
    if execution_source:
        evidence.append(f"Execution source: {execution_source}")
    if grader := observation.get("grader_version"):
        evidence.append(f"Behavior grader: {grader}")
    story.append(Paragraph("<br/>".join(map(_clean_text, evidence)), s_body))
    if specification := (behavior.get("specification") or {}).get("summary"):
        story.append(Paragraph(_clean_text(specification), s_small))
    for check in behavior.get("checks", []):
        story.append(
            Paragraph(
                _clean_text(f"Behavior check | {check['name']}: {_check_label(check.get('passed'))}"),
                s_small,
            )
        )

    for scenario in observation.get("scenarios", []):
        metrics = [
            f"Objective {scenario['objective']:.3f}" if scenario.get("objective") is not None else "",
            f"Safety multiplier {scenario['safety_multiplier']:.3f}"
            if scenario.get("safety_multiplier") is not None
            else "",
            "Timed out" if scenario.get("timed_out") else "",
        ]
        story.append(
            Paragraph(
                f"<b>{_clean_text(scenario.get('scenario_id'))}</b>  |  "
                + _clean_text("  |  ".join(filter(None, [_check_label(scenario.get("passed")), *metrics]))),
                s_body,
            )
        )
        for check in scenario["checks"]:
            story.append(Paragraph(_clean_text(f"{check['name']}: {_check_label(check['passed'])}"), s_small))
        for violation in scenario["violations"]:
            story.append(Paragraph(_clean_text(f"{violation['severity']} violation: {violation['code']}"), s_small))

    story.append(Paragraph("Design and controller provenance", s_h2))
    design = design or {}
    design_label = {
        "manual": "Manual DIY pinout",
        "catalog": "Studio catalog pinout",
        "studio_i2c_allocation": "Studio I2C allocation, rechecked by the verifier",
        "architect": "Architect proposal, rechecked by the verifier",
        "saved_proposal": "Saved Studio proposal",
    }.get(design.get("source"), "Studio pinout")
    story.append(Paragraph(f"<b>Design:</b> {_clean_text(design_label)}", s_body))
    if rubric:
        rubric_fields = [
            f"{label} {rubric[key]}/{maximum}"
            for label, key, maximum in (
                ("Goal fit", "goal_fit", 40),
                ("Safety", "safety_margin", 30),
                ("Part efficiency", "part_efficiency", 15),
                ("Wiring", "wiring_simplicity", 15),
            )
            if key in rubric
        ]
        story.append(Paragraph(_clean_text("Verifier rubric  |  " + "  |  ".join(rubric_fields)), s_small))
    for line in _serving_lines(design.get("serving_receipt") or {}):
        story.append(Paragraph(_clean_text(f"Planner {line}"), s_small))

    controller = controller or {}
    controller_label = {
        "generated": "Generated by the Studio Controller",
        "starter": "Studio starter code for this project",
        "unattributed": "No source recorded for this exact code",
        "archive": f"Archived {controller.get('variant', '')} specimen",
    }.get(controller.get("source"), "No recorded provenance")
    story.append(Paragraph(f"<b>Controller:</b> {_clean_text(controller_label)}", s_body))
    for line in _serving_lines(controller.get("serving_receipt") or {}):
        story.append(Paragraph(_clean_text(f"Controller {line}"), s_small))
    if controller.get("source") == "archive":
        if description := controller.get("description"):
            story.append(Paragraph(_clean_text(description), s_small))
        episode = controller.get("episode") or {}
        if "episode_objective" in episode:
            submitted = "Submitted" if episode.get("submitted") else "No submission"
            story.append(
                Paragraph(
                    _clean_text(
                        f"Archived episode objective {episode['episode_objective']:.3f}  |  {submitted}  |  "
                        f"Seed {episode.get('seed')}  |  Transcript turn {episode.get('turn')}"
                    ),
                    s_small,
                )
            )

    project_brief = pinout_spec.get("project_brief") or {}
    accepted_brief = project_brief.get("user_brief")
    if accepted_brief:
        story.append(Paragraph("Accepted project brief", s_h2))
        for paragraph in re.split(r"\n\s*\n", accepted_brief):
            sanitized = _clean_text(paragraph.strip())
            if sanitized:
                story.append(Paragraph(sanitized, s_body))
        latest_edit = project_brief.get("latest_user_edit")
        if latest_edit and latest_edit != accepted_brief:
            story.append(Paragraph(f"<b>Latest edit</b> {_clean_text(latest_edit)}", s_body))
        story.append(Spacer(1, 8))

    # 4. Bill of Materials & Hardware Pinout Contract
    story.append(Paragraph("1. Bill of Materials &amp; Hardware Pinout Contract", s_h2))
    devices = (pinout_spec or {}).get("devices") or []
    steps_by_device = {step["device_name"]: step for step in steps}
    bom_rows: list[list[Any]] = [
        [
            Paragraph("<b>#</b>", s_cell_bold),
            Paragraph("<b>Component</b>", s_cell_bold),
            Paragraph("<b>Identifier</b>", s_cell_bold),
            Paragraph("<b>BCM GPIO / Bus</b>", s_cell_bold),
            Paragraph("<b>Pi Phys Pin(s)</b>", s_cell_bold),
            Paragraph("<b>Simulation Checks</b>", s_cell_bold),
        ]
    ]
    for idx, dev in enumerate(devices, start=1):
        dtype = str(dev.get("device_type", "")).lower()
        name = str(dev.get("name") or dev.get("device_id") or dtype)
        bcm_s, phys_s = _format_pin_summary(dev, steps_by_device.get(name, {}))
        bom_rows.append(
            [
                Paragraph(str(idx), s_cell),
                Paragraph(_clean_text(_FRIENDLY_PART.get(dtype, dtype)), s_cell_bold),
                Paragraph(_inline_code(name), s_cell),
                Paragraph(_clean_text(bcm_s), s_cell),
                Paragraph(_clean_text(phys_s), s_cell),
                Paragraph(_clean_text(_SAFETY_RULES.get(dtype, "Deterministic pin & teardown check.")), s_cell),
            ]
        )

    bom_tbl = Table(
        bom_rows,
        colWidths=[
            content_w * 0.05,
            content_w * 0.19,
            content_w * 0.14,
            content_w * 0.18,
            content_w * 0.16,
            content_w * 0.28,
        ],
        repeatRows=1,
    )
    bom_tbl.setStyle(
        _table_style(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _BG_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(bom_tbl)
    story.append(Spacer(1, 10))

    # 5. Step-by-Step Guided Wiring Instructions
    if assembly:
        story.append(PageBreak())
        story.append(Paragraph("Power-off layout   /   " + assembly["revision"], s_h2))
        inventory = " · ".join(
            f"{part['count']} × {part['kind']}"
            + (f" {part['value']} {'ohm' if part['kind'] == 'resistor' else 'nF'}" if part["value"] else "")
            for part in assembly["bom"]
        )
        story.append(Paragraph(inventory, s_body))
        extras = ["Pi 4B", "40-pin breakout and ribbon", "830-point board", "four-wire I2C LCD1602 (0x27)"]
        if "motor_l293d" in assembly["chapters"]:
            extras.append("DC motor")
        if "hcsr04" in assembly["chapters"]:
            extras.append("HC-SR04")
        story.append(
            Paragraph("Also needed · " + ", ".join(extras) + ". Wires include off-board connections.", s_small)
        )
        story.append(Paragraph("How to follow this guide", s_h2))
        story.append(
            Paragraph(
                _clean_text(assembly["orientation"])
                + " Within each numbered column, A through E share a strip. F through J share another. The breakout occupies columns 1–20. Leave the long edge rails unused.",
                s_body,
            )
        )
        story.append(Spacer(1, 8))
        story.append(
            Paragraph(
                "Each row matches one Assembly screen in Studio. An orange dot indicates the first visible contact of an item. A green dot indicates another contact. The two endpoint names are authoritative. Cable bends and off-board device positions are approximate.",
                s_body,
            )
        )
        story.append(Paragraph("Chapter index", s_h2))
        for chapter, label in assembly["chapters"].items():
            seq = [i for i, a in enumerate(assembly["actions"], 1) if a["chapter"] == chapter]
            story.append(Paragraph(f"<b>{seq[0]:02}–{seq[-1]:02}</b> &nbsp; {label}", s_body))
        story.append(Paragraph("What the checks cover", s_h2))
        story.append(
            Paragraph(
                "The placement check traces declared connections and checks for shared holes. It cannot measure voltage, establish component ratings or verify your board. Wiring checks are separate. Practice records simulated observations only.",
                s_body,
            )
        )
        story.append(Spacer(1, 8))
        story.append(Paragraph(_clean_text(assembly["power"]), s_body))
        story.append(Spacer(1, 8))
        story.append(Paragraph(_clean_text(assembly["lcd_check"]), s_body))
        story.extend(assembly_pages(assembly, content_w, s_h2, s_body, s_small))
        story.append(Paragraph("2. Wiring observations after assembly", s_h2))
    else:
        story.append(Paragraph("2. Step-by-Step Guided Wiring Instructions", s_h2))
    if verified_simulation and profiled:
        companion_instruction = "Copy the pairing command from Studio after you start a live wiring session."
    else:
        companion_instruction = "Open the project in Studio to practice the wiring in simulation."
    legend = Paragraph(
        "<b>LED Feedback Key (Hardware Console):</b> "
        '<font color="#1D4ED8"><b>BLUE</b></font> = Connected &amp; Linked | '
        '<font color="#B45309"><b>YELLOW</b></font> = Wire Current Step | '
        '<font color="#15803D"><b>GREEN</b></font> = Step Verified | '
        '<font color="#B91C1C"><b>RED</b></font> = Miswire / Disconnection Detected.<br/>'
        f"{companion_instruction}",
        s_small,
    )
    legend_box = Table([[legend]], colWidths=[content_w])
    legend_box.setStyle(
        _table_style(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _AMBER_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, _BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(legend_box)
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "The table gives signal jumper coordinates. Follow each component's power and ground guidance before applying power.",
            s_small,
        )
    )
    if assembly:
        story.append(
            Paragraph(
                "<b>FNK0025 common-anode console.</b> Use the matching Pi companion. Simulation and practice do not verify electrical connections. Keep motor power disconnected. Check the LCD signal levels and sonar divider before live observations.",
                s_body,
            )
        )
    elif featured_shuttle and verified_simulation:
        story.append(
            Paragraph(
                "<b>Pi 4B shuttle. Bench qualification pending.</b> Use the shared console LCD for operator messages. "
                "Leave motor power disconnected during wiring. Use a motor-rated supply with a common ground, "
                "an enable pulldown, protected sonar echo and Pi-safe SDA/SCL pull-ups. Wire the active-high stop button to 3.3 V. "
                "After the wiring check releases the pins, secure the drive and keep its power cutoff within reach. "
                f"Start {_inline_code('python3 -m piguard.bringup.shuttle_runner --hardware')} locally "
                f"and type {_inline_code('arm')} "
                "when ready. The controller appendix is the simulator version.",
                s_body,
            )
        )
    elif profiled:
        story.append(
            Paragraph(
                "<b>Pi 4B feedback-console v1 pinout.</b> The console owns BCM 5, 6, and 13 and the LCD on I2C1 at 0x27. "
                "A role marked as sharing the console LCD uses the existing display. "
                "The controller appendix is for simulation. Physical qualification is pending.",
                s_body,
            )
        )

    for step in steps:
        idx = step.get("index", "")
        total = step.get("total", len(steps))
        part_lbl = _FRIENDLY_PART.get(str(step.get("device_type", "")).lower(), str(step.get("device_type", "")))
        instr = step.get("instruction") or ""
        notes = step_wiring_notes(step["device_type"], shared_with=step.get("shared_with"))
        enables = step.get("enables") or notes["enables"]
        needed_for = step.get("needed_for") or notes["needed_for"]
        caution = step.get("caution") or notes["caution"]
        wiring_matrix = "".join(f"{_clean_text(line)}<br/>" for line in _format_wiring_signals(step))

        step_html = (
            f"<b>Step {idx}/{total}: {_clean_text(part_lbl)} ({_clean_text(step.get('device_name'))})</b> "
            f'<font color="#475569">({_clean_text(instr)})</font><br/>'
            f"{wiring_matrix}"
            f"<b>Enables:</b> {_clean_text(enables)}<br/>"
            f"<b>Why This Order Matters:</b> {_clean_text(needed_for)}<br/>"
            f'<font color="#9A3412"><b>Caution:</b> {_clean_text(caution)}</font>'
        )
        card = Table([[Paragraph(step_html, s_cell)]], colWidths=[content_w])
        card.setStyle(
            _table_style(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), _BG_LIGHT),
                    ("BOX", (0, 0), (-1, -1), 0.6, _BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(KeepTogether([card, Spacer(1, 5)]))

    # 6. Optional MCP 2.0 Safe Agent Interface Section
    next_sec = 3
    mcp_tools = (mcp_manifest or {}).get("tools") or []
    if mcp_tools:
        story.append(Spacer(1, 8))
        story.append(Paragraph("3. MCP 2.0 Safe Agent Interface (2026-07-28 Stateless)", s_h2))
        sha_short = str((mcp_manifest or {}).get("manifest_sha256") or "")[:16]
        mcp_meta = Paragraph(
            f"<b>Security Profile:</b> Stateless {_inline_code('POST /mcp')} (MCP 2026-07-28), OAuth 2.1 Resource Server "
            f"({_inline_code('RFC 9728')} + {_inline_code('RFC 8707')}), Origin validation and human approval for applicable simulated actions.<br/>"
            f"<b>Pinned Manifest Digest:</b> {_inline_code(f'{sha_short}...')} ({len(mcp_tools)} tools)<br/>"
            f"<b>Simulated worker:</b> {_inline_code(f'python3 {task_id}_piguard_mcp_server.py --transport stdio --dry-run')} "
            f"(or {_inline_code('--transport http --port 8765')})",
            s_small,
        )
        mcp_box = Table([[mcp_meta]], colWidths=[content_w])
        mcp_box.setStyle(
            _table_style(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), _BG_LIGHT),
                    ("BOX", (0, 0), (-1, -1), 0.6, _BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(mcp_box)
        story.append(Spacer(1, 6))

        mcp_rows: list[list[Any]] = [
            [
                Paragraph("<b>Tool Name</b>", s_cell_bold),
                Paragraph("<b>Bound Device</b>", s_cell_bold),
                Paragraph("<b>OAuth Scope</b>", s_cell_bold),
                Paragraph("<b>MRTR</b>", s_cell_bold),
                Paragraph("<b>Safety Envelope</b>", s_cell_bold),
            ]
        ]
        for tool in mcp_tools:
            sec = tool.get("security") or {}
            mcp_rows.append(
                [
                    Paragraph(_inline_code(tool.get("name", "")), s_cell_bold),
                    Paragraph(_clean_text(sec.get("device_name") or "System"), s_cell),
                    Paragraph(_inline_code(sec.get("required_scope", "")), s_cell),
                    Paragraph("Required" if sec.get("mrtr_approval_required") else "Auto", s_cell),
                    Paragraph(_clean_text(sec.get("safety_envelope", "")), s_cell),
                ]
            )
        mcp_tbl = Table(
            mcp_rows,
            colWidths=[content_w * 0.22, content_w * 0.16, content_w * 0.16, content_w * 0.09, content_w * 0.37],
            repeatRows=1,
        )
        mcp_tbl.setStyle(
            _table_style(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _BG_LIGHT]),
                    ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(mcp_tbl)
        next_sec = 4

    # 7. Verified Python Controller Appendix
    if (code or "").strip():
        story.append(PageBreak())
        label = "Simulation-verified Python Controller" if verified_simulation else "Python Controller for Practice"
        story.append(Paragraph(f"{next_sec}. {label} (run_controller.py)", s_h2))
        story.append(
            Paragraph(
                "The exact controller passed the server's safety and requested-behavior checks in VirtualPiBench. "
                "Physical qualification is pending."
                if verified_simulation
                else "Use this controller with the digital simulator and confirm wiring in practice mode.",
                s_small,
            )
        )
        source_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
        story.append(
            Paragraph(
                "This is a line-wrapped reading copy. Use the Python download in Safety simulation for the exact source.<br/>"
                f"<b>Controller source SHA-256:</b> {_inline_code(source_hash)}",
                s_small,
            )
        )
        story.append(Spacer(1, 6))
        story.append(Preformatted(_wrap_code(code), s_code))

    def _draw_footer(canvas_obj: Any, _doc: Any) -> None:
        canvas_obj.saveState()
        canvas_obj.setFont(_FONT_TEXT, 8)
        canvas_obj.setFillColor(_MUTED)
        footer_txt = f"PiGuard Safe-by-Design Guide  |  {clean_title[:56]}  |  Page {_doc.page}"
        canvas_obj.drawString(0.6 * inch, 0.38 * inch, footer_txt)
        canvas_obj.drawRightString(letter[0] - 0.6 * inch, 0.38 * inch, date_str)
        canvas_obj.restoreState()

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return buf.getvalue()
