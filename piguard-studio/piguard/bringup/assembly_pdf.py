"""Printable pages from the validated FNK0025 action sequence."""

from itertools import groupby
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.platypus import PageBreak, Paragraph, Spacer, Table, TableStyle

INK = colors.HexColor("#183D32")
GREEN = colors.HexColor("#19724E")
AMBER = colors.HexColor("#9E431C")
PALE = colors.HexColor("#EFF3EC")


def _diagram(actions, width):
    board = Drawing(width, 128)
    lcd = actions[0]["chapter"] == "lcd1602"
    grid_width = width * 0.55 if lcd else width
    holes = [p for a in actions for p in a["points"] if "." not in p and int(p[1:]) > 20]
    lo = max(21, min((int(p[1:]) for p in holes), default=21) - 1)
    hi = min(63, max((int(p[1:]) for p in holes), default=35) + 1)
    if not holes:
        lo, hi = 1, 5
    dx = min(35, (grid_width - 64) / (hi - lo + 1))

    def x(c):
        return grid_width / 2 + (c - (lo + hi) / 2) * dx

    def y(r):
        return 105 - r * 9.5 - (11 if r >= 5 else 0)

    def text(xx, yy, s, size=8, fill=INK):
        board.add(
            String(
                xx,
                yy,
                str(s),
                textAnchor="middle",
                fontName="PiGuardSans-Bold",
                fontSize=size,
                fillColor=fill,
            )
        )

    board.add(Rect(0, 0, width, 128, rx=7, ry=7, fillColor=PALE, strokeColor=None))
    board.add(Rect(5, 51, grid_width - 10, 12, fillColor=colors.HexColor("#D4DFD6"), strokeColor=None))
    if lcd:
        left = grid_width + 12
        board.add(Rect(left, 6, width - left - 8, 116, rx=5, ry=5, fillColor=INK, strokeColor=None))
        text((width + left) / 2 - 4, 105, "1602IIC   /   FOUR-PIN HEADER", 8, colors.white)
        for a in actions:
            pin = a["header_pin"]
            yy = 108 - 20 * pin
            board.add(Circle(left + 22, yy, 4.7, fillColor=GREEN, strokeColor=colors.white, strokeWidth=0.6))
            text(left + 45, yy - 3, pin, 9, colors.white)
            text(left + 87, yy - 3, a["points"][1].split(".")[1], 9, colors.white)
            text(width - 47, yy - 3, a["points"][0], 9, PALE)
    cells = {}
    for c in range(lo, hi + 1):
        text(x(c), 116, c)
        for i, row in enumerate("JIHGFEDCBA"):
            if c == lo:
                text(14, y(i) - 2.5, row)
                text(grid_width - 14, y(i) - 2.5, row)
            cells[row + str(c)] = (x(c), y(i))
            board.add(Circle(x(c), y(i), 1.85, fillColor=colors.HexColor("#A3B4AC"), strokeColor=None))
    for a in actions:
        pts = [cells[p] for p in a["points"] if p in cells]
        if a["kind"] == "dip":
            board.add(Rect(pts[0][0] - 6, 51, pts[7][0] - pts[0][0] + 12, 12, fillColor=INK, strokeColor=None))
            text(width / 2, 54.7, "L293D   /   NOTCH LEFT", 7, colors.white)
        elif len(pts) == 2 and a["kind"] in {"resistor", "cap"}:
            board.add(Line(*pts[0], *pts[1], strokeWidth=1.6, strokeColor=GREEN))
        for i, (xx, yy) in enumerate(pts):
            board.add(
                Circle(
                    xx,
                    yy,
                    4.7,
                    fillColor=AMBER if i == 0 else GREEN,
                    strokeColor=colors.white,
                    strokeWidth=0.5,
                )
            )
            if a["kind"] == "dip":
                text(xx, yy - 2, i + 1, 5.8, colors.white)
            elif "labels" in a:
                text(xx, yy - 2, a["labels"][i], 6, colors.white)
    return board


def assembly_pages(plan, width, heading, body, small):
    pages = []
    groups = groupby(enumerate(plan["actions"], 1), key=lambda entry: entry[1]["chapter"])
    for chapter, items in groups:
        rows = list(items)
        # Keep each chunk intact, including the complete DIP orientation and leg list.
        for start in range(0, len(rows), 9):
            chunk = rows[start : start + 9]
            actions = [a for _, a in chunk]
            first, last = chunk[0][0], chunk[-1][0]
            pages.extend(
                [
                    PageBreak(),
                    Paragraph(
                        f"<b>{plan['revision']} &nbsp; / &nbsp; POWER OFF &nbsp; / &nbsp; {first:02}–{last:02} OF {len(plan['actions'])}</b>",
                        small,
                    ),
                    Paragraph(escape(plan["chapters"][chapter]), heading),
                    Paragraph(escape(plan["orientation"]), small),
                    Spacer(1, 8),
                    _diagram(actions, width),
                    Spacer(1, 4),
                    Paragraph(
                        "Match pin 1 on the four-pin side connector to GND. Leave the sixteen solder pads alone."
                        if chapter == "lcd1602"
                        else "Board detail. Dots mark the holes used on this page within the numbered range shown. Off-board leads are named below.",
                        small,
                    ),
                    Spacer(1, 9),
                ]
            )
            data = [["NO.", "PART OR CONNECTION", "ENDPOINTS"]]
            for i, a in chunk:
                name = escape(a["title"])
                detail = escape(a["detail"])
                if a.get("color"):
                    name += f' <font color="#557166">/ {a["color"]}</font>'
                points = "  /  ".join(a["points"])
                if a["kind"] == "dip":
                    # Compact two rows of eight positions, indexed in physical pin order.
                    points = (
                        "1–8 &nbsp; " + " ".join(a["points"][:8]) + "<br/>9–16 &nbsp; " + " ".join(a["points"][8:])
                    )
                data.append(
                    [
                        f"{i:02}",
                        Paragraph(f"<b>{name}</b><br/>{detail}", small),
                        Paragraph(f"<b>{points}</b>", body),
                    ]
                )
            table = Table(data, colWidths=[33, width - 220, 187])
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), INK),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("FONTNAME", (0, 0), (-1, -1), "PiGuardSans-Bold"),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                        ("TEXTCOLOR", (0, 1), (0, -1), GREEN),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            pages.extend([table, Spacer(1, 9)])
            if chapter == "lcd1602":
                pages.append(Paragraph(f'<font color="#963716"><b>{escape(plan["lcd_check"])}</b></font>', body))
            if actions[0]["kind"] == "dip":
                pages.append(
                    Paragraph(
                        "Pin functions in order, 1 to 16. "
                        + " · ".join(escape(s) for s in actions[0]["labels"])
                        + ". Leave outputs 11 and 14 open.",
                        small,
                    )
                )
            pages.append(Paragraph(escape(plan["power"]), small))
    return pages + [PageBreak()]
