"""The browser tab icon draws the same mark as the header logo."""

import re
from pathlib import Path
from urllib.parse import unquote

INDEX = Path(__file__).resolve().parents[1] / "static" / "index.html"


def _shapes(svg):
    return re.findall(r"""\sd=["']([^"']+)["']""", svg)


def _colors(svg):
    return {color.lower() for color in re.findall(r"#[0-9a-fA-F]{6}\b", svg)}


def test_tab_icon_draws_the_header_mark():
    html = INDEX.read_text(encoding="utf-8")
    icon = unquote(re.search(r'<link rel="icon"[^>]*href="data:image/svg\+xml,([^"]+)"', html).group(1))
    logo = re.search(r'<svg class="brand-logo-svg".*?</svg>', html, re.S).group(0)

    assert _shapes(icon) == _shapes(logo)
    assert _colors(icon) == _colors(logo)
    assert "<rect" in icon and "<rect" in logo
