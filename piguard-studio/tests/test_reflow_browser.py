"""The header and in-page links reflow when a narrow window is zoomed or its text is enlarged."""

import pytest
from test_workbench_browser import playwright

ROUTES = [
    "#workbench",
    "#replay?task=blind_seismic_009&scenario=blind1_hidden_double_quake",
    "#benchmarks",
    "#guides",
    "#hardware",
    "#credits",
]


MEASURE = r"""() => {
  const viewport = document.documentElement.clientWidth;
  const box = (element) => {
    const { left, right, top, bottom } = element.getBoundingClientRect();
    return { left, right, top, bottom, name: (element.getAttribute("aria-label") || element.textContent).trim() };
  };
  const shown = (element) => element.getClientRects().length > 0 && getComputedStyle(element).visibility !== "hidden";
  const controls = [...document.querySelectorAll(
    ".topbar a, .topbar button, .route-contents a, #kit-toggle-label, .hero-actions :is(a, button)",
  )].filter(shown);
  const links = controls.map(box);
  const escapedLabels = controls.filter((element) => {
    const { left, right } = box(element);
    const range = document.createRange();
    range.selectNodeContents(element);
    return [...range.getClientRects()].some(rect => rect.width > 0 && (rect.left < left - 0.5 || rect.right > right + 0.5));
  }).map(element => box(element).name);
  const overlap = (a, b) => a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5;
  const header = [...document.querySelectorAll(".topbar a, .topbar button")].filter(shown).map(box);
  const collisions = [];
  header.forEach((first, index) => header.slice(index + 1).forEach((second) => {
    if (overlap(first, second)) collisions.push(`${first.name} / ${second.name}`);
  }));
  return {
    viewport,
    page: document.documentElement.scrollWidth,
    outside: links.filter(({ left, right }) => left < -0.5 || right > viewport + 0.5).map(({ name, right }) => `${name} (${Math.round(right)})`),
    escapedLabels,
    collisions,
    header: header.length,
  };
}"""

HEADING_FIT = r"""heading => {
  const { left, right, width } = heading.getBoundingClientRect();
  const bounds = heading.closest(".route-header, .product-hero").getBoundingClientRect();
  const visibleLeft = Math.max(left, bounds.left, 0);
  const visibleRight = Math.min(right, bounds.right, document.documentElement.clientWidth);
  const walker = document.createTreeWalker(heading, NodeFilter.SHOW_TEXT);
  const clipped = [];
  const broken = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    for (const word of node.data.matchAll(/\S+/g)) {
      const range = document.createRange();
      range.setStart(node, word.index);
      range.setEnd(node, word.index + word[0].length);
      const fragments = [...range.getClientRects()].filter(({ width }) => width > 0);
      if (fragments.some(rect => rect.left < visibleLeft - 0.5 || rect.right > visibleRight + 0.5)) {
        clipped.push(word[0]);
      }
      if (new Set(fragments.map(({ top }) => Math.round(top))).size > 1) {
        // A single word can wrap when it cannot fit on a whole line at the chosen text size.
        const ruler = document.createElement("span");
        ruler.style.cssText = "position: fixed; visibility: hidden; white-space: nowrap";
        ruler.textContent = word[0];
        heading.append(ruler);
        if (ruler.getBoundingClientRect().width <= width + 0.5) broken.push(word[0]);
        ruler.remove();
      }
    }
  }
  return { clipped, broken };
}"""


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("width", "text_percent"),
    [(160, 100), (320, 200)],
    ids=["320px at 200% browser zoom", "320px with 200% text size"],
)
def test_header_and_links_reflow_in_a_narrow_window(page, studio_url, width, text_percent, route):
    # Full-page zoom halves the CSS viewport. Text-only enlargement leaves it at 320 CSS px.
    page.set_viewport_size({"width": width, "height": width * 2})
    page.goto(f"{studio_url}/{route}")
    playwright.expect(page.get_by_role("navigation", name="Primary")).to_be_visible()
    heading = page.locator("[data-studio-view]:not([hidden]) h1").first
    playwright.expect(heading).to_be_visible()
    page.evaluate("size => document.documentElement.style.fontSize = `${size}%`", text_percent)
    page.wait_for_timeout(400)

    measured = page.evaluate(MEASURE)
    # Brand link, four primary links and the theme control.
    assert measured["header"] == 6
    assert measured["collisions"] == [], "Header controls overlap"
    assert measured["outside"] == [], f"Links leave the {measured['viewport']} px viewport"
    assert measured["escapedLabels"] == [], "Control labels leave their boxes"
    assert measured["page"] <= measured["viewport"], f"Page needs {measured['page']} px"
    heading_fit = heading.evaluate(HEADING_FIT)
    assert heading_fit["clipped"] == [], "Heading text leaves its box"
    assert heading_fit["broken"] == [], "Heading breaks a word that fits on one line"
