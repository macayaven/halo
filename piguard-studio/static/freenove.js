// Read-only assembly cursor. Moving it never submits a practice or a Pi observation.
const el = (id) => document.getElementById(id);
export const consolePlan = JSON.parse(globalThis.document?.getElementById("kit-plan")?.textContent || "null");
export const kitCommand = () => (consolePlan ? "PIGUARD_KIT=fnk0025 " : "");
const tones = {
  red: "#d53c32",
  green: "#16884e",
  blue: "#1868c0",
  yellow: "#cc8700",
  black: "#273131",
  orange: "#ec6823",
  brown: "#955024",
  white: "#697d92",
};
const pointText = (a) =>
  a.kind === "dip" ? "E34–E41   /   F41–F34" : a.points.join(a.kind === "wire" ? "  →  " : "   ·   ");
function setupInstructions(plan) {
  const consoleParts = plan.actions.filter((a) => a.chapter === "console");
  const bullets = (ul, lines) =>
    ul.replaceChildren(
      ...lines.map((text) => {
        const li = document.createElement("li");
        li.textContent = text;
        return li;
      }),
    );
  const items = (id) => el(id).parentNode.querySelector("ul");
  const rgb = consoleParts.map((a) => a.title + " · " + pointText(a));
  const lcd = plan.actions.filter((a) => a.chapter === "lcd1602")
    .map((a) => "Pin " + a.header_pin + " · " + a.title + " · " + pointText(a));
  bullets(items("setup-lcd"), [
    "Use the four-pin header on the Freenove 1602IIC. Locate the printed 1 beside GND.",
    ...lcd, plan.lcd_check,
  ]);
  const breakout = document.querySelector(".setup-breakout-note");
  breakout.replaceChildren("Seat the breakout across the center gap. Leave the ribbon unplugged at the Pi during assembly. ", breakout.querySelector("a"));
  bullets(items("setup-rgb"), [plan.orientation, consoleParts[0].detail, ...rgb]);
  bullets(items("project-breadboard"), [
    plan.orientation,
    plan.power,
    "For the shuttle, start with the loose RGB LED. Place the bridge at E34 only after the RGB section. Use Wiring checks to rehearse the five observations separately.",
  ]);
  el("setup-reference-title").textContent = "FNK0025  ·  Console preview";
  const fallback = el("setup-wiring-diagram");
  const [lcdList, rgbList] = fallback.querySelectorAll("ul");
  [lcdList, rgbList].forEach((ul) => {
    ul.className = "guide-bullets";
  });
  lcdList.setAttribute("aria-label", "Four-pin LCD connections");
  bullets(lcdList, [...lcd, plan.lcd_check]);
  bullets(rgbList, rgb);
  el("setup-diagram-led").nextElementSibling.textContent = "Common anode · 3.3 V · active low";
  el("setup-diagram-project").closest("section").querySelector("img").hidden = true;
  el("setup-diagram-project").nextElementSibling.textContent = plan.orientation;
  el("setup-lcd").textContent = "1. LCD1602 · four wires";
  el("setup-rgb").textContent = "2. Common-anode RGB";
  el("shuttle-handoff").querySelector("p").textContent =
    "The console has released the pins and display. Drive qualification is pending. Keep motor power disconnected " +
    "until you have independently checked the supply, stall current, sensor readings and stop input.";
}
if (consolePlan) setupInstructions(consolePlan);

// Small orthographic insertion views. Keep distant jumper ends readable as two separate crops.
function diagram(a) {
  const holes = a.points.filter((p) => !p.includes("."));
  const cols = holes.map((p) => +p.slice(1));
  const split = a.points.length === 2 && (holes.length < 2 || Math.max(...cols) - Math.min(...cols) > 9);
  const color = tones[a.color] || "#157553";
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 430 170");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", a.title + " " + pointText(a));
  let out = "";
  const label = (x, y, text, size = 12, fill = "#43574d") =>
    `<text font-family="Geist Mono,monospace" font-size="${size}" text-anchor="middle" fill="${fill}" x="${x}" y="${y}">${text}</text>`;
  function plot(points, cx, width) {
    if (points[0].includes(".")) {
      const [part, pin] = points[0].split(".");
      if (part === "LCD") {
        out += `<rect x="${cx - 84}" y="7" width="168" height="156" rx="9" fill="#204b3c"/>`;
        out += label(cx, 28, "LCD  ·  1602IIC", 13, "#d4ecdf");
        for (const lead of plan.actions.filter((item) => item.chapter === "lcd1602")) {
          const y = 25 + lead.header_pin * 29;
          const active = lead === a;
          const text = active ? "#153b2a" : "#c2d8ca";
          if (active) out += `<rect x="${cx-79}" y="${y-14}" width="158" height="27" rx="5" fill="#f3f5e9"/>`;
          out += `<circle cx="${cx-58}" cy="${y-1}" r="7" stroke="#fff" stroke-width="1.2" fill="${active ? color : "#82998e"}"/>`;
          out += label(cx-30, y+4, lead.header_pin, 14, text);
          out += label(cx+27, y+4, lead.points[1].slice(4), 16, text);
        }
        return;
      }
      out += `<rect x="${cx - 79}" y="41" width="158" height="90" rx="8" fill="#204b3c"/>`;
      out += label(cx, 69, part, 14, "#d4ecdf") + label(cx, 106, pin, 25, "#fff");
      return;
    }
    const numbers = points.map((p) => +p.slice(1));
    const lo = Math.min(...numbers),
      hi = Math.max(...numbers);
    const n = Math.min(13, Math.max(split ? 5 : 9, hi - lo + 3));
    const first = Math.max(1, Math.min(64 - n, Math.floor((hi + lo - n + 1) / 2)));
    const pitch = Math.min(33, (width - 44) / n);
    const x = (col) => cx + (col - first - (n - 1) / 2) * pitch;
    const y = (r) => 25 + r * 13 + (r >= 5 ? 15 : 0);
    out += `<rect x="${cx - width / 2 + 6}" y="83" width="${width - 12}" height="15" rx="3" fill="#d9ddcf"/>`;
    for (let i = first; i < first + n; i++) {
      out += label(x(i), 13, i, 11, numbers.includes(i) ? "#13271e" : "#69756c");
      for (let j = 0; j < 10; j++) {
        const key = "JIHGFEDCBA"[j] + i;
        const blocked = i <= 20 && j >= 3 && j <= 6;
        out += `<circle cx="${x(i)}" cy="${y(j)}" r="${blocked ? 4 : 2.6}" fill="${blocked ? "#6f87a4" : "#b9bdb3"}"/>`;
        if (i !== first) continue;
        out +=
          label(cx - width / 2 + 12, y(j) + 4, key[0], 11) + label(cx + width / 2 - 12, y(j) + 4, key[0], 11);
      }
    }
    const xy = (p) => [x(+p.slice(1)), y("JIHGFEDCBA".indexOf(p[0]))];
    if (a.kind === "dip") {
      out += `<rect x="${x(34) - 13}" y="80" width="${7 * pitch + 26}" height="22" rx="4" fill="#25342f"/>
        <circle cx="${x(34) - 12}" cy="91" r="5" fill="#d9ddcf"/>`;
      out += label(cx, 95, "L293D   ·   NOTCH LEFT", 11, "#fff");
    } else if ((a.kind === "wire" && !split) || a.kind === "resistor" || a.kind === "cap") {
      const [[x1, y1], [x2, y2]] = points.map(xy);
      out += `<path d="M${x1},${y1} L${x2},${y2}" stroke="${color}" stroke-width="3"/>`;
      if (a.kind === "resistor")
        out += `<rect x="${(x1 + x2) / 2 - 23}" y="${y1 - 5}" width="46" height="10" fill="#559fc9" rx="4"/>`;
    }
    points.forEach((p) => {
      const idx = a.points.indexOf(p);
      const [px, py] = xy(p);
      const name = a.kind === "dip" ? idx + 1 : a.labels?.[idx] || "";
      const tint = a.kind === "dip" && !idx ? "#c44c13" : color;
      out += `<circle cx="${px}" cy="${py}" r="8" stroke="#fff" stroke-width="1.5" fill="${tint}"/>`;
      out += label(px, py + 3.3, name, 9.5, "#fff");
    });
  }
  if (split) {
    plot([a.points[0]], 104, 200);
    plot([a.points[1]], 326, 200);
    out += label(215, 97, "→", 24, color);
  } else plot(a.points, 215, 390);
  // Only fixed terminal names, numeric indices and package markings from the kit schema enter this SVG.
  svg.innerHTML = out;
  return svg;
}

let cursor = 0,
  plan,
  checking = false,
  wide = false,
  refresh,
  key,
  paired;
function render() {
  const active = plan && !checking;
  el("wf-pane-3").classList.toggle("kit-building", Boolean(active));
  el("kit-modes").hidden = !plan;
  el("kit-card").hidden = !active;
  el("kit-camera").hidden = !active;
  if (!plan) return;
  el("kit-build").disabled = paired;
  el("kit-build").setAttribute("aria-pressed", String(!checking));
  el("kit-checks").setAttribute("aria-pressed", String(checking));
  el("kit-revision").textContent =
    plan.revision + "   ·   " + (checking ? "Separate observations" : "Power off");
  if (checking) return;
  const a = plan.actions[cursor],
    next = plan.actions[cursor + 1];
  el("kit-chapter").value = a.chapter;
  el("kit-counter").textContent = `${cursor + 1} / ${plan.actions.length}`;
  el("kit-progress").max = plan.actions.length;
  el("kit-progress").value = cursor + 1;
  el("kit-prev").disabled = cursor === 0;
  el("kit-next").textContent = next ? "Next" : "Review checks";
  el("kit-kicker").textContent = "FNK0025   /   " + (a.color ? a.color + " jumper" : a.id);
  el("kit-title").textContent = a.title;
  el("kit-points").textContent = pointText(a);
  el("kit-detail").textContent = a.detail;
  const lcd = a.chapter === "lcd1602";
  el("kit-note").textContent = lcd ? plan.lcd_check : (!cursor ? plan.orientation + " " : "") + plan.power;
  el("kit-note").classList.toggle("hold", lcd);
  el("kit-diagram").replaceChildren(diagram(a));
  el("kit-camera").textContent = wide ? "Focus on part" : "Full bench";
}
function change(offset) {
  if (offset >= plan.actions.length) checking = true;
  else cursor = Math.max(offset, 0);
  render();
  refresh();
}
export function showKit(st, live, redraw) {
  plan = st.assembly;
  paired = live;
  refresh = redraw;
  const id = plan && JSON.stringify(plan.actions.map((a) => a.id));
  if (key !== id) {
    key = id;
    cursor = 0;
    checking = false;
    wide = false;
    if (plan)
      el("kit-chapter").replaceChildren(
        ...Object.entries(plan.chapters).map(([v, t], i) => new Option(`${i + 1}. ${t}`, v)),
      );
  }
  if (live) checking = true;
  render();
}
export function seekKit(position) {
  if (plan && !paired && position > 0 && position <= plan.actions.length) {
    checking = false;
    change(position - 1);
    el("kit-modes").scrollIntoView({ block: "start", behavior: "instant" });
  }
}
export function kitView(st) {
  if (!st?.assembly) return st;
  return { ...st, preview: checking ? null : cursor, overview: checking || wide };
}
if (globalThis.document?.getElementById("kit-card")) {
  el("kit-next").onclick = () => change(cursor + 1);
  el("kit-prev").onclick = () => change(cursor - 1);
  el("kit-chapter").onchange = (e) => change(plan.actions.findIndex((a) => a.chapter === e.target.value));
  el("kit-checks").onclick = () => {
    checking = true;
    change(cursor);
  };
  el("kit-build").onclick = () => {
    checking = false;
    change(cursor);
  };
  el("kit-camera").onclick = () => {
    wide = !wide;
    change(cursor);
  };
}
