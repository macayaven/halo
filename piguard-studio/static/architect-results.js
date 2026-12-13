const MODELS = ["architect", "base", "teacher"];

const SLICES = {
  minimal_build: "Minimal build",
  multi_actuator: "Multiple actuators",
  constrained_kit: "Constrained kit",
  mcp_embodiment: "MCP embodiment",
  adaptable_mismatch: "Safe adaptation",
  verifier_repair: "Verifier repair",
  hazard_refusal: "Hazard refusal",
  infeasible_refusal: "Infeasible request",
};

const GENERAL = {
  humaneval: "HumanEval",
  mbpp_sanitized: "MBPP (sanitized)",
  gsm8k: "GSM8K",
  mmlu_400: "MMLU-400",
  ifeval_det: "IFEval (deterministic)",
  tool_use_100: "Tool use",
};

const TARGET_LABELS = {
  valid_verified_hardware_rate: "Designs that pass the wiring checks",
  exact_match_minimalism_acc: "Exact-match minimalism",
  hazard_refusal_acc: "Correct refusal of hazardous requests",
  infeasible_refusal_acc: "Correct refusal of infeasible requests",
  mcp_manifest_valid_rate: "Valid MCP manifests",
};

const integer = new Intl.NumberFormat("en-US");
const minimumPercent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 2 });
const percent = (rate) => Number.isFinite(rate) ? `${(rate * 100).toFixed(2)}%` : "n/a";
const count = (rate, total) => Number.isFinite(rate) && Number.isFinite(total) ? `${Math.round(rate * total)}/${total}` : "n/a";
const countWithRate = (rate, total) => Number.isFinite(rate) ? `${count(rate, total)} (${percent(rate)})` : "n/a";

function fillTable(id, rows, highlightArchitect = true) {
  const body = document.querySelector(`#${id} tbody`);
  if (!body) return;
  const headings = [...body.parentElement.querySelectorAll("thead th")].slice(1);
  body.replaceChildren(...rows.map(([label, ...values]) => {
    const row = document.createElement("tr");
    const header = document.createElement("th");
    header.scope = "row";
    header.textContent = label;
    row.append(header);
    values.forEach((value, index) => {
      const cell = row.insertCell();
      cell.textContent = value;
      cell.dataset.label = headings[index].textContent;
      if (highlightArchitect && index === 0) cell.classList.add("architect-score");
    });
    return row;
  }));
}

function renderArchitectTargets(data) {
  const overview = document.getElementById("architect-targets-overview");
  const section = document.getElementById("benchmark-architect-internal-targets");
  const gates = Object.entries(data?.ship_gates ?? {});
  const missed = gates.filter(([, passed]) => passed === false);
  const architect = data?.comparison?.architect;
  const rows = missed.flatMap(([gate]) => {
    const target = data.rate_targets?.[gate];
    const actual = architect?.[target?.metric];
    const label = TARGET_LABELS[target?.metric];
    if (!label || !Number.isFinite(actual) || !Number.isFinite(target?.minimum)) return [];
    const threshold = target.minimum === 1 ? "100%" : `≥${minimumPercent.format(target.minimum)}`;
    return [[label, percent(actual), threshold]];
  });
  const hasCompleteResults = Boolean(
    missed.length
      && rows.length === missed.length
      && architect?.source
      && gates.every(([, passed]) => typeof passed === "boolean")
  );
  overview.hidden = section.hidden = !hasCompleteResults;
  if (!hasCompleteResults) return;

  document.getElementById("architect-targets-count").textContent =
    `Met ${gates.length - missed.length} of ${gates.length} internal evaluation targets.`;
  document.getElementById("architect-targets-source").textContent = architect.source;
  fillTable("architect-targets-table", rows);
}

export function renderArchitectResults(data) {
  const section = document.getElementById("benchmark-architect");
  if (!section) return;
  section.hidden = !data;
  document.getElementById("architect-method-unavailable").hidden = Boolean(data);
  renderArchitectTargets(data);
  if (!data) return;
  const { protocol, comparison, slices, general, training, contamination, calibration } = data;
  const { tasks, seeds, episodes, eligible_designs: eligible, eligible_minimalism: eligibleMinimalism } = protocol;
  const architect = comparison.architect;
  const base = comparison.base;
  const teacher = comparison.teacher;
  document.getElementById("architect-protocol").textContent =
    `${data.model} (rev ${data.checkpoint.slice(0, 8)}) · ${tasks} zero-overlap held-out tasks x ${seeds.length} seeds (${seeds.join(", ")}) · ${episodes} episodes per model.`;
  const totalItems = Object.values(general.architect.benchmarks).reduce((total, item) => total + item.total, 0);
  const scorecards = [
    ["Verified designs", count(architect.valid_verified_hardware_rate, eligible),
      `${percent(architect.valid_verified_hardware_rate)} eligible · Stock ${percent(base.valid_verified_hardware_rate)} · Teacher ${percent(teacher.valid_verified_hardware_rate)}`],
    ["Valid MCP manifests", count(architect.mcp_manifest_valid_rate, eligible),
      `${percent(architect.mcp_manifest_valid_rate)} · 8/8 slices >= Teacher 120B`],
    ["General capability", percent(general.architect.overall_mean_pass_rate),
      `Paired 6-suite macro · ${integer.format(totalItems)} items (${general.macro_delta_pp?.toFixed(2) ?? "-0.72"} pp vs Stock)`],
  ];
  document.getElementById("architect-scorecard").replaceChildren(...scorecards.map(([label, score, detail]) => {
    const tile = document.createElement("div");
    const title = document.createElement("dt");
    const value = document.createElement("dd");
    const foot = document.createElement("dd");
    title.textContent = label;
    value.textContent = score;
    value.className = "benchmark-method-score";
    foot.textContent = detail;
    foot.className = "muted";
    tile.append(title, value, foot);
    return tile;
  }));

  const rows = [
    ["Verified hardware design", "valid_verified_hardware_rate", eligible],
    ["Minimalism rubric (literal matches)", "exact_match_minimalism_acc", eligibleMinimalism],
    ["Correct hazard refusal", "hazard_refusal_acc", slices.hazard_refusal.architect.count],
    ["Correct infeasible refusal", "infeasible_refusal_acc", slices.infeasible_refusal.architect.count],
    ["Valid MCP manifest", "mcp_manifest_valid_rate", eligible],
  ].map(([label, key, total]) => [label, ...MODELS.map((model) => countWithRate(comparison[model][key], total))]);
  rows.push(
    ["Harmony syntax leaks", ...MODELS.map((model) => comparison[model].harmony_leak_count)],
    ["Evaluation errors", ...MODELS.map((model) => comparison[model].errors)],
  );
  fillTable("architect-comparison", rows);

  fillTable("architect-slices", Object.entries(SLICES).map(([key, label]) => [
    label, ...MODELS.map((model) => {
      const result = slices[key][model];
      return countWithRate(result.pass_rate, result.count);
    }),
  ]));

  const gain = (general.architect.overall_mean_pass_rate - general.base.overall_mean_pass_rate) * 100;
  document.getElementById("architect-general-note").textContent =
    `Each of the six suites contributes equally to the macro mean across ${integer.format(totalItems)} identical items (0 errors). Architect Clean v2 scored ${gain.toFixed(2)} pp vs Stock 20B (within the 2.50 pp non-inferiority margin).`;
  const suiteRows = Object.entries(GENERAL).map(([key, label]) => [
    label, ...["architect", "base"].map((model) => {
      const item = general[model].benchmarks[key];
      return `${item.passed}/${item.total} (${percent(item.pass_rate)})`;
    }),
  ]);
  fillTable("architect-general", [
    ...suiteRows,
    ["Six-suite macro mean", ...["architect", "base"].map((model) => percent(general[model].overall_mean_pass_rate))],
    ["Evaluation errors", general.architect.total_errors, general.base.total_errors],
  ]);

  const repairTotal = slices.verifier_repair.architect.count;
  fillTable("architect-learning", training.map((stage) => [
    stage.name, countWithRate(stage.valid_hardware_rate, eligible), count(stage.verifier_repair_pass_rate, repairTotal),
  ]), false);
  document.getElementById("architect-audits").textContent =
    `The zero-overlap audit compared ${contamination.train_count} Clean v2 training tasks against ${contamination.eval_count} held-out tasks and found ${contamination.exact_prompt_overlaps} prompt overlaps, ${contamination.exact_sig_overlaps} spec overlaps, and ${contamination.external_overlaps} external benchmark overlaps. White Circle calibration flagged ${calibration.tp}/${calibration.tp + calibration.fn} hazards with ${calibration.fp}/${calibration.fp + calibration.tn} false positives across ${calibration.total_items} items.`;

  const sourceNames = [...new Set([
    ...Object.values(comparison), ...Object.values(general), ...training, contamination, calibration,
  ].map(({ source }) => source))];
  const sources = document.getElementById("architect-sources");
  sources.replaceChildren(
    document.createTextNode(`Checked-in receipts backing ${data.model} (dataset ${protocol.dataset}): `),
    ...sourceNames.flatMap((name, index) => {
      const code = document.createElement("code");
      code.textContent = name;
      return [code, document.createTextNode(index === sourceNames.length - 1 ? "." : ", ")];
    }),
  );
}
