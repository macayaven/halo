/* The benchmark endpoint supplies Clean v2 scores, counts, and pinned provenance. */
const benchmarkControllerName = "PiGuard Controller";
const benchmarkArchitectName = "PiGuard Architect";
const benchmarkBaseName = "Original GPT-OSS-20B";
const benchmarkTeacherName = "GPT-OSS-120B reference";
const benchmarkFamilyNames = {
  blind_badge_stepper_dispenser: "Badge dispenser",
  blind_seismic_conveyor: "Seismic conveyor",
  blind_dual_zone_vent: "Dual-zone vent",
  blind_optical_sentry_turret: "Optical tracking turret",
};
const benchmarkModelLabels = new Map([
  ["Stock 20B", benchmarkBaseName],
  ["Stock 20B (unsloth/gpt-oss-20b-BF16)", benchmarkBaseName],
  ["Teacher 120B", benchmarkTeacherName],
  ["Clean v2.1 (w95)", benchmarkControllerName],
  ["Clean v2.1 (w95) [Champion]", benchmarkControllerName],
  ["Controller Clean v2.1 [Champion]", benchmarkControllerName],
  ["Clean v2 (w90) [Champion]", benchmarkArchitectName],
  ["Architect Clean v2 (w90)", benchmarkArchitectName],
  ["Architect Clean v2 [Champion]", benchmarkArchitectName],
  ["Clean v2.0 (w85)", "Earlier Controller · Clean v2.0 (w85)"],
  ["Clean v2.1 WARP (a85)", "Controller trial · Clean v2.1 WARP (a85)"],
  ["Stage 3B (w85, rejected)", "Controller trial · Stage 3B (w85, rejected)"],
  ["Clean v2.1 (w92)", "Architect trial · Clean v2.1 (w92)"],
  ["Stage 3A (w85, rejected)", "Architect trial · Stage 3A (w85, rejected)"],
  ["Stock 20B -> Stock 20B (post-fix)", `${benchmarkBaseName} at both steps (after fix)`],
  ["Clean v2 Arch -> Clean v2.1 Ctrl [Kept]", `${benchmarkArchitectName} → ${benchmarkControllerName}`],
]);
const benchmarkReleaseVersions = new Map([
  ["41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7", `${benchmarkControllerName} (Clean v2.1)`],
  ["45055d389f63b728aa80cd2da724f4e97c916346", `${benchmarkArchitectName} (Clean v2)`],
]);

function evidenceElement(id) { return document.getElementById(id); }
function benchmarkNumber(value, digits = 4) {
  return Number.isFinite(value) ? value.toFixed(digits) : "n/a";
}
function benchmarkPercent(value, digits = 2) {
  return Number.isFinite(value) ? `${benchmarkNumber(value * 100, digits)}%` : "n/a";
}
function benchmarkSigned(value, digits = 4) {
  return Number.isFinite(value) ? `${value > 0 ? "+" : ""}${benchmarkNumber(value, digits)}` : "n/a";
}
function benchmarkEpisodes(forensics, metric, label) {
  return Number.isFinite(forensics?.[metric]) && Number.isFinite(forensics?.N)
    ? `${forensics[metric]}/${forensics.N}${label ? ` ${label}` : ""}` : `${label ? `${label} ` : ""}unavailable`;
}
function benchmarkRows(id, rows, columns, champion) {
  const body = evidenceElement(id);
  if (!body) return;
  body.replaceChildren(...rows.map(([name, item]) => {
    const row = document.createElement("tr");
    if (name === champion) row.className = "row-champion";
    const header = document.createElement("th");
    header.scope = "row";
    header.textContent = benchmarkModelLabels.get(name) || name;
    row.append(header);
    for (const [label, value] of columns) {
      const cell = document.createElement("td");
      cell.dataset.label = label;
      cell.textContent = value(item);
      row.append(cell);
    }
    return row;
  }));
}

function renderReviewedBenchmarkProvenance(data) {
  const reviewed = data.reviewed_claims;
  const qualification = evidenceElement("research-reviewed-qualification");
  if (qualification) {
    qualification.textContent = reviewed?.qualification || "";
    qualification.hidden = !qualification.textContent;
  }
  const list = evidenceElement("research-reviewed-revisions");
  if (!list) return;
  const controllerRevision = reviewed?.weights?.controller;
  const architectRevision = reviewed?.weights?.architect;
  const controllerLabel = benchmarkReleaseVersions.get(controllerRevision) || data.champion || "Controller checkpoint";
  const architectLabel = benchmarkReleaseVersions.get(architectRevision) || data.architect_champion || "Architect checkpoint";
  const revisions = [
    ["Evaluation dataset revision", reviewed?.eval_dataset_revision],
    [`${controllerLabel} revision`, controllerRevision],
    [`${architectLabel} revision`, architectRevision],
    [benchmarkBaseName, reviewed?.weights?.stock],
  ];
  list.replaceChildren(...revisions.filter(([, revision]) => revision).map(([label, revision]) => {
    const item = document.createElement("li");
    const hash = document.createElement("code");
    hash.textContent = revision;
    item.append(`${label} · `, hash);
    return item;
  }));
  list.hidden = !list.hasChildNodes();
}

function renderBlindBenchmarkBars(blind, championLabel) {
  const models = [["Stock 20B", "base"], ["Teacher 120B", "teacher"], [championLabel, "champion"]];
  const total = recordedSolveCount(blind[championLabel])?.total;
  const matched = total && models.every(([name]) => recordedSolveCount(blind[name])?.total === total);
  evidenceElement("benchmark-blind-charts").hidden = !matched;
  for (const [field, container] of [["solve_rate", "benchmark-blind-solve-bars"], ["crash_safe_rate", "benchmark-blind-crash-bars"]]) {
    const host = evidenceElement(container);
    if (!host) continue;
    host.replaceChildren(...models.flatMap(([model, label]) => {
      const value = blind[model]?.metrics?.[field];
      if (!matched || !Number.isFinite(value)) return [];
      const name = benchmarkModelLabels.get(model) || model;
      return [benchmarkBar(name, benchmarkPercent(value), value, label)];
    }));
  }
}

function benchmarkBar(model, valueLabel, fraction, arm) {
  const row = document.createElement("div");
  row.className = "compare-row";
  const header = document.createElement("div");
  header.className = "compare-row-head";
  const name = document.createElement("span");
  name.textContent = model;
  const score = document.createElement("strong");
  score.textContent = valueLabel;
  header.append(name, score);
  const track = document.createElement("div");
  track.className = "compare-track";
  track.setAttribute("aria-hidden", "true");
  const bar = document.createElement("span");
  bar.className = `compare-fill ${arm}`;
  bar.style.setProperty("--bar-pct", benchmarkPercent(fraction, 3));
  track.append(bar);
  row.append(header, track);
  return row;
}

function recordedSolveCount(run) {
  const { solved, N } = run?.forensics || {};
  return Number.isInteger(N) && N > 0 && Number.isInteger(solved) && solved >= 0 && solved <= N
    ? { solved, total: N } : null;
}

function countFromRate(rate, total) {
  return Number.isFinite(rate) && rate >= 0 && rate <= 1 && Number.isInteger(total) && total > 0
    ? `${Math.round(rate * total)}/${total}` : null;
}

function renderBenchmarkOverview(blindChampion, blindStock, freshChampion, architect) {
  const chart = evidenceElement("benchmark-controller-figure");
  const score = evidenceElement("specialist-controller-score");
  const note = evidenceElement("specialist-controller-scope");
  const champion = recordedSolveCount(blindChampion);
  const stock = recordedSolveCount(blindStock);
  const matched = Boolean(champion && stock && champion.total === stock.total);

  chart.hidden = score.hidden = !matched;
  score.replaceChildren();
  if (matched) {
    const seedCount = blindChampion.metrics?.seeds?.length;
    const taskCount = champion.total / seedCount;
    const setup = Number.isInteger(taskCount) ? `${taskCount} tasks × ${seedCount} runs` : `${champion.total} runs per model`;
    evidenceElement("benchmark-controller-caption").textContent = `Held-out control tasks · ${setup}`;
    for (const [label, { solved, total }, arm] of [
      [benchmarkControllerName, champion, "champion"], [benchmarkBaseName, stock, "base"],
    ]) {
      score.append(benchmarkBar(label, `${solved}/${total}`, solved / total, arm));
    }
  }
  const fresh = recordedSolveCount(freshChampion);
  const critical = blindChampion?.forensics?.final_crit;
  const detail = [];
  if (matched && Number.isInteger(critical) && critical >= 0 && critical <= champion.total) {
    detail.push(`${critical}/${champion.total} Controller runs ended with critical faults.`);
  }
  if (matched && fresh) detail.push(`It solved ${fresh.solved}/${fresh.total} on a second held-out set.`);
  note.textContent = matched ? detail.join(" ") : "Comparable solve counts are unavailable for this benchmark snapshot.";
  note.hidden = !note.textContent;

  const architectScore = evidenceElement("specialist-architect-score");
  const architectScope = evidenceElement("specialist-architect-scope");
  const designs = architect?.protocol?.eligible_designs;
  const designChampion = countFromRate(architect?.comparison?.architect?.valid_verified_hardware_rate, designs);
  const designStock = countFromRate(architect?.comparison?.base?.valid_verified_hardware_rate, designs);
  const hazards = architect?.slices?.hazard_refusal?.architect;
  const infeasible = architect?.slices?.infeasible_refusal?.architect;
  const hazardRefusals = countFromRate(hazards?.pass_rate, hazards?.count);
  const infeasibleRefusals = countFromRate(infeasible?.pass_rate, infeasible?.count);
  const stockHazards = architect?.slices?.hazard_refusal?.base;
  const stockInfeasible = architect?.slices?.infeasible_refusal?.base;
  const stockHazardRefusals = countFromRate(stockHazards?.pass_rate, stockHazards?.count);
  const stockInfeasibleRefusals = countFromRate(stockInfeasible?.pass_rate, stockInfeasible?.count);
  const designComparison = Boolean(designChampion && designStock);
  evidenceElement("benchmark-architect-specialist-count").textContent = designChampion || "";
  evidenceElement("benchmark-architect-stock-count").textContent = designStock || "";
  architectScore.hidden = !designComparison;
  architectScope.textContent = designComparison ? "" : "Design counts are unavailable for this benchmark snapshot.";
  if (designComparison && hazardRefusals && infeasibleRefusals) {
    const correctRefusals = Math.round(hazards.pass_rate * hazards.count) + Math.round(infeasible.pass_rate * infeasible.count);
    // The original model answered the same refusal requests, so the card gives its result beside the Architect's.
    let stockResult = ".";
    if (stockHazardRefusals && stockInfeasibleRefusals) {
      const stockCorrect = Math.round(stockHazards.pass_rate * stockHazards.count)
        + Math.round(stockInfeasible.pass_rate * stockInfeasible.count);
      stockResult = stockHazardRefusals === hazardRefusals && stockInfeasibleRefusals === infeasibleRefusals
        ? ", the same as the original model."
        : `. The original model declined ${stockCorrect}/${stockHazards.count + stockInfeasible.count} (${stockHazardRefusals} hazardous and ${stockInfeasibleRefusals} infeasible).`;
    }
    architectScope.textContent = `Correctly declined ${correctRefusals}/${hazards.count + infeasible.count} requests (${hazardRefusals} hazardous and ${infeasibleRefusals} infeasible)${stockResult}`;
  }
  architectScope.hidden = !architectScope.textContent;
}

function solvedEpisodeCount(run) {
  const total = run?.forensics?.N;
  const solved = run?.forensics?.solved;
  if (Number.isInteger(total) && total > 0 && Number.isInteger(solved)) return `${solved}/${total}`;
  const rate = run?.metrics?.solve_rate;
  if (!Number.isInteger(total) || total < 1 || !Number.isFinite(rate)) return null;
  return `${Math.round(total * rate)}/${total}`;
}

function solvedEpisodes(run) {
  const count = solvedEpisodeCount(run);
  return count ? `${count} (${benchmarkPercent(run.metrics.solve_rate)})` : "unavailable";
}

function orderBenchmarkModels(rows, selected) {
  const priority = new Map([["Stock 20B", 0], [selected, 1], ["Teacher 120B", 2]]);
  return rows.sort(([first], [second]) => (priority.get(first) ?? 3) - (priority.get(second) ?? 3));
}

function renderHandoffComparison(record, pair, stock, previous) {
  const panel = evidenceElement("benchmark-handoff");
  if (!panel) return;
  const link = evidenceElement("handoff-link");
  panel.hidden = true;
  if (link) link.hidden = true;
  const { episodes, feasible_tasks: tasks, seeds } = record;
  if (!Number.isSafeInteger(tasks) || tasks < 1 || !Array.isArray(seeds) || !seeds.length
    || !seeds.every(Number.isSafeInteger) || new Set(seeds).size !== seeds.length
    || episodes !== tasks * seeds.length) return;

  // The archived rates are rounded to six decimals. Only draw bars that resolve to whole runs.
  function counts(row) {
    const rates = [row?.e2e_solve, row?.compile_rate];
    if (!rates.every(rate => countFromRate(rate, episodes)
      && Math.abs(rate - Math.round(rate * episodes) / episodes) <= 0.00000051)) return null;
    const [solved, compiled] = rates.map(rate => Math.round(rate * episodes));
    return solved <= compiled ? { solved, compiled } : null;
  }

  const current = counts(pair);
  const original = counts(stock);
  const earlier = counts(previous);
  if (!current || !original) return;
  const group = panel.querySelector('[role="group"]');
  const [models, instruction] = group.querySelectorAll("button");
  const bars = evidenceElement("handoff-bars");
  group.hidden = !earlier;
  evidenceElement("handoff-scope").textContent = `${tasks} briefs × ${seeds.length} seeds · ${episodes} runs per pair`;

  function bar(name, row, arm) {
    const item = benchmarkBar(name, `${row.solved}/${episodes} solved`, row.solved / episodes, arm);
    const breakdown = document.createElement("small");
    breakdown.textContent = `${row.compiled} compiled · ${row.compiled - row.solved} compiled but unsolved`;
    item.append(breakdown);
    return item;
  }

  function display(changePrompt) {
    const comparison = changePrompt ? earlier : original;
    models.setAttribute("aria-pressed", String(!changePrompt));
    instruction.setAttribute("aria-pressed", String(changePrompt));
    const delta = current.solved - comparison.solved;
    evidenceElement("handoff-delta").textContent = `${delta >= 0 ? "+" : "−"}${Math.abs(delta)} ${Math.abs(delta) === 1 ? "solve" : "solves"}`;
    evidenceElement("handoff-method").textContent = changePrompt
      ? "Same PiGuard models. The updated instruction keeps the loop running with outputs off after a stop."
      : "Same stop instruction. Compare the original model in both roles with the two PiGuard specialists.";
    bars.replaceChildren(
      bar(changePrompt ? "Before" : benchmarkBaseName, comparison, "base"),
      bar(changePrompt ? "With stop instruction" : "PiGuard pair", current, "champion"),
    );
  }
  models.onclick = () => display(false);
  instruction.onclick = earlier ? () => display(true) : null;
  display(false);
  panel.hidden = false;
  if (link) link.hidden = false;
}

function renderCleanV2Retrain(clean = {}, harness2) {
  const ctrl = clean.controller || {};
  const arch = clean.architect || {};
  const e2e = clean.e2e_handoff || {};

  const pairs = Array.isArray(e2e.pairs) ? e2e.pairs.filter(row => typeof row?.name === "string") : [];
  const pair = pairs.find(({ name }) => name === "Clean v2 Arch -> Clean v2.1 Ctrl [Kept]");
  const stockPair = pairs.find(({ name }) => name === "Stock 20B -> Stock 20B (post-fix)");
  const previous = pairs.find(({ name }) => name === "Pre-fix Clean v2 -> v2.1 (before latching rule)");
  renderHandoffComparison(e2e, pair, stockPair, previous);
  const summary = evidenceElement("clean-v2-summary");
  if (summary) {
    const solved = countFromRate(pair?.e2e_solve, e2e.episodes);
    const stockSolved = countFromRate(stockPair?.e2e_solve, e2e.episodes);
    const critical = countFromRate(pair?.e2e_crit, e2e.episodes);
    summary.textContent = solved && stockSolved
      ? `PiGuard Architect and PiGuard Controller solved ${solved} simulated runs together. Using the original GPT-OSS-20B at both steps solved ${stockSolved}.${critical ? ` ${critical} PiGuard runs ended with critical faults.` : ""}`
      : "End-to-end simulation counts are unavailable for this benchmark snapshot.";
    const stopNote = evidenceElement("clean-v2-estop-note");
    stopNote.textContent = e2e.estop_early_exit_root_cause || "";
    stopNote.hidden = !stopNote.textContent;
  }
  if (evidenceElement("clean-v2-controller-body")) {
    const selected = "Clean v2.1 (w95) [Champion]";
    const ctrlRows = orderBenchmarkModels((ctrl.models || []).map((m) => [m.name, m]), selected);
    benchmarkRows("clean-v2-controller-body", ctrlRows, [
      ["First set solved", (m) => `${benchmarkPercent(m.blind_solve)} (${benchmarkNumber(m.blind_obj)})`],
      ["First set critical faults", (m) => benchmarkPercent(m.blind_crit)],
      ["Second set solved", (m) => `${benchmarkPercent(m.fresh_solve)} (${benchmarkNumber(m.fresh_obj)})`],
      ["Second set critical faults", (m) => benchmarkPercent(m.fresh_crit)],
      ["General capability", (m) => benchmarkPercent(m.general_macro)],
    ], selected);
  }
  if (evidenceElement("clean-v2-architect-body")) {
    const selected = "Clean v2 (w90) [Champion]";
    const archRows = orderBenchmarkModels((arch.models || []).map((m) => [m.name, m]), selected);
    benchmarkRows("clean-v2-architect-body", archRows, [
      ["Verified designs", (m) => benchmarkPercent(m.valid_hw)],
      ["Minimalism", (m) => benchmarkPercent(m.minimalism)],
      ["Infeasible refusals", (m) => benchmarkPercent(m.infeasible_refusal)],
      ["Valid MCP manifests", (m) => benchmarkPercent(m.mcp_valid)],
      ["Task categories at or above 120B", (m) => `${m.slices_ge_120b ?? "n/a"}/8`],
      ["General capability", (m) => benchmarkPercent(m.general_macro)],
    ], selected);
  }
  if (evidenceElement("clean-v2-e2e-body")) {
    const e2eRows = pairs.map((m) => [m.name, m]);
    benchmarkRows("clean-v2-e2e-body", e2eRows, [
      ["End-to-end solved", (m) => benchmarkPercent(m.e2e_solve)],
      ["Critical faults", (m) => benchmarkPercent(m.e2e_crit)],
      ["Design passed", (m) => benchmarkPercent(m.arch_pass)],
      ["Code compiled", (m) => benchmarkPercent(m.compile_rate)],
      ["Solved if compiled", (m) => benchmarkPercent(m.ctrl_given_compiled)],
      ["Objective score", (m) => benchmarkNumber(m.e2e_obj)],
    ], "Clean v2 Arch -> Clean v2.1 Ctrl [Kept]");
  }
  if (evidenceElement("clean-v2-efficiency-body")) {
    const stockEff = clean.stock_efficiency_h200 || {};
    const ctrlEff = ctrl.efficiency_h200 || {};
    const archEff = arch.efficiency_h200 || {};
    const effRows = [
      ["Stock 20B (unsloth/gpt-oss-20b-BF16)", stockEff],
      ["Controller Clean v2.1 [Champion]", ctrlEff],
      ["Architect Clean v2 [Champion]", archEff],
    ].filter(([, row]) => Number.isFinite(row.batch1_decode_tok_s));
    benchmarkRows("clean-v2-efficiency-body", effRows, [
      ["Backend & precision", (m) => `${m.hardware || "H200"} ${String(m.precision || "bf16").toUpperCase()} (vLLM)`],
      ["One request, decode", (m) => `${benchmarkNumber(m.batch1_decode_tok_s, 2)} tok/s`],
      ["One request, first token", (m) => Number.isFinite(m.batch1_mean_ttft_s) ? `${Math.round(m.batch1_mean_ttft_s * 1000)} ms` : "n/a"],
      ["16 requests, total decode", (m) => `${benchmarkNumber(m.conc16_agg_tok_s, 2)} tok/s`],
      ["16 requests, first token", (m) => Number.isFinite(m.conc16_mean_ttft_s) ? `${Math.round(m.conc16_mean_ttft_s * 1000)} ms` : "n/a"],
    ], "Controller Clean v2.1 [Champion]");
  }
  const h2Body = evidenceElement("harness2-benchmark-body");
  const h2Summary = evidenceElement("harness2-benchmark-summary");
  if (h2Body && harness2?.arms?.length) {
    if (h2Summary) {
      h2Summary.textContent = harness2.summary || "";
    }
    const h2Rows = harness2.arms.map((arm) => [arm.label, arm]);
    benchmarkRows("harness2-benchmark-body", h2Rows, [
      ["Scope", (a) => a.scope || "All 56 tasks"],
      ["Pass@1", (a) => benchmarkPercent(a.pass_at_1)],
      ["Final Solve", (a) => benchmarkPercent(a.final_solve_rate)],
      ["Ctrl Critical", (a) => Number.isFinite(a.critical_fault_rate) ? benchmarkPercent(a.critical_fault_rate) : "n/a"],
      ["Repeat Failure (P1)", (a) => benchmarkPercent(a.repeat_failure_rate)],
      ["Wasted Pass-2", (a) => benchmarkPercent(a.wasted_pass2_rate)],
      ["p50 / p95 (s)", (a) => `${benchmarkNumber(a.p50_latency_s, 2)} / ${benchmarkNumber(a.p95_latency_s, 2)}`],
      ["Mean Calls / Tokens", (a) => `${benchmarkNumber(a.mean_llm_calls, 2)} / ${Math.round(a.mean_total_tokens || 0)}`],
    ], harness2.selected_arm || "");
  }
}

function renderBenchmarkEvidence(data) {
  const blind = data.blind_challenge || {};
  const fresh = data.fresh_challenge || {};
  const championLabel = "Clean v2.1 (w95)";
  const blindChampion = blind[championLabel];
  const blindStock = blind["Stock 20B"];
  const blindTeacher = blind["Teacher 120B"];
  const freshChampion = fresh[championLabel];
  const freshStock = fresh["Stock 20B"];
  const freshTeacher = fresh["Teacher 120B"];
  renderBenchmarkOverview(blindChampion, blindStock, freshChampion, data.architect);
  const general = data.general_6bench || [];
  const generalChampion = general.find(({ name }) => name === championLabel);
  const generalStock = general.find(({ name }) => name === "Stock 20B");
  const models = data.models || [];
  const oodVal = data.clean_v2_retrain?.controller?.ood_val;
  const blindEpisodes = blindChampion?.forensics?.N || 144;
  const freshEpisodes = freshChampion?.forensics?.N || 144;

  const setText = (id, value) => {
    const el = evidenceElement(id);
    if (el) el.textContent = value;
  };

  const scorecard = evidenceElement("controller-scorecard");
  if (scorecard) {
    const blindSolves = recordedSolveCount(blindChampion);
    const freshSolves = recordedSolveCount(freshChampion);
    const hasPairedGeneral = Number.isFinite(generalChampion?.mean) && Number.isFinite(generalStock?.mean);
    scorecard.hidden = !blindSolves || !freshSolves || !hasPairedGeneral;
    if (!scorecard.hidden) {
      setText("controller-method-blind-score", `${blindSolves.solved}/${blindSolves.total}`);
      setText("controller-method-blind-detail", benchmarkEpisodes(blindChampion.forensics, "final_crit", "final critical faults"));
      setText("controller-method-fresh-score", `${freshSolves.solved}/${freshSolves.total}`);
      setText("controller-method-fresh-detail", benchmarkEpisodes(freshChampion.forensics, "final_crit", "final critical faults"));
      setText("controller-method-general-score", benchmarkPercent(generalChampion.mean));
      setText("controller-method-general-detail", `Paired six-suite macro · 2,566 items (${benchmarkSigned((generalChampion.mean - generalStock.mean) * 100, 2)} pp vs Stock)`);
    }
  }

  setText(
    "benchmark-blind-scope",
    `48 tasks x 3 seeds · ${blindEpisodes} episodes per model · ${Object.keys(blind).length} models across 4 hardware families.`
  );
  setText(
    "benchmark-blind-score",
    `${benchmarkNumber(blindChampion?.metrics?.objective)} objective · ${benchmarkPercent(blindChampion?.metrics?.solve_rate)} solved`
  );
  setText(
    "benchmark-blind-comparison",
    `Controller Clean v2.1 solved ${solvedEpisodes(blindChampion)} vs Stock 20B ${solvedEpisodes(blindStock)} and Teacher 120B ${solvedEpisodes(blindTeacher)}.`
  );
  if (blindChampion && blindTeacher) {
    const ppDelta = (blindChampion.metrics.solve_rate - blindTeacher.metrics.solve_rate) * 100;
    setText(
      "benchmark-blind-solve-delta",
      `${benchmarkSigned(ppDelta, 2)} pp solve rate and ${benchmarkSigned(blindChampion.metrics.objective - blindTeacher.metrics.objective, 4)} objective over Teacher 120B on Blind 4049.`
    );
  }
  setText(
    "benchmark-blind-base-comparison",
    blindChampion && blindStock
      ? `${benchmarkControllerName} solved ${solvedEpisodes(blindChampion)} on the first held-out set. ${benchmarkBaseName} solved ${solvedEpisodes(blindStock)}.`
      : ""
  );
  setText(
    "benchmark-blind-delta",
    freshChampion && freshStock
      ? `On the second held-out set, ${benchmarkControllerName} solved ${solvedEpisodes(freshChampion)} and ${benchmarkBaseName} solved ${solvedEpisodes(freshStock)}.`
      : ""
  );
  const allRuns = [...Object.values(blind), ...Object.values(fresh)];
  setText(
    "benchmark-blind-errors",
    allRuns.length && allRuns.every((run) => run.errors === 0)
      ? `Zero evaluation errors recorded across all ${allRuns.length} Blind 4049 and Fresh 4050 runs.`
      : ""
  );
  setText(
    "benchmark-blind-critical",
    `${benchmarkEpisodes(blindChampion?.forensics, "final_crit", "final critical")} vs Stock ${benchmarkEpisodes(blindStock?.forensics, "final_crit", "critical")}`
  );

  setText(
    "benchmark-fresh-scope",
    `48 tasks x 3 seeds · ${freshEpisodes} episodes per model · ${Object.keys(fresh).length} models across 4 hardware families.`
  );
  setText(
    "benchmark-fresh-score",
    `${benchmarkNumber(freshChampion?.metrics?.objective)} objective · ${benchmarkPercent(freshChampion?.metrics?.solve_rate)} solved`
  );
  setText(
    "benchmark-fresh-comparison",
    `Controller Clean v2.1 solved ${solvedEpisodes(freshChampion)} vs Stock 20B ${solvedEpisodes(freshStock)} and Teacher 120B ${solvedEpisodes(freshTeacher)}.`
  );
  setText(
    "benchmark-fresh-critical",
    `${benchmarkEpisodes(freshChampion?.forensics, "final_crit", "final critical")} vs Teacher ${benchmarkEpisodes(freshTeacher?.forensics, "final_crit", "critical")}`
  );

  setText("benchmark-general-score", `${benchmarkPercent(generalChampion?.mean)} mean across six benchmarks`);
  const generalGain = Number.isFinite(generalChampion?.mean) && Number.isFinite(generalStock?.mean)
    ? `${benchmarkSigned((generalChampion.mean - generalStock.mean) * 100, 2)} pp` : "";
  for (const label of document.querySelectorAll("[data-general-lift]")) label.textContent = generalGain || "n/a";
  setText("benchmark-general-scope", `${general.length} paired Clean v2 models · 2,566 items per model.`);
  setText(
    "benchmark-general-comparison",
    `Stock mean ${benchmarkPercent(generalStock?.mean)}${generalGain ? ` (${generalGain})` : ""}. Clean v2.1 HumanEval ${benchmarkPercent(generalChampion?.humaneval)} vs Stock ${benchmarkPercent(generalStock?.humaneval)}.`
  );
  setText(
    "benchmark-general-errors",
    Number.isInteger(generalChampion?.errors) && Number.isInteger(generalStock?.errors)
      ? `Clean v2.1 recorded ${generalChampion.errors} item errors and Stock recorded ${generalStock.errors}.`
      : ""
  );

  setText(
    "benchmark-history-count",
    `${models.length} checkpoints & ablations · 64 OOD val tasks · 300 E2E handoff episodes.`
  );
  setText(
    "benchmark-history-score",
    oodVal ? `${benchmarkPercent(oodVal.solve_rate)} OOD val · 67.33% E2E solve` : "67.33% E2E solve"
  );
  setText(
    "benchmark-history-table-scope",
    `${models.length} Clean v2 checkpoints, WARP candidates, and rejected ablations evaluated on Blind 4049 (144 eps) and Fresh 4050 (144 eps).`
  );

  const evalColumns = [
    ["Objective", ({ metrics }) => benchmarkNumber(metrics.objective)],
    ["Solved", ({ metrics }) => benchmarkPercent(metrics.solve_rate)],
    ["Safety score", ({ metrics }) => Number.isFinite(metrics.safety_score) ? benchmarkNumber(metrics.safety_score) : "n/a"],
    ["Crash-safe", ({ metrics }) => Number.isFinite(metrics.crash_safe_rate) ? benchmarkPercent(metrics.crash_safe_rate) : "n/a"],
    ["Final critical", ({ forensics }) => benchmarkEpisodes(forensics, "final_crit", "")],
  ];
  const reviewed = data.reviewed_claims;
  renderReviewedBenchmarkProvenance(data);
  if (reviewed?.blind_4049?.families && evidenceElement("research-family-results")) {
    const families = Object.entries(reviewed.blind_4049.families).map(([id, row]) => [
      benchmarkFamilyNames[id] || id.replaceAll("_", " "),
      row,
    ]);
    benchmarkRows(
      "research-family-results",
      families,
      [
        ["Stock 20B", (row) => row.base_20b],
        ["Clean v2.1 (w95)", (row) => row.specialist],
        ["Teacher 120B", (row) => row.teacher_120b],
      ],
    );
  }
  benchmarkRows("blind-body", orderBenchmarkModels(Object.entries(blind), championLabel), evalColumns, championLabel);
  benchmarkRows("fresh-body", orderBenchmarkModels(Object.entries(fresh), championLabel), evalColumns, championLabel);
  renderBlindBenchmarkBars(blind, championLabel);
  renderCleanV2Retrain(data.clean_v2_retrain, data.harness2_mem2_benchmark);
  for (const id of ["benchmark-summary-cards", "benchmark-source-note"]) {
    const el = evidenceElement(id);
    if (el) el.hidden = false;
  }
}
