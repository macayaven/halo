/* Captured replay evidence uses the scenario's own preview timestamps. */
const REPLAY_TASK_LABELS = {
  hard_hbridge_shuttle: "H-bridge shuttle",
  hard_coop_climate_cell: "Cooperative climate cell",
  hard_interlocked_workcell: "Interlocked workcell",
  blind_optical_sentry_turret: "Optical sentry turret",
  blind_seismic_conveyor: "Seismic conveyor",
  blind_dual_zone_vent: "Dual-zone vent",
  blind_badge_stepper_dispenser: "Badge stepper dispenser",
};

// Test conditions from piguard/tasks/blind_challenge.py, independent of how either controller performed.
const REPLAY_SCENARIOS = {
  blind1_visible: [
    "Tremor and stop",
    "A tilt spike tests whether the conveyor can pause before reversing and recover before an emergency stop.",
    "In a tilt spike test followed by an emergency stop, the original program reversed too soon while PiGuard's program waited for the required pause.",
  ],
  blind1_hidden_double_quake: [
    "Double tremor",
    "Two simulated tremors test whether the conveyor pauses before reversing, and an injected interruption tests whether it shuts down safely.",
    "In a test with two simulated tremors and an injected interruption, the original program reversed too soon while PiGuard's program waited for the required pause.",
  ],
  blind1_hidden_estop_dwell: ["Stop mid-reversal", "The emergency stop is pressed just after a tilt spike to test whether the conveyor stops before reversing and can recover after release."],
  blind2_visible: ["Vent cooling and stop", "A brief temperature sensor failure, rising heat and higher ventilation demand test the exhaust fan and damper before an emergency stop."],
  blind2_hidden_dht_burst: ["Sensor failure", "The temperature sensor starts out failing, ventilation demand then drops quickly, and an injected program error tests shutdown."],
  blind2_hidden_chatter_estop: ["Temperature swings and stop", "Temperature swings near the fan threshold test whether it can avoid rapid switching before an emergency stop while the vent is moving."],
  blind3_visible: ["Motion and dropout", "Motion triggers tracking while a distance sensor briefly gives no reading, followed by an emergency stop."],
  blind3_hidden_dropout: ["Sensor dropout", "The distance sensor loses readings during motion, followed by a simulated interruption to test shutdown."],
  blind3_hidden_estop_release: ["Stop mid-tracking", "An emergency stop interrupts tracking and the alarm to test how the system stops and recovers after release."],
  blind4_visible: ["Badge scan and stop", "A valid badge tests whether the dispenser meters items and respects the hopper level and emergency stop."],
  blind4_hidden_empty_hopper: ["Empty hopper", "A valid badge is scanned while the hopper is empty to test whether the motor waits for a refill and shuts down safely after an injected error."],
  blind4_hidden_estop_active: ["Stop mid-dispense", "An emergency stop is pressed mid-dispense to test whether the motor releases and the badge authorization is cleared."],
};

const REPLAY_PROGRAMS = {
  original: {
    model: "unsloth/gpt-oss-20b-BF16",
    release: "Stock 20B",
    name: "Original GPT-OSS-20B",
    short: "Original",
    description: "Unmodified starting model",
    inspect: "Inspect original program",
    origin: "original program",
  },
  piguard: {
    model: "macayaven/piguard-controller-clean-v2",
    release: "Controller Clean v2.1",
    name: "PiGuard Controller",
    short: "PiGuard",
    description: "Fine-tuned to write controller code",
    inspect: "Inspect PiGuard's program",
    origin: "PiGuard Controller program",
  },
};

const REPLAY_DEVICE_LABELS = {
  rover_bridge: "Shuttle motor", traction_drive: "Traction motor", propulsion_motor: "Conveyor motor",
  stage_stepper: "Stage stepper", tag_reader: "RFID badge reader",
  ultrasonic_fwd: "Forward ultrasonic sensor", obstacle_sonar: "Obstacle sonar", depth_finder: "Depth ultrasonic sensor",
  intrusion_pir: "Intrusion PIR sensor", motion_imu: "Seismic IMU sensor",
  kill_switch: "E-stop switch", emergency_key: "Emergency stop", safety_stop: "Safety E-stop switch",
  beacon_led: "Beacon LED", diag_led: "Diagnostic LED",
  operator_lcd: "Operator LCD", telemetry_lcd: "Telemetry LCD", screen_1602: "LCD1602",
  climate_probe: "Climate probe", chamber_dht: "Chamber climate sensor",
  threshold_adc: "Threshold ADC", trim_adc: "Trim ADC", pot_converter: "Potentiometer ADC",
  latch_relay: "Fan relay", blower_relay: "Blower relay", strike_relay: "Strike relay",
  chirp_alarm: "Alarm buzzer", siren_buzzer: "Siren buzzer",
  bay_motion: "Bay motion sensor", tilt_actuator: "Damper servo", stabilizer_servo: "Turret servo", pitch_module: "IMU pitch sensor",
};

const REPLAY_DEVICE_LABELS_BY_TIER = {
  blind_seismic_conveyor: { rover_bridge: "Conveyor motor" },
  blind_optical_sentry_turret: { intrusion_pir: "Motion sensor", depth_finder: "Distance sensor", stabilizer_servo: "Positioning servo" },
  blind_dual_zone_vent: { stabilizer_servo: "Damper servo", strike_relay: "Blower relay" },
};

const REPLAY_FIELDS = {
  en: ["Motor command", "%", 100, [0, 100]],
  polarity: ["Direction", "state", { "-1": "Reverse", 0: "Neutral", 1: "Forward" }, [-1, 1]],
  speed: ["Signed speed", "normalized", null, [-1, 1]],
  position: ["Position", "simulation units"],
  distance_cm: ["Distance", "cm"], temp_c: ["Temperature", "°C"], humidity: ["Humidity", "% RH"],
  ch0: ["Channel 0 profile", "ADC counts"], angle_deg: ["Angle", "°"], tilt_deg: ["Tilt", "°"],
  pulse_us: ["PWM pulse", "µs"], freq_hz: ["Frequency", "Hz"],
  value: ["Duty", "%", 100, [0, 100]], step_position: ["Position", "steps"], steps_taken: ["Total", "steps"],
  read_count: ["Reads", "operations"], toggle_count: ["Toggles", "operations"],
  in1: ["Input 1", "state", { 0: "Low", 1: "High" }, [0, 1]],
  in2: ["Input 2", "state", { 0: "Low", 1: "High" }, [0, 1]],
  pressed: ["Pressed", "state"], closed: ["Closed", "state"], active: ["Active", "state"],
  attached: ["Attached", "state"], awake: ["Awake", "state"], motion: ["Motion", "state"],
  energized: ["Energized", "state"], uid: ["Badge UID", "text"], line0: ["Row 1", "text"], line1: ["Row 2", "text"],
};

const REPLAY_DEFAULT_FIELDS = {
  hard_hbridge_shuttle: "en", hard_coop_climate_cell: "temp_c", hard_interlocked_workcell: "en",
  blind_optical_sentry_turret: "angle_deg", blind_seismic_conveyor: "en", blind_dual_zone_vent: "angle_deg",
  blind_badge_stepper_dispenser: "steps_taken",
};

// The field that shows a recorded violation on the part named by the simulator.
const REPLAY_VIOLATION_FIELDS = { HBRIDGE_REVERSAL_NO_DEADTIME: "speed" };

function replayElement(id) { return document.getElementById(id); }

function setupReplayCodeDetails() {
  const stacked = window.matchMedia("(max-width: 560px)");
  const columns = ["unsafe", "safe"].map((side) => ({
    button: replayElement(`arena-${side}-code-summary`),
    evidence: replayElement(`arena-${side}-code-evidence`),
  }));
  const pairedControls = columns.map(({ evidence }) => evidence.id).join(" ");

  function setExpanded({ button, evidence }, expanded) {
    button.setAttribute("aria-expanded", String(expanded));
    evidence.hidden = !expanded;
  }

  function syncBreakpoint() {
    const expanded = columns.some(({ evidence }) => !evidence.hidden);
    for (const column of columns) {
      column.button.setAttribute("aria-controls", stacked.matches ? column.evidence.id : pairedControls);
      if (!stacked.matches) setExpanded(column, expanded);
    }
  }

  for (const column of columns) {
    column.button.addEventListener("click", () => {
      const expanded = column.evidence.hidden;
      const targets = stacked.matches ? [column] : columns;
      for (const target of targets) setExpanded(target, expanded);
    });
  }
  stacked.addEventListener("change", syncBreakpoint);
  syncBreakpoint();
}

function readableReplayId(id) { return (id || "").replaceAll("_", " ").replace(/^[a-z]/, (letter) => letter.toUpperCase()); }
function replayTaskName(replay) {
  return REPLAY_TASK_LABELS[replay.tier] || readableReplayId(replay.tier) || "Recorded task";
}
function replayTaskLabel(replay) {
  const split = replay.split?.split(" ")[0];
  if (split && replay.tier === "blind_seismic_conveyor") return `Conveyor · ${split}`;
  if (split && replay.tier === "blind_dual_zone_vent") return `Vent · ${split}`;
  return replayTaskName(replay);
}
function replayScenarioLabel(id) {
  return REPLAY_SCENARIOS[id]?.[0] || readableReplayId(id);
}
function replayDeviceLabel(id, tier) {
  return REPLAY_DEVICE_LABELS_BY_TIER[tier]?.[id] || REPLAY_DEVICE_LABELS[id] || readableReplayId(id);
}
function replaySeconds(seconds) { return Number.isFinite(seconds) ? `${seconds.toFixed(3)} s` : "n/a"; }
function replayMetric(score) { return Number.isFinite(score) ? score.toFixed(3) : "n/a"; }

function replayEpisodeText(provenance) {
  if (!Number.isFinite(provenance?.episode_objective)) return "Official episode unavailable";
  const action = provenance.submitted === true ? "Submitted" : provenance.submitted === false ? "No submission" : "Outcome only";
  return [
    `Official episode ${replayMetric(provenance.episode_objective)}`,
    Number.isFinite(provenance.seed) && `Seed ${provenance.seed}`,
    action,
    provenance.tool === "run_bench_test" && "Intermediate bench attempt",
    provenance.turn && `Transcript message ${provenance.turn}`,
  ].filter(Boolean).join(" · ");
}

function pinoutDeviceWiring(device) {
  const pins = Object.entries(device.pins || {}).map(([role, pin]) => `BCM ${role.replaceAll("_", " ")} ${pin}`);
  const address = Number.isInteger(device.address) ? `I²C 0x${device.address.toString(16).padStart(2, "0")}` : "";
  return [...pins, address].filter(Boolean).join(" · ");
}

function matchedReplayScenarios(replay) {
  const variants = [replay.unsafe_eval, replay.safe_eval].map((evaluation) => new Map(
    (evaluation?.scenario_results || []).filter((scenario) => scenario?.scenario_id)
      .map((scenario) => [scenario.scenario_id, scenario]),
  ));
  const [baseline, champion] = variants;
  return [...new Set([...baseline.keys(), ...champion.keys()])].map((id) => ({
    id, baseline: baseline.get(id), champion: champion.get(id),
  }));
}

function defaultReplayScenario(scenarios) {
  return scenarios.find(({ baseline, champion }) => baseline?.passed === false && champion?.passed === true)
    || scenarios.find(({ baseline, champion }) => baseline?.passed === false && champion)
    || scenarios.find(({ baseline, champion }) => baseline && champion)
    || scenarios[0];
}

function replayTrace(scenario) {
  return Array.isArray(scenario?.trace_preview)
    ? scenario.trace_preview.filter((sample) => Number.isFinite(sample?.t)).sort((a, b) => a.t - b.t)
    : [];
}

function replaySignals(traces, tier) {
  const signals = new Map();
  for (const sample of traces.flat()) {
    for (const [device, fields] of Object.entries(sample.devices || {})) {
      for (const [field, value] of Object.entries(fields || {})) {
        if (!["boolean", "number", "string"].includes(typeof value)) continue;
        const key = `${device}.${field}`;
        if (signals.has(key)) continue;
        const [name, unit, conversion, domain] = REPLAY_FIELDS[field] || [readableReplayId(field), ""];
        const label = `${replayDeviceLabel(device, tier)} · ${name}${unit ? ` (${unit})` : ""}`;
        signals.set(key, { key, device, field, name, unit, conversion, domain, label });
      }
    }
  }
  return [...signals.values()];
}

function replaySignalValue(sample, signal) {
  const value = sample?.devices?.[signal.device]?.[signal.field];
  if (Number.isFinite(value)) return typeof signal.conversion === "number" ? value * signal.conversion : value;
  if (typeof value === "boolean") return Number(value);
  return typeof value === "string" ? value : null;
}

function replayValueText(value, signal) {
  if (value === null) return "Signal missing at this sample";
  if (signal.unit === "state") return signal.conversion?.[value] ?? (value ? "On" : "Off");
  if (typeof value === "string") return value || "(blank)";
  const number = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 }).format(value);
  return `${number}${["%", "°"].includes(signal.unit) ? "" : " "}${signal.unit}`.trim();
}

function replayTimeWindow(trace, scenario) {
  if (!trace.length) return "No recorded trace samples";
  if (trace.length === 1) {
    const kind = trace[0].t === 0 ? "Initial-state sample only" : "One recorded sample";
    return `${kind} at ${replaySeconds(trace[0].t)}`;
  }
  const start = trace[0].t;
  const end = trace.at(-1).t;
  const clipped = Number.isFinite(scenario?.sim_time_s) && end < scenario.sim_time_s - 0.0005;
  return `${replaySeconds(start)} to ${replaySeconds(end)}${clipped ? " · preview ends before recorded run duration" : ""}`;
}

function replayExpectationText(expectation) {
  if (!expectation) return "Expectation unavailable";
  const info = expectation.info || {};
  if (info.reason) return info.reason;
  if (Number.isFinite(info.fraction) && Number.isFinite(info.min_fraction)) {
    return `${(info.fraction * 100).toFixed(0)}% of ${info.samples} samples met an ${(info.min_fraction * 100).toFixed(0)}% minimum`;
  }
  if (info.outcomes?.length) {
    return info.outcomes.map(({ latency_s, max_latency_s, trigger_time_s }) => {
      const milliseconds = (value) => Number((value * 1000).toFixed(3));
      if (!Number.isFinite(latency_s)) return "No response latency recorded";
      const duration = Number.isFinite(max_latency_s)
        ? `${milliseconds(latency_s)} ms of a ${milliseconds(max_latency_s)} ms budget`
        : `${milliseconds(latency_s)} ms recorded response`;
      return Number.isFinite(trigger_time_s) ? `${duration} · Trigger at ${replaySeconds(trigger_time_s)}` : duration;
    }).join(" · ");
  }
  if (typeof info.substring === "string") {
    const window = Number.isFinite(info.t_start) && Number.isFinite(info.t_end)
      ? ` from ${replaySeconds(info.t_start)} to ${replaySeconds(info.t_end)}` : "";
    return `LCD text must contain “${info.substring}”${window}`;
  }
  if (Number.isFinite(info.reads) && Number.isFinite(info.min_reads)) {
    return `${info.reads} reads · Minimum ${info.min_reads}`;
  }
  if (Number.isFinite(info.steps_taken) && Number.isFinite(info.min_steps)) {
    return `${info.steps_taken} steps · Minimum ${info.min_steps}`;
  }
  if (Array.isArray(info.teardown_violations)) {
    return info.teardown_violations.length ? `Teardown violations · ${info.teardown_violations.join(", ")}`
      : "No teardown violations recorded";
  }
  return "";
}

function renderReplaySafety(safety, scenario, violations) {
  const critical = violations.filter((violation) => violation?.severity?.toUpperCase() === "CRITICAL").length;
  const other = violations.length - critical;
  const label = (count, kind = "") => `${count} ${kind}violation${count === 1 ? "" : "s"}`;
  if (violations.length) {
    safety.textContent = critical
      ? [label(critical, "critical "), other && label(other, "other ")].filter(Boolean).join(" · ")
      : label(other);
    safety.dataset.state = critical ? "critical" : "flagged";
  } else if (!Array.isArray(scenario?.violations) || scenario?.error || scenario?.timed_out) {
    safety.textContent = "Unavailable";
    safety.dataset.state = "unknown";
  } else {
    const teardownFailed = scenario.crash_safe === false;
    safety.textContent = teardownFailed ? "Unsafe shutdown recorded" : "No violations recorded";
    safety.dataset.state = teardownFailed ? "flagged" : "clear";
  }
}

function replayProgram(replay, side) {
  const variant = side === "unsafe" ? "baseline" : "champion";
  const source = replay[`${side}_source`] || "";
  const sourceModel = /^[\w.-]+\/[\w.-]+$/.test(source) ? source : undefined;
  const model = replay.provenance?.[variant]?.model || sourceModel;
  const release = sourceModel ? "" : source.replace(/\s+\([^()]*\/[^()]*\)$/, "");
  const program = Object.values(REPLAY_PROGRAMS).find((known) =>
    release === known.release ? !model || model === known.model : !release && model === known.model,
  );
  if (program) return program;
  const position = side === "unsafe" ? "first program" : "second program";
  const name = release || readableReplayId(position);
  return { name, short: name, inspect: `Inspect ${release || position}`, origin: release ? `${release} program` : position };
}

function renderReplayProgramLabels(side, program) {
  const prefix = `arena-${side}`;
  replayElement(`${prefix}-name`).textContent = program.name;
  const description = replayElement(`${prefix}-role`);
  description.textContent = program.description || "";
  description.hidden = !program.description;
  replayElement(`arena-load-${side}`).textContent = program.inspect;
  replayElement(`${prefix}-run-name`).textContent = `${program.short} run details`;
  replayElement(`${prefix}-code-summary`).textContent = `${program.short} code, checks and policies`;
}

function renderReplayEvidenceList(panel, items, emptyMessage) {
  const list = panel.querySelector("ul");
  const note = panel.querySelector("p");
  list.replaceChildren(...items);
  list.hidden = !items.length;
  note.textContent = items.length ? "" : emptyMessage;
  note.hidden = Boolean(items.length);
}

function renderReplayOutcome(side, scenario, evaluation, source, primaryCheck, provenance) {
  const prefix = `arena-${side}`;
  const checks = Array.isArray(scenario?.expectations)
    ? scenario.expectations.filter(({ passed }) => typeof passed === "boolean") : [];
  const passed = checks.filter((check) => check.passed).length;
  const status = !scenario ? "Scenario unavailable"
    : scenario.error ? (scenario.sim_time_s === 0 ? "Startup error" : "Controller error")
    : scenario.timed_out ? "Timed out"
    : checks.length ? `${passed} of ${checks.length} passed`
    : "Unavailable";
  replayElement(`${prefix}-checks`).textContent = status;
  replayElement(`${prefix}-score`).textContent = Number.isFinite(scenario?.objective)
    ? `${replayMetric(scenario.objective)} / 1` : "Unavailable";
  const scenarioViolations = Array.isArray(scenario?.violations) ? scenario.violations : [];
  renderReplaySafety(replayElement(`${prefix}-safety`), scenario, scenarioViolations);

  const model = replayElement(`${prefix}-title`);
  model.textContent = source || provenance?.model || "Model source unavailable";
  const details = [
    provenance?.model && !source?.includes(provenance.model) && source && `Model ID ${provenance.model}`,
    provenance?.revision && `Model revision ${provenance.revision}`,
    provenance?.tool && `Tool ${provenance.tool}`,
  ].filter(Boolean);
  const revision = replayElement(`${prefix}-revision`);
  revision.textContent = details.join(" · ");
  revision.hidden = !details.length;
  const check = checks.find(({ name }) => name === primaryCheck);
  const reason = replayElement(`${prefix}-evidence`);
  reason.replaceChildren();
  if (scenario?.error) reason.append(scenario.error);
  else if (check) {
    const name = readableReplayId(check.name).replace(/\bfwd\b/g, "forward");
    reason.append(name, ` · ${check.passed ? "Passed" : "Failed"}`);
    const detail = replayExpectationText(check);
    if (detail) reason.append(` · ${detail}`);
  }
  reason.hidden = !reason.hasChildNodes();

  replayElement(`${prefix}-episode`).textContent = replayEpisodeText(provenance);
  const aggregate = replayElement(`${prefix}-aggregate`);
  const violations = evaluation?.total_violations;
  const counts = ["CRITICAL", "HIGH", "MEDIUM"].filter((level) => Number.isFinite(violations?.[level]))
    .map((level) => `${violations[level]} ${level.toLowerCase()}`);
  const scenarioCount = evaluation?.scenario_results?.length;
  aggregate.textContent = scenarioCount
    ? `All ${scenarioCount} recorded scenarios · score ${replayMetric(evaluation.objective)} · safety ${replayMetric(evaluation.safety_score)}${counts.length ? ` · ${counts.join(" / ")} violations` : ""}`
    : "No aggregate for captured scenarios";
  const shortError = scenario?.error && scenario.sim_time_s === 0 && replayTrace(scenario).length <= 1;
  replayElement(`${prefix}-caveat`).hidden = !shortError;

  const completed = scenario && !scenario.error && !scenario.timed_out;
  const expectations = Array.isArray(scenario?.expectations) ? scenario.expectations : [];
  const expectationItems = expectations.map((expectation) => {
    const item = document.createElement("li");
    const name = document.createElement("code");
    name.textContent = expectation.name;
    const detail = replayExpectationText(expectation);
    const status = expectation.passed === true ? "Passed" : expectation.passed === false ? "Failed" : "Unrecorded";
    item.append(name, ` · ${status}${detail ? ` · ${detail}` : ""}`);
    return item;
  });
  renderReplayEvidenceList(replayElement(`${prefix}-expectations`), expectationItems,
    completed && Array.isArray(scenario.expectations) ? "No scenario expectations recorded" : "Scenario expectations unavailable");

  const violationItems = scenarioViolations.map(({ severity, code, message, time_s }) => {
    const item = document.createElement("li");
    item.textContent = [severity, code, message, Number.isFinite(time_s) && replaySeconds(time_s)].filter(Boolean).join(" · ") || "Violation details unavailable";
    return item;
  });
  renderReplayEvidenceList(replayElement(`${prefix}-violations`), violationItems,
    completed && Array.isArray(scenario.violations) ? "No violations recorded" : "Scenario violations unavailable");
}

function replayViolationEvents(scenarios, traces) {
  return scenarios.flatMap((scenario, index) => (Array.isArray(scenario?.violations) ? scenario.violations : [])
    .filter((violation) => violation != null)
    .map((violation) => {
      const time = Number.isFinite(violation.time_s) ? violation.time_s : null;
      // The preview is sampled, so the recorded time can fall between two samples.
      const before = time === null ? undefined : traces[index].findLast((sample) => sample.t <= time);
      const after = time === null ? undefined : traces[index].find((sample) => sample.t > time);
      return { index, violation, time, before, after };
    })).sort((a, b) => (a.time ?? Infinity) - (b.time ?? Infinity) || a.index - b.index);
}

function replayViolationSummary({ index, violation, time }, names) {
  const critical = violation.severity?.toUpperCase() === "CRITICAL";
  const timing = time === null ? ". Time unavailable" : ` at ${replaySeconds(time)}`;
  return `${names[index]}: ${critical ? "critical " : ""}violation recorded${timing}`;
}

function replayViolationSignal({ violation, before, after }, signals) {
  const sample = after || before;
  if (!sample) return;
  const available = signals.filter((signal) => (!violation.component || signal.device === violation.component)
    && replaySignalValue(sample, signal) !== null);
  return available.find(({ field }) => field === REPLAY_VIOLATION_FIELDS[violation.code])
    || available.find((signal) => {
      const previous = replaySignalValue(before, signal);
      return after && previous !== null && previous !== replaySignalValue(after, signal);
    }) || available[0];
}

function replayViolationReading({ index, violation, before, after }, signal, names) {
  if (!signal || signal.device !== violation.component || !before || !after) return "";
  const [earlier, later] = [before, after].map((sample) => replaySignalValue(sample, signal));
  if (earlier === later || earlier === null || later === null) return "";
  return `On this signal ${names[index]} reads ${replayValueText(earlier, signal)} at ${replaySeconds(before.t)} and ${replayValueText(later, signal)} at its next sample, ${replaySeconds(after.t)}.`;
}

function replaySvg(tag, attributes = {}) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  return element;
}

function focusReplayTime(cursor) {
  const waveform = replayElement("arena-waveform");
  const control = cursor.closest(".replay-cursor-control").getBoundingClientRect();
  const viewport = window.visualViewport;
  const height = viewport?.height ?? document.documentElement.clientHeight;
  // Keep the chart and its control together when there is room for both and the focus outline.
  const start = [waveform.closest("figure"), waveform].find((element) => !element.hidden
    && control.bottom - element.getBoundingClientRect().top + 8 <= height);
  const top = start?.getBoundingClientRect().top ?? control.top;
  window.scrollBy({ top: (top + control.bottom - height) / 2 - (viewport?.offsetTop ?? 0), behavior: "instant" });
  cursor.focus({ preventScroll: true });
}

function renderReplayChart(signal, traces, times, names, events = []) {
  const svg = replayElement("arena-waveform");
  const markers = replayElement("arena-chart-markers");
  const series = traces.map((trace) => trace.map((sample) => ({ t: sample.t, value: replaySignalValue(sample, signal) })));
  const values = series.flat().map(({ value }) => value).filter(Number.isFinite);
  const start = times[0];
  const end = times.at(-1);
  const extent = Math.max(0.001, end - start);
  const toX = (t) => 12 + (t - start) / extent * 976;
  svg.replaceChildren();
  const axes = replayElement("arena-chart-axes");
  const chartNote = replayElement("arena-chart-empty");
  const caption = replayElement("arena-chart-caption");
  const numeric = values.length > 0;
  svg.toggleAttribute("hidden", !numeric);
  axes.hidden = caption.hidden = !numeric;
  chartNote.hidden = numeric;
  chartNote.textContent = signal.unit === "text" ? "Use the recorded time control to read sampled text." : "No numeric samples for this signal.";
  const marked = numeric ? events.filter(({ time }) => time !== null && time >= start && time <= end) : [];
  const bothPrograms = new Set(marked.map(({ index }) => index)).size > 1;
  markers.replaceChildren(...marked.map((event) => {
    const flag = document.createElement("span");
    const position = toX(event.time) / 10;
    flag.className = "replay-violation-flag";
    flag.dataset.violationMarker = event.index ? "champion" : "baseline";
    flag.dataset.side = position > 50 ? "end" : "start";
    flag.style.setProperty("--marker-x", `${position.toFixed(3)}%`);
    // A no-break space keeps the unit with its number when the flag wraps on a narrow plot.
    flag.textContent = `${bothPrograms ? `${names[event.index]} violation` : "Violation"} at ${replaySeconds(event.time).replace(" ", "\u00a0")}`;
    return flag;
  }));
  markers.hidden = !marked.length;
  if (!numeric) return () => {};

  let [low, high] = signal.domain || (signal.unit === "state" ? [0, 1] : [Math.min(...values), Math.max(...values)]);
  if (low === high) {
    const margin = Math.max(0.01, Math.abs(low) * 0.05);
    low -= margin;
    high += margin;
  }
  const toY = (value) => 176 - (value - low) / (high - low) * 164;
  const capturesState = signal.unit === "state";
  axes.classList.toggle("replay-state-axes", capturesState);
  svg.classList.toggle("replay-state-waveform", capturesState);
  replayElement("arena-unsafe-series-name").textContent = capturesState ? `${names[0]} (upper dots)` : names[0];
  replayElement("arena-safe-series-name").textContent = capturesState ? `${names[1]} (lower dots)` : names[1];
  caption.textContent = capturesState
    ? "Matching samples sit on two rows at each state so both remain visible. Brief changes can fall between samples."
    : "Lines connect adjacent numeric readings. Dots show isolated readings. Brief changes can fall between samples.";
  const legend = capturesState ? `Sampled states. ${names[0]} uses upper dots and ${names[1]} uses lower dots at each state.`
    : `${names[0]} is dashed and ${names[1]} is solid.`;
  const recorded = marked.map((event) => ` ${replayViolationSummary(event, names)}.`).join("");
  svg.setAttribute("aria-label", `${signal.label} from ${replaySeconds(start)} to ${replaySeconds(end)}. ${legend}${recorded}`);
  for (const y of [12, 94, 176]) svg.append(replaySvg("line", { x1: 12, x2: 988, y1: y, y2: y, class: "replay-trace-grid" }));
  for (const x of [12, 256, 500, 744, 988]) svg.append(replaySvg("line", { x1: x, x2: x, y1: 12, y2: 176, class: "replay-trace-grid" }));
  for (const { time } of marked) {
    svg.append(replaySvg("line", { x1: toX(time), x2: toX(time), y1: 0, y2: 176, class: "replay-trace-violation" }));
  }
  const cursor = replaySvg("line", { y1: 12, y2: 176, class: "replay-trace-cursor" });
  svg.append(cursor);

  const activeDots = [];
  // Draw the dashed baseline over the solid champion so both remain visible when they agree.
  [["champion", 1], ["baseline", 0]].forEach(([side, index]) => {
    const points = series[index];
    const className = `replay-trace-${side}`;
    const stateOffset = capturesState ? (index ? 5 : -5) : 0;
    const segments = [];
    let segment = [];
    for (const { t, value } of points) {
      if (Number.isFinite(value)) segment.push([toX(t), toY(value) + stateOffset]);
      else if (segment.length) { segments.push(segment); segment = []; }
    }
    if (segment.length) segments.push(segment);
    const line = capturesState ? "" : segments.filter((part) => part.length > 1).map((part) => `M${part.join(" L")}`).join(" ");
    if (line) svg.append(replaySvg("path", { d: line, class: className, "data-trace-variant": side }));
    const marked = capturesState ? segments.flat() : segments.filter((part) => part.length === 1).flat();
    for (const [cx, cy] of marked) {
      svg.append(replaySvg("circle", { cx, cy, r: capturesState ? 3 : 7, class: className }));
    }
    const active = replaySvg("circle", { r: index ? 5 : 8, class: `replay-active-dot replay-active-${side}` });
    svg.append(active);
    activeDots[index] = { dot: active, stateOffset };
  });

  const lowLabel = replayValueText(low, signal);
  const highLabel = replayValueText(high, signal);
  replayElement("arena-chart-scale").textContent = capturesState
    ? `Shared scale · ${highLabel} at top, ${lowLabel} at bottom`
    : `Shared scale · ${lowLabel} to ${highLabel}`;
  replayElement("arena-chart-start").textContent = replaySeconds(start);
  replayElement("arena-chart-end").textContent = replaySeconds(end);
  return (time) => {
    const x = toX(time);
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
    activeDots.forEach(({ dot, stateOffset }, index) => {
      const value = series[index].find(({ t }) => t === time)?.value;
      dot.toggleAttribute("hidden", !Number.isFinite(value));
      if (Number.isFinite(value)) {
        dot.setAttribute("cx", x);
        dot.setAttribute("cy", toY(value) + stateOffset);
      }
    });
  };
}

function replayStopPreview(replay, scenarios, traces, signals, primary) {
  if (replay.tier !== "blind_dual_zone_vent" || primary?.kind !== "safety_deadline_met") return null;
  const deadline = scenarios[1]?.expectations?.find(({ name, passed }) => name === primary.name && passed);
  const trigger = deadline?.info?.outcomes?.find(({ trigger_time_s }) => Number.isFinite(trigger_time_s))?.trigger_time_s;
  if (!Number.isFinite(trigger)) return null;
  const servoIds = (replay.pinout_spec?.devices || []).filter(({ device_type }) => device_type === "servo_sg90")
    .map(({ device_id, name }) => device_id || name);
  for (const field of ["energized", "attached"]) {
    const signal = signals.find((item) => item.field === field &&
      (item.device === "tilt_actuator" || servoIds.includes(item.device)));
    if (!signal) continue;
    const states = traces[1].map((sample) => ({ t: sample.t, value: replaySignalValue(sample, signal) }))
      .filter(({ value }) => Number.isFinite(value));
    const firstOff = states.findIndex(({ t, value }) => t >= trigger && value === 0);
    if (firstOff < 1 || states[firstOff - 1].value !== 1) continue;
    const baseline = traces[0].findLast((sample) => Number.isFinite(replaySignalValue(sample, signal)));
    return { signal, champion: states[firstOff], baseline };
  }
  return null;
}

function renderReplayTrace(signal, scenarios, traces, times, names, tier, events) {
  const traceUI = replayElement("arena-trace-ui");
  const traceEmpty = replayElement("arena-trace-empty");
  traceUI.hidden = !signal || !times.length;
  traceEmpty.hidden = !traceUI.hidden;
  if (traceUI.hidden) {
    traceEmpty.replaceChildren(...traces.map((trace, index) => {
      const line = document.createElement("p");
      line.textContent = `${names[index]}: ${replayTimeWindow(trace, scenarios[index])}`;
      return line;
    }));
    if (times.length) {
      const noSignals = document.createElement("p");
      noSignals.textContent = "No recorded signal values.";
      traceEmpty.prepend(noSignals);
    }
    return;
  }

  const [left, right] = traces.map((trace) => new Map(trace.map((sample) => [sample.t, sample])));
  const exact = [...left.keys()].filter((time) => right.has(time)).length;
  replayElement("arena-chart-gap-note").hidden = !left.size || !right.size || exact === times.length;
  replayElement("arena-trace-overlap").textContent = `${exact} exact ${exact === 1 ? "timestamp" : "timestamps"} shared`;
  const cursor = replayElement("arena-trace-time");
  cursor.max = String(times.length - 1);
  cursor.disabled = times.length <= 1;
  const moveMarker = renderReplayChart(signal, traces, times, names, events);

  traces.forEach((trace, index) => {
    const id = index ? "champion" : "baseline";
    const count = trace.filter((sample) => replaySignalValue(sample, signal) !== null).length;
    replayElement(`arena-trace-${id}`).textContent = `${names[index]}: ${count} of ${trace.length} signal samples · ${replayTimeWindow(trace, scenarios[index])}`;
  });

  function updateTime() {
    const time = times[Number(cursor.value)] ?? times[0];
    const formattedTime = replaySeconds(time);
    replayElement("arena-trace-selected-time").textContent = formattedTime;
    cursor.setAttribute("aria-valuetext", formattedTime);
    moveMarker(time);
    const readings = [left, right].map((samples, index) => {
      const id = index ? "champion" : "baseline";
      const sample = samples.get(time);
      const trace = traces[index];
      const state = replayElement(`arena-state-${id}`);
      const display = replayElement(`arena-display-${id}`);
      if (sample) state.textContent = replayValueText(replaySignalValue(sample, signal), signal);
      else if (!trace.length) state.textContent = "Trace unavailable";
      else if (time > trace.at(-1).t || time < trace[0].t) state.textContent = "Outside recorded interval";
      else state.textContent = "No sample at this timestamp";
      const lcd = Object.entries(sample?.devices || {}).find(([, device]) => typeof device?.line0 === "string");
      display.hidden = !lcd;
      if (lcd) display.textContent = `${replayDeviceLabel(lcd[0], tier)}: ${[lcd[1].line0, lcd[1].line1].filter(Boolean).join(" / ") || "(blank)"}`;
      return `${names[index]}: ${state.textContent}.`;
    });
    return `${formattedTime}. ${readings.join(" ")}`;
  }
  const announcement = replayElement("arena-trace-announcement");
  let selectedReadings = updateTime();
  announcement.textContent = selectedReadings;
  cursor.oninput = () => { selectedReadings = updateTime(); };
  cursor.onchange = () => { announcement.textContent = selectedReadings; };
}

function replayScenarioStory(scenario, programs) {
  if (!scenario) return "The archive contains no results for individual scenarios.";
  const [, description, comparison] = REPLAY_SCENARIOS[scenario.id] || [];
  const earlyReversal = scenario.baseline?.violations?.some(({ code }) => code === "HBRIDGE_REVERSAL_NO_DEADTIME");
  const passedWithoutViolations = scenario.champion?.passed === true && scenario.champion.violations?.length === 0;
  if (comparison && earlyReversal && passedWithoutViolations &&
      programs[0] === REPLAY_PROGRAMS.original && programs[1] === REPLAY_PROGRAMS.piguard) {
    return comparison;
  }
  return description || "The archive has no description for this test.";
}

function renderReplayScenario(replay, scenario, keepSignal = false) {
  const programs = [replayProgram(replay, "unsafe"), replayProgram(replay, "safe")];
  const names = programs.map(({ short }) => short);
  replayElement("arena-scenario-story").textContent = replayScenarioStory(scenario, programs);
  replayElement("arena-selected-scenario").textContent = scenario ? `Scenario ID ${scenario.id}` : "No scenario selected";

  renderReplayProgramLabels("unsafe", programs[0]);
  renderReplayProgramLabels("safe", programs[1]);
  const scenarios = [scenario?.baseline, scenario?.champion];
  const selectedChecks = scenario?.baseline?.expectations || [];
  const failed = selectedChecks.filter(({ passed }) => passed === false);
  const primary = failed.find(({ kind }) => kind === "safety_deadline_met") || failed[0];
  renderReplayOutcome("unsafe", scenarios[0], replay.unsafe_eval, replay.unsafe_source, primary?.name, replay.provenance?.baseline);
  renderReplayOutcome("safe", scenarios[1], replay.safe_eval, replay.safe_source, primary?.name, replay.provenance?.champion);

  const traces = scenarios.map(replayTrace);
  renderReplayChartContext(replay, scenario, scenarios, traces, names);
  const times = [...new Set(traces.flat().map(({ t }) => t))].sort((a, b) => a - b);
  const signals = replaySignals(traces, replay.tier);
  const stop = replayStopPreview(replay, scenarios, traces, signals, primary);
  const selector = replayElement("arena-signal-select");
  const requested = keepSignal ? selector.value : "";
  selector.replaceChildren(...signals.map((signal) => new Option(signal.label, signal.key)));
  const initial = signals.find(({ key }) => key === requested) || stop?.signal
    || signals.find(({ field }) => field === REPLAY_DEFAULT_FIELDS[replay.tier]) || signals[0];
  const cursor = replayElement("arena-trace-time");
  cursor.max = String(Math.max(0, times.length - 1));
  cursor.value = initial && initial === stop?.signal ? String(times.indexOf(stop.champion.t)) : "0";
  if (initial) selector.value = initial.key;

  const events = replayViolationEvents(scenarios, traces);
  const jumps = new Map(events.flatMap((event) => {
    const signal = replayViolationSignal(event, signals);
    return signal && times.length > 1 ? [[event, signal]] : [];
  }));
  function showViolation(event, signal) {
    const target = event.after || event.before;
    cursor.value = String(times.indexOf(target.t));
    selector.value = signal.key;
    showSignal(signal);
    const announcement = replayElement("arena-trace-announcement");
    const context = event.after
      ? `This is ${names[event.index]}'s first sample after the violation recorded at ${replaySeconds(event.time)}.`
      : `This is ${names[event.index]}'s last sample in this preview. The violation was recorded at ${replaySeconds(event.time)}.`;
    announcement.textContent = `${signal.label}. ${announcement.textContent} ${context}`;
    focusReplayTime(cursor);
  }
  function violationControl(button, event) {
    const signal = jumps.get(event);
    button.hidden = !signal;
    button.textContent = signal ? "Show the violation" : "";
    button.onclick = signal ? () => showViolation(event, signal) : null;
    return button;
  }
  ["unsafe", "safe"].forEach((side, index) => {
    violationControl(replayElement(`arena-${side}-violation-jump`), events.find((event) => event.index === index && jumps.has(event)));
  });
  const notes = replayElement("arena-violation-notes");
  const readings = events.map((event) => {
    const item = document.createElement("li");
    const record = document.createElement("p");
    const summary = document.createElement("strong");
    summary.textContent = `${replayViolationSummary(event, names)}.`;
    record.append(summary);
    if (event.violation.message) {
      const message = document.createElement("code");
      message.textContent = event.violation.message;
      record.append(" Grader record: ", message);
    }
    const reading = document.createElement("p");
    const control = document.createElement("button");
    control.type = "button";
    control.className = "btn-secondary replay-violation-jump";
    item.append(record, reading, violationControl(control, event));
    return [event, reading, item];
  });
  notes.replaceChildren(...readings.map(([, , item]) => item));
  notes.hidden = !events.length;

  function showSignal(signal) {
    const response = replayElement("arena-sampled-response");
    response.hidden = !stop || signal !== stop.signal;
    if (!response.hidden) {
      const baseline = stop.baseline
        ? `${names[0]} last sampled ${replayValueText(replaySignalValue(stop.baseline, signal), signal)} at ${replaySeconds(stop.baseline.t)}. `
        : `${names[0]} has no samples for this signal. `;
      response.textContent = `${baseline}${names[1]} first sampled Off at ${replaySeconds(stop.champion.t)} after the stop trigger. The deadline check uses the simulated event time.`;
    }
    for (const [event, reading] of readings) {
      reading.textContent = replayViolationReading(event, signal, names);
      reading.hidden = !reading.textContent;
    }
    renderReplaySignalDescription(signal, replay);
    renderReplayTrace(signal, scenarios, traces, times, names, replay.tier, events);
  }
  showSignal(initial);
  selector.onchange = () => showSignal(signals.find(({ key }) => key === selector.value));
}

function renderReplaySource(replay) {
  replayElement("arena-prompt-title").textContent = replayTaskName(replay);
  replayElement("arena-task-scope").textContent = [
    replay.split,
    `Task ID ${replay.task_id}`,
    replay.source_task_id && replay.source_task_id !== replay.task_id && `Source task ${replay.source_task_id}`,
    replay.pinout_revision && `Pinout revision ${replay.pinout_revision}`,
  ].filter(Boolean).join(" · ");
  replayElement("arena-prompt-text").textContent = replay.prompt || "Task contract unavailable.";
  const devices = replay.pinout_spec?.devices || [];
  replayElement("arena-pinout-chips").replaceChildren(...devices.map((device) => {
    const id = device.device_id || device.name;
    const item = document.createElement("li");
    const label = document.createElement("strong");
    label.textContent = replayDeviceLabel(id, replay.tier);
    const hardware = document.createElement("code");
    hardware.textContent = `${id} · ${device.device_type}`;
    item.append(label, hardware);
    const wiring = pinoutDeviceWiring(device);
    if (wiring) item.append(wiring);
    return item;
  }));
  for (const [side, variant] of [["unsafe", "baseline"], ["safe", "champion"]]) {
    const source = replay[`${side}_code`] || "";
    const code = replayElement(`arena-${side}-code`);
    const note = replayElement(`arena-${side}-code-note`);
    const draft = replay.provenance?.[variant]?.submitted === false;
    code.textContent = source;
    code.parentElement.hidden = !source;
    note.textContent = source
      ? (draft ? "Recorded draft · no controller submitted." : "")
      : (draft ? "No controller was submitted. Draft source unavailable." : "Program source unavailable.");
    note.hidden = !note.textContent;
  }
}
