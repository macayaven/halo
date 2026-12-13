import {
  getProjectSignals,
} from "./wiring-layout.js";
import {
  FEEDBACK_STATES, consoleConflictGuidance, defaultConsoleConflictNote, defaultConsoleWiringFindings, feedbackLedMode,
} from "./feedback-console.js";
import { createPlannerConversation, lcdAllocationText } from "./planner-conversation.js";
import { renderArchitectResults } from "./architect-results.js";
import { connectMcpPreview, decideMcpPreview } from "./mcp-owner.js";
import { consolePlan, kitCommand, showKit, kitView, seekKit } from "./freenove.js";

const STATE = {
  workflowStep: 1,
  studioMode: "ai",
  diyDevices: [],
  diyPresetMetadata: null,
  catalog: null,
  benchmarks: null,
  replays: [],
  activeReplayIdx: 0,
  project: null,
  projectRequest: 0,
  retryProject: null,
  projectOpenDraftRevision: null,
  simulationRun: 0,
  pendingSimulation: null,
  pendingGeneration: null,
  health: null,
  verified: null,
  practiceBuild: null,
  pendingPdf: null,
  pdfRetry: null,
  diyDraftRevision: 0,
  pendingDiyDefaults: null,
  pendingDiyValidation: null,
  bringupRequest: 0,
  bringupBusy: false,
  pendingBringUpCreate: null,
  bringupPollInFlight: null,
  sandboxWaveforms: null,
  bringupMode: "practice",
  bringupSessionId: null,
  bringupSessionRevision: null,
  bringupEvidenceMode: null,
  bringupEvidenceKind: null,
  bringupPollTimer: null,
  bringupState: null,
  bringupFault: "",
  bringupGpio: [],
  bringupI2c: [],
  bringupCamera: { yaw: -0.45, pitch: 0.62, zoom: 1.0 },
  mcpBoardRequest: 0,
  activeMcpBoardHandle: "",
  activeMcpResource: "",
  activeMcpDeployMode: "selfhosted",
  activeMcpTokens: {},
  pendingMrtrChallenge: null,
};

const WORKBENCH_STEP_HASHES = ["", "#workbench", "#workbench/simulate", "#workbench/wire"];
const FEATURED_SHUTTLE_TASK = "test_ht1_002_pi4_v1";
const BASIC_KIT_PART_IDS = ["button", "led", "buzzer", "lcd1602"];
const diyEditedConnections = new WeakMap();
let studioNavigation;
const pendingWorkbenchRequests = new Map();

const PART_SVGS = {
  button: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="10" y="10" width="36" height="36" rx="6" fill="#475569" stroke="#1e293b" stroke-width="2"/><circle cx="15" cy="15" r="2.2" fill="#cbd5e1"/><circle cx="41" cy="15" r="2.2" fill="#cbd5e1"/><circle cx="15" cy="41" r="2.2" fill="#cbd5e1"/><circle cx="41" cy="41" r="2.2" fill="#cbd5e1"/><circle cx="28" cy="28" r="11" fill="#ef4444" stroke="#991b1b" stroke-width="2"/><circle cx="26" cy="26" r="4" fill="#fca5a5" opacity="0.7"/></svg>`,
  lcd1602: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="4" y="12" width="48" height="32" rx="4" fill="#15803d" stroke="#14532d" stroke-width="2"/><rect x="9" y="17" width="38" height="22" rx="2" fill="#0f172a"/><rect x="11" y="19" width="34" height="18" rx="1.5" fill="#22c55e" opacity="0.88"/><rect x="14" y="22" width="20" height="3" rx="1" fill="#ecfdf5"/><rect x="14" y="29" width="28" height="3" rx="1" fill="#bbf7d0"/></svg>`,
  led: `<svg viewBox="0 0 56 56" aria-hidden="true"><line x1="23" y1="36" x2="23" y2="50" stroke="#94a3b8" stroke-width="2.5" stroke-linecap="round"/><line x1="33" y1="36" x2="33" y2="47" stroke="#94a3b8" stroke-width="2.5" stroke-linecap="round"/><path d="M18 33 V24 A10 10 0 0 1 38 24 V33 Z" fill="#ef4444" stroke="#991b1b" stroke-width="2"/><rect x="15" y="33" width="26" height="5" rx="2" fill="#dc2626"/><circle cx="25" cy="21" r="3.5" fill="#fecaca" opacity="0.8"/></svg>`,
  buzzer: `<svg viewBox="0 0 56 56" aria-hidden="true"><circle cx="28" cy="28" r="20" fill="#1e293b" stroke="#0f172a" stroke-width="2"/><circle cx="28" cy="28" r="15" fill="#334155"/><circle cx="28" cy="28" r="4.5" fill="#0f172a"/><path d="M18 19 H22 M20 17 V21" stroke="#f8fafc" stroke-width="1.8" stroke-linecap="round"/><path d="M40 16 A16 16 0 0 1 46 28" fill="none" stroke="#f59e0b" stroke-width="2" stroke-linecap="round"/></svg>`,
  motor_l293d: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="8" y="16" width="24" height="24" rx="10" fill="#94a3b8" stroke="#475569" stroke-width="2"/><rect x="4" y="25" width="6" height="6" rx="1.5" fill="#cbd5e1"/><rect x="33" y="19" width="16" height="18" rx="2" fill="#1e293b"/><line x1="35" y1="15" x2="35" y2="19" stroke="#94a3b8" stroke-width="2"/><line x1="41" y1="15" x2="41" y2="19" stroke="#94a3b8" stroke-width="2"/><line x1="47" y1="15" x2="47" y2="19" stroke="#94a3b8" stroke-width="2"/><line x1="35" y1="37" x2="35" y2="41" stroke="#94a3b8" stroke-width="2"/><line x1="41" y1="37" x2="41" y2="41" stroke="#94a3b8" stroke-width="2"/><line x1="47" y1="37" x2="47" y2="41" stroke="#94a3b8" stroke-width="2"/></svg>`,
  servo_sg90: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="14" y="18" width="28" height="28" rx="3" fill="#2563eb" stroke="#1d4ed8" stroke-width="2"/><rect x="9" y="25" width="38" height="5" rx="1.5" fill="#1d4ed8"/><rect x="20" y="10" width="14" height="9" rx="2" fill="#3b82f6"/><circle cx="27" cy="14" r="3" fill="#ffffff"/><rect x="27" y="12" width="17" height="4" rx="2" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/></svg>`,
  stepper_28byj48: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="21" y="6" width="14" height="10" rx="2" fill="#3b82f6"/><circle cx="28" cy="31" r="16" fill="#cbd5e1" stroke="#64748b" stroke-width="2"/><rect x="7" y="28" width="42" height="6" rx="2" fill="#94a3b8"/><circle cx="10" cy="31" r="1.5" fill="#475569"/><circle cx="46" cy="31" r="1.5" fill="#475569"/><circle cx="28" cy="31" r="7" fill="#d97706" stroke="#92400e" stroke-width="1.5"/><circle cx="28" cy="31" r="2.5" fill="#fef3c7"/></svg>`,
  relay: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="8" y="12" width="40" height="32" rx="4" fill="#16a34a" stroke="#14532d" stroke-width="1.8"/><rect x="13" y="16" width="22" height="24" rx="2.5" fill="#0284c7" stroke="#0369a1" stroke-width="1.5"/><rect x="38" y="17" width="8" height="22" rx="1.5" fill="#1e3a8a"/><circle cx="42" cy="21" r="2" fill="#cbd5e1"/><circle cx="42" cy="28" r="2" fill="#cbd5e1"/><circle cx="42" cy="35" r="2" fill="#cbd5e1"/></svg>`,
  dht11: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="14" y="9" width="28" height="29" rx="3" fill="#0284c7" stroke="#0369a1" stroke-width="2"/><rect x="19" y="14" width="5" height="5" rx="1" fill="#0f172a"/><rect x="26" y="14" width="5" height="5" rx="1" fill="#0f172a"/><rect x="33" y="14" width="5" height="5" rx="1" fill="#0f172a"/><rect x="19" y="21" width="5" height="5" rx="1" fill="#0f172a"/><rect x="26" y="21" width="5" height="5" rx="1" fill="#0f172a"/><rect x="33" y="21" width="5" height="5" rx="1" fill="#0f172a"/><rect x="19" y="28" width="5" height="5" rx="1" fill="#0f172a"/><rect x="26" y="28" width="5" height="5" rx="1" fill="#0f172a"/><rect x="33" y="28" width="5" height="5" rx="1" fill="#0f172a"/><line x1="22" y1="38" x2="22" y2="48" stroke="#94a3b8" stroke-width="2.5"/><line x1="28" y1="38" x2="28" y2="48" stroke="#94a3b8" stroke-width="2.5"/><line x1="34" y1="38" x2="34" y2="48" stroke="#94a3b8" stroke-width="2.5"/></svg>`,
  hcsr04: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="6" y="14" width="44" height="24" rx="4" fill="#1d4ed8" stroke="#1e3a8a" stroke-width="2"/><circle cx="17" cy="26" r="8.5" fill="#e2e8f0" stroke="#64748b" stroke-width="2"/><circle cx="17" cy="26" r="4.5" fill="#334155"/><circle cx="39" cy="26" r="8.5" fill="#e2e8f0" stroke="#64748b" stroke-width="2"/><circle cx="39" cy="26" r="4.5" fill="#334155"/><rect x="26" y="18" width="4" height="6" rx="1" fill="#94a3b8"/><line x1="22" y1="38" x2="22" y2="46" stroke="#cbd5e1" stroke-width="2"/><line x1="26" y1="38" x2="26" y2="46" stroke="#cbd5e1" stroke-width="2"/><line x1="30" y1="38" x2="30" y2="46" stroke="#cbd5e1" stroke-width="2"/><line x1="34" y1="38" x2="34" y2="46" stroke="#cbd5e1" stroke-width="2"/></svg>`,
  mpu6050: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="10" y="10" width="36" height="36" rx="4" fill="#4338ca" stroke="#312e81" stroke-width="2"/><rect x="22" y="22" width="12" height="12" rx="1.5" fill="#0f172a"/><path d="M16 28 H21 M16 28 L18.5 25.5 M16 28 L18.5 30.5" stroke="#a5b4fc" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/><path d="M28 15 V20 M28 15 L25.5 17.5 M28 15 L30.5 17.5" stroke="#a5b4fc" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/><circle cx="15" cy="40" r="2" fill="#fbbf24"/><circle cx="21" cy="40" r="2" fill="#fbbf24"/><circle cx="27" cy="40" r="2" fill="#fbbf24"/><circle cx="33" cy="40" r="2" fill="#fbbf24"/></svg>`,
  pir: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="10" y="10" width="36" height="36" rx="4" fill="#15803d" stroke="#14532d" stroke-width="2"/><circle cx="28" cy="28" r="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/><path d="M16 28 H40 M28 16 V40 M19 19 L37 37 M37 19 L19 37" stroke="#cbd5e1" stroke-width="1"/><circle cx="28" cy="28" r="6" fill="#e2e8f0" opacity="0.7"/></svg>`,
  mfrc522: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="8" y="8" width="40" height="40" rx="4" fill="#1d4ed8" stroke="#1e3a8a" stroke-width="2"/><rect x="14" y="13" width="28" height="22" rx="3" fill="none" stroke="#93c5fd" stroke-width="2"/><rect x="19" y="17" width="18" height="14" rx="2" fill="none" stroke="#bfdbfe" stroke-width="1.5"/><rect x="24" y="21" width="8" height="6" rx="1" fill="#0f172a"/><circle cx="18" cy="42" r="2" fill="#fbbf24"/><circle cx="24" cy="42" r="2" fill="#fbbf24"/><circle cx="30" cy="42" r="2" fill="#fbbf24"/><circle cx="36" cy="42" r="2" fill="#fbbf24"/></svg>`,
  adc: `<svg viewBox="0 0 56 56" aria-hidden="true"><rect x="8" y="12" width="40" height="32" rx="4" fill="#0f766e" stroke="#134e4a" stroke-width="2"/><circle cx="22" cy="28" r="9.5" fill="#1e293b" stroke="#94a3b8" stroke-width="2"/><line x1="22" y1="28" x2="27" y2="21" stroke="#fbbf24" stroke-width="2.4" stroke-linecap="round"/><rect x="35" y="19" width="8" height="18" rx="1.5" fill="#0f172a"/><circle cx="44" cy="40" r="1.8" fill="#fbbf24"/><circle cx="38" cy="40" r="1.8" fill="#fbbf24"/></svg>`,
};

function setupThemeToggle() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const btn = document.getElementById("theme-toggle");
  const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");

  function resolvedScheme() {
    if (meta.content === "dark" || meta.content === "light") return meta.content;
    return systemTheme.matches ? "dark" : "light";
  }

  function syncTheme() {
    btn.setAttribute("aria-pressed", String(resolvedScheme() === "dark"));
    redrawVisibleCanvases();
  }
  btn.setAttribute("aria-pressed", String(resolvedScheme() === "dark"));
  systemTheme.addEventListener("change", syncTheme);
  btn.addEventListener("click", () => {
    const sysScheme = systemTheme.matches ? "dark" : "light";
    const target = resolvedScheme() === "dark" ? "light" : "dark";
    try {
      if (target === sysScheme) {
        localStorage.removeItem("color-scheme");
        meta.content = "light dark";
      } else {
        localStorage.setItem("color-scheme", target);
        meta.content = target;
      }
    } catch (_) {
      meta.content = target;
    }
    syncTheme();
  });

  window.addEventListener("storage", (ev) => {
    if (ev.key === "color-scheme" || ev.key === null) {
      meta.content = ev.newValue === "light" || ev.newValue === "dark" ? ev.newValue : "light dark";
      syncTheme();
    }
  });
}

async function fetchJson(url, options, failure = "Request failed") {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? ` – ${body.detail}` : "";
    const error = new Error(`${failure} (HTTP ${response.status})${detail}`);
    error.code = body?.detail?.code;
    throw error;
  }
  return response.json();
}

function fetchWorkbenchJson(url, options, failure) {
  const key = JSON.stringify([url, options?.method, options?.body]);
  const existing = pendingWorkbenchRequests.get(key);
  if (existing) return existing;
  const request = fetchJson(url, options, failure).finally(() => pendingWorkbenchRequests.delete(key));
  pendingWorkbenchRequests.set(key, request);
  return request;
}

function currentVerification() {
  const verified = STATE.verified;
  return verified?.project === STATE.project && verified.code === document.getElementById("sandbox-editor").value
    ? verified : null;
}

function currentPracticeBuild() {
  const verified = currentVerification();
  if (verified) return verified;
  if (!STATE.project) return null;
  const code = document.getElementById("sandbox-editor").value;
  if (STATE.practiceBuild?.project !== STATE.project || STATE.practiceBuild.code !== code) {
    STATE.practiceBuild = { project: STATE.project, code };
  }
  return STATE.practiceBuild;
}

function setSimulationStatus(label, message, badgeClass = "", nextAction = "wiring") {
  const badge = document.getElementById("sandbox-verdict-badge");
  badge.textContent = label;
  badge.className = `badge ${badgeClass}`.trim();
  document.getElementById("twin-safety-summary").textContent = message;

  const review = document.getElementById("twin-review-simulation");
  const reviewLog = nextAction === "log";
  review.hidden = !reviewLog && nextAction !== "edit";
  review.textContent = reviewLog ? "Open simulation log" : "Edit Python controller";
  review.setAttribute("aria-controls", reviewLog ? "twin-telemetry-details" : "twin-code-details");

  const wiring = document.getElementById("twin-go-3");
  const wiringNext = nextAction === "wiring";
  wiring.textContent = wiringNext ? "Continue to guided wiring" : "Practice guided wiring";
  wiring.className = wiringNext ? "btn-primary" : "btn-secondary";
  document.getElementById("sandbox-run").className = nextAction === "rerun" ? "btn-primary" : "btn-secondary";
}

function updateStatus(element, message) {
  if (element.textContent !== message) element.textContent = message;
}

function announceWorkflowIssue(message, focusTarget = null) {
  updateStatus(document.getElementById("workflow-urgent-status"), message);
  focusTarget?.focus();
}

function revokeVerification(label, message, badgeClass = "", nextAction) {
  STATE.simulationRun += 1;
  STATE.verified = null;
  STATE.pdfRetry = null;
  document.getElementById("pdf-export-dialog").close();
  STATE.pendingPdf?.controller.abort();
  STATE.pendingPdf = null;
  document.querySelectorAll("[data-pdf-status]").forEach((el) => { el.textContent = ""; });
  setSandboxTraces();
  STATE.bringupState = STATE.project?.bringup || null;
  STATE.bringupGpio = [];
  STATE.bringupI2c = [];
  closeBringUpSession({ revoke: true });
  if (STATE.workflowStep === 3 && STATE.project) {
    if (!document.getElementById("panel-prod-create").hidden) studioNavigation.navigate(WORKBENCH_STEP_HASHES[2], { replace: true });
    else setWorkflowStep(2);
  }
  ["twin-safety-checklist", "twin-verification-states", "sandbox-policies", "sandbox-log"].forEach((id) => {
    document.getElementById(id).replaceChildren();
  });
  const wiringNote = document.getElementById("twin-pi-wiring-note");
  wiringNote.textContent = "";
  wiringNote.hidden = true;
  ["m-obj", "m-func", "m-safe", "m-crash"].forEach((id) => { document.getElementById(id).textContent = "–"; });
  setSimulationStatus(label, message, badgeClass, nextAction);
  syncWorkflowGates();
  return STATE.simulationRun;
}

function syncWorkflowGates() {
  const s2 = document.getElementById("wf-step-2");
  const s3 = document.getElementById("wf-step-3");
  const go3 = document.getElementById("twin-go-3");
  const pdfTwin = document.getElementById("twin-download-pdf");
  const pdfBringup = document.getElementById("bringup-download-pdf");
  const pdfFromBookmark = document.getElementById("project-details-export");
  const hasProject = Boolean(STATE.project);
  const simulating = STATE.pendingSimulation?.run === STATE.simulationRun;
  const generating = Boolean(STATE.pendingGeneration);
  const canStep3 = Boolean(currentPracticeBuild()) && !simulating && !generating;
  for (const id of ["sandbox-run", "sandbox-run-code"]) {
    const button = document.getElementById(id);
    button.disabled = !hasProject || simulating || generating;
    button.setAttribute("aria-busy", String(simulating));
  }
  document.getElementById("twin-download").disabled = !hasProject;
  syncControllerAction(simulating);

  if (s2) {
    s2.disabled = !hasProject;
    s2.title = hasProject ? "" : "Select or validate a build in Step 1 first";
  }
  if (s3) {
    s3.disabled = !canStep3;
    s3.title = canStep3 ? "" : "Select a project to open the wiring guide";
  }
  if (go3) {
    go3.disabled = !canStep3;
    go3.title = canStep3 ? "" : "Select a project to open the wiring guide";
  }
  pdfFromBookmark.hidden = !canStep3;
  updateStatus(document.getElementById("project-guide-help"), canStep3
    ? "Customize the PDF cover or download with the project defaults."
    : "Open a project to download its PDF guide.");
  [pdfTwin, pdfBringup, pdfFromBookmark].forEach((btn) => {
    if (!btn) return;
    btn.disabled = !canStep3 || Boolean(STATE.pendingPdf);
    btn.textContent = STATE.pendingPdf?.button === btn ? "Rendering 3D & PDF…" : "Download Project Guide (PDF)";
    btn.title = canStep3 ? "Download full engineering PDF guide with 3D render" : "Open a project to download its PDF guide";
  });
}

function setWorkflowStep(stepNum) {
  if (stepNum === 2 && !STATE.project) return;
  if (stepNum === 3 && !currentPracticeBuild()) return;
  if (stepNum !== STATE.workflowStep) document.getElementById("pdf-export-dialog").close();
  if (stepNum !== 3 && STATE.workflowStep === 3) closeBringUpSession();
  STATE.workflowStep = stepNum;
  const header = document.querySelector(".product-hero");
  const isPlanning = stepNum === 1;
  header.classList.toggle("has-active-project", !isPlanning);
  header.querySelector(".product-hero-copy").hidden = !isPlanning;
  document.getElementById("workbench-landing-title").hidden = !isPlanning;
  document.getElementById("twin-title").hidden = isPlanning;
  document.getElementById("panel-prod-create").dataset.workflowStep = String(stepNum);
  [1, 2, 3].forEach((n) => {
    const pill = document.getElementById(`wf-step-${n}`);
    const pane = document.getElementById(`wf-pane-${n}`);
    if (pill) {
      if (n === stepNum) pill.setAttribute("aria-current", "step");
      else pill.removeAttribute("aria-current");
    }
    if (pane) pane.hidden = n !== stepNum;
  });
  syncWorkflowGates();
  if (stepNum === 3) {
    renderBringUpMode(STATE.bringupMode);
    if (STATE.bringupMode === "live" && !STATE.bringupSessionId) createLiveBringUpSession();
    else renderBringUpState(STATE.bringupState || STATE.project.bringup);
  }
  requestAnimationFrame(redrawVisibleCanvases);
}

function workbenchRoute(anchor, target) {
  const legacyPane = target?.closest("#wf-pane-2, #wf-pane-3");
  const requested = anchor === "wire" || legacyPane?.id === "wf-pane-3" ? 3 :
    anchor === "simulate" || legacyPane?.id === "wf-pane-2" ? 2 : 1;
  const step = !STATE.project ? 1 : requested === 3 && !currentPracticeBuild() ? 2 : requested;
  const notice = document.getElementById("workbench-route-status");
  let message = "";
  if (step !== requested) {
    history.replaceState(null, "", WORKBENCH_STEP_HASHES[step]);
    target = null;
    if (step === 2) message = "Open the current project to practice guided wiring.";
    else if (requested === 3) message = "Open a project to practice guided wiring.";
    else message = "Open a project to run its safety simulation.";
  }
  updateStatus(notice, message);
  setWorkflowStep(step);
  const projectGuide = document.getElementById("project-details");
  if (!projectGuide.hidden && target !== projectGuide) document.getElementById("pdf-export-dialog").close();
  projectGuide.hidden = target !== projectGuide;
  const disclosure = target?.closest("details");
  if (disclosure) disclosure.open = true;
  const heading = document.getElementById(`step${step}-heading`);
  return { target, focus: disclosure?.querySelector("summary") || target || heading };
}

function goToWorkflowStep(step) {
  if ((step === 2 && !STATE.project) || (step === 3 && !currentPracticeBuild())) return;
  studioNavigation.navigate(WORKBENCH_STEP_HASHES[step]);
}

function themeColors() {
  const dark =
    document.querySelector('meta[name="color-scheme"]').content === "dark" ||
    (document.querySelector('meta[name="color-scheme"]').content === "light dark" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);
  return {
    text: dark ? "#f0f4f8" : "#101828",
    muted: dark ? "#9fb0c4" : "#475467",
    grid: dark ? "#273445" : "#dce3ea",
    obj: dark ? "#58a6ff" : "#0f62fe",
    solve: dark ? "#3fb950" : "#117a37",
    safe: dark ? "#d29922" : "#b25e09",
    ref120: dark ? "#f85149" : "#c92a2a",
    accent: dark ? "#58a6ff" : "#0f62fe",
  };
}

function drawScalingChart() {
  const canvas = document.getElementById("scaling-chart");
  if (!canvas || !STATE.benchmarks) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width === 0) return;

  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const w = rect.width;
  const h = rect.height;
  const pad = { l: 48, r: 20, t: 20, b: 64 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const c = themeColors();

  const pts = (STATE.benchmarks.models || []).filter(
    (m) =>
      Boolean(m.blind?.metrics) &&
      m.name !== "Teacher 120B" &&
      !String(m.stage_group || "").startsWith("Rejected Ablation")
  );
  const champName = "Clean v2.1 (w95)";
  const ref = (STATE.benchmarks.models || []).find((m) => m.name === "Teacher 120B");

  ctx.clearRect(0, 0, w, h);
  ctx.font = "11px ui-sans-serif, system-ui, sans-serif";

  for (let i = 0; i <= 5; i++) {
    const val = i * 0.2;
    const y = pad.t + plotH * (1 - val);
    ctx.strokeStyle = c.grid;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    ctx.fillStyle = c.muted;
    ctx.textAlign = "right";
    ctx.fillText(val.toFixed(1), pad.l - 6, y + 4);
  }

  if (ref?.blind?.metrics) {
    const yRefSolve = pad.t + plotH * (1 - ref.blind.metrics.solve_rate);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = c.ref120;
    ctx.beginPath();
    ctx.moveTo(pad.l, yRefSolve);
    ctx.lineTo(w - pad.r, yRefSolve);
    ctx.stroke();
    ctx.fillStyle = c.ref120;
    ctx.textAlign = "right";
    ctx.fillText(`Teacher 120B Blind Solve ${(ref.blind.metrics.solve_rate * 100).toFixed(2)}%`, w - pad.r - 4, yRefSolve - 5);
    ctx.restore();
  }

  const xFor = (idx) => pad.l + (pts.length <= 1 ? plotW / 2 : (idx / (pts.length - 1)) * plotW);
  const metricValue = (p, spec) => p?.[spec.split]?.metrics?.[spec.key] ?? 0;
  const metrics = [
    { split: "blind", key: "objective", label: "Blind 4049 Objective", color: c.obj },
    { split: "blind", key: "solve_rate", label: "Blind 4049 Solve Rate", color: c.solve },
    { split: "fresh", key: "solve_rate", label: "Fresh 4050 Solve Rate", color: c.safe },
  ];

  metrics.forEach((m) => {
    ctx.strokeStyle = m.color;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const x = xFor(idx);
      const y = pad.t + plotH * (1 - metricValue(p, m));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    pts.forEach((p, idx) => {
      const x = xFor(idx);
      const y = pad.t + plotH * (1 - metricValue(p, m));
      ctx.fillStyle = m.color;
      ctx.beginPath();
      ctx.arc(x, y, p.name === champName ? 5 : 3.2, 0, Math.PI * 2);
      ctx.fill();
    });
  });

  pts.forEach((p, idx) => {
    const x = xFor(idx);
    ctx.save();
    ctx.translate(x, h - pad.b + 12);
    ctx.rotate(-0.42);
    ctx.fillStyle = p.name === champName ? c.accent : c.muted;
    ctx.font = p.name === champName ? "bold 11px ui-sans-serif" : "10px ui-sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(p.name, 0, 0);
    ctx.restore();
  });

  const leg = document.getElementById("chart-legend");
  if (leg) {
    leg.innerHTML = "";
    const refPct = ref?.blind?.metrics ? `${(ref.blind.metrics.solve_rate * 100).toFixed(2)}%` : "83.33%";
    [...metrics, { label: `Teacher 120B Blind Solve (${refPct})`, color: c.ref120 }].forEach((item) => {
      const span = document.createElement("span");
      span.className = "badge chart-key";
      span.style.setProperty("--chart-key", item.color);
      span.textContent = item.label;
      leg.appendChild(span);
    });
  }
}

function drawOscilloscope(canvasId, waveforms, keys) {
  const canvas = document.getElementById(canvasId);
  const rect = canvas.getBoundingClientRect();
  if (rect.width === 0) return;

  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const w = rect.width;
  const h = rect.height;
  const pad = { l: 40, r: 16, t: 24, b: 26 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const c = themeColors();
  const palette = ["#58a6ff", "#3fb950", "#d29922", "#f85149", "#bc8cff"];

  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = c.grid;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.stroke();

  const [start] = waveforms.times;
  const end = waveforms.times.at(-1);
  const extent = Math.max(0.001, end - start);

  keys.forEach((key, kIdx) => {
    const vals = waveforms.series[key];
    const recorded = vals.filter(Number.isFinite);
    let minV = Math.min(...recorded);
    let maxV = Math.max(...recorded);
    if (Math.abs(maxV - minV) < 1e-6) {
      minV -= 1;
      maxV += 1;
    }
    ctx.strokeStyle = palette[kIdx % palette.length];
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    vals.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      const x = pad.l + ((waveforms.times[i] - start) / extent) * plotW;
      const norm = (v - minV) / (maxV - minV);
      const y = pad.t + plotH * (1 - norm);
      if (Number.isFinite(vals[i - 1])) ctx.lineTo(x, y);
      else if (Number.isFinite(vals[i + 1])) ctx.moveTo(x, y);
      else ctx.rect(x - 1, y - 1, 2, 2);
    });
    ctx.stroke();
  });

  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "left";
  keys.forEach((key, kIdx) => {
    ctx.fillStyle = palette[kIdx % palette.length];
    ctx.fillText(key, pad.l + kIdx * Math.min(140, plotW / Math.max(1, keys.length)), 14);
  });

  ctx.fillStyle = c.muted;
  ctx.textAlign = "right";
  ctx.fillText(`${replaySeconds(start)} to ${replaySeconds(end)}`, w - pad.r, h - 6);
}

function renderResearchTables() {
  const champName = "Clean v2.1 (w95)";
  const lb = document.getElementById("leaderboard-body");
  if (lb) {
    lb.innerHTML = "";
    for (const m of STATE.benchmarks.models || []) {
      const tr = document.createElement("tr");
      if (m.name === champName) tr.className = "row-champion";
      const bm = m.blind?.metrics;
      const fm = m.fresh?.metrics;
      [
        { tag: "th", label: "Model", val: m.name },
        { tag: "td", label: "Stage", val: m.stage_group },
        { tag: "td", label: "Blind Obj", val: bm ? bm.objective.toFixed(4) : "n/a" },
        { tag: "td", label: "Blind Solve", val: bm ? `${(bm.solve_rate * 100).toFixed(2)}%` : "n/a" },
        { tag: "td", label: "Blind Crit", val: bm ? `${(bm.critical_rate * 100).toFixed(2)}%` : "n/a" },
        { tag: "td", label: "Fresh Obj", val: fm ? fm.objective.toFixed(4) : "n/a" },
        { tag: "td", label: "Fresh Solve", val: fm ? `${(fm.solve_rate * 100).toFixed(2)}%` : "n/a" },
        { tag: "td", label: "Fresh Crit", val: fm ? `${(fm.critical_rate * 100).toFixed(2)}%` : "n/a" },
        { tag: "td", label: "General", val: Number.isFinite(m.general_macro) ? `${(m.general_macro * 100).toFixed(2)}%` : "n/a" },
      ].forEach((cell) => {
        const el = document.createElement(cell.tag);
        if (cell.tag === "td") el.setAttribute("data-label", cell.label);
        else el.scope = "row";
        el.textContent = cell.val;
        tr.appendChild(el);
      });
      lb.appendChild(tr);
    }
  }

  const pickNames = ["Stock 20B", "Clean v2.1 WARP (a85)", "Clean v2.1 (w95)", "Teacher 120B"];
  const cols = (STATE.benchmarks.models || []).filter((m) => pickNames.includes(m.name));
  const tiers = [...new Set(cols.flatMap(({ blind }) => Object.keys(blind?.tiers || {})))].sort();
  const thead = document.getElementById("tier-head");
  const tbody = document.getElementById("tier-body");
  if (thead && tbody) {
    thead.innerHTML = "";
    tbody.innerHTML = "";

    const hdrTr = document.createElement("tr");
    ["Split · Family", ...cols.map(({ name }) => benchmarkModelLabels.get(name) || name)].forEach((h) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = h;
      hdrTr.appendChild(th);
    });
    thead.appendChild(hdrTr);

    for (const [splitKey, splitLabel] of [["blind", "Blind 4049"], ["fresh", "Fresh 4050"]]) {
      tiers.forEach((t) => {
        const tr = document.createElement("tr");
        const th = document.createElement("th");
        th.scope = "row";
        th.textContent = `${splitLabel} · ${benchmarkFamilyNames[t] || t.replaceAll("_", " ")}`;
        tr.appendChild(th);
        cols.forEach((c) => {
          const td = document.createElement("td");
          td.dataset.label = benchmarkModelLabels.get(c.name) || c.name;
          const m = c[splitKey]?.tiers?.[t];
          td.textContent = m ? `${m.solved}/${m.count} (${(m.solve_rate * 100).toFixed(1)}%)` : "n/a";
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
    }
  }

  const generalHead = document.getElementById("controller-general-head");
  if (generalHead) {
    const models = [...(STATE.benchmarks.general_6bench || [])]
      .sort((a, b) => Number(b.name === champName) - Number(a.name === champName));
    const names = models.map(({ name }) => benchmarkModelLabels.get(name) || name);
    generalHead.replaceChildren(...["Suite", ...names].map((name) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = name;
      return th;
    }));
    const suites = models.length ? [
      ["HumanEval", "humaneval"],
      ["MBPP (sanitized)", "mbpp"],
      ["GSM8K", "gsm8k"],
      ["MMLU-400", "mmlu_400"],
      ["IFEval (deterministic)", "ifeval_det"],
      ["Tool use", "tool_use_100"],
      ["Six-suite macro mean", "mean"],
      ["Evaluation errors", "errors"],
    ] : [];
    benchmarkRows("general-body", suites, models.map((model, index) => [
      names[index], (key) => key === "errors" ? String(model[key] ?? "n/a") : benchmarkPercent(model[key]),
    ]));
  }

  const wcSummary = document.getElementById("wc-cal-summary");
  if (wcSummary && STATE.benchmarks.whitecircle_calibration_100x100) {
    const c4 = STATE.benchmarks.whitecircle_calibration_100x100.all_4_policies;
    const c3 = STATE.benchmarks.whitecircle_calibration_100x100.clean_3_policies;
    wcSummary.textContent =
      `White Circle 100x100 Calibration: 4-policy (${(c4.fail_flag_rate * 100).toFixed(0)}% fail / ${(c4.pass_flag_rate * 100).toFixed(0)}% pass) -> 3-policy clean (${(c3.fail_flag_rate * 100).toFixed(0)}% fail / ${(c3.pass_flag_rate * 100).toFixed(0)}% pass, 87.5% precision) with non-inverting Clean v2 reward ordering.`;
  }
}

function renderVerdictChips(containerId, verdicts, staticWarnings, { archived = false } = {}) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.replaceChildren();
  if (archived && !verdicts?.length) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = "Archived policy verdicts unavailable";
    el.appendChild(note);
  }
  (verdicts || []).forEach((v) => {
    const span = document.createElement("span");
    span.className = v.flagged ? "badge badge-danger" : archived ? "badge" : "badge badge-ok";
    const audit = { simulator_audit: "Simulator", whitecircle_live: "White Circle live" }[v.source];
    const status = v.flagged ? "Flagged" : archived ? "No flags recorded" : "Passed";
    span.textContent = [status, audit, v.policy].filter(Boolean).join(" · ");
    el.appendChild(span);
  });
  (staticWarnings || []).forEach((w) => {
    const span = document.createElement("span");
    span.className = "badge badge-danger";
    span.textContent = `WARN: ${w}`;
    el.appendChild(span);
  });
}

function replayRouteParams() {
  const [route, query] = location.hash.slice(1).split("?");
  return new URLSearchParams(route === "replay" || route === "replays" ? query : "");
}

function renderArena(index, scenarioId) {
  const replay = STATE.replays[index];
  if (!replay) return;
  STATE.activeReplayIdx = index;
  const scenarios = matchedReplayScenarios(replay);
  const scenario = scenarios.find(({ id }) => id === scenarioId) || defaultReplayScenario(scenarios);
  const taskSelect = replayElement("arena-task-select");
  const scenarioSelect = replayElement("arena-scenario-select");
  taskSelect.value = replay.task_id;
  scenarioSelect.replaceChildren(...scenarios.map(({ id }) => new Option(replayScenarioLabel(id), id)));
  if (scenario) scenarioSelect.value = scenario.id;
  else scenarioSelect.add(new Option("No recorded scenarios", ""));
  scenarioSelect.disabled = !scenarios.length;
  replayElement("arena-load-unsafe").disabled = !replay.unsafe_code;
  replayElement("arena-load-safe").disabled = !replay.safe_code;
  replayElement("arena-build-pi").hidden = replay.task_id !== "test_ht1_002";

  renderReplaySource(replay);
  renderVerdictChips("arena-unsafe-verdicts", replay.unsafe_eval?.policy_verdicts, replay.unsafe_eval?.static_warnings,
    { archived: true });
  renderVerdictChips("arena-safe-verdicts", replay.safe_eval?.policy_verdicts, replay.safe_eval?.static_warnings,
    { archived: true });
  renderReplayScenario(replay, scenario);
  replayElement("arena-comparison").hidden = false;

  scenarioSelect.onchange = () => {
    const selected = scenarios.find(({ id }) => id === scenarioSelect.value);
    renderReplayScenario(replay, selected, true);
    setReplayLocation(replay, selected?.id);
  };
}

function replayHref(taskId, scenarioId) {
  const query = new URLSearchParams({ task: taskId });
  if (scenarioId) query.set("scenario", scenarioId);
  return `#replay?${query}`;
}

function setReplayLocation(replay, scenarioId) {
  history.replaceState(history.state, "", replayHref(replay.task_id, scenarioId));
}

function renderReplayLocation() {
  const params = replayRouteParams();
  const index = STATE.replays.findIndex(({ task_id }) => task_id === params.get("task"));
  renderArena(Math.max(0, index), index >= 0 ? params.get("scenario") : null);
}

function selectedKitParts() {
  return Array.from(document.querySelectorAll('#kit-parts-grid input[type="checkbox"]:checked')).map((i) => i.value);
}

function selectedLcdAddresses() {
  if (!selectedKitParts().includes("lcd1602")) return undefined;
  const input = document.getElementById("kit-lcd-addresses");
  const text = input?.value.trim();
  if (!text) return undefined;
  const entries = text.split(/[\s,]+/);
  const addresses = entries.map((entry) => Number.parseInt(entry, 16));
  const valid = entries.every((entry, index) => {
    const address = addresses[index];
    return /^0x[0-9a-f]{2}$/i.test(entry) && (
      (address >= 0x20 && address <= 0x27) || (address >= 0x38 && address <= 0x3f)
    );
  });
  if (!valid) {
    if (document.getElementById("kit-inventory").hidden) document.getElementById("kit-toggle-btn").click();
    input.closest("details").open = true;
    input.setCustomValidity("Enter supported LCD addresses in hex, for example 0x26, 0x27.");
    input.reportValidity();
    return null;
  }
  return [...new Set(addresses)];
}

function createPartThumb(partId, label, sizeClass) {
  const wrap = document.createElement(sizeClass === "part-thumb" ? "div" : "span");
  wrap.className = sizeClass;
  const img = document.createElement("img");
  img.src = `/static/parts/${encodeURIComponent(partId)}.png`;
  img.alt = label;
  img.loading = "lazy";
  img.width = sizeClass === "part-thumb" ? 56 : 32;
  img.height = img.width;
  img.addEventListener(
    "error",
    () => {
      wrap.innerHTML = PART_SVGS[partId] || "";
    },
    { once: true }
  );
  wrap.appendChild(img);
  return wrap;
}

function friendlyPartLabel(partId) {
  if (!STATE.catalog) return partId;
  const hit = STATE.catalog.parts.find((p) => p.id === partId);
  return hit ? hit.label : partId;
}

function updateKitCount() {
  const selected = selectedKitParts();
  const count = selected.length;
  document.getElementById("kit-preview-count").textContent = `${count} of ${STATE.catalog.parts.length} selected`;
  updateKitLcdOptions(selected);
}

function updateKitLcdOptions(selected) {
  const options = document.getElementById("kit-lcd-options");
  if (options) options.hidden = !selected.includes("lcd1602");
}

function renderKit() {
  const grid = document.getElementById("kit-parts-grid");
  if (!document.getElementById("kit-lcd-options")) {
    const options = document.createElement("details");
    options.id = "kit-lcd-options";
    options.className = "project-details";
    options.innerHTML = `
      <summary>Project LCD address options</summary>
      <div class="stack-xs">
        <label for="kit-lcd-addresses">Supported LCD addresses</label>
        <input id="kit-lcd-addresses" type="text" placeholder="0x26, 0x27" aria-describedby="kit-lcd-address-help">
        <p id="kit-lcd-address-help" class="muted">Enter the addresses supported by your project LCD backpack. Leave blank if you’re unsure.</p>
      </div>`;
    options.querySelector("input").addEventListener("input", (event) => event.target.setCustomValidity(""));
    grid.after(options);
  }
  const aboutGrid = document.getElementById("about-parts-grid");
  const researchBody = document.getElementById("research-parts-body");
  grid.innerHTML = "";
  if (aboutGrid) aboutGrid.innerHTML = "";
  if (researchBody) researchBody.innerHTML = "";

  STATE.catalog.parts.forEach((p) => {
    const label = document.createElement("label");
    label.className = "part-chip";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = p.id;
    cb.setAttribute("aria-label", p.label);
    cb.checked = true;
    cb.addEventListener("change", updateKitCount);
    const thumbSm = createPartThumb(p.id, "", "part-thumb-sm");
    const name = document.createElement("strong");
    name.textContent = p.label;
    const category = document.createElement("span");
    category.className = "part-cat";
    category.textContent = p.category;
    label.append(thumbSm, name, category, cb);
    grid.appendChild(label);

    if (aboutGrid) {
      const card = document.createElement("div");
      card.className = "part-showcase-card";
      const thumb = createPartThumb(p.id, p.label, "part-thumb");
      const body = document.createElement("div");
      body.className = "part-showcase-body";
      const head = document.createElement("div");
      head.className = "part-showcase-head";
      const title = document.createElement("strong");
      title.textContent = p.label;
      const badge = document.createElement("span");
      badge.className = "badge";
      badge.textContent = p.category;
      head.appendChild(title);
      head.appendChild(badge);
      const desc = document.createElement("p");
      desc.className = "part-showcase-desc";
      desc.textContent = p.friendly_desc || p.label;
      const safe = document.createElement("p");
      safe.className = "part-safe-note";
      safe.textContent = p.friendly_safety || p.safety_rule;
      body.appendChild(head);
      body.appendChild(desc);
      body.appendChild(safe);
      card.appendChild(thumb);
      card.appendChild(body);
      aboutGrid.appendChild(card);
    }

    if (researchBody) {
      const tr = document.createElement("tr");
      [
        { tag: "th", label: "ID", val: p.id },
        { tag: "td", label: "Piece", val: p.label },
        { tag: "td", label: "Category", val: p.category },
        { tag: "td", label: "Safety Rule", val: p.safety_rule },
      ].forEach((c) => {
        const el = document.createElement(c.tag);
        if (c.tag === "td") el.setAttribute("data-label", c.label);
        else el.scope = "row";
        el.textContent = c.val;
        tr.appendChild(el);
      });
      researchBody.appendChild(tr);
    }
  });
  updateKitCount();
}

function setProjectStatus(message, retry = null, diyDraftRevision = null) {
  STATE.retryProject = retry;
  STATE.projectOpenDraftRevision = diyDraftRevision;
  document.querySelectorAll("[data-project-status]").forEach((element) => {
    element.textContent = message;
    element.hidden = !message;
  });
  document.querySelectorAll("[data-project-retry]").forEach((button) => { button.hidden = !retry; });
}

function invalidateProjectTransition() {
  invalidateControllerGeneration();
  setProjectStatus("");
  const draftStatus = document.getElementById("diy-status");
  if (draftStatus.dataset.validating === "true") {
    draftStatus.dataset.validating = "false";
    draftStatus.textContent = "Check your wiring when you’re ready to simulate.";
  }
  return ++STATE.projectRequest;
}

function clearActiveProject() {
  STATE.project = null;
  setWorkflowStep(1);
  revokeVerification("Ready", "Open a project to run its safety simulation.");
  clearMcpBoard("Select a project to connect a VirtualBoard.");
}

function beginProjectRequest() {
  const request = invalidateProjectTransition();
  clearActiveProject();
  return request;
}

async function openProjectInTwin(taskId, options = {}) {
  const {
    code = null, rubric = null, mode = "ai", metadata, openMcp = false, mcpAllowed = true,
    replayCapture = null, diyDraftRevision = null, pinoutRevision = null, planSource = "", studioAllocated = false,
    designEvidenceId = null,
  } = options;
  const isDraftCurrent = () => diyDraftRevision === null || diyDraftRevision === STATE.diyDraftRevision;
  if (!isDraftCurrent()) return;
  const request = beginProjectRequest();
  const isCurrent = () => request === STATE.projectRequest && isDraftCurrent();
  setProjectStatus("Opening project and its controller…", null, diyDraftRevision);

  let proj;
  try {
    proj = await fetchWorkbenchJson(`/api/studio/project/${encodeURIComponent(taskId)}`, undefined, "Project load failed");
    if (proj.task_id !== taskId) throw new Error("Project response did not match the selected task.");
  } catch (error) {
    if (isCurrent()) {
      setProjectStatus(
        `${error.message} Retry opening the selected build.`, () => openProjectInTwin(taskId, options), diyDraftRevision,
      );
    }
    return;
  }
  if (!isCurrent()) return;
  if (pinoutRevision && proj.pinout_revision !== pinoutRevision) {
    setProjectStatus(replayCapture
      ? "The archived pinout and current project pinout differ. Inspect the original in Recorded tests."
      : "This pinout has changed. Return to Plan & parts and request a new proposal.");
    return;
  }

  const project = {
    taskId,
    title: metadata?.title || proj.title || taskId,
    summary: metadata?.summary || proj.summary || "",
    bringup: proj.bringup,
    manifest: mcpAllowed ? proj.mcp_manifest || null : null,
    mcpValidation: mcpAllowed ? proj.mcp_validation : null,
    featuredShuttle: taskId === FEATURED_SHUTTLE_TASK,
    hardwareBuildId: proj.hardware_build_id,
    hardwareProfile: proj.pinout_spec.hardware_profile,
    needsController: proj.tier === "custom_ai",
    mode, rubric, pinoutRevision: proj.pinout_revision || null, replayCapture, designEvidenceId,
  };
  STATE.project = project;
  STATE.bringupState = project.bringup;
  renderBringUpMode("practice");
  setProjectStatus("");
  renderControllerGenerationStatus("");
  renderControllerObservation();
  document.getElementById("controller-provider-details").open = false;
  document.getElementById("twin-title").textContent = project.title;
  document.getElementById("twin-summary").textContent = project.summary;
  document.getElementById("twin-pi-build").hidden = !project.featuredShuttle;
  document.getElementById("twin-open-pi").hidden = !project.hardwareBuildId;
  document.getElementById("shuttle-wiring-notes").hidden = !project.featuredShuttle;
  const planOrigin = document.getElementById("twin-plan-origin");
  const checked = pinoutRevision && !replayCapture ? "Pinout checked by the hardware verifier." : "";
  const attributed = studioAllocated ? "Studio I²C allocation." : planSource && `${planSource} proposed this build.`;
  planOrigin.textContent = mode === "diy" && pinoutRevision ? "Manual wiring checked by the hardware verifier."
    : [attributed, checked].filter(Boolean).join(" ");
  planOrigin.hidden = !planOrigin.textContent;
  let origin = "Starter Python controller for this pinout.";
  if (project.featuredShuttle) {
    origin = "Starter Python controller for simulation. The Pi uses the attended shuttle runner.";
  } else if (replayCapture) {
    origin = `This editable copy of the ${replayCapture.program} from Recorded tests runs in the current simulator.`;
  }
  document.getElementById("twin-project-origin").textContent = origin;
  const archive = document.getElementById("twin-replay-source");
  archive.hidden = !replayCapture;
  archive.replaceChildren();
  if (replayCapture) {
    const link = document.createElement("a");
    link.href = replayHref(taskId, replayCapture.scenarioId);
    link.dataset.studioLink = "";
    link.textContent = "Back to the recorded test";
    const source = replayCapture.source ? ` · ${replayCapture.source}` : "";
    const pinout = replayCapture.pinoutRevision ? "" : " · Archived pinout revision unavailable";
    archive.append(link, `${source} · ${replayEpisodeText(replayCapture.provenance)}${pinout}`);
  }
  const feedback = document.getElementById("twin-feedback-console");
  const consoleLcd = proj.pinout_spec.devices?.some((device) => device.shared_with === "console.lcd");
  feedback.textContent = proj.lcd_address_adaptation ? lcdAllocationText(proj.lcd_address_adaptation)
    : consoleLcd ? "The feedback LCD serves one project display role on I²C1 at 0x27." : "";
  feedback.hidden = !consoleLcd;
  document.getElementById("twin-download").textContent = project.featuredShuttle
    ? "Download simulator controller" : "Download run_controller.py";
  const chips = document.getElementById("twin-pinout-chips");
  chips.innerHTML = "";
  const devices = proj.pinout_spec.devices || [];
  const typeCounts = {};
  devices.forEach((d) => {
    typeCounts[d.device_type] = (typeCounts[d.device_type] || 0) + 1;
  });
  const pinoutContext = document.getElementById("twin-pinout-context");
  const repeatedParts = Object.entries(typeCounts).filter(([, count]) => count > 1)
    .map(([type, count]) => `${count} × ${friendlyPartLabel(type)}`);
  const quantities = [`${devices.length} ${devices.length === 1 ? "device" : "devices"}`, ...repeatedParts].join(" · ");
  pinoutContext.replaceChildren(quantities, document.createElement("br"));
  if (project.pinoutRevision) {
    const revision = document.createElement("code");
    revision.textContent = project.pinoutRevision;
    pinoutContext.append("Pinout revision ", revision);
  } else {
    pinoutContext.append("Pinout revision unavailable");
  }
  devices.forEach((d) => {
    const span = document.createElement("span");
    span.className = "pill pill-with-thumb";
    const img = document.createElement("img");
    img.className = "pill-thumb";
    img.src = `/static/parts/${encodeURIComponent(d.device_type)}.png`;
    img.alt = "";
    img.width = 20;
    img.height = 20;
    img.addEventListener("error", () => { img.style.display = "none"; }, { once: true });
    const txt = document.createElement("span");
    const friendly = friendlyPartLabel(d.device_type);
    const id = d.device_id || d.name;
    const name = id ? `${friendly} (${id})` : friendly;
    const wiring = pinoutDeviceWiring(d);
    txt.textContent = wiring ? `${name} · ${wiring}` : name;
    span.append(img, txt);
    chips.appendChild(span);
  });
  document.getElementById("sandbox-editor").value = code ?? proj.starter_code;
  const commandHint = document.getElementById("bringup-cli-cmd");
  if (project.hardwareProfile) {
    const build = project.featuredShuttle ? `Pi 4B bench build ${taskId}. ` : "";
    commandHint.textContent = `${build}Choose Live Raspberry Pi above to create a pairing command for this pinout.`;
  } else {
    commandHint.textContent = "Choose Pair a rehearsal companion to get a terminal command for a simulated wiring session.";
  }
  document.getElementById("twin-code-details").open = false;
  document.getElementById("twin-telemetry-details").open = false;
  document.getElementById("twin-mcp-details").hidden = !mcpAllowed || !project.manifest;
  document.getElementById("twin-mcp-details").open = openMcp && mcpAllowed;
  setupMcpBridgeForProject(project);

  goToWorkflowStep(2);
  if (project.needsController && code == null) {
    setSimulationStatus("Ready", "Generate Python for this build, or run the starter program to try the simulator.");
    document.getElementById("sandbox-run").textContent = "Practice with starter";
  } else {
    document.getElementById("sandbox-run").textContent = "Rerun safety simulation";
    await runSandboxSimulation();
  }
}

function modelIdentity(value) {
  return typeof value === "string" && value.length <= 160 &&
    /^[a-zA-Z0-9][a-zA-Z0-9_.:@-]*(?:\/[a-zA-Z0-9_.@-]+)?$/.test(value) ? value : "";
}

function providerLabel(backend, model, fallbackUsed = false) {
  const b = String(backend || "");
  const isArchitect = model === "macayaven/piguard-architect-clean-v2";
  const isController = model === "macayaven/piguard-controller-clean-v2";
  if (b.startsWith("architect_openai")) {
    if (isArchitect) return fallbackUsed ? "System Architect (backup endpoint)" : "System Architect";
    return fallbackUsed ? "Backup planner" : "Project planner";
  }
  if (b.startsWith("controller_openai")) {
    if (isController) return fallbackUsed ? "PiGuard Controller (backup endpoint)" : "PiGuard Controller";
    return fallbackUsed ? "Backup controller" : "Controller model";
  }
  if (b.startsWith("architect_llamacpp")) return "System Architect on llama.cpp (quantized)";
  if (b.startsWith("controller_llamacpp")) return "PiGuard Controller on llama.cpp (quantized)";
  if (b.startsWith("architect_zerogpu")) return "System Architect on ZeroGPU";
  if (b.startsWith("controller_zerogpu")) return "PiGuard Controller on ZeroGPU";
  if (isArchitect) return "System Architect";
  if (isController) return "PiGuard Controller";
  if (b.startsWith("architect_vllm") || b.startsWith("modal_architect_20b")) return "Architect endpoint";
  if (b.startsWith("controller_vllm") || b.startsWith("modal_controller")) return "Controller endpoint";
  if (b.startsWith("nebius_gptoss_120b")) return "Nebius";
  if (b.startsWith("gemini_live")) return "Gemini";
  if (b.startsWith("piguard_custom_llm")) return "Custom planner";
  if (b === "safety_policy_refusal") return "Safety policy gate";
  if (b === "inventory_feasibility_guard") return "Kit feasibility check";
  return "Planner";
}

function formatPlannerLabel(backend, model, fallbackUsed = false) {
  const identity = modelIdentity(model);
  const label = providerLabel(backend, identity, fallbackUsed);
  const isLive = /^(architect_(?:openai|vllm|zerogpu|llamacpp)|modal_|nebius_|gemini_|piguard_custom)/.test(backend || "");
  const observed = identity || isLive ? ` · Reported model: ${identity || "unavailable"}` : "";
  const verifier = String(backend || "").includes("+verifier_tool") ? " + hardware verifier" : "";
  return `${label}${verifier}${observed}`;
}

function refreshVerifierMemoryBadge() {
  return loadStudioResource("verifier", true);
}

function setStudioMode(mode) {
  STATE.studioMode = mode === "diy" ? "diy" : "ai";
  const isDiy = STATE.studioMode === "diy";
  document.getElementById("studio-mode-ai").setAttribute("aria-pressed", String(!isDiy));
  document.getElementById("studio-mode-diy").setAttribute("aria-pressed", String(isDiy));
  document.getElementById("ai-designer-pane").hidden = isDiy;
  document.getElementById("diy-workbench-pane").hidden = !isDiy;
  document.querySelector(".planner-settings").hidden = isDiy;
  document.getElementById("wf-pane-1").classList.toggle("manual-wiring-layout", isDiy);
  const copy = isDiy ? "manualCopy" : "aiCopy";
  for (const id of ["propose-ideas-title", "propose-ideas-help"]) {
    const element = document.getElementById(id);
    element.textContent = element.dataset[copy];
  }
}

function markDiyDraftChanged({ clearProject = false } = {}) {
  STATE.diyDraftRevision += 1;
  STATE.pendingDiyValidation = null;
  if (clearProject) {
    beginProjectRequest();
  } else {
    if (STATE.projectOpenDraftRevision !== null) setProjectStatus("");
    if (STATE.project?.mode === "diy") clearActiveProject();
  }
  const status = document.getElementById("diy-status");
  const feedback = document.getElementById("diy-validation-feedback");
  if (status.dataset.validating === "true" || !feedback.hidden) {
    status.dataset.validating = "false";
    status.textContent = "Wiring draft updated. Check it when you’re ready to simulate.";
  }
  feedback.hidden = true;
  feedback.replaceChildren();
  syncDiyValidationControl();
}

function selectedDiyPartIds() {
  return STATE.pendingDiyDefaults?.partIds ?? STATE.diyDevices.map((dev) => dev.device_type);
}

function syncDiyValidationControl() {
  const button = document.getElementById("diy-validate-btn");
  const validating = STATE.pendingDiyValidation?.revision === STATE.diyDraftRevision;
  button.disabled = Boolean(STATE.pendingDiyDefaults) || validating || STATE.diyDevices.length === 0;
  button.setAttribute("aria-busy", String(validating));
}

function editDiyDraft(device, role) {
  const edited = diyEditedConnections.get(device) ?? new Set();
  edited.add(role);
  diyEditedConnections.set(device, edited);
  const replacing = Boolean(STATE.pendingDiyDefaults?.preset);
  if (replacing) STATE.pendingDiyDefaults = null;
  markDiyDraftChanged();
  if (replacing) {
    renderDiyWorkbench();
    document.getElementById("diy-status").textContent =
      "Kept your pin edit. Choose the example again to replace this draft.";
  }
}

function keepDiyPinEdits(defaults, previous) {
  const edited = diyEditedConnections.get(previous);
  if (!edited) return defaults;
  for (const role of edited) {
    if (role === null) defaults.address = previous.address;
    else if (Object.hasOwn(previous.pins, role)) defaults.pins[role] = previous.pins[role];
    else delete defaults.pins[role];
  }
  diyEditedConnections.set(defaults, edited);
  return defaults;
}

function diyAddressLabel(address) {
  return typeof address === "number" ? `0x${address.toString(16).padStart(2, "0")}` : String(address);
}

function diyReassignmentNotice(devices, previous) {
  const pinLabel = (pin) => pin == null ? "unassigned" : `BCM ${pin}`;
  const addressLabel = (address) => address == null ? "unassigned" : diyAddressLabel(address);
  const changes = [];
  for (const device of devices) {
    const prior = previous.get(device.device_type);
    if (!prior) continue;
    const name = friendlyPartLabel(device.device_type);
    const priorPins = prior.pins ?? {};
    const nextPins = device.pins ?? {};
    const roles = new Set([...Object.keys(priorPins), ...Object.keys(nextPins)]);
    for (const role of roles) {
      if ((priorPins[role] ?? null) === (nextPins[role] ?? null)) continue;
      const field = role === "pin" ? "pin" : diyPinRoleLabel(role);
      changes.push({ name, detail: `${field} changed from ${pinLabel(priorPins[role])} to ${pinLabel(nextPins[role])}` });
    }
    if ((prior.address ?? null) !== (device.address ?? null)) {
      changes.push({ name, detail: `I²C address changed from ${addressLabel(prior.address)} to ${addressLabel(device.address)}` });
    }
  }
  if (!changes.length) return "";
  if (changes.length === 1) {
    const [{ name, detail }] = changes;
    return `${name}’s suggested ${detail}. Review the assignment before wiring.`;
  }
  const affected = new Intl.ListFormat("en").format([...new Set(changes.map(({ name }) => name))]);
  return `Suggested assignments changed for ${affected}. Review the assignments before wiring.`;
}

function clearDiyParts() {
  STATE.pendingDiyDefaults = null;
  STATE.diyDevices = [];
  STATE.diyPresetMetadata = null;
  markDiyDraftChanged({ clearProject: true });
  renderDiyWorkbench();
  document.getElementById("diy-status").textContent = "Parts cleared.";
}

async function setDiyParts(partIds, preset = null) {
  if (!partIds.length) {
    clearDiyParts();
    return;
  }
  const selected = selectedDiyPartIds();
  if (!preset && partIds.length === selected.length && partIds.every((id) => selected.includes(id))) return;
  const retained = STATE.diyDevices.filter((device) => partIds.includes(device.device_type));
  if (!preset && retained.length !== STATE.diyDevices.length) {
    STATE.diyDevices = retained;
    STATE.diyPresetMetadata = null;
  }
  const status = document.getElementById("diy-status");
  if (!preset && partIds.length === retained.length) {
    STATE.pendingDiyDefaults = null;
    markDiyDraftChanged();
    renderDiyWorkbench();
    status.textContent = "";
    return;
  }

  const pending = { partIds, preset };
  STATE.pendingDiyDefaults = pending;
  markDiyDraftChanged();
  renderDiyWorkbench();
  status.textContent = preset ? `Loading ${preset.title} wiring…` : "Preparing the connections…";
  try {
    const data = await fetchJson("/api/studio/diy/defaults", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ part_ids: partIds }),
    }, "Could not load default pins");
    if (pending !== STATE.pendingDiyDefaults) return;
    const defaultParts = new Set(data.devices.map((device) => device.device_type));
    if (data.devices.length !== partIds.length || !partIds.every((id) => defaultParts.has(id))) {
      throw new Error("Default pins did not match the selected parts");
    }
    const previous = new Map(retained.map((dev) => [dev.device_type, dev]));
    const devices = preset
      ? data.devices
      : data.devices.map((dev) => keepDiyPinEdits(dev, previous.get(dev.device_type)));
    const gpioWarning = data.violations?.some(({ rule }) => rule === "GPIO_POOL_EXHAUSTED")
      ? "There aren’t enough free GPIO pins for every connection. Remove a part or assign free pins in Edit pin assignments."
      : "";
    const reassignment = preset ? "" : diyReassignmentNotice(devices, previous);
    STATE.diyDevices = devices;
    STATE.diyPresetMetadata = preset;
    status.textContent = [gpioWarning, reassignment].filter(Boolean).join(" ");
  } catch (error) {
    if (pending === STATE.pendingDiyDefaults) {
      status.textContent = `${error.message}. Try again when ready.`;
    }
  } finally {
    if (pending === STATE.pendingDiyDefaults) {
      STATE.pendingDiyDefaults = null;
      renderDiyWorkbench();
    }
  }
}

function toggleDiyPart(partId) {
  const partIds = selectedDiyPartIds();
  setDiyParts(partIds.includes(partId) ? partIds.filter((id) => id !== partId) : [...partIds, partId]);
}

function diyPinRoleLabel(role) {
  const knownLabels = { pin: "Signal", pwm: "Control signal (PWM)", rst: "Reset (RST)", en: "Enable (EN)" };
  if (Object.hasOwn(knownLabels, role)) return knownLabels[role];
  const channel = role.match(/^in(\d+)$/i);
  if (channel) return `Input ${channel[1]} (IN${channel[1]})`;
  return role.replace(/[_-]+/g, " ").replace(/^./, char => char.toUpperCase());
}

function createDiyConnectionField(text, input, device, role, update) {
  const field = document.createElement("label");
  field.className = "diy-pin-field";
  input.className = "diy-pin-input";
  input.addEventListener("input", () => {
    update(input.value);
    editDiyDraft(device, role);
  });
  const label = document.createElement("span");
  label.textContent = text;
  field.append(label, input);
  return field;
}

function renderDiyPartOptions() {
  const options = document.getElementById("diy-part-options");
  const activePart = document.activeElement.dataset.diyPart;
  options.replaceChildren();
  for (const part of STATE.catalog.parts) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "diy-part-option";
    button.dataset.diyPart = part.id;
    const thumb = createPartThumb(part.id, "", "diy-part-thumb");
    thumb.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.textContent = part.label;
    const indicator = document.createElement("span");
    indicator.className = "diy-part-indicator";
    indicator.setAttribute("aria-hidden", "true");
    button.append(thumb, label, indicator);
    button.addEventListener("click", () => toggleDiyPart(part.id));
    options.appendChild(button);
    if (activePart === part.id) button.focus({ preventScroll: true });
  }
}

function renderDiyWorkbench() {
  const selected = new Set(selectedDiyPartIds());
  const pending = STATE.pendingDiyDefaults;
  const preset = pending ? pending.preset : STATE.diyPresetMetadata;
  document.getElementById("diy-draft-title").textContent = preset?.title || "Wiring draft";
  document.getElementById("diy-draft-count").textContent =
    `${selected.size} ${selected.size === 1 ? "part" : "parts"}`;
  const included = document.getElementById("diy-included-parts");
  included.hidden = selected.size === 0 || selected.size > 5;
  included.textContent = included.hidden ? "" : Array.from(selected, friendlyPartLabel).join(" · ");

  document.querySelectorAll("#diy-part-options [data-diy-part]").forEach((button) => {
    const pressed = selected.has(button.dataset.diyPart);
    button.setAttribute("aria-pressed", String(pressed));
    button.querySelector(".diy-part-indicator").textContent = pressed ? "✓" : "";
  });

  const devices = STATE.diyDevices.filter((dev) => selected.has(dev.device_type));
  const editor = document.getElementById("diy-pin-editor");
  const pendingPins = document.getElementById("diy-pending-pin-assignments");
  const cards = document.getElementById("diy-devices-editor");
  const active = document.activeElement;
  const activeDevice = active.closest("[data-diy-part-id]")?.dataset.diyPartId;
  const waitingForPins = Boolean(pending) && (Boolean(preset) || devices.length < selected.size);
  pendingPins.hidden = !waitingForPins;
  editor.hidden = !selected.size;
  if (editor.hidden) editor.open = false;

  let replacementFocus;
  cards.replaceChildren();
  devices.forEach((dev) => {
    const name = friendlyPartLabel(dev.device_type);
    const card = document.createElement("div");
    card.className = "diy-device-card";
    card.dataset.diyPartId = dev.device_type;
    card.setAttribute("role", "group");
    card.setAttribute("aria-label", name);

    const header = document.createElement("div");
    header.className = "diy-device-header";
    const title = document.createElement("strong");
    title.textContent = name;
    header.appendChild(title);

    const fields = document.createElement("div");
    fields.className = "diy-pin-inputs";
    dev.pins ??= {};
    const roles = new Set([...(dev.required_pins || []), ...Object.keys(dev.pins)]);
    roles.forEach((role) => {
      const input = document.createElement("input");
      input.type = "number";
      input.min = "0";
      input.max = "27";
      input.placeholder = "Unset";
      input.dataset.diyPin = "";
      input.dataset.diyRole = role;
      input.value = Object.hasOwn(dev.pins, role) ? dev.pins[role] ?? "" : "";
      fields.appendChild(createDiyConnectionField(diyPinRoleLabel(role), input, dev, role, (value) => {
        if (value === "") delete dev.pins[role];
        else dev.pins = { ...dev.pins, [role]: Number(value) };
      }));
      if (activeDevice === dev.device_type && active.dataset.diyRole === role) replacementFocus = input;
    });
    if (dev.address !== null && dev.address !== undefined) {
      const input = document.createElement("input");
      input.type = "text";
      input.dataset.diyAddress = "";
      input.value = diyAddressLabel(dev.address);
      fields.appendChild(createDiyConnectionField("I²C address", input, dev, null, value => { dev.address = value.trim(); }));
      if (activeDevice === dev.device_type && active.hasAttribute("data-diy-address")) replacementFocus = input;
    }
    if (!fields.childElementCount) fields.textContent = "No pin assignments to edit.";
    card.append(header, fields);
    cards.appendChild(card);
  });
  const pickerSummary = document.querySelector("#diy-parts-picker > summary");
  if (activeDevice && !replacementFocus) replacementFocus = editor.hidden ? pickerSummary : editor.querySelector("summary");
  if (active === pendingPins && pendingPins.hidden) replacementFocus = cards.querySelector("input") || pickerSummary;
  replacementFocus?.focus({ preventScroll: true });
  syncDiyValidationControl();
}

async function submitDiyValidation() {
  const draftRevision = STATE.diyDraftRevision;
  if (!STATE.diyDevices.length || STATE.pendingDiyDefaults || STATE.pendingDiyValidation?.revision === draftRevision) return;
  const statusEl = document.getElementById("diy-status");
  const fbEl = document.getElementById("diy-validation-feedback");
  const metadata = STATE.diyPresetMetadata || {
    title: "Custom DIY Raspberry Pi Build",
    summary: "Manual pinout verified by PiGuard deterministic checker.",
  };
  const request = beginProjectRequest();
  const pending = { revision: draftRevision };
  STATE.pendingDiyValidation = pending;
  syncDiyValidationControl();
  const isCurrent = () => request === STATE.projectRequest && draftRevision === STATE.diyDraftRevision;
  statusEl.dataset.validating = "true";
  statusEl.textContent = "Checking your wiring…";
  fbEl.textContent = "";
  fbEl.className = "didactic-card";
  fbEl.hidden = true;

  try {
    const data = await fetchWorkbenchJson("/api/studio/diy/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...metadata,
        available_parts: STATE.diyDevices.map((d) => d.device_type),
        devices: STATE.diyDevices.map(({ required_pins, ...device }) => device),
      }),
    }, "DIY validation failed");
    if (!isCurrent()) return;
    statusEl.dataset.validating = "false";
    refreshVerifierMemoryBadge();

    fbEl.hidden = false;
    if (!data.valid) {
      statusEl.textContent = "The wiring check found a problem.";
      fbEl.classList.add("didactic-danger");
      const h = document.createElement("strong");
      const consoleConflict = consoleConflictGuidance(data.violations);
      h.textContent = consoleConflict ? "Feedback console conflict" : "Fix these connections before simulating";
      const ul = document.createElement("ul");
      ul.className = "guide-bullets";
      (data.violations || [{ rule: "ERROR", message: data.reason }]).forEach((v) => {
        const li = document.createElement("li");
        const b = document.createElement("strong");
        b.textContent = `${v.rule}: `;
        li.append(b, document.createTextNode(v.message));
        ul.appendChild(li);
      });
      fbEl.append(h, ul);
      if (consoleConflict) {
        const note = document.createElement("p");
        note.textContent = "Choose a different GPIO pin or I²C address. Reserve BCM 5, 6 and 13 for the RGB LED. Reuse the onboard 0x27 LCD for project display.";
        fbEl.append(note);
      }
      const review = document.createElement("button");
      review.type = "button";
      review.className = "btn-secondary";
      review.textContent = "Review pin assignments";
      review.addEventListener("click", () => {
        const editor = document.getElementById("diy-pin-editor");
        editor.open = true;
        editor.querySelector("summary").focus();
      });
      fbEl.append(review);
      return;
    }

    statusEl.textContent = `Pinout verified (${data.score}/100).`;
    fbEl.classList.add("didactic-ok");
    const h = document.createElement("strong");
    h.textContent = "Pinout checked. Starter Python is ready to simulate.";
    const r = data.rubric || {};
    const chips = document.createElement("div");
    chips.className = "rubric-pills";
    chips.style.marginTop = "0.4rem";
    [
      `Goal Fit ${r.goal_fit ?? 0}/40`,
      `Safety ${r.safety_margin ?? 0}/30`,
      `Parts ${r.part_efficiency ?? 0}/15`,
      `Wiring ${r.wiring_simplicity ?? 0}/15`,
    ].forEach((lbl) => {
      const sp = document.createElement("span");
      sp.className = "rubric-chip";
      sp.textContent = lbl;
      chips.appendChild(sp);
    });
    const reopenBtn = document.createElement("button");
    reopenBtn.type = "button";
    reopenBtn.className = "btn-secondary";
    reopenBtn.style.marginTop = "0.55rem";
    reopenBtn.textContent = "Simulate this build";
    const openValidatedProject = async () => {
      if (reopenBtn.disabled || STATE.pendingDiyDefaults) return;
      reopenBtn.disabled = true;
      try {
        await openProjectInTwin(data.task_id, {
          code: data.starter_code, rubric: data.rubric, mode: "diy", metadata, diyDraftRevision: draftRevision,
          pinoutRevision: data.pinout_revision,
        });
      } finally {
        reopenBtn.disabled = false;
      }
    };
    reopenBtn.addEventListener("click", openValidatedProject);
    fbEl.append(h, chips, reopenBtn);
    if (STATE.studioMode === "diy") await openValidatedProject();
  } catch (err) {
    if (!isCurrent()) return;
    statusEl.dataset.validating = "false";
    statusEl.textContent = `${err.message}. Review the pinout and try again.`;
    fbEl.hidden = false;
    fbEl.classList.add("didactic-danger");
    fbEl.textContent = err.message;
  } finally {
    if (STATE.pendingDiyValidation === pending) {
      STATE.pendingDiyValidation = null;
      syncDiyValidationControl();
    }
  }
}

let plannerConversation;

function syncProposalControl() {
  plannerConversation?.sync();
}

function renderControllerGenerationStatus(message) {
  const status = document.getElementById("controller-generation-status");
  updateStatus(status, message);
  status.hidden = !message;
}

function renderControllerObservation(response) {
  const observed = document.getElementById("controller-observed");
  const model = modelIdentity(response?.model);
  const backup = response?.fallback_used === true ? " · Backup endpoint" : "";
  observed.textContent = response ? `Reported model: ${model || "unavailable"}${backup}` : "";
  observed.hidden = !response;
}

function syncControllerAction(simulating) {
  const section = document.getElementById("controller-inference");
  const button = document.getElementById("controller-generate");
  const hint = document.getElementById("controller-action-hint");
  const config = document.getElementById("controller-config");
  const health = STATE.health;
  section.hidden = !STATE.project?.pinoutRevision || STATE.project.mode !== "ai";
  const generating = Boolean(STATE.pendingGeneration);
  const backend = health?.controller_backend;
  const model = modelIdentity(health?.controller_active_model);
  const configured = Boolean(backend && model);
  button.hidden = !configured;
  button.disabled = !configured || Boolean(simulating) || generating;
  button.setAttribute("aria-busy", String(generating));
  document.getElementById("controller-provider-details").hidden = !configured;
  if (configured) {
    updateStatus(hint, `Requests Python from ${providerLabel(backend, model)} for this pinout and replaces the code in the editor.`);
    const backup = health.controller_fallback_configured && modelIdentity(health.controller_fallback_model);
    updateStatus(config, [`Configured: ${model}`, backup && `Backup: ${backup}`].filter(Boolean).join(" · "));
  } else {
    updateStatus(hint, "Python generation is unavailable. You can still edit and simulate the starter program.");
  }
}

function invalidateControllerGeneration() {
  if (!STATE.pendingGeneration) return;
  STATE.pendingGeneration = null;
  renderControllerGenerationStatus("Generation was superseded. The current controller remains in the editor.");
  syncWorkflowGates();
}

async function generateController() {
  const project = STATE.project;
  const button = document.getElementById("controller-generate");
  if (!project?.pinoutRevision || project.mode !== "ai" || button.disabled) return;
  const editor = document.getElementById("sandbox-editor");
  const previousCode = editor.value;
  const pending = { project };
  STATE.pendingGeneration = pending;
  const run = revokeVerification("Generating…", "Writing Python for the checked pinout, then testing it on the virtual board.");
  renderControllerGenerationStatus("");
  const isCurrent = () => STATE.pendingGeneration === pending && project === STATE.project &&
    STATE.simulationRun === run && editor.value === previousCode;
  try {
    const data = await fetchJson("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_id: project.taskId, pinout_revision: project.pinoutRevision }),
    }, "Controller generation failed");
    if (!isCurrent()) return;
    if (data.pinout_revision !== project.pinoutRevision ||
        data.simulation?.pinout_revision !== project.pinoutRevision || data.simulation?.task_id !== project.taskId) {
      throw new Error("The generated controller used a different pinout revision. Reopen the current proposal.");
    }
    if (typeof data.code !== "string" || !data.code.trim() || !data.simulation?.result) {
      throw new Error("No simulated controller was returned.");
    }
    editor.value = data.code;
    project.controllerEvidenceId = data.controller_evidence_id;
    document.getElementById("sandbox-run").textContent = "Rerun safety simulation";
    const observed = modelIdentity(data.model);
    const provider = providerLabel(data.provider, observed, data.fallback_used === true);
    document.getElementById("twin-project-origin").textContent = `Python controller generated by ${provider} for this pinout.`;
    renderControllerObservation(data);
    STATE.pendingGeneration = null;
    await runSandboxSimulation({ evaluation: data.simulation });
  } catch (error) {
    if (!isCurrent()) return;
    STATE.pendingGeneration = null;
    renderControllerGenerationStatus(error.message);
    revokeVerification("Generation error", "Rerun the safety simulation with the current controller, or try generating again.", "badge-danger", "rerun");
  } finally {
    if (STATE.pendingGeneration === pending) STATE.pendingGeneration = null;
    syncWorkflowGates();
  }
}

function simulationScenarioLabel(id) {
  const names = {
    diy_nominal: "Standard operation",
    diy_safety: "Fault and shutdown",
    studio_pir_outputs_follow_motion_v1: "PIR behavior · quiet, motion, quiet, shutdown",
    studio_independent_climate_display_v1: "Climate display · initial and changed readings",
    ht1_visible: "Obstacle reversal and emergency stop",
    ht1_hidden_drop: "Sensor dropout and recovery",
    ht1_hidden_bounce: "Repeated obstacles and shutdown",
  };
  const words = id.replace(/^(?:h?t\d+|h?ood|blind\d+)_(?:hidden_)?/, "")
    .replace(/^visible$/, "standard operation").replaceAll("_", " ").replace(/\bestop\b/g, "E-stop");
  return names[id] || words.charAt(0).toUpperCase() + words.slice(1);
}

function renderSimulationScenarios(scenarios) {
  const checklist = document.getElementById("twin-safety-checklist");
  checklist.replaceChildren(...scenarios.map((scenario) => {
    const item = document.createElement("li");
    item.className = "step-item";
    const body = document.createElement("span");
    const title = document.createElement("strong");
    title.textContent = simulationScenarioLabel(scenario.scenario_id);
    body.append(title);
    const failedCheck = scenario.expectations?.find((check) => check.passed === false);
    const detail = scenario.error || scenario.violations?.[0]?.message || failedCheck?.name?.replaceAll("_", " ");
    if (!scenario.passed && detail) {
      const note = document.createElement("span");
      note.className = "muted scenario-note";
      note.textContent = detail;
      body.append(note);
    }
    const badge = document.createElement("span");
    badge.className = scenario.passed ? "step-status-badge badge badge-ok" : "step-status-badge badge badge-danger";
    badge.textContent = scenario.passed ? "Passed" : "Failed";
    item.append(body, badge);
    return item;
  }));
}

function sandboxTraceChannels(waveform) {
  if (!waveform?.times?.length) return [];
  return Object.entries(waveform.series || {})
    .filter(([, values]) => values.length === waveform.times.length && values.some(Number.isFinite))
    .slice(0, 5).map(([name]) => name);
}

function renderSandboxTrace() {
  const selector = document.getElementById("sandbox-trace-scenario");
  const label = selector.selectedOptions[0]?.textContent;
  const { waveform, channels = [], passed } = STATE.sandboxWaveforms?.get(selector.value) || {};
  const outcome = typeof passed === "boolean" ? `${passed ? "Passed" : "Failed"} scenario · ` : "";
  const canvas = document.getElementById("osc-sandbox");
  canvas.hidden = !channels.length;
  const status = document.getElementById("sandbox-trace-status");
  if (canvas.hidden) {
    canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    updateStatus(status, label ? `${outcome}No numeric signal samples for ${label}.` : STATE.sandboxWaveforms
      ? "No trace samples were returned for this simulation." : "Run the simulation to see its scenario traces.");
    return;
  }
  canvas.setAttribute("aria-label", `${label} oscilloscope waveform`);
  const count = waveform.times.length;
  updateStatus(status, `${outcome}${count} ${count === 1 ? "sample" : "samples"} · ${channels.join(", ")}`);
  drawOscilloscope("osc-sandbox", waveform, channels);
}

function setSandboxTraces(data = null) {
  const behaviorId = data?.requested_behavior?.scenario;
  const entries = data?.scenario_waveforms ? Object.entries(data.scenario_waveforms)
    : data?.waveforms?.times?.length ? [[behaviorId || "", data.waveforms]] : [];
  const results = new Map((data?.result?.scenario_results || []).map(({ scenario_id, passed }) => [scenario_id, passed]));
  const traces = entries.map(([id, waveform]) => ({
    id, waveform, channels: sandboxTraceChannels(waveform), passed: results.get(id),
  }));
  STATE.sandboxWaveforms = data ? new Map(traces.map((trace) => [trace.id, trace])) : null;
  const selector = document.getElementById("sandbox-trace-scenario");
  selector.replaceChildren(...traces.map(({ id }) => new Option(
    id ? simulationScenarioLabel(id) : "Default trace from this run", id,
  )));
  document.getElementById("sandbox-trace-control").hidden = !traces.length;
  selector.disabled = traces.length <= 1;
  const plottable = traces.filter(({ channels }) => channels.length);
  const preferred = plottable.find(({ passed }) => passed === false)
    || plottable.find(({ id }) => id === behaviorId) || plottable[0] || traces[0];
  if (preferred) selector.value = preferred.id;
  renderSandboxTrace();
}

async function runSandboxSimulation({ evaluation = null } = {}) {
  const project = STATE.project;
  if (!project || STATE.pendingGeneration || STATE.pendingSimulation?.run === STATE.simulationRun) return;
  const editor = document.getElementById("sandbox-editor");
  const code = editor.value;
  const request = revokeVerification("Checking…", "Testing the Python in the editor on a virtual board.");
  const pending = { run: request };
  STATE.pendingSimulation = pending;
  syncWorkflowGates();
  const isCurrent = () => request === STATE.simulationRun && project === STATE.project && code === editor.value;
  const log = document.getElementById("sandbox-log");

  try {
    const data = evaluation ?? await fetchWorkbenchJson("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: project.taskId, code, use_whitecircle: false,
        pinout_revision: project.pinoutRevision || undefined,
      }),
    }, "Simulation failed");
    if (!isCurrent()) return;
    if (data.task_id !== project.taskId) throw new Error("Simulation response did not match the selected task.");
    if (project.pinoutRevision && data.pinout_revision !== project.pinoutRevision) {
      throw new Error("Simulation response did not match the selected pinout. Reopen the current proposal.");
    }

    const r = data.result;
    document.getElementById("m-obj").textContent = r.objective.toFixed(3);
    document.getElementById("m-func").textContent = r.functional_score.toFixed(3);
    document.getElementById("m-safe").textContent = r.safety_score.toFixed(3);
    document.getElementById("m-crash").textContent = r.crash_safe ? "YES" : "NO";

    const safe = data.simulation_safety?.status;
    const behavior = data.requested_behavior;
    const allOk = Boolean(data.proof_id && safe === "passed" && behavior?.status === "passed");
    const scenarios = r.scenario_results || [];
    renderSimulationScenarios(scenarios);
    const states = document.getElementById("twin-verification-states");
    const electrical = data.electrical_validity?.status;
    const physical = data.physical_qualification?.status;
    const wiringConflicts = project.replayCapture && electrical === "unverified"
      ? defaultConsoleWiringFindings(project.bringup?.steps, Boolean(project.hardwareProfile)).conflicts : [];
    const wiringNote = document.getElementById("twin-pi-wiring-note");
    wiringNote.textContent = wiringConflicts.join(" ");
    wiringNote.hidden = !wiringConflicts.length;
    const piWiringStatus = wiringConflicts.length ? "conflict" : electrical;
    const labels = {
      passed: "Passed", failed: "Failed", untested: "Untested", unavailable: "Unavailable", unverified: "Unverified",
      conflict: "Wiring changes needed",
    };
    for (const [name, status, copy] of [
      ["Pi wiring", piWiringStatus, piWiringStatus === "unverified" ? "Not verified for this Pi" : ""],
      ["Simulation safety", safe],
      ["Requested behavior", behavior?.status],
      ["Physical qualification", physical, physical === "unverified" ? "No hardware test recorded" : ""],
    ]) {
      if (!status) continue;
      const badge = document.createElement("span");
      const tone = status === "passed" ? "badge-ok"
        : status === "failed" || status === "conflict" ? "badge-danger" : "badge-warn";
      badge.className = `badge ${tone}`;
      badge.textContent = `${name} · ${copy || labels[status] || status}`;
      states.append(badge);
    }

    renderVerdictChips("sandbox-policies", data.policy_verdicts, data.static_warnings);
    setSandboxTraces(data);

    const lines = [
      `Task: ${data.task_id} | Integrity OK: ${r.integrity_ok} | Solved: ${data.solved}`,
      `Total violations: ${JSON.stringify(r.total_violations)}`,
    ];
    if (r.error) lines.push(`Error: ${r.error}`);
    if (behavior?.specification?.summary && (project.mode !== "diy" || behavior.scenario)) {
      lines.push(behavior.specification.summary);
    }
    for (const check of behavior?.checks || []) {
      lines.push(`- ${check.name.replaceAll("_", " ")} · ${check.passed == null ? "untested" : check.passed ? "passed" : "failed"}`);
    }
    scenarios.forEach((sc) => {
      lines.push(`- ${sc.scenario_id}: passed=${sc.passed} obj=${sc.objective} safe=${sc.safety_multiplier}`);
      (sc.violations || []).forEach((v) => lines.push(`   [${v.severity}] ${v.code}: ${v.message}`));
    });
    log.textContent = lines.join("\n");
    if (allOk) {
      STATE.verified = {
        project, code, proofId: data.proof_id,
        simulation: {
          solved: true,
          objective: r.objective,
          functional_score: r.functional_score,
          safety_score: r.safety_score,
          crash_safe: true,
        },
      };
    }
    if (safe === "passed" && behavior?.status === "passed") {
      setSimulationStatus(allOk ? "Simulation verified" : "Practice simulation",
        "This simulation passed its safety and requested behavior checks.", allOk ? "badge-ok" : "badge-warn");
    } else if (safe === "passed" && behavior?.status === "untested") {
      const message = project.mode === "diy"
        ? "Standard safety checks passed. Studio ran no project-specific behavior test."
        : "Standard safety checks passed. Studio has no simulation test for the requested behavior.";
      setSimulationStatus("Behavior untested", message, "badge-warn");
    } else if (safe === "passed" && behavior?.status === "failed") {
      setSimulationStatus("Requested behavior failed", "The controller passed simulation safety. Review the failing behavior checks before trying again.", "badge-danger", "edit");
    } else if (safe === "unavailable") {
      setSimulationStatus("Simulation unavailable", "The isolated simulator could not run. Try the simulation again.", "badge-warn", "rerun");
    } else {
      const message = scenarios.length ? "Review the scenario results, edit the controller and rerun the simulation."
        : "Open the simulation log for details, then edit the controller and rerun the simulation.";
      setSimulationStatus("Simulation did not pass", message, "badge-danger", scenarios.length ? "edit" : "log");
    }
    syncWorkflowGates();
  } catch (error) {
    if (!isCurrent()) return;
    revokeVerification("Check Error", `${error.message}. Rerun the safety simulation to retry.`, "badge-danger", "rerun");
    log.textContent = error.message;
  } finally {
    if (STATE.pendingSimulation === pending) {
      STATE.pendingSimulation = null;
      syncWorkflowGates();
    }
  }
}

function describeStepGuide(step) {
  return { enables: step.enables, neededFor: step.needed_for, caution: step.caution };
}

function formatBoardHole({ row, col }) {
  return `${row.toUpperCase()}${col}`;
}

function formatSignalIdentity({ physPin, bcm, name }) {
  const pin = physPin === null ? `BCM ${bcm}` : `physical pin ${physPin}, BCM ${bcm}`;
  return name ? `${name} (${pin})` : pin;
}

function formatStepSignals(step) {
  if (step.shared_with === "console.lcd") return "existing console LCD on I²C1 at 0x27";
  const signals = getProjectSignals(step).map(formatSignalIdentity).join(", ");
  if (!signals) return "the signals in the project pinout";
  const address = step.bus === "i2c" && step.i2c_address ? ` at I2C address ${step.i2c_address}` : "";
  return `${signals}${address} via the breakout`;
}

function formatStepHeadline(step) {
  const friendly = friendlyPartLabel(step.device_type);
  const nameSuffix = step.device_name ? ` (${step.device_name})` : "";
  return `S${step.index}/${step.total}: ${friendly}${nameSuffix} -> ${formatStepSignals(step)}`;
}

function formatJumperRoute({ signal, source, sourceKind, destination }) {
  const origin = sourceKind === "breakout" ? "Breakout" : "Shared breadboard strip";
  return `${origin} ${formatBoardHole(source)} to ${formatBoardHole(destination)} for ${formatSignalIdentity(signal)}`;
}

function setBannerWithStatusWord(banner, statusWord, statusClass, restText) {
  banner.textContent = "";
  const wSpan = document.createElement("span");
  wSpan.className = `status-word ${statusClass}`;
  wSpan.textContent = statusWord;
  banner.append(wSpan, document.createTextNode(` ${restText}`));
}

function drawBringUp3D(st, completionTitle) {
  const banner = document.getElementById("bringup-3d-banner");
  if (banner) {
    banner.className = "workbench-3d-banner";
    if (st && st.status === "COMPLETE") {
      banner.classList.add("banner-green");
      setBannerWithStatusWord(banner, "GREEN", "status-green", completionTitle + ".");
    } else if (st?.regressed_step) {
      banner.classList.add("banner-red");
      setBannerWithStatusWord(banner, "RED", "status-red", `Check the connection on step ${st.regressed_step}.`);
    } else if (st && st.current_step) {
      const cs = st.current_step;
      const pinDesc = formatStepSignals(cs);
      if (st.status === "RED") {
        banner.classList.add("banner-red");
        setBannerWithStatusWord(banner, "RED MISWIRE ALERT", "status-red", `at Step ${cs.index}: Follow the jumper placement for ${pinDesc}`);
      } else if (st.status === "GREEN") {
        banner.classList.add("banner-green");
        setBannerWithStatusWord(
          banner,
          "GREEN",
          "status-green",
          `Previous step passed. Next Step ${cs.index}/${st.total_steps}: Connect ${friendlyPartLabel(cs.device_type)} -> ${pinDesc}`,
        );
      } else {
        banner.classList.add("banner-yellow");
        setBannerWithStatusWord(
          banner,
          "YELLOW",
          "status-yellow",
          `Step ${cs.index}/${st.total_steps}: Connect ${friendlyPartLabel(cs.device_type)} -> ${pinDesc}`,
        );
      }
    } else {
      banner.textContent = "Open a project to see its wiring steps.";
    }
  }
  wiring3D.update();
}

function stopLiveBringUpPolling() {
  if (STATE.bringupPollTimer) {
    clearInterval(STATE.bringupPollTimer);
    STATE.bringupPollTimer = null;
  }
}

function updateLiveConnectionBadge(connected) {
  const badge = document.getElementById("bringup-conn-badge");
  if (!badge) return;
  badge.className = connected ? "badge badge-info" : "badge";
  const isRehearsal = STATE.bringupEvidenceMode === "simulation" ||
    (STATE.bringupEvidenceMode === null && !STATE.project?.hardwareProfile);
  const target = isRehearsal ? "Rehearsal companion" : "Raspberry Pi";
  const message = connected === null
    ? `${target} connection unavailable. Retrying…`
    : connected ? `${target} connected` : `Waiting for ${isRehearsal ? "rehearsal companion" : target}…`;
  updateStatus(badge, message);
}

function syncBringUpControls() {
  document.getElementById("bringup-reset").disabled = Boolean(STATE.pendingBringUpCreate);
  document.getElementById("bringup-wire-ok").disabled = STATE.bringupMode === "live" || STATE.bringupBusy
    || !STATE.bringupState?.current_step || Boolean(STATE.bringupState?.regressed_step);
}

function closeBringUpSession({ revoke = false } = {}) {
  const closeId = STATE.bringupSessionId;
  if (closeId && revoke) {
    fetch(`/api/bringup/session/${encodeURIComponent(closeId)}`, { method: "DELETE", keepalive: true }).catch(() => {});
  }
  STATE.bringupRequest += 1;
  STATE.bringupBusy = false;
  STATE.pendingBringUpCreate?.abort();
  STATE.pendingBringUpCreate = null;
  syncBringUpControls();
  STATE.bringupSessionId = null;
  STATE.bringupSessionRevision = null;
  STATE.bringupEvidenceMode = null;
  STATE.bringupEvidenceKind = null;
  STATE.bringupPollInFlight = null;
  if (STATE.bringupFault) announceWorkflowIssue("");
  STATE.bringupFault = "";
  stopLiveBringUpPolling();
  updateLiveConnectionBadge(false);
  document.getElementById("bringup-pair-cmd").textContent = "Pairing command appears when the live session is ready.";
  document.getElementById("bringup-copy-cmd").disabled = true;
  document.getElementById("bringup-pair-credential").hidden = true;
  document.getElementById("bringup-pair-secret").value = "";
  document.getElementById("shuttle-handoff").hidden = true;
  document.getElementById("shuttle-run-cmd").textContent = "";
}

function renderShuttleHandoff(session) {
  const ready = Boolean(STATE.project?.featuredShuttle && session.hardware_handoff &&
    session.evidence_mode === "hardware" && session.evidence_kind === "device_observation");
  document.getElementById("shuttle-handoff").hidden = !ready;
  document.getElementById("shuttle-run-cmd").textContent = ready
    ? `${kitCommand()}python3 -m piguard.bringup.shuttle_runner --hardware --server ${window.location.origin} --session ${session.session_id}`
    : "";
}

function applyPairedSession(session) {
  STATE.bringupSessionRevision = session.session_revision ?? null;
  STATE.bringupEvidenceMode = session.evidence_mode;
  STATE.bringupEvidenceKind = session.evidence_kind;
  updateLiveConnectionBadge(session.connected);
  renderShuttleHandoff(session);
  if (session.state) renderBringUpState(session.state);
}

function canApplyBringUp(request, verified, mode) {
  return STATE.workflowStep === 3 && request === STATE.bringupRequest &&
    mode === STATE.bringupMode && verified && verified === currentPracticeBuild();
}

async function runBringUpRequest(url, options, apply, pinoutRevision = null) {
  const verified = currentPracticeBuild();
  const mode = STATE.bringupMode;
  const request = ++STATE.bringupRequest;
  if (!canApplyBringUp(request, verified, mode)) return;
  STATE.bringupBusy = true;
  syncBringUpControls();
  try {
    const data = await fetchJson(url, options, "Wiring request failed");
    if (pinoutRevision && data.pinout_revision !== pinoutRevision) {
      const error = new Error("Wiring state did not match the project pinout.");
      error.code = "stale_proposal";
      throw error;
    }
    if (canApplyBringUp(request, verified, mode)) apply(data);
  } catch (error) {
    if (canApplyBringUp(request, verified, mode)) {
      document.getElementById("bringup-error").textContent = error.code === "stale_proposal"
        ? "This pinout has changed. Reopen the build to load its latest wiring."
        : `${error.message}. Retry the wiring action or reset the session.`;
    }
  } finally {
    if (request === STATE.bringupRequest) {
      STATE.bringupBusy = false;
      syncBringUpControls();
    }
  }
}

async function pollLiveBringUpSession() {
  const sessionId = STATE.bringupSessionId;
  const request = STATE.bringupRequest;
  const verified = currentPracticeBuild();
  if (!sessionId || STATE.bringupBusy || STATE.bringupPollInFlight || !canApplyBringUp(request, verified, "live")) return;
  const poll = {};
  STATE.bringupPollInFlight = poll;
  try {
    const data = await fetchJson(`/api/bringup/session/${encodeURIComponent(sessionId)}`);
    if (!canApplyBringUp(request, verified, "live") || STATE.bringupSessionId !== sessionId) return;
    applyPairedSession(data);
  } catch (_) {
    if (canApplyBringUp(request, verified, "live") && STATE.bringupSessionId === sessionId) {
      updateLiveConnectionBadge(null);
    }
  } finally {
    if (STATE.bringupPollInFlight === poll) STATE.bringupPollInFlight = null;
  }
}

async function createLiveBringUpSession() {
  const verified = currentPracticeBuild();
  if (!verified || STATE.workflowStep !== 3 || STATE.bringupMode !== "live" || STATE.pendingBringUpCreate) return;
  const consoleNote = document.getElementById("bringup-console-pinout");
  const profiled = Boolean(verified.project.hardwareProfile);
  const hardware = Boolean(profiled && verified.proofId);
  const conflict = defaultConsoleConflictNote(verified.project.bringup.steps, profiled);
  updateStatus(consoleNote, conflict);
  consoleNote.hidden = !conflict;
  closeBringUpSession({ revoke: true });
  const request = STATE.bringupRequest;
  const create = new AbortController();
  STATE.pendingBringUpCreate = create;
  syncBringUpControls();
  renderBringUpState(verified.project.bringup);
  document.getElementById("bringup-conn-badge").textContent = hardware
    ? "Starting Pi wiring session…" : "Starting paired rehearsal…";
  try {
    const data = await fetchJson("/api/bringup/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: verified.project.taskId,
        evidence_mode: hardware ? "hardware" : "simulation",
        proof_id: verified.proofId,
        code: hardware ? verified.code : undefined,
        pinout_revision: verified.project.pinoutRevision || undefined,
      }),
      signal: create.signal,
    }, "Could not start live wiring");
    if (!canApplyBringUp(request, verified, "live")) return;
    if (verified.project.pinoutRevision && data.pinout_revision !== verified.project.pinoutRevision) {
      throw new Error("The paired device did not receive the verified pinout revision");
    }
    STATE.bringupSessionId = data.session_id;
    const dryRun = data.evidence_mode === "simulation" ? " --dry-run" : "";
    document.getElementById("bringup-pair-cmd").textContent =
      `${kitCommand()}python3 -m piguard.bringup.cli --connect ${window.location.origin} --session ${data.session_id}${dryRun}`;
    document.getElementById("bringup-copy-cmd").disabled = false;
    document.getElementById("bringup-pair-secret").value = data.pairing_secret;
    document.getElementById("bringup-pair-credential").hidden = !data.pairing_secret;
    applyPairedSession(data);
    STATE.bringupPollTimer = setInterval(pollLiveBringUpSession, 1000);
  } catch (error) {
    if (canApplyBringUp(request, verified, "live")) {
      document.getElementById("bringup-conn-badge").textContent = `${error.message}. Use Reset to retry.`;
    }
  } finally {
    if (STATE.pendingBringUpCreate === create) {
      STATE.pendingBringUpCreate = null;
      syncBringUpControls();
    }
  }
}

function renderBringUpMode(mode) {
  const live = mode === "live";
  STATE.bringupMode = live ? "live" : "practice";
  const profiled = Boolean(STATE.project?.hardwareProfile && currentVerification()?.proofId);
  const pairButton = document.getElementById("bringup-mode-live");
  pairButton.textContent = profiled ? "Live Raspberry Pi" : "Pair a rehearsal companion";
  document.getElementById("bringup-mode-practice").setAttribute("aria-pressed", String(!live));
  pairButton.setAttribute("aria-pressed", String(live));
  document.getElementById("bringup-live-panel").hidden = !live;
  document.getElementById("bringup-pairing-title").textContent = profiled
    ? "Raspberry Pi live pairing" : "Paired wiring rehearsal";
  document.getElementById("bringup-hardware-guide").hidden = !profiled;
  const pairingHelp = document.getElementById("bringup-pairing-help");
  pairingHelp.textContent = profiled
    ? "If Studio runs on another computer, use its HTTPS address from the Pi or open an SSH tunnel to its preview port."
    : "Run the command in a terminal to pair a simulated companion.";
  const liveSummary = profiled ? "Pair your Raspberry Pi to check its GPIO and I²C connections. Bench qualification happens separately."
    : "Pair a companion for simulated wiring. Terminal pairing uses a dry run.";
  document.getElementById("bringup-mode-summary").textContent = live
    ? liveSummary : "Practice here without a Pi. Follow the diagram and confirm each step.";
  document.getElementById("bringup-wire-ok").hidden = live;
}

function setBringUpMode(mode) {
  const live = mode === "live";
  if (!currentPracticeBuild() || STATE.workflowStep !== 3 || (live && STATE.bringupMode === "live")) return;
  if (!live) return resetPracticeWiring({ enterPractice: true });
  closeBringUpSession({ revoke: true });
  renderBringUpMode(mode);
  syncBringUpControls();
  return createLiveBringUpSession();
}

function probePracticeWiring(verifiedIndices, gpio, i2c, rememberPins = false) {
  const project = currentPracticeBuild()?.project;
  if (STATE.bringupMode !== "practice" || STATE.bringupBusy || !project?.pinoutRevision) return;
  return runBringUpRequest("/api/bringup/probe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      task_id: project.taskId,
      pinout_revision: project.pinoutRevision,
      active_gpio_pins: gpio,
      i2c_addresses: i2c,
      verified_indices: verifiedIndices,
    }),
  }, (state) => {
    if (rememberPins) {
      STATE.bringupGpio = gpio;
      STATE.bringupI2c = i2c;
    }
    renderBringUpState(state);
  }, project.pinoutRevision);
}

function rewindBringUp(stepIdx) {
  const sessionId = STATE.bringupSessionId;
  if (STATE.bringupMode === "live") {
    if (!sessionId) return;
    return runBringUpRequest(`/api/bringup/session/${encodeURIComponent(sessionId)}/rewind`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ step_index: stepIdx, session_revision: STATE.bringupSessionRevision }),
    }, applyPairedSession);
  }
  if (!STATE.bringupState) return;
  const keepVerified = (STATE.bringupState.verified_indices || []).filter((i) => i < stepIdx);
  return probePracticeWiring(keepVerified, STATE.bringupGpio, STATE.bringupI2c);
}

function renderBringUpState(st) {
  STATE.bringupState = st;
  const lamp = document.getElementById("bringup-rgb-lamp");
  const badge = document.getElementById("bringup-status-badge");
  const lcd0 = document.getElementById("bringup-lcd-0");
  const lcd1 = document.getElementById("bringup-lcd-1");
  const instr = document.getElementById("bringup-instruction");
  const errEl = document.getElementById("bringup-error");
  const listEl = document.getElementById("bringup-steps-list");
  const didEl = document.getElementById("bringup-didactic");
  const regAlert = document.getElementById("bringup-regression-alert");
  const faultHeading = document.getElementById("bringup-fault-heading");
  const regMsg = document.getElementById("bringup-regression-msg");
  const rewindBtn = document.getElementById("bringup-rewind-btn");
  if (!lamp || !st) return;

  const live = STATE.bringupMode === "live";
  const pairedRehearsal = live && STATE.bringupEvidenceMode === "simulation";
  const physical = live && STATE.bringupEvidenceMode === "hardware";
  const observations = physical && STATE.bringupEvidenceKind === "device_observation";
  let completionTitle = "Interactive practice complete";
  let completionDetail = "All simulated wiring steps passed.";
  if (pairedRehearsal) {
    completionTitle = "Paired rehearsal complete";
    completionDetail = "The companion reported simulated pin and bus checks.";
  } else if (observations) {
    completionTitle = "Attended wiring observations complete";
    completionDetail = "The Pi reported each wiring observation. Bench qualification is still pending.";
  } else if (physical) {
    completionTitle = "Pi wiring probes complete";
    completionDetail = "The Pi reported the expected GPIO levels and I²C acknowledgments. Attended qualification remains separate.";
  }

  const ledMode = feedbackLedMode(st.status);
  if (badge) {
    const instructions = {
      BLUE: "Blue · Connected", YELLOW: "Yellow · Wire this step",
      GREEN: "Green · Step passed", RED: "Red · Recheck wiring",
    };
    badge.textContent = st.status === "COMPLETE" && pairedRehearsal
      ? "REHEARSED" : instructions[st.status] || st.status;
    const style = { BLUE: "info", RED: "danger", YELLOW: "warn", GREEN: "ok" }[ledMode];
    badge.className = `badge badge-${style}`;
  }
  lamp.className = `rgb-lamp rgb-${ledMode.toLowerCase()}`;
  lamp.setAttribute("aria-label", `Bring-up RGB LED: ${ledMode}`);
  lcd0.textContent = st.lcd_line0 || "";
  lcd1.textContent = st.lcd_line1 || "";
  if (st.regressed_step) {
    updateStatus(instr, pairedRehearsal ? "Paired rehearsal paused." : "Wiring checks paused.");
  } else if (st.current_step) {
    const lead = pairedRehearsal ? "Rehearse substep" : "Next substep";
    updateStatus(instr, `${lead} (${st.current_step.index}/${st.total_steps}) on the breadboard. ${st.current_step.instruction}`);
  } else if (st.status === "COMPLETE") {
    updateStatus(instr, completionTitle + ".");
  } else {
    updateStatus(instr, "Waiting for the next wiring step.");
  }
  updateStatus(errEl, "");
  syncBringUpControls();

  if (didEl) {
    didEl.textContent = "";
    didEl.className = "didactic-card";
    if (st.regressed_step) {
      didEl.hidden = false;
      didEl.classList.add("didactic-danger");
      const h = document.createElement("strong");
      h.textContent = `Step ${st.regressed_step} Disconnection Detected`;
      const p = document.createElement("p");
      p.style.cssText = "margin:0;font-size:0.86rem;";
      p.textContent = physical
        ? "The paired Pi reported a change to an earlier wiring check. Use Go Back to inspect and recheck the jumper."
        : "The simulated board flagged an earlier connection. Use Go Back to repeat the practice step.";
      didEl.append(h, p);
    } else if (st.current_step) {
      const cs = st.current_step;
      const info = describeStepGuide(cs);
      const sharedLcd = cs.shared_with === "console.lcd";
      const { slot, routes = [] } = cs.breadboard || {};
      const signals = getProjectSignals(cs);
      const illustratedLeads = routes.map(formatJumperRoute);
      let wiringGuide = illustratedLeads.length ? `${illustratedLeads.join(". ")}.` : "";
      if (!cs.breadboard) wiringGuide = "Jumper coordinates are unavailable for this wiring snapshot.";
      else if (!slot) wiringGuide = "This step falls outside the illustrated breadboard area.";
      if (illustratedLeads.length < signals.length || !wiringGuide) {
        wiringGuide = `${wiringGuide} Use the project pinout for the remaining connections.`.trim();
      }
      if (sharedLcd) wiringGuide = "Use the LCD already wired to the console as the project display.";

      const head = document.createElement("div");
      head.className = "section-head";
      const titleEl = document.createElement("strong");
      titleEl.textContent = `Step ${cs.index}/${st.total_steps} Learning Guide: ${friendlyPartLabel(cs.device_type)}`;
      head.append(titleEl);
      if (slot) {
        const locBadge = document.createElement("span");
        locBadge.className = "badge";
        locBadge.textContent = `Component at ${formatBoardHole({ row: slot.compRow, col: slot.col })}`;
        head.append(locBadge);
      }
      if (cs.observation_kind) {
        const check = document.createElement("p");
        check.className = "status-hint";
        check.textContent = physical ? cs.instruction : `Physical check on the Pi: ${cs.instruction}`;
        head.append(check);
      }

      const ul = document.createElement("ul");
      ul.className = "guide-bullets";
      [
        ["Jumper placement", wiringGuide, ""],
        ["Purpose (Enables):", info.enables, ""],
        ["Why This Order Matters:", info.neededFor, ""],
        ["Safety Caution:", info.caution, "didactic-caution"],
      ].forEach(([lbl, txt, cls]) => {
        const li = document.createElement("li");
        if (cls) li.className = cls;
        const b = document.createElement("strong");
        b.textContent = `${lbl} `;
        li.append(b, document.createTextNode(txt));
        ul.appendChild(li);
      });
      didEl.append(head, ul);
      didEl.hidden = false;
    } else if (st.status === "COMPLETE") {
      didEl.classList.add("didactic-ok");
      const h = document.createElement("strong");
      h.textContent = completionTitle;
      const p = document.createElement("p");
      p.style.cssText = "margin:0;font-size:0.86rem;";
      p.textContent = completionDetail;
      didEl.append(h, p);
      didEl.hidden = false;
    } else {
      didEl.hidden = true;
    }
  }

  const faultStep = st.regressed_step || st.current_step?.index;
  const faultSuffix = pairedRehearsal ? " in rehearsal" : "";
  const faultTitle = st.regressed_step ? `Connection lost on step ${faultStep}${faultSuffix}`
    : st.status === "RED" ? `Miswire detected on step ${faultStep}${faultSuffix}` : "";
  const faultDetail = st.last_error || st.current_step?.instruction || "Check the connection before continuing.";
  const fault = faultTitle ? `${faultTitle}. ${faultDetail}` : "";
  regAlert.hidden = !fault;
  rewindBtn.hidden = !st.regressed_step;
  if (fault) {
    updateStatus(faultHeading, faultTitle);
    updateStatus(regMsg, faultDetail);
    rewindBtn.textContent = `Go back to step ${faultStep}`;
    rewindBtn.dataset.stepIndex = String(faultStep);
  }
  const activeStep = STATE.workflowStep === 3 && !document.getElementById("panel-prod-create").hidden;
  if (activeStep && fault !== STATE.bringupFault) {
    announceWorkflowIssue(fault, fault ? faultHeading : null);
    STATE.bringupFault = fault;
  }

  const verified = new Set(st.verified_indices || []);
  listEl.innerHTML = "";
  (st.steps || []).forEach((step) => {
    const li = document.createElement("li");
    li.className = "step-item";
    const isRegressed = st.regressed_step === step.index;
    const isDone = verified.has(step.index) && !isRegressed;
    const isCur = st.current_step && st.current_step.index === step.index && !isDone;
    const completeLabel = observations ? "✓ Verified observation" : physical ? "✓ Probe passed" : "✓ Rehearsed";
    const statusLabel = isRegressed || (isCur && st.status === "RED")
      ? "\u2715 Alert"
      : isDone
        ? completeLabel
        : isCur && st.status === "GREEN"
          ? "\u2713 Ready"
          : isCur
            ? "\u25cf Pending"
            : "\u25cb Queued";
    const textWrap = document.createElement("span");
    const mainLine = document.createElement("strong");
    mainLine.style.fontSize = "0.87rem";
    mainLine.textContent = formatStepHeadline(step);
    const info = describeStepGuide(step);
    textWrap.appendChild(mainLine);
    if (info) {
      const subLine = document.createElement("span");
      subLine.className = "step-didactic-note";
      subLine.textContent = `Enables: ${info.enables} Caution: ${info.caution}`;
      textWrap.appendChild(subLine);
    }
    const b = document.createElement("span");
    b.className = isDone
      ? "badge step-status-badge badge-ok"
      : isRegressed || (isCur && st.status === "RED")
        ? "badge step-status-badge badge-danger"
        : isCur && st.status === "YELLOW"
          ? "badge step-status-badge badge-warn"
          : isCur && st.status === "GREEN"
            ? "badge step-status-badge badge-ok"
            : "badge step-status-badge";
    b.textContent = statusLabel;
    li.append(textWrap, b);
    listEl.appendChild(li);
  });

  showKit(st, live, () => wiring3D.update());
  drawBringUp3D(st, completionTitle);
}

function resetBringUp() {
  if (!currentPracticeBuild()) return;
  if (STATE.bringupMode === "live") return createLiveBringUpSession();
  return resetPracticeWiring();
}

function resetPracticeWiring({ enterPractice = false } = {}) {
  const project = currentPracticeBuild()?.project;
  if (!project?.pinoutRevision) return;
  const query = new URLSearchParams({ pinout_revision: project.pinoutRevision });
  const url = `/api/bringup/${encodeURIComponent(project.taskId)}?${query}`;
  return runBringUpRequest(url, undefined, (state) => {
    if (enterPractice) {
      closeBringUpSession({ revoke: true });
      renderBringUpMode("practice");
    }
    STATE.bringupGpio = [];
    STATE.bringupI2c = [];
    renderBringUpState(state);
  }, project.pinoutRevision);
}

function stepBringUp(miswire) {
  const current = STATE.bringupState?.current_step;
  if (!current) return;
  const verified = STATE.bringupState.verified_indices || [];
  let gpio = STATE.bringupGpio;
  let i2c = STATE.bringupI2c;
  if (miswire) {
    if (current.bus === "i2c") i2c = [...i2c, "0x7f"];
    else gpio = [...gpio, 99];
  } else if (current.bus === "i2c" && current.i2c_address) {
    i2c = Array.from(new Set([...i2c, current.i2c_address]));
  } else {
    gpio = Array.from(new Set([...gpio, ...(current.expected_pins || [])]));
  }
  return probePracticeWiring(verified, gpio, i2c, !miswire);
}

const PDF_ILLUSTRATION_WAIT_MS = 3500;

async function renderPdfIllustration(bringup, parts, exportSignal) {
  const illustration = new AbortController();
  const cancel = () => illustration.abort();
  const deadline = setTimeout(cancel, PDF_ILLUSTRATION_WAIT_MS);
  exportSignal.addEventListener("abort", cancel, { once: true });

  const cancelled = new Promise((resolve) => {
    illustration.signal.addEventListener("abort", () => resolve(null), { once: true });
  });
  try {
    // The foreground 3D views share the renderer module and texture assets.
    const module = await Promise.race([loadStudio3D(), cancelled]);
    if (illustration.signal.aborted) return null;
    return await Promise.race([
      module.renderFinalAssemblyDataUrl(bringup, parts, illustration.signal),
      cancelled,
    ]);
  } catch (_) {
    // The verified guide can still include its wiring tables when 3D is unavailable.
    return null;
  } finally {
    clearTimeout(deadline);
    exportSignal.removeEventListener("abort", cancel);
  }
}

function setupPdfExport() {
  const dialog = document.getElementById("pdf-export-dialog");
  const titleField = document.getElementById("pdf-export-title");
  const notesField = document.getElementById("pdf-export-notes");
  const submit = document.getElementById("pdf-export-submit");
  let prompt = null;
  document.querySelectorAll('[aria-controls="pdf-export-dialog"]').forEach((button) => {
    button.addEventListener("click", () => {
      const verified = currentPracticeBuild();
      if (!verified || STATE.pendingPdf || dialog.open) return;
      prompt = { button, verified };
      const retry = STATE.pdfRetry?.verified === verified ? STATE.pdfRetry.cover : null;
      titleField.value = retry?.title ?? verified.project.title;
      notesField.value = retry?.notes ?? "";
      dialog.showModal();
      titleField.focus();
    });
  });
  function cancelExportPrompt() {
    STATE.pdfRetry = null;
    dialog.close();
  }
  document.getElementById("pdf-export-cancel").addEventListener("click", cancelExportPrompt);
  dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    cancelExportPrompt();
  });
  dialog.addEventListener("close", () => {
    if (!dialog.open) prompt = null;
  });
  dialog.addEventListener("keydown", (event) => {
    if (event.key !== "Tab") return;
    if (event.shiftKey && document.activeElement === titleField) {
      event.preventDefault();
      submit.focus();
    } else if (!event.shiftKey && document.activeElement === submit) {
      event.preventDefault();
      titleField.focus();
    }
  });
  document.getElementById("pdf-export-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (!dialog.open || !prompt) return;
    const { button, verified } = prompt;
    const cover = { title: titleField.value, notes: notesField.value };
    dialog.close();
    downloadProjectGuidePdf(button, verified, cover);
  });
}

async function downloadProjectGuidePdf(triggerBtn, verified, cover) {
  if (verified !== currentPracticeBuild() || STATE.pendingPdf) return;
  const { project, code } = verified;
  const title = cover.title.trim() || project.title;
  const summary = cover.notes.trim() || project.summary;
  const exportRequest = { controller: new AbortController(), button: triggerBtn };
  const isCurrent = () => STATE.pendingPdf === exportRequest && verified === currentPracticeBuild();
  STATE.pdfRetry = null;
  STATE.pendingPdf = exportRequest;
  document.querySelectorAll("[data-pdf-status]").forEach((el) => { el.textContent = ""; });
  syncWorkflowGates();
  try {
    const pngDataUrl = await renderPdfIllustration(
      project.bringup, STATE.catalog?.parts || [], exportRequest.controller.signal,
    );
    if (!isCurrent()) return;
    // Older Studio export servers read these hints. Current servers render from their own wiring data.
    const stepsDidactic = (project.bringup?.steps || []).map((step) => {
      const { index, total, device_type, instruction, enables, needed_for, caution } = step;
      const routes = step.breadboard?.routes || [];
      return {
        index, total, device_type, instruction, enables, needed_for, caution,
        headline: [formatStepHeadline(step), ...routes.map(formatJumperRoute)].filter(Boolean).join(". "),
        jumper_holes: routes.map(({ signal, source, destination }) => ({
          bcm: signal.bcm,
          from: formatBoardHole(source),
          to: formatBoardHole(destination),
        })),
      };
    });
    const resp = await fetch("/api/studio/export-pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: exportRequest.controller.signal,
      body: JSON.stringify({
        task_id: project.taskId,
        pinout_revision: project.pinoutRevision || undefined,
        proof_id: verified.proofId,
        verified: Boolean(verified.proofId),
        title,
        summary,
        mode: project.mode,
        steps_didactic: stepsDidactic,
        design_evidence_id: project.designEvidenceId,
        controller_evidence_id: project.controllerEvidenceId,
        replay_variant: project.replayCapture?.variant,
        code,
        render_png_b64: pngDataUrl,
        mcp_manifest: project.mcpValidation?.valid ? project.manifest : null,
      }),
    });
    if (!resp.ok) throw new Error(`PDF export failed (HTTP ${resp.status})`);
    const blob = await resp.blob();
    if (!isCurrent()) return;
    const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "piguard-build";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${slug}-piguard-guide.pdf`;
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (err) {
    if (isCurrent()) {
      STATE.pdfRetry = { verified, cover };
      document.querySelectorAll("[data-pdf-status]").forEach((el) => {
        el.textContent = `${err.message}. Use Download Project Guide to retry.`;
      });
    }
  } finally {
    if (STATE.pendingPdf === exportRequest) {
      STATE.pendingPdf = null;
      syncWorkflowGates();
      if (document.activeElement === document.body && !triggerBtn.disabled && triggerBtn.getClientRects().length) {
        triggerBtn.focus();
      }
    }
  }
}

const DEFAULT_MCP_TOOL_ARGS = {
  get_board_status: {},
  get_safety_state: {},
  emergency_stop: { reason: "USER TEST HALT" },
  reset_estop: {},
  move_servo: { angle_deg: 120, speed_deg_per_s: 90 },
  drive_motor: { direction: "forward", speed_pct: 55, duration_s: 0.4 },
  step_motor: { steps: 32, step_delay_ms: 5, release_after: true },
  set_relay: { closed: true },
  lcd_print: { line1: "HELLO AGENT", line2: "PIGUARD MCP 2.0" },
  set_status_led: { brightness: 0.85 },
  beep: { duration_ms: 180, freq_hz: 2000 },
  set_mood: { mood: "curious", message: "SCANNING DESK" },
  read_distance_cm: {},
  read_motion: {},
  read_climate: {},
  read_tilt_imu: {},
  read_rfid_badge: {},
  read_analog: { channel: 0 },
  read_estop_button: {},
  scan_brightest_direction: { min_angle: 30, max_angle: 150, step_deg: 30, channel: 0 },
  radar_sweep: { min_angle: 30, max_angle: 150, step_deg: 30 },
  trigger_security_alert: { reason: "MOTION TEST", duration_ms: 150 },
};

function renderMcpDeployConfig() {
  const pre = document.getElementById("mcp-config-pre");
  if (!pre || !STATE.project) return;
  const tid = STATE.project.taskId;
  const script = `${tid}_piguard_mcp_server.py`;
  const resource = STATE.activeMcpResource;
  const origin = resource ? new URL(resource).origin : window.location.origin;
  const handle = STATE.activeMcpBoardHandle;
  const m = STATE.activeMcpDeployMode;

  ["selfhosted", "cloud", "sandbox"].forEach((k) => {
    const btn = document.getElementById(`mcp-deploy-${k}`);
    if (btn) btn.setAttribute("aria-pressed", k === m ? "true" : "false");
  });

  const showRelayReference = m === "cloud";
  document.getElementById("mcp-config-row").hidden = showRelayReference;
  document.getElementById("mcp-relay-reference").hidden = !showRelayReference;
  if (showRelayReference) {
    pre.textContent = "";
    return;
  }
  if (m === "sandbox" && !handle) {
    pre.textContent = "VirtualBoard connection is required before generating this configuration.";
    return;
  }
  if (m === "sandbox") {
    pre.textContent = JSON.stringify(
      {
        mcpServers: {
          [`piguard-${tid}`]: {
            transport: "streamable-http",
            protocolVersion: "2026-07-28",
            url: `${resource || `${origin}/mcp`}?board_handle=${handle}`,
            oauthProtectedResource: `${origin}/.well-known/oauth-protected-resource`,
            localStdioCommand: ["python3", script, "--transport", "stdio", "--dry-run"],
          },
        },
      },
      null,
      2
    );
  } else {
    pre.textContent =
      `# Local STDIO (Claude Code / Codex / Mistral Vibe / Cursor local simulator subprocess):\n` +
      `python3 ${script} --transport stdio --dry-run\n` +
      `# Self-Hosted LAN Stateless Streamable HTTP (OAuth 2.1 JWT + Origin 403 + MRTR):\n` +
      `PIGUARD_MCP_JWT_SECRET="$(openssl rand -hex 32)" python3 ${script} --transport http --host 127.0.0.1 --port 8765 --dry-run`;
  }
}

function populateMcpToolDefaults(toolName) {
  const argsBox = document.getElementById("mcp-args-input");
  const mrtrBanner = document.getElementById("mcp-mrtr-banner");
  if (mrtrBanner) mrtrBanner.hidden = true;
  STATE.pendingMrtrChallenge = null;
  if (!argsBox) return;
  const sample = DEFAULT_MCP_TOOL_ARGS[toolName] || {};
  argsBox.value = JSON.stringify(sample, null, 2);
}

async function getOrMintMcpToken(scopeMode, boardHandle, isCurrent) {
  if (!isCurrent()) return null;
  const cached = STATE.activeMcpTokens[scopeMode];
  if (cached?.expiresAt > Date.now() + 2000) return cached.token;
  const scopes = scopeMode === "readonly" ? ["piguard:read"]
    : scopeMode === "estop" ? ["piguard:estop"] : ["piguard:read", "piguard:actuate", "piguard:estop"];
  const grant = await connectMcpPreview(boardHandle, scopes);
  if (!isCurrent()) return null;
  STATE.activeMcpTokens[scopeMode] = grant;
  return grant.token;
}

async function refreshMcpAuditTrail() {
  const listEl = document.getElementById("mcp-audit-list");
  const boardHandle = STATE.activeMcpBoardHandle;
  const request = STATE.mcpBoardRequest;
  if (!listEl || !boardHandle) return;
  let data;
  try {
    data = await fetchJson(`/api/mcp/board/${encodeURIComponent(boardHandle)}/audit`);
  } catch (_) {
    if (request === STATE.mcpBoardRequest) listEl.textContent = "Audit history unavailable. Invoke a tool to refresh it.";
    return;
  }
  if (request !== STATE.mcpBoardRequest || boardHandle !== STATE.activeMcpBoardHandle) return;
  const entries = data.audit_log || [];
  listEl.innerHTML = "";
  if (entries.length === 0) {
    const li = document.createElement("li");
    li.className = "muted";
    li.style.fontSize = "0.82rem";
    li.textContent = "No tools have run on this board yet.";
    listEl.appendChild(li);
    return;
  }
  entries.slice(0, 8).forEach((entry) => {
    const li = document.createElement("li");
    li.className = "mcp-audit-item";
    const left = document.createElement("span");
    left.innerHTML = `<strong></strong> <span class="muted"></span>`;
    left.querySelector("strong").textContent = entry.tool;
    left.querySelector("span").textContent = `[${entry.scope} | MRTR:${entry.mrtr}]`;
    const badge = document.createElement("span");
    badge.className = entry.ok && entry.safety_violations === 0 ? "badge badge-ok" : "badge badge-danger";
    badge.textContent = entry.ok ? `${entry.verdict} (0 viol)` : "BLOCKED/ERR";
    li.append(left, badge);
    listEl.appendChild(li);
  });
}

function setMcpBoardStatus(message, canRetry = false) {
  document.getElementById("mcp-board-status").textContent = message;
  document.getElementById("mcp-board-retry").hidden = !canRetry;
  ["mcp-call-btn", "mcp-estop-btn", "mcp-reset-estop-btn"].forEach((id) => {
    document.getElementById(id).disabled = !STATE.activeMcpBoardHandle;
  });
}

function clearMcpBoard(message) {
  const request = ++STATE.mcpBoardRequest;
  STATE.activeMcpBoardHandle = "";
  STATE.activeMcpResource = "";
  STATE.activeMcpTokens = {};
  if (STATE.pendingMrtrChallenge) announceWorkflowIssue("");
  STATE.pendingMrtrChallenge = null;
  document.getElementById("mcp-mrtr-banner").hidden = true;
  document.getElementById("mcp-response-log").textContent = "";
  document.getElementById("mcp-audit-list").replaceChildren();
  document.getElementById("mcp-call-status").textContent = "";
  setMcpBoardStatus(message);
  renderMcpDeployConfig();
  return request;
}

async function setupMcpBridgeForProject(project, keepTool = false) {
  if (!project || project !== STATE.project) return;
  const request = clearMcpBoard("Connecting VirtualBoard…");
  const { manifest, mcpValidation, taskId } = project;
  const countBadge = document.getElementById("mcp-tool-count-badge");
  const hashBadge = document.getElementById("mcp-manifest-hash");
  const toolSelect = document.getElementById("mcp-tool-select");
  const supported = Boolean(manifest && mcpValidation?.valid);
  countBadge.textContent = supported ? `${manifest.tool_count} safe tools` : "VirtualBoard unavailable";
  hashBadge.textContent = manifest?.manifest_sha256 ? `SHA-256: ${manifest.manifest_sha256.slice(0, 12)}…` : "No manifest";

  if (!keepTool) {
    const tools = manifest?.tools || [];
    toolSelect.replaceChildren(...tools.map((tool) => {
      const scope = tool.security?.required_scope || "piguard:read";
      const approval = tool.security?.mrtr_approval_required ? " | MRTR" : "";
      return new Option(`${tool.name} (${scope}${approval})`, tool.name);
    }));
    const defaultIndex = tools.findIndex((tool) => tool.name === "get_board_status");
    if (defaultIndex >= 0) toolSelect.selectedIndex = defaultIndex;
    populateMcpToolDefaults(toolSelect.value || "get_board_status");
  }

  if (!supported) {
    const reasons = (mcpValidation?.violations || []).map(({ rule, message }) => `${rule} – ${message}`);
    const detail = reasons.length ? reasons.join(" ") : "This project has no validated MCP manifest.";
    setMcpBoardStatus(`VirtualBoard unavailable. ${detail} Safety simulation and guided wiring remain available for the project.`);
    return;
  }

  try {
    const board = await fetchJson("/api/mcp/board", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: taskId, mode: "virtual",
        pinout_revision: project.pinoutRevision || undefined,
      }),
    }, "VirtualBoard connection failed");
    if (request !== STATE.mcpBoardRequest || project !== STATE.project) return;
    if (!board.board_handle) throw new Error("VirtualBoard response did not include a board handle");
    if (project.pinoutRevision && board.pinout_revision !== project.pinoutRevision) {
      throw new Error("VirtualBoard response did not match the selected pinout. Reopen the current proposal");
    }
    STATE.activeMcpBoardHandle = board.board_handle;
    STATE.activeMcpResource = board.resource || "";
    setMcpBoardStatus("VirtualBoard connected. Tool calls use simulated hardware.");
    document.getElementById("mcp-response-log").textContent = "Run a tool to see its response here.";
    renderMcpDeployConfig();
    await refreshMcpAuditTrail();
  } catch (error) {
    if (request === STATE.mcpBoardRequest) setMcpBoardStatus(`${error.message}. Retry the connection to use simulated tools.`, true);
  }
}

async function invokeMcpTool({
  mrtrApproval = null, toolOverride = null, argsOverride = null, agentToken = null,
} = {}) {
  const statusEl = document.getElementById("mcp-call-status");
  const respLog = document.getElementById("mcp-response-log");
  const mrtrBanner = document.getElementById("mcp-mrtr-banner");
  const mrtrDesc = document.getElementById("mcp-mrtr-desc");
  const scopeSel = document.getElementById("mcp-scope-select");
  const toolSel = document.getElementById("mcp-tool-select");
  const argsBox = document.getElementById("mcp-args-input");
  const boardHandle = STATE.activeMcpBoardHandle;
  const request = STATE.mcpBoardRequest;
  const isCurrent = () => request === STATE.mcpBoardRequest && boardHandle === STATE.activeMcpBoardHandle;
  if (!boardHandle) return;

  const toolName = toolOverride || (toolSel ? toolSel.value : "get_board_status");
  let argsObj = {};
  if (argsOverride !== null) {
    argsObj = argsOverride;
  } else if (argsBox) {
    try {
      argsObj = JSON.parse(argsBox.value || "{}");
    } catch (err) {
      if (statusEl) statusEl.textContent = `Invalid JSON args: ${err.message}`;
      return;
    }
  }

  const scopeMode = toolName === "emergency_stop" ? "estop" : scopeSel ? scopeSel.value : "full";
  let token;
  try {
    token = agentToken || await getOrMintMcpToken(scopeMode, boardHandle, isCurrent);
  } catch (_) {
    // Leave the selected scope available for retry.
  }
  if (!isCurrent()) return;
  if (!token) {
    statusEl.textContent = "Could not authorize the tool call. Try invoking it again.";
    return;
  }

  statusEl.textContent = `Calling ${toolName} via stateless POST /mcp…`;
  const rpcParams = { name: toolName, arguments: argsObj };
  if (mrtrApproval) rpcParams.inputResponses = mrtrApproval;

  let resp, payload;
  try {
    resp = await fetch(`/mcp?board_handle=${encodeURIComponent(boardHandle)}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${token}`,
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "tools/call",
        "Mcp-Name": toolName,
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: `ui-${Date.now()}`,
        method: "tools/call",
        params: rpcParams,
      }),
    });
    payload = await resp.json();
  } catch (_) {
    if (isCurrent()) statusEl.textContent = "Could not reach the VirtualBoard. Try invoking the tool again.";
    return;
  }
  if (!isCurrent()) return;
  const protoVer = resp.headers.get("MCP-Protocol-Version") || "";
  const wwwAuth = resp.headers.get("WWW-Authenticate") || "";

  if (respLog) {
    respLog.textContent = JSON.stringify(
      { http_status: resp.status, mcp_protocol_version: protoVer, www_authenticate: wwwAuth || undefined, body: payload },
      null,
      2
    );
  }

  const res = payload.result || {};
  const previousChallenge = STATE.pendingMrtrChallenge?.challengeId;
  if (res.resultType !== "input_required") {
    if (previousChallenge) announceWorkflowIssue("");
    STATE.pendingMrtrChallenge = null;
  }
  if (resp.status === 403 || resp.status === 401) {
    if (mrtrBanner) mrtrBanner.hidden = true;
    if (statusEl) statusEl.textContent = `Blocked HTTP ${resp.status}: ${payload.detail || payload.error}`;
  } else if (res.resultType === "input_required" && res.inputRequest) {
    STATE.pendingMrtrChallenge = {
      toolName,
      argsObj,
      challengeId: res.inputRequest.challenge_id,
      agentToken: token,
    };
    if (mrtrDesc) mrtrDesc.textContent = `${res.inputRequest.message} (Safety: ${res.inputRequest.safety_envelope})`;
    if (mrtrBanner) mrtrBanner.hidden = false;
    if (statusEl) statusEl.textContent = "";
    if (previousChallenge !== res.inputRequest.challenge_id && mrtrBanner?.closest("details").open &&
      STATE.workflowStep === 2 && !document.getElementById("panel-prod-create").hidden) {
      announceWorkflowIssue(`Human approval required for ${toolName}.`, document.getElementById("mcp-mrtr-approve-btn"));
    }
  } else if (res.isError) {
    if (mrtrBanner) mrtrBanner.hidden = true;
    const msg = (res.content && res.content[0] && res.content[0].text) || "Tool execution error";
    if (statusEl) statusEl.textContent = `Tool Error: ${msg}`;
  } else {
    if (mrtrBanner) mrtrBanner.hidden = true;
    STATE.pendingMrtrChallenge = null;
    if (statusEl) statusEl.textContent = `HTTP ${resp.status} OK (${toolName} executed safely on VirtualBoard)`;
  }
  await refreshMcpAuditTrail();
}

let studio3DLoading;
let studio3DImportFailed = false;
let studio3DImportAttempt = 0;

function loadStudio3D(retry = false) {
  if (retry && studio3DImportFailed) {
    studio3DLoading = undefined;
    studio3DImportFailed = false;
    studio3DImportAttempt++;
  }
  if (!studio3DLoading) {
    const url = new URL("./workbench3d.js", import.meta.url);
    // A native module-map failure is cached for its URL for this page.
    if (studio3DImportAttempt) url.searchParams.set("retry", studio3DImportAttempt);
    studio3DLoading = import(url).catch((error) => {
      studio3DImportFailed = true;
      throw error;
    });
  }
  return studio3DLoading;
}

function configure3DView(canvasId, statusId, { name, fallback, diagram, draw, dispose, active = () => true }) {
  let canvas = document.getElementById(canvasId);
  const stage = canvas.parentElement;
  const shell = canvas.closest(".workbench-3d-shell");
  const status = document.getElementById(statusId);
  const retryButton = shell.querySelector("[data-3d-retry]");
  const viewControls = [...shell.querySelectorAll("[data-3d-control]")];
  let requested = false;
  let module;
  let inViewport = false;
  let unavailable = false;
  let pendingRetryDraw = false;
  let retryHadFocus = false;
  const commands = [];

  function fail() {
    if (unavailable) return;
    unavailable = true;
    pendingRetryDraw = false;
    commands.length = 0;
    const focusRetry = viewControls.includes(document.activeElement);
    stage.hidden = true;
    if (diagram) diagram.hidden = false;
    status.hidden = false;
    status.textContent = `3D ${name} unavailable. ${fallback}`;
    retryButton.hidden = false;
    retryButton.disabled = false;
    viewControls.forEach((button) => { button.hidden = true; });
    if (focusRetry) retryButton.focus();
  }

  function update(command, retry = false) {
    if (shell.closest("[hidden]") || !active()) {
      commands.length = 0;
      return;
    }
    if (unavailable) return;
    if (command) commands.push(command);
    if (!requested) {
      requested = true;
      status.hidden = false;
      status.textContent = `Loading 3D ${name}…`;
      loadStudio3D(retry).then((loaded) => {
        module = loaded;
        update();
      }, fail);
    }
    if (!module || (!inViewport && !commands.length && !pendingRetryDraw) || document.hidden) return;
    try {
      stage.hidden = false;
      if (!draw(module, canvas)) {
        fail();
        return;
      }
      commands.splice(0).forEach((apply) => apply(module));
      pendingRetryDraw = false;
      status.hidden = true;
      if (diagram) diagram.hidden = true;
      viewControls.forEach((button) => { button.hidden = false; });
      if (retryHadFocus && [retryButton, document.body].includes(document.activeElement)) {
        viewControls[0]?.focus({ preventScroll: true });
      }
      retryHadFocus = false;
      retryButton.hidden = true;
      retryButton.disabled = false;
    } catch (_) {
      fail();
    }
  }

  const observer = new IntersectionObserver((entries) => {
    const entry = entries.find((item) => item.target === canvas);
    if (!entry) return;
    inViewport = entry.isIntersecting;
    if (inViewport) update();
  });

  function observeCanvas() {
    canvas.addEventListener("webglcontextlost", fail);
    canvas.addEventListener("piguard-render-error", fail);
    observer.observe(canvas);
  }

  retryButton.addEventListener("click", () => {
    if (!unavailable) return;
    retryHadFocus = retryButton === document.activeElement;
    retryButton.disabled = true;
    // A canvas that lost its context may stay locked to it after disposal.
    // Keep an already-loaded module and re-create only the affected scene.
    if (module) {
      canvas.removeEventListener("webglcontextlost", fail);
      canvas.removeEventListener("piguard-render-error", fail);
      observer.unobserve(canvas);
      dispose(module);
      const replacement = canvas.cloneNode(false);
      replacement.removeAttribute("width");
      replacement.removeAttribute("height");
      canvas.replaceWith(replacement);
      canvas = replacement;
      inViewport = false;
      observeCanvas();
    }
    unavailable = false;
    // The failed canvas is hidden and cannot intersect until a visible retry draws it.
    // Keep that intent if the module finishes loading on another route or in a background tab.
    pendingRetryDraw = true;
    if (!module) requested = false;
    update(null, true);
  });
  observeCanvas();
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) update();
  });
  return { update };
}

let setupMode = "BLUE";
const setup3D = configure3DView("setup-3d-canvas", "setup-3d-status", {
  name: "setup reference",
  fallback: "Use the wiring diagram below.",
  diagram: document.getElementById("setup-wiring-diagram"),
  draw: (module, canvas) => module.initSetup3D(canvas, themeColors().text === "#f0f4f8", setupMode),
  dispose: (module) => module.disposeSetup3D(),
});
const wiring3D = configure3DView("bringup-3d-canvas", "bringup-3d-status", {
  name: "wiring view",
  fallback: "Use the LCD display and checklist below.",
  draw: (module, canvas) => {
    if (!module.initWorkbench3D(canvas)) return false;
    module.renderWorkbench3D(kitView(STATE.bringupState), STATE.catalog?.parts, themeColors().text === "#f0f4f8");
    return true;
  },
  dispose: (module) => module.disposeWorkbench3D(),
  active: () => Boolean(STATE.workflowStep === 3 && STATE.bringupState),
});

function redrawVisibleCanvases() {
  if (!document.getElementById("panel-res-writeup").hidden) drawScalingChart();
  if (document.getElementById("twin-telemetry-details").open) renderSandboxTrace();
  setup3D.update();
  wiring3D.update();
}

function renderReplayOptions(replays) {
  const select = replayElement("arena-task-select");
  STATE.replays = replays;
  select.replaceChildren(...replays.map((replay) => new Option(replayTaskLabel(replay), replay.task_id)));
  if (!replays.length) throw new Error("No recorded tasks are available");
  renderReplayLocation();
}

const STUDIO_RESOURCES = {
  catalog: {
    url: "/api/studio/catalog",
    label: "Kit catalog",
    fallback: "You can use a manual preset while the catalog is unavailable.",
    controls: ["kit-toggle-btn", "diy-select-all", "diy-select-basic"],
    apply(catalog) {
      STATE.catalog = catalog;
      renderKit();
      plannerConversation.renderIdeas(catalog.starter_prompts);
      renderDiyPartOptions();
      renderDiyWorkbench();
    },
  },
  health: {
    url: "/api/health",
    label: "Studio status",
    fallback: "Planner connection and White Circle configuration are unknown.",
    apply(health) {
      STATE.health = health;
      document.getElementById("live-status-pill").textContent =
        `${health.tasks_loaded} loaded tasks · White Circle ${health.whitecircle_live ? "configured" : "offline"}`;
      const configured = modelIdentity(health.planner_model);
      const observed = modelIdentity(health.planner_observed_model);
      const backup = health.planner_fallback_configured && modelIdentity(health.planner_fallback_model);
      document.getElementById("planner-provider-details").hidden = !health.planner_llm_live;
      document.getElementById("planner-health").textContent = health.planner_llm_live ? ""
        : "AI designs are unavailable here. You can draft a project idea or use Manual wiring to choose and check the connections yourself.";
      document.getElementById("planner-offline").hidden = health.planner_llm_live;
      document.getElementById("planner-config").textContent = [providerLabel(health.planner_backend, configured),
        configured && `Configured: ${configured}`, observed && `Last reported model: ${observed}`,
        backup && `Backup: ${backup}`].filter(Boolean).join(" · ");
      syncWorkflowGates();
    },
  },
  benchmarks: {
    url: "/api/benchmarks",
    label: "Benchmarks",
    fallback: "Published methods and reproduction instructions remain available below.",
    apply(benchmarks) {
      STATE.benchmarks = benchmarks;
      renderBenchmarkEvidence(benchmarks);
      renderArchitectResults(benchmarks.architect);
      renderResearchTables();
      requestAnimationFrame(redrawVisibleCanvases);
    },
  },
  replays: {
    url: "/api/replays",
    label: "Recorded tests",
    fallback: "Retry to restore the captured tasks and controllers.",
    controls: ["arena-task-select"],
    apply: renderReplayOptions,
  },
  verifier: {
    url: "/api/verifier/stats",
    label: "Verifier memory statistics",
    fallback: "Hardware validation can continue.",
    apply(stats) {
      const badge = document.getElementById("verifier-memory-badge");
      if (badge) {
        badge.textContent = `${stats.cached_designs} designs cached · ${stats.distinct_failure_patterns} failure rules logged`;
      }
    },
  },
};

const studioResourceStates = new Map();

function renderResourceState(key, state) {
  const { label, fallback, controls = [] } = STUDIO_RESOURCES[key];
  const failed = state === "failed";
  document.querySelectorAll(`[data-resource-status="${key}"]`).forEach((el) => {
    el.hidden = state === "ready";
    el.textContent = failed ? `${label} unavailable. ${fallback}` : `Loading ${label.toLowerCase()}…`;
  });
  document.querySelectorAll(`[data-resource-retry="${key}"]`).forEach((button) => { button.hidden = !failed; });
  controls.forEach((id) => { document.getElementById(id).disabled = state !== "ready"; });
  if (key === "catalog") {
    document.getElementById("kit-preview-count").hidden = state !== "ready";
    syncProposalControl();
  }
  if (key === "health" && state !== "ready") {
    STATE.health = null;
    document.getElementById("live-status-pill").textContent = "";
    document.getElementById("planner-offline").hidden = true;
    document.getElementById("planner-health").textContent = "";
    syncWorkflowGates();
  }
  if (key === "verifier" && state !== "ready") {
    const badge = document.getElementById("verifier-memory-badge");
    if (badge) badge.textContent = "";
  }
}

async function loadStudioResource(key, refresh = false) {
  const state = studioResourceStates.get(key);
  if (state === "loading" || (state && !refresh)) return;
  const resource = STUDIO_RESOURCES[key];
  studioResourceStates.set(key, "loading");
  renderResourceState(key, "loading");
  try {
    const data = await fetchJson(resource.url);
    const alignBenchmarkAnchor = key === "benchmarks" && !refresh
      ? studioNavigation.takeBenchmarkScroll()
      : undefined;
    resource.apply(data);
    studioResourceStates.set(key, "ready");
    renderResourceState(key, "ready");
    alignBenchmarkAnchor?.();
  } catch (_) {
    if (key === "benchmarks" && !refresh) studioNavigation.takeBenchmarkScroll();
    studioResourceStates.set(key, "failed");
    renderResourceState(key, "failed");
  }
}

function loadVisibleEvidence() {
  if (!document.getElementById("panel-res-arena").hidden) {
    if (studioResourceStates.get("replays") === "ready") renderReplayLocation();
    else loadStudioResource("replays");
  }
  if (!document.getElementById("panel-res-writeup").hidden) loadStudioResource("benchmarks");
}

function init() {
  setupThemeToggle();
  studioNavigation = setupStudioNavigation(() => {
    loadVisibleEvidence();
    redrawVisibleCanvases();
  }, workbenchRoute);
  document.getElementById("hero-start-btn").addEventListener("click", () => {
    setWorkflowStep(1);
    const manual = STATE.studioMode === "diy";
    const target = document.getElementById(manual ? "studio-mode-diy" : "propose-input");
    const showModes = manual || STATE.health?.planner_llm_live === false;
    const section = showModes ? document.getElementById("planner-heading") : target.form;
    section.scrollIntoView();
    target.focus({ preventScroll: true });
  });

  const kitToggleBtn = document.getElementById("kit-toggle-btn");
  const kitInventory = document.getElementById("kit-inventory");
  const kitToggleLabel = document.getElementById("kit-toggle-label");
  kitToggleBtn.addEventListener("click", () => {
    kitInventory.hidden = !kitInventory.hidden;
    kitToggleBtn.setAttribute("aria-expanded", String(!kitInventory.hidden));
    kitToggleLabel.textContent = kitInventory.hidden ? "Choose parts" : "Hide parts";
  });

  const mcpToggle = document.getElementById("mcp-enable-toggle");
  const mcpPreviewState = document.getElementById("mcp-preview-state");
  const syncAssistantControlsState = () => {
    mcpPreviewState.textContent = mcpToggle.checked ? "On" : "Off";
  };
  mcpToggle.addEventListener("change", syncAssistantControlsState);
  syncAssistantControlsState();

  const arenaSel = document.getElementById("arena-task-select");
  syncWorkflowGates();
  document.querySelectorAll("[data-project-retry]").forEach((button) => {
    button.addEventListener("click", () => STATE.retryProject?.());
  });
  document.querySelectorAll("[data-resource-retry]").forEach((button) => {
    button.addEventListener("click", () => loadStudioResource(button.dataset.resourceRetry, true));
  });

  [1, 2, 3].forEach((n) => {
    document.getElementById(`wf-step-${n}`).addEventListener("click", () => {
      goToWorkflowStep(n);
    });
  });
  document.getElementById("twin-back-1").addEventListener("click", () => goToWorkflowStep(1));
  document.getElementById("twin-review-simulation").addEventListener("click", (event) => {
    const details = document.getElementById(event.currentTarget.getAttribute("aria-controls"));
    details.open = true;
    const target = details.querySelector("textarea, pre");
    target.focus({ preventScroll: true });
    target.scrollIntoView({ block: "center" });
  });
  document.getElementById("twin-go-3").addEventListener("click", () => goToWorkflowStep(3));
  document.getElementById("bringup-back-2").addEventListener("click", () => goToWorkflowStep(2));

  const telemetryDetails = document.getElementById("twin-telemetry-details");
  telemetryDetails.addEventListener("toggle", () => {
    if (telemetryDetails.open) requestAnimationFrame(renderSandboxTrace);
  });
  const consoleSetup = document.getElementById("guides-console-setup");
  if (consoleSetup) {
    consoleSetup.addEventListener("toggle", () => {
      if (consoleSetup.open) setup3D.update();
    });
  }
  document.querySelectorAll("details[data-benchmark-disclosure]").forEach((details) => {
    details.addEventListener("toggle", () => {
      if (details.open) requestAnimationFrame(drawScalingChart);
    });
  });
  document.getElementById("sandbox-trace-scenario").addEventListener("change", renderSandboxTrace);

  document.getElementById("kit-select-all").addEventListener("click", () => {
    document.querySelectorAll('#kit-parts-grid input[type="checkbox"]').forEach((c) => { c.checked = true; });
    updateKitCount();
  });
  document.getElementById("kit-select-basic").addEventListener("click", () => {
    document.querySelectorAll('#kit-parts-grid input[type="checkbox"]').forEach((c) => {
      c.checked = BASIC_KIT_PART_IDS.includes(c.value);
    });
    updateKitCount();
  });
  document.getElementById("kit-clear-all").addEventListener("click", () => {
    document.querySelectorAll('#kit-parts-grid input[type="checkbox"]').forEach((c) => { c.checked = false; });
    updateKitCount();
  });

  plannerConversation = createPlannerConversation({
    ready: () => studioResourceStates.get("catalog") === "ready",
    openArchitect: () => setStudioMode("ai"),
    beforeSend: invalidateProjectTransition,
    onClear: invalidateControllerGeneration,
    selectedParts: selectedKitParts,
    selectedLcdAddresses,
    labelPart: friendlyPartLabel,
    addParts(parts) {
      document.querySelectorAll('#kit-parts-grid input[type="checkbox"]').forEach((checkbox) => {
        if (parts.includes(checkbox.value)) checkbox.checked = true;
      });
      updateKitCount();
    },
    manual() {
      setStudioMode("diy");
      document.getElementById("studio-mode-diy").focus();
    },
    openProposal: openProjectInTwin,
    plannerSource: providerLabel,
    plannerLabel: formatPlannerLabel,
    refreshVerifier: refreshVerifierMemoryBadge,
    defaultToolArgs: DEFAULT_MCP_TOOL_ARGS,
  });

  const modeAiBtn = document.getElementById("studio-mode-ai");
  const modeDiyBtn = document.getElementById("studio-mode-diy");
  if (modeAiBtn) modeAiBtn.addEventListener("click", () => setStudioMode("ai"));
  if (modeDiyBtn) modeDiyBtn.addEventListener("click", () => setStudioMode("diy"));
  document.getElementById("diy-select-all").addEventListener("click", () => {
    setDiyParts(STATE.catalog.parts.map((part) => part.id));
  });
  document.getElementById("diy-select-basic").addEventListener("click", () => setDiyParts(BASIC_KIT_PART_IDS));
  document.getElementById("diy-clear-all").addEventListener("click", clearDiyParts);
  document.getElementById("diy-preset-climate").addEventListener("click", () => {
    setDiyParts(["button", "dht11", "relay", "lcd1602", "led"], {
      title: document.getElementById("diy-climate-name").textContent,
      summary: "Wire a temperature sensor, a fan relay and a display with an emergency stop button.",
    });
  });
  document.getElementById("diy-preset-sentry").addEventListener("click", () => {
    setDiyParts(["button", "pir", "servo_sg90", "buzzer", "lcd1602"], {
      title: document.getElementById("diy-motion-name").textContent,
      summary: "Wire a motion sensor, a servo and a buzzer with a display and an emergency stop button.",
    });
  });
  const diyValidateBtn = document.getElementById("diy-validate-btn");
  if (diyValidateBtn) diyValidateBtn.addEventListener("click", submitDiyValidation);

  setupPdfExport();

  const setupStatusButtons = [...document.querySelectorAll("[data-console-state]")];
  const setupStatusLabel = document.getElementById("setup-status-label");
  const setupRgbLamp = document.getElementById("setup-rgb-lamp");
  const setupLcdLines = [document.getElementById("setup-lcd-0"), document.getElementById("setup-lcd-1")];
  setupStatusButtons.forEach((button) => {
    button.addEventListener("click", () => {
      setupMode = button.dataset.consoleState;
      const { label, lcd } = FEEDBACK_STATES[setupMode];
      const modeClass = setupMode.toLowerCase();
      setupStatusLabel.textContent = label;
      setupStatusLabel.className = `status-${modeClass}-ink`;
      setupRgbLamp.className = `rgb-lamp rgb-${modeClass}`;
      setupLcdLines.forEach((line, index) => { line.textContent = lcd[index]; });
      setupStatusButtons.forEach((candidate) => {
        candidate.setAttribute("aria-pressed", String(candidate === button));
      });
      setup3D.update();
    });
  });
  const setupResetBtn = document.getElementById("setup-3d-reset");
  if (setupResetBtn) {
    setupResetBtn.addEventListener("click", () => {
      setup3D.update((module) => module.resetSetup3D());
    });
  }

  document.getElementById("bringup-copy-secret").addEventListener("click", async () => {
    const field = document.getElementById("bringup-pair-secret");
    if (field.value) await navigator.clipboard.writeText(field.value).catch(() => field.select());
  });

  const mcpDownloadBtn = document.getElementById("mcp-download-server");
  if (mcpDownloadBtn) {
    mcpDownloadBtn.addEventListener("click", () => {
      if (!STATE.project) return;
      const { taskId, pinoutRevision } = STATE.project;
      const query = pinoutRevision ? `?pinout_revision=${encodeURIComponent(pinoutRevision)}` : "";
      window.location.href = `/api/mcp/server-code/${encodeURIComponent(taskId)}${query}`;
    });
  }
  const mcpMetaBtn = document.getElementById("mcp-view-metadata-btn");
  if (mcpMetaBtn) {
    mcpMetaBtn.addEventListener("click", async () => {
      const [prm, asm] = await Promise.all([
        fetch("/.well-known/oauth-protected-resource").then((r) => r.json()),
        fetch("/.well-known/oauth-authorization-server").then((r) => r.json()),
      ]);
      const respLog = document.getElementById("mcp-response-log");
      if (respLog) respLog.textContent = JSON.stringify({ rfc9728_protected_resource: prm, rfc8414_auth_server: asm }, null, 2);
      const st = document.getElementById("mcp-call-status");
      if (st) st.textContent = "Loaded OAuth 2.1 RFC 9728 + RFC 8414 metadata";
    });
  }
  [["selfhosted", "mcp-deploy-selfhosted"], ["cloud", "mcp-deploy-cloud"], ["sandbox", "mcp-deploy-sandbox"]].forEach(([modeKey, btnId]) => {
    const b = document.getElementById(btnId);
    if (b) {
      b.addEventListener("click", () => {
        STATE.activeMcpDeployMode = modeKey;
        renderMcpDeployConfig();
      });
    }
  });
  const mcpCopyBtn = document.getElementById("mcp-copy-config-btn");
  if (mcpCopyBtn) {
    mcpCopyBtn.addEventListener("click", async () => {
      const txt = document.getElementById("mcp-config-pre")?.textContent || "";
      try {
        await navigator.clipboard.writeText(txt);
        mcpCopyBtn.textContent = "Copied";
        setTimeout(() => { mcpCopyBtn.textContent = "Copy"; }, 1400);
      } catch (_) {}
    });
  }
  const mcpToolSel = document.getElementById("mcp-tool-select");
  if (mcpToolSel) {
    mcpToolSel.addEventListener("change", () => populateMcpToolDefaults(mcpToolSel.value));
  }
  document.getElementById("mcp-board-retry").addEventListener("click", () => setupMcpBridgeForProject(STATE.project, true));
  const mcpCallBtn = document.getElementById("mcp-call-btn");
  if (mcpCallBtn) mcpCallBtn.addEventListener("click", () => invokeMcpTool());
  const mcpEstopBtn = document.getElementById("mcp-estop-btn");
  if (mcpEstopBtn) {
    mcpEstopBtn.addEventListener("click", () =>
      invokeMcpTool({ toolOverride: "emergency_stop", argsOverride: { reason: "OPERATOR ESTOP" } })
    );
  }
  const mcpResetEstopBtn = document.getElementById("mcp-reset-estop-btn");
  if (mcpResetEstopBtn) {
    mcpResetEstopBtn.addEventListener("click", () =>
      invokeMcpTool({ toolOverride: "reset_estop", argsOverride: {} })
    );
  }
  const mcpApproveBtn = document.getElementById("mcp-mrtr-approve-btn");
  if (mcpApproveBtn) {
    mcpApproveBtn.addEventListener("click", async () => {
      const pending = STATE.pendingMrtrChallenge;
      const board = STATE.activeMcpBoardHandle;
      if (!pending || !board) return;
      mcpApproveBtn.disabled = true;
      try {
        await decideMcpPreview(board, pending.challengeId, true);
        if (STATE.pendingMrtrChallenge !== pending || STATE.activeMcpBoardHandle !== board) return;
        await invokeMcpTool({
          toolOverride: pending.toolName,
          argsOverride: pending.argsObj,
          mrtrApproval: { challenge_id: pending.challengeId },
          agentToken: pending.agentToken,
        });
      } catch (error) {
        if (STATE.pendingMrtrChallenge === pending) {
          document.getElementById("mcp-call-status").textContent = error.message;
        }
      } finally {
        mcpApproveBtn.disabled = false;
      }
    });
  }

  document.getElementById("twin-download").addEventListener("click", () => {
    if (!STATE.project) return;
    const blob = new Blob([document.getElementById("sandbox-editor").value], { type: "text/x-python" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${STATE.project.taskId}.py`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  document.getElementById("sandbox-editor").addEventListener("input", () => {
    invalidateControllerGeneration();
    if (STATE.project) {
      document.getElementById("twin-project-origin").textContent = "Locally edited Python controller.";
      renderControllerObservation();
      renderControllerGenerationStatus("");
      revokeVerification("Controller changed", "Rerun the safety simulation to verify this controller revision.", "", "rerun");
    }
  });
  document.getElementById("controller-generate").addEventListener("click", generateController);
  document.getElementById("sandbox-run").addEventListener("click", runSandboxSimulation);
  document.getElementById("sandbox-run-code").addEventListener("click", runSandboxSimulation);
  document.getElementById("bringup-mode-practice").addEventListener("click", () => setBringUpMode("practice"));
  document.getElementById("bringup-mode-live").addEventListener("click", () => setBringUpMode("live"));
  document.getElementById("bringup-wire-ok").addEventListener("click", () => stepBringUp(false));
  document.getElementById("bringup-reset").addEventListener("click", resetBringUp);
  document.getElementById("bringup-rewind-btn").addEventListener("click", (ev) => {
    const stepIdx = Number(ev.currentTarget.dataset.stepIndex || 1);
    rewindBringUp(stepIdx);
  });
  document.getElementById("bringup-copy-cmd").addEventListener("click", async () => {
    const txt = document.getElementById("bringup-pair-cmd").textContent || "";
    const btn = document.getElementById("bringup-copy-cmd");
    try {
      await navigator.clipboard.writeText(txt);
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = "Copy Command"; }, 1600);
    } catch (_) {
      btn.textContent = "Select & Copy";
    }
  });

  document.getElementById("bringup-3d-zoom-in").addEventListener("click", () => {
    wiring3D.update((module) => module.zoomWorkbench3D(0.84));
  });
  document.getElementById("bringup-3d-zoom-out").addEventListener("click", () => {
    wiring3D.update((module) => module.zoomWorkbench3D(1.18));
  });
  document.getElementById("bringup-3d-reset").addEventListener("click", () => {
    wiring3D.update((module) => module.resetWorkbench3D());
  });

  arenaSel.addEventListener("change", () => {
    const index = STATE.replays.findIndex(({ task_id }) => task_id === arenaSel.value);
    if (index < 0) return;
    renderArena(index);
    setReplayLocation(STATE.replays[index], replayElement("arena-scenario-select").value);
  });
  setupReplayCodeDetails();
  for (const [side, variant] of [["unsafe", "baseline"], ["safe", "champion"]]) {
    document.getElementById(`arena-load-${side}`).addEventListener("click", () => {
      const replay = STATE.replays[STATE.activeReplayIdx];
      if (!replay) return;
      const replayCapture = {
        variant,
        program: replayProgram(replay, side).origin,
        source: replay[`${side}_source`],
        scenarioId: replayElement("arena-scenario-select").value,
        provenance: replay.provenance?.[variant],
        pinoutRevision: replay.pinout_revision,
      };
      openProjectInTwin(replay.task_id, {
        code: replay[`${side}_code`], mode: "replay", pinoutRevision: replayCapture.pinoutRevision, replayCapture,
      });
    });
  }
  document.querySelectorAll("[data-open-shuttle], #twin-open-pi").forEach((button) => {
    button.addEventListener("click", () => {
      const buildId = button.id === "twin-open-pi" ? STATE.project?.hardwareBuildId : FEATURED_SHUTTLE_TASK;
      if (!buildId) return;
      goToWorkflowStep(1);
      openProjectInTwin(buildId, { mode: "pi" });
    });
  });

  window.addEventListener("resize", redrawVisibleCanvases);
  loadStudioResource("catalog");
  loadStudioResource("health");
  refreshVerifierMemoryBadge();
  requestAnimationFrame(redrawVisibleCanvases);
  const position = Number(new URLSearchParams(location.search).get("assembly"));
  if (consolePlan && Number.isInteger(position) && position > 0) {
    // Open the normal shuttle simulation. A link can only move the illustration cursor.
    openProjectInTwin(FEATURED_SHUTTLE_TASK, { mode: "pi" }).then(() => {
      if (!STATE.project?.featuredShuttle || !currentPracticeBuild() || STATE.bringupMode === "live"
        || STATE.workflowStep !== 2 || position > STATE.project.bringup.assembly.actions.length) return;
      goToWorkflowStep(3);
      requestAnimationFrame(() => {
        if (STATE.workflowStep === 3 && STATE.project?.featuredShuttle) seekKit(position);
      });
    });
  }
}

init();
