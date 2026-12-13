import { renderAgentPreview } from "./planner-agent-preview.js";
import { consoleConflictGuidance } from "./feedback-console.js";

const MAX_BRIEF = 8000;

const ASSISTANT_IDEAS = [
  {
    label: "Greenhouse assistant",
    prompt: "Design a greenhouse that reports temperature and humidity and asks before adjusting the vent.",
    includeAssistant: true,
  },
  {
    label: "Desk obstacle mapper",
    prompt: "Design a desk scanner that measures the nearest obstacle and asks before sweeping side to side.",
    includeAssistant: true,
  },
];

export function lcdAllocationText(adaptation) {
  const projectAddress = `0x${adaptation.project_address.toString(16).toUpperCase()}`;
  const consoleAddress = `0x${adaptation.console_address.toString(16).toUpperCase()}`;
  const compatibility = adaptation.compatibility === "declared"
    ? `Your parts list shows the project LCD at ${projectAddress}.`
    : `Confirm your module supports ${projectAddress} before wiring.`;
  return `Console keeps ${consoleAddress} on I²C${adaptation.i2c_bus}. ${compatibility}`;
}

function element(tag, classes, label) {
  const node = document.createElement(tag);
  if (classes) node.className = classes;
  if (label) node.textContent = label;
  return node;
}

function button(label, action, classes = "btn-secondary") {
  const node = element("button", classes, label);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function message(speaker, kind, text) {
  const container = element("div", `chat-msg chat-msg-${kind}`);
  const speakerLabel = element("strong", "chat-speaker", speaker);
  const body = element("p", "chat-message-text", text);
  container.append(speakerLabel, body);
  return { container, speakerLabel, body };
}

function combinedBrief(previous, prompt) {
  return previous ? `${previous}\n\nRefinement: ${prompt}` : prompt;
}

function briefIsTooLong(brief) {
  // Match the server's Unicode character count rather than the UTF-16 length.
  return Array.from(brief).length > MAX_BRIEF;
}

async function propose(request, signal) {
  const response = await fetch("/api/studio/propose", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });
  const result = await response.json().catch(() => null);
  if (!response.ok || !result) {
    const detail = result?.detail;
    const error = new Error(
      (typeof detail === "string" ? detail : detail?.message) || `Studio returned HTTP ${response.status}.`,
    );
    error.stale = response.status === 409 && detail?.code === "stale_proposal";
    if (response.status === 503 && response.headers.get("X-PiGuard-Error") === "architect_output_truncated") {
      error.headline = "Design incomplete";
    } else if (response.status === 429 && /\bquota\b/i.test(error.message)) {
      error.headline = "AI planner quota reached";
    } else if ([429, 503].includes(response.status) && /\brate[- ]limit(?:ed|ing)?\b/i.test(error.message)) {
      error.headline = "AI planner rate limited";
    } else if (response.status === 503 && /\b(?:requires an inference endpoint|not configured)\b/i.test(error.message)) {
      error.headline = "AI planning is not configured";
      error.message = "You can still choose and check the connections yourself.";
    }
    throw error;
  }
  return result;
}

export function createPlannerConversation(options) {
  const transcript = document.getElementById("propose-chat-log");
  const form = document.getElementById("propose-form");
  const composer = document.getElementById("propose-input");
  const composerLabel = form.querySelector('label[for="propose-input"]');
  const openingLabel = composerLabel.textContent;
  const openingPlaceholder = composer.placeholder;
  const sendButton = document.getElementById("propose-submit");
  const reset = document.getElementById("propose-reset");
  const undo = document.getElementById("propose-undo");
  const status = document.getElementById("propose-status");
  const revision = document.getElementById("propose-revision");
  const mcp = document.getElementById("mcp-enable-toggle");
  const chooser = document.getElementById("propose-project-ideas");
  const starters = document.getElementById("propose-starters");
  const recordedExample = document.getElementById("hero-conveyor-test").hash;
  const composerNotice = element("p", "muted");
  composerNotice.id = "propose-brief-notice";
  composerNotice.hidden = true;
  composer.after(composerNotice);
  const previousDraft = element("details", "project-details");
  previousDraft.id = "propose-input-backup";
  const previousDraftText = element("p", "chat-message-text");
  const restoreDraft = button("Restore draft", () => {
    const text = previousDraftText.textContent;
    setPreviousDraft(composer.value === ideaDraft ? "" : composer.value);
    ideaDraft = null;
    fillComposer(text);
  });
  previousDraft.append(element("summary", "", "Previous draft"), previousDraftText, restoreDraft);
  previousDraft.hidden = true;
  composerNotice.after(previousDraft);
  const turns = [];
  let selection = null;
  let nextTurn = 1;
  let expanded = null;
  let waitingForBrief = null;
  let clearedConversation = null;
  let ideaDraft = null;

  function fillComposer(text) {
    composer.value = text;
    setComposerNotice();
    sync();
    composer.focus();
    composer.setSelectionRange(text.length, text.length);
  }

  function setPreviousDraft(text = "") {
    previousDraftText.textContent = text;
    previousDraft.open = false;
    previousDraft.hidden = !text;
  }

  function composerCaret() {
    return [composer.selectionStart, composer.selectionEnd, composer.selectionDirection];
  }

  function sync() {
    sendButton.disabled = !options.ready() || !composer.value.trim();
    reset.disabled = !turns.length && !composer.value && !selection;
    undo.hidden = !clearedConversation;
  }

  function setComposerNotice(text = "", pendingTurn = null) {
    waitingForBrief = pendingTurn;
    composerNotice.textContent = text;
    composerNotice.hidden = !text;
    if (text) {
      composer.setAttribute("aria-describedby", composerNotice.id);
    } else {
      composer.removeAttribute("aria-describedby");
    }
  }

  function showBriefLimit(source) {
    const recovery = source.failed
      ? "Retry the previous turn, then send your draft."
      : source.controller
        ? "Wait for the previous reply, then send your draft."
        : "Start a new conversation with a consolidated brief.";
    setComposerNotice(`The brief is over the 8,000-character limit. ${recovery}`, source);
  }

  function setSelection(target) {
    selection = target;
    revision.hidden = !target;
    revision.querySelector("strong").textContent = target ? `Revising ${target.proposal.title}` : "";
  }

  function updateExpanded(row, open) {
    row.summary.setAttribute("aria-expanded", String(open));
    row.details.hidden = !open;
  }

  function toggleRow(row) {
    if (expanded) updateExpanded(expanded, false);
    expanded = expanded === row ? null : row;
    if (expanded) updateExpanded(expanded, true);
  }

  function readBrief(turn) {
    return turn.effectiveBrief || combinedBrief(turn.request.context?.effective_brief, turn.request.prompt);
  }

  function renderNotice(data, hasVerifiedBuild) {
    const unsupported = data.unsupported_hardware || [];
    const consoleConflict = hasVerifiedBuild ? null : consoleConflictGuidance(data.violations);
    if (consoleConflict) {
      const notice = element("div", "didactic-card didactic-warn");
      notice.append(element("strong", "", "Feedback console conflict"));
      for (const message of consoleConflict.messages) notice.append(element("p", "muted", message));
      notice.append(element("p", "", consoleConflict.guidance));
      return notice;
    }
    const title = {
      infeasible: "Not feasible with the current kit",
      refused_hazard: "Safety policy refusal: outside the low-voltage kit scope",
      partial_adaptation: "Adapted to available bench hardware",
      no_feasible_match: unsupported.some(({ severity }) => severity === "adaptable") ? "Available wiring alternatives" : null,
    }[data.feasibility];
    if (!title) return null;
    const severity = data.feasibility === "refused_hazard" ? "danger" : "warn";
    const notice = element("div", `didactic-card didactic-${severity}`);
    notice.append(element("strong", "", title));
    const origin = { studio_safety_policy: "Studio safety check", studio_inventory_check: "Studio inventory check", architect: "Architect" }[data.refusal_source];
    if (origin) notice.append(element("p", "muted", `Decision source · ${origin}`));
    if (unsupported.length) {
      const list = element("ul", "guide-bullets");
      for (const { label, reason } of unsupported) list.append(element("li", "", `${label}: ${reason}`));
      notice.append(list);
    }
    return notice;
  }

  function renderRow(turn, proposal, listRank, reduced, source, mcpEnabled) {
    const item = element("li");
    const rank = proposal.rank ?? listRank;
    const tags = element("span", "proposal-summary-tags");
    if (proposal.rubric_score != null) tags.append(element("span", "badge", `Design score ${proposal.rubric_score}/100`));
    if (proposal.proposal_origin === "catalog") tags.append(element("span", "badge", "Catalog build"));
    if (proposal.proposal_origin === "studio_i2c_allocation") tags.append(element("span", "badge", "Studio I²C allocation"));
    const invalidPinout = proposal.verifier_checked === false;
    const checkedPinout = proposal.verifier_checked === true;
    const checkLabel = checkedPinout ? "Pinout checked" : invalidPinout ? "Pinout check failed" : "Pinout check unavailable";
    tags.append(element("span", checkedPinout ? "badge badge-ok" : "badge badge-warn", checkLabel));
    if (proposal.lcd_address_adaptation) tags.append(element("span", "badge badge-warn", "Address adaptation"));
    else if (reduced) tags.append(element("span", "badge badge-warn", "Reduced scope"));
    else if (proposal.exact_match) tags.append(element("span", "badge", "Exact match"));
    if (!invalidPinout && mcpEnabled && proposal.mcp_manifest?.tools?.length && proposal.mcp_validation?.valid !== false) {
      tags.append(element("span", "badge", `${proposal.mcp_manifest.tools.length} agent tools`));
    }

    const summary = button("", () => {
      summary.focus({ preventScroll: true });
      toggleRow(row);
    }, "proposal-summary");
    summary.id = `${turn.id}-${listRank}-${encodeURIComponent(proposal.task_id)}`;
    summary.setAttribute("aria-expanded", "false");
    const title = element("span", "proposal-title", `${rank}. ${proposal.title}`);
    const chevron = element("span", "proposal-chevron", "⌄");
    chevron.setAttribute("aria-hidden", "true");
    summary.append(title, tags, chevron);

    const details = element("div", "proposal-detail stack-xs");
    details.id = `${summary.id}-details`;
    details.hidden = true;
    summary.setAttribute("aria-controls", details.id);
    item.append(summary, details);
    const row = { item, summary, details, proposal };
    for (const explanation of [proposal.summary, proposal.why_ranked].filter(Boolean)) {
      details.append(element("p", "muted", explanation));
    }
    const adaptation = proposal.lcd_address_adaptation;
    const projectAddress = adaptation && `0x${adaptation.project_address.toString(16).toUpperCase()}`;
    if (adaptation) {
      details.append(element("p", "muted", lcdAllocationText(adaptation)));
    }

    if (proposal.rubric) {
      const rubric = element("div", "rubric-pills");
      for (const [label, key, max] of [
        ["Goal fit", "goal_fit", 40], ["Safety", "safety_margin", 30],
        ["Parts", "part_efficiency", 15], ["Wiring", "wiring_simplicity", 15],
      ]) {
        if (proposal.rubric[key] != null) rubric.append(element("span", "rubric-chip", `${label} ${proposal.rubric[key]}/${max}`));
      }
      details.append(rubric);
    }

    const parts = element("div", "chip-row");
    for (const part of proposal.required_parts || []) parts.append(element("span", "pill", options.labelPart(part)));
    if (parts.childElementCount) details.append(parts);
    const devices = proposal.pinout_spec?.devices;
    if (Array.isArray(devices) && devices.length) {
      const bindings = element("ul", "guide-bullets");
      bindings.setAttribute("aria-label", "Assigned pins and bus addresses");
      for (const device of devices) {
        const wiring = Object.entries(device.pins || {}).map(([role, pin]) => `${role} BCM ${pin}`);
        if (device.i2c_bus != null && device.address != null) {
          wiring.push(`I²C${device.i2c_bus} · 0x${Number(device.address).toString(16).padStart(2, "0")}`);
        }
        if (device.shared_with === "console.lcd") wiring.push("Shared with the feedback LCD");
        bindings.append(element("li", "", [device.name, ...wiring].join(" · ")));
      }
      details.append(bindings);
    }
    if (proposal.requirement_checks?.length) {
      const checks = element("ul", "guide-bullets");
      checks.setAttribute("aria-label", "Hardware requirement checks");
      for (const check of proposal.requirement_checks) {
        const part = options.labelPart(check.device_type);
        const state = { covered: "Covered", changed: "Changed", unmet: "Unmet" }[check.status];
        checks.append(element("li", "", `${state} · ${check.count} × ${part}${check.detail ? ` · ${check.detail}` : ""}`));
      }
      details.append(checks);
    }
    if (proposal.verifier_receipt) {
      const text = proposal.verifier_receipt.native_model_check_matches
        ? "The Architect called the verifier for these exact device bindings. The server rechecked the final pinout."
        : "The server checked the final pinout. No matching Architect tool check was recorded for these bindings.";
      details.append(element("p", "muted", text));
    }
    if (invalidPinout) {
      details.append(element("p", "muted", "Run a pinout check before using this proposal."));
      return row;
    }
    const tools = renderAgentPreview(proposal, mcpEnabled, options.defaultToolArgs);
    if (tools) details.append(tools);

    const actions = element("div", "arena-controls");
    actions.append(
      button(adaptation ? `Use ${projectAddress} and simulate` : "Simulate this build", () => options.openProposal(proposal.task_id, {
        rubric: proposal.rubric,
        designEvidenceId: proposal.design_evidence_id,
        planSource: source,
        studioAllocated: proposal.proposal_origin === "studio_i2c_allocation",
        pinoutRevision: checkedPinout ? proposal.pinout_revision : null,
        mcpAllowed: mcpEnabled,
        openMcp: mcpEnabled && Boolean(tools) && proposal.mcp_validation?.valid !== false,
      }), "btn-primary"),
      button("Revise this proposal", () => {
        setSelection({ turn, proposal });
        composer.focus();
      }),
    );
    details.append(actions);
    return row;
  }

  function renderResults(turn, data) {
    const direct = data.feasible || [];
    const proposals = direct.length ? direct : (data.closest_safe_adaptations || []);
    const reduced = (!direct.length || data.feasibility === "partial_adaptation") && proposals.length > 0;
    const count = proposals.length;
    const countText = reduced ? `${count} reduced-scope ${count === 1 ? "option" : "options"}`
      : data.exact_match && count === 1 ? "1 exact match" : `${count} ranked ${count === 1 ? "proposal" : "proposals"}`;
    const list = element("ol", "proposal-list");
    list.setAttribute("role", "list");
    const backup = data.planner_fallback_used === true;
    const source = options.plannerSource(data.planner_backend, data.planner_model, backup);
    turn.reply.speakerLabel.textContent = source;
    const mcpEnabled = turn.request.include_mcp !== false && (data.mcp_enabled ?? turn.request.include_mcp);
    const rows = proposals.map((proposal, index) => renderRow(turn, proposal, index + 1, reduced, source, mcpEnabled));
    const recommendation = data.recommended_task_id
      ? rows.find(({ proposal }) => proposal.task_id === data.recommended_task_id && proposal.verifier_checked !== false) : null;
    const notice = renderNotice(data, rows.some(({ proposal }) => proposal.verifier_checked === true));
    turn.reply.body.textContent = count
      ? `${countText}. ${recommendation && data.assistant_reply ? data.assistant_reply : ""}`.trim()
      : data.assistant_reply || (consoleConflictGuidance(data.violations)
        ? "The proposed pinout conflicts with the Raspberry Pi feedback console."
        : "No verified direct build fits this request and kit inventory.");
    if (recommendation) {
      const link = element("a", "", `View recommendation: ${recommendation.proposal.title}`);
      link.href = `#${recommendation.summary.id}`;
      link.addEventListener("click", (event) => {
        event.preventDefault();
        if (expanded !== recommendation) toggleRow(recommendation);
        recommendation.summary.focus();
      });
      turn.output.append(link);
    }
    if (notice) turn.output.append(notice);
    if (rows.length) {
      list.append(...rows.map((row) => row.item));
      turn.output.append(list);
    } else {
      turn.output.append(
        element("p", "muted", "Adjust the parts selected for this project or switch to Manual wiring."),
        button("Switch to manual wiring", options.manual),
      );
    }
    for (const suggested of data.suggested_revisions || []) {
      turn.output.append(button(suggested.label, () => addTurn(suggested.prompt, { source: turn, includeMcp: mcpEnabled })));
    }
    const blocked = data.almost_feasible || [];
    if (blocked.length) {
      const missing = element("div", "stack-xs");
      missing.append(element("h4", "", "Options that need more parts"));
      for (const proposal of blocked) {
        const card = element("div", "blueprint-card blocked-card");
        const parts = proposal.missing_parts || [];
        card.append(
          element("strong", "", proposal.title),
          element("p", "muted", `Missing: ${parts.map(options.labelPart).join(", ")}`),
          button("Add Missing Parts & Re-Rank", () => {
            addTurn("Re-rank this build with the missing parts added.", {
              source: turn, includeMcp: turn.request.include_mcp, partsToAdd: parts,
            });
          }),
        );
        missing.append(card);
      }
      turn.output.append(missing);
    }
    if (data.planner_backend || data.verifier_calls) {
      const count = data.verifier_calls;
      const checks = count ? ` · ${count} wiring check${count === 1 ? "" : "s"}` : "";
      const native = data.native_verifier_calls;
      const requested = native > 0 && native <= count ? ` (${native} requested by the planner)` : "";
      const trace = element("details", "workflow-provenance");
      trace.append(
        element("summary", "", "How this reply was checked"),
        element("p", "muted", `${options.plannerLabel(data.planner_backend, data.planner_model, backup)}${checks}${requested}`),
      );
      if (typeof data.server_verifier_calls === "number") {
        trace.append(element("p", "muted", `${data.server_verifier_calls} final server recheck${data.server_verifier_calls === 1 ? "" : "s"}.`));
      }
      turn.output.append(trace);
    }
  }

  function announce(turn, text) {
    if (turn.reply.container.isConnected) status.textContent = `${turn.reply.speakerLabel.textContent}, turn ${turn.number}. ${text}`;
  }

  async function runTurn(turn) {
    if (turn.controller) return;
    const controller = new AbortController();
    turn.controller = controller;
    turn.failed = false;
    turn.reply.body.textContent = "Running AI planner and hardware verifier…";
    turn.output.replaceChildren();
    try {
      const data = await propose(turn.request, controller.signal);
      if (controller.signal.aborted) return;
      const brief = data.effective_brief;
      if (typeof brief === "string" && briefIsTooLong(brief)) {
        throw new Error("The System Architect returned a brief over the 8,000-character limit. Retry this turn.");
      }
      turn.effectiveBrief = typeof brief === "string" && brief ? brief : null;
      renderResults(turn, data);
      if (waitingForBrief === turn && turn.effectiveBrief) setComposerNotice();
      announce(turn, turn.reply.body.textContent);
      options.refreshVerifier();
    } catch (error) {
      if (controller.signal.aborted) return;
      turn.failed = true;
      const failureHeadline = error.headline || "AI planner unavailable";
      turn.reply.body.textContent = error.stale
        ? "This proposal is no longer available. Regenerate it from the brief to continue."
        : failureHeadline;
      const label = error.stale ? "Regenerate from brief" : "Retry";
      const exampleCaption = element("p", "muted", "This recorded test shows how two programs respond to two simulated tremors. Follow the belt to see when each program reverses.");
      exampleCaption.id = `${turn.id}-example`;
      const example = element("a", "btn-secondary", "View the recorded conveyor belt test");
      example.href = recordedExample;
      example.dataset.studioLink = "";
      example.setAttribute("aria-describedby", exampleCaption.id);
      const recovery = element("div", "arena-controls");
      recovery.append(
        button(label, () => {
          if (error.stale && turn.request.context) {
            const { turn_id, effective_brief } = turn.request.context;
            turn.request = { ...turn.request, context: { turn_id, effective_brief } };
          }
          runTurn(turn);
          turn.reply.body.focus({ preventScroll: true });
        }),
        example,
        button("Switch to manual wiring", options.manual),
      );
      turn.output.append(element("p", "muted", error.message), recovery, exampleCaption);
      const headline = error.stale ? turn.reply.body.textContent : `${failureHeadline}.`;
      announce(turn, `${headline} ${error.message}`);
    } finally {
      if (turn.controller === controller) turn.controller = null;
      if (waitingForBrief === turn) showBriefLimit(turn);
    }
  }

  function addTurn(prompt, { source, proposal, includeMcp, partsToAdd } = {}) {
    const brief = source ? readBrief(source) : "";
    if (briefIsTooLong(brief)) {
      showBriefLimit(source);
      status.textContent = composerNotice.textContent;
      composer.focus();
      return false;
    }
    if (partsToAdd?.length) options.addParts(partsToAdd);
    const lcdAddresses = options.selectedLcdAddresses();
    if (lcdAddresses === null) return false;
    options.beforeSend();
    for (const turn of clearedConversation?.turns || []) turn.controller?.abort();
    clearedConversation = null;
    setPreviousDraft();
    const number = turns.length + 1;
    const id = `planner-turn-${nextTurn++}`;
    const request = { prompt, available_parts: options.selectedParts(), include_mcp: includeMcp ?? mcp.checked };
    if (lcdAddresses) request.lcd_address_options = lcdAddresses;
    if (source) {
      request.context = { turn_id: source.id, effective_brief: brief };
      if (proposal?.task_id && proposal?.pinout_revision) {
        request.context.task_id = proposal.task_id;
        request.context.pinout_revision = proposal.pinout_revision;
      }
    }
    const entry = element("article", "conversation-turn");
    const user = message("You", "user", prompt);
    const reply = message("System Architect", "bot");
    reply.body.tabIndex = -1;
    const output = element("div", "proposal-output stack-xs");
    reply.container.append(output);
    entry.append(user.container, reply.container);
    const turn = { id, number, request, reply, output };
    turns.push(turn);
    transcript.append(entry);
    composerLabel.textContent = "Message the System Architect";
    composer.placeholder = "Describe a refinement, or choose a proposal above to revise it.";
    runTurn(turn);
    return true;
  }

  function send() {
    const prompt = composer.value.trim();
    if (!options.ready() || !prompt || prompt.length > composer.maxLength) return;
    const target = selection;
    const source = target?.turn || turns.at(-1);
    if (!addTurn(prompt, { source, proposal: target?.proposal })) return;
    composer.value = "";
    ideaDraft = null;
    sync();
    setSelection(null);
    setComposerNotice();
    composer.focus();
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    send();
  });

  function chooseIdea({ prompt, includeAssistant }) {
    const current = composer.value;
    if (current.trim() && current !== prompt && current !== ideaDraft) {
      setPreviousDraft(current);
    }
    options.openArchitect();
    if (includeAssistant && !mcp.checked) {
      mcp.checked = true;
      mcp.dispatchEvent(new Event("change", { bubbles: true }));
    }
    chooser.open = false;
    ideaDraft = prompt;
    fillComposer(prompt);
  }

  function renderIdeas(catalogPrompts = []) {
    const catalogIdeas = catalogPrompts.map((idea) => ({
      label: idea.display_title ?? idea.label,
      prompt: idea.draft ?? idea.prompt,
      includeAssistant: idea.include_assistant === true,
    }));
    const items = [...catalogIdeas, ...ASSISTANT_IDEAS].map((idea, index) => {
      const item = element("li");
      const select = button("", () => chooseIdea(idea));
      const name = element("span", "", idea.label);
      select.append(name);
      if (idea.includeAssistant) {
        name.id = `planner-idea-name-${index}`;
        const detail = element("span", "planner-idea-detail", "Includes assistant controls");
        detail.id = `planner-idea-detail-${index}`;
        select.setAttribute("aria-labelledby", name.id);
        select.setAttribute("aria-describedby", detail.id);
        select.append(detail);
      }
      item.append(select);
      return item;
    });
    starters.replaceChildren(...items);
    chooser.hidden = false;
  }

  composer.addEventListener("input", sync);
  composer.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.isComposing || !(event.ctrlKey || event.metaKey)) return;
    event.preventDefault();
    form.requestSubmit();
  });
  revision.querySelector("button").addEventListener("click", () => {
    setSelection(null);
    composer.focus();
  });
  reset.addEventListener("click", () => {
    if (reset.disabled) return;
    options.onClear?.();
    for (const turn of clearedConversation?.turns || []) turn.controller?.abort();
    const messages = document.createDocumentFragment();
    messages.append(...transcript.childNodes);
    clearedConversation = {
      turns: turns.splice(0),
      messages,
      expanded,
      selection,
      draft: composer.value,
      caret: composerCaret(),
      waitingForBrief,
    };
    expanded = null;
    setSelection(null);
    composer.value = "";
    ideaDraft = null;
    composerLabel.textContent = openingLabel;
    composer.placeholder = openingPlaceholder;
    setPreviousDraft();
    setComposerNotice();
    status.textContent = "Conversation cleared. Undo clear is available.";
    sync();
    composer.focus();
  });
  undo.addEventListener("click", () => {
    const saved = clearedConversation;
    if (!saved) return;
    const keepDraft = Boolean(composer.value);
    const draftConflict = keepDraft && composer.value !== saved.draft;
    const caret = keepDraft ? composerCaret() : saved.caret;
    clearedConversation = null;
    turns.push(...saved.turns);
    transcript.append(saved.messages);
    expanded = saved.expanded;
    if (!draftConflict && !selection) {
      setSelection(saved.selection);
      if (saved.waitingForBrief && !saved.waitingForBrief.effectiveBrief) showBriefLimit(saved.waitingForBrief);
    }
    if (!keepDraft) composer.value = saved.draft;
    const recoveredDraft = draftConflict ? saved.draft : "";
    setPreviousDraft(recoveredDraft);
    if (turns.length) {
      composerLabel.textContent = "Message the System Architect";
      composer.placeholder = "Describe a refinement, or choose a proposal above to revise it.";
    }
    status.textContent = recoveredDraft
      ? "Conversation restored. The previous draft is available below the composer."
      : "Conversation restored.";
    sync();
    composer.focus();
    composer.setSelectionRange(...caret);
  });
  sync();
  return { renderIdeas, sync };
}
