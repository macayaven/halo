import { connectMcpPreview, decideMcpPreview } from "./mcp-owner.js";

const FRIENDLY_NAMES = {
  read_climate: "Read temperature and humidity",
  move_servo: "Adjust vent angle",
};

function node(tag, label, className) {
  const item = document.createElement(tag);
  if (label) item.textContent = label;
  if (className) item.className = className;
  return item;
}

async function post(url, payload, headers = {}) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(payload),
  });
  const result = await response.json();
  if (!response.ok) {
    throw new Error(typeof result.detail === "string" ? result.detail : `Simulator returned HTTP ${response.status}.`);
  }
  return result;
}

function exampleArgs(tool, defaults) {
  const sample = {};
  const required = new Set(tool.inputSchema?.required || []);
  for (const [name, property] of Object.entries(tool.inputSchema?.properties || {})) {
    const example = property.default ?? defaults?.[name];
    if (example == null && !required.has(name)) continue;
    if (property.enum) {
      sample[name] = property.enum.includes(example) ? example : property.enum[0];
    } else if (property.type === "number" || property.type === "integer") {
      const min = property.minimum ?? -Infinity;
      const max = property.maximum ?? Infinity;
      sample[name] = Math.min(max, Math.max(min, example ?? 0));
    } else {
      sample[name] = example ?? "";
    }
  }
  return sample;
}

function schemaLimits(tool) {
  const items = Object.entries(tool.inputSchema?.properties || {}).flatMap(([name, rule]) => {
    if (rule.minimum != null && rule.maximum != null) return [`${name}: ${rule.minimum}–${rule.maximum}`];
    if (rule.minimum != null) return [`${name}: min ${rule.minimum}`];
    if (rule.maximum != null) return [`${name}: max ${rule.maximum}`];
    if (rule.enum?.length) return [`${name}: ${rule.enum.join(", ")}`];
    return [];
  });
  if (tool.security?.rate_limit_per_min > 0) items.push(`${tool.security.rate_limit_per_min} calls/minute`);
  if (tool.security?.safety_envelope) items.push(tool.security.safety_envelope);
  return items.join(" · ");
}

export function renderAgentPreview(proposal, showCount, defaultToolArgs) {
  const manifest = proposal.mcp_manifest;
  const tools = manifest?.tools || [];
  if (!tools.length) return null;
  const section = node("details", "", "proposal-agent-tools");
  if (proposal.mcp_validation?.valid === false) {
    section.append(node("summary", "Agent tool availability"));
    section.append(node("p", "The Model Context Protocol (MCP) manifest did not pass validation.", "muted"));
    const reasons = node("ul", "", "guide-bullets");
    for (const { message } of proposal.mcp_validation.violations || []) reasons.append(node("li", message));
    if (reasons.childElementCount) section.append(reasons);
    return section;
  }
  section.append(
    node("summary", showCount ? `View agent tools (${tools.length})` : "View agent tools"),
    node("p", "These Model Context Protocol (MCP) tools let an AI assistant read or control this build in the simulator.", "muted"),
  );
  const wrapped = node("div", "", "stack-xs");
  const toolSelect = node("select", "", "text-input");
  for (const tool of tools) toolSelect.add(new Option(FRIENDLY_NAMES[tool.name] || tool.title || tool.name, tool.name));
  const suggested = tools.findIndex(({ name }) => name === "read_climate");
  if (suggested >= 0) toolSelect.selectedIndex = suggested;
  const toolLabel = node("label", "Agent tool", "stack-xs field-label");
  toolLabel.append(toolSelect);
  const permission = node("p", "", "muted");
  const description = node("p", "", "muted");
  const limits = node("p", "", "muted");
  const args = node("textarea", "", "text-input proposal-tool-args");
  args.rows = 3;
  const argsLabel = node("label", "Simulator arguments (JSON)", "stack-xs field-label");
  argsLabel.append(args);
  const run = node("button", "Run in simulator", "btn-secondary");
  const approve = node("button", "Approve simulated call", "btn-secondary");
  run.type = approve.type = "button";
  approve.hidden = true;
  const status = node("p", "", "muted");
  status.setAttribute("role", "status");
  const result = node("pre", "", "proposal-tool-result");
  result.hidden = true;
  const controls = node("div", "", "arena-controls");
  controls.append(run, approve);
  wrapped.append(toolLabel, description, permission, limits, argsLabel, controls, status, result);
  section.append(wrapped);

  let challenge = null;
  const tokens = new Map();
  let boardHandle = null;

  function updateTool() {
    const tool = tools[toolSelect.selectedIndex];
    description.textContent = tool.description || "";
    const scope = tool.security?.required_scope ?? "piguard:read";
    const approval = tool.security?.mrtr_approval_required ? "Approval required" : "No approval required";
    const type = tool.annotations?.readOnlyHint ? "Read only" : "Changes simulated state";
    permission.textContent = `${tool.name} · ${type} · ${scope} · ${approval}`;
    limits.textContent = schemaLimits(tool);
    args.value = JSON.stringify(exampleArgs(tool, defaultToolArgs[tool.name]), null, 2);
    argsLabel.hidden = !Object.keys(tool.inputSchema?.properties || {}).length;
    challenge = null;
    approve.hidden = result.hidden = true;
    status.textContent = "";
  }

  async function simulate(previous = null) {
    const tool = tools[toolSelect.selectedIndex];
    const scope = tool.security?.required_scope || "piguard:read";
    let toolArgs;
    try {
      toolArgs = previous ? previous.args : JSON.parse(args.value);
      if (!toolArgs || Array.isArray(toolArgs) || typeof toolArgs !== "object") throw new Error();
    } catch {
      status.textContent = "Enter simulator arguments as a JSON object.";
      return;
    }
    run.disabled = approve.disabled = toolSelect.disabled = args.disabled = true;
    approve.hidden = result.hidden = true;
    challenge = null;
    status.textContent = "Running on simulated hardware…";
    try {
      if (!boardHandle) {
        const revision = proposal.verifier_checked === true ? proposal.pinout_revision : null;
        const board = await post("/api/mcp/board", {
          task_id: proposal.task_id, mode: "virtual", require_mrtr_approval: true,
          pinout_revision: revision || undefined,
        });
        if (!board.board_handle) throw new Error("VirtualBoard returned no session.");
        if (revision && board.pinout_revision !== revision) throw new Error("The pinout revision changed. Regenerate the proposal.");
        boardHandle = board.board_handle;
      }
      let grant = tokens.get(scope);
      if (!grant || grant.expiresAt <= Date.now() + 2000) {
        grant = await connectMcpPreview(boardHandle, [scope], 180);
        tokens.set(scope, grant);
      }
      const params = { name: tool.name, arguments: toolArgs };
      if (previous) {
        await decideMcpPreview(boardHandle, previous.id, true);
        params.inputResponses = { challenge_id: previous.id };
      }
      const data = await post(`/mcp?board_handle=${encodeURIComponent(boardHandle)}`, {
        jsonrpc: "2.0", id: `preview-${Date.now()}`, method: "tools/call", params,
      }, {
        Authorization: `Bearer ${grant.token}`,
        "MCP-Protocol-Version": manifest.protocol_version || "2026-07-28",
        "Mcp-Method": "tools/call",
        "Mcp-Name": tool.name,
      });
      const simulation = data.result;
      const response = simulation?.structuredContent?.result ?? simulation?.content ?? data.error;
      result.hidden = response == null;
      result.textContent = response == null ? "" : JSON.stringify(response, null, 2);
      if (simulation?.resultType === "input_required" && simulation.inputRequest?.challenge_id) {
        challenge = { id: simulation.inputRequest.challenge_id, args: toolArgs };
        approve.hidden = false;
        status.textContent = simulation.inputRequest.message || "Approval required for this simulated call.";
      } else {
        status.textContent = data.error || simulation?.isError ? "Simulated call failed." : "Simulated call complete.";
      }
    } catch (error) {
      boardHandle = null;
      tokens.clear();
      status.textContent = `Simulation unavailable. ${error.message}`;
    } finally {
      run.disabled = approve.disabled = toolSelect.disabled = args.disabled = false;
    }
  }

  toolSelect.addEventListener("change", updateTool);
  args.addEventListener("input", () => {
    challenge = null;
    approve.hidden = true;
  });
  run.addEventListener("click", () => simulate());
  approve.addEventListener("click", () => { if (challenge) simulate(challenge); });
  updateTool();

  const task = proposal.task_id;
  const filename = `${task}_piguard_mcp_server.py`;
  const link = node("a", "Download MCP server");
  const revision = proposal.verifier_checked === true ? proposal.pinout_revision : null;
  const query = revision ? `?pinout_revision=${encodeURIComponent(revision)}` : "";
  link.href = `/api/mcp/server-code/${encodeURIComponent(task)}${query}`;
  const config = node("details");
  config.append(node("summary", "Client configuration (simulator)"));
  config.append(
    node("pre", JSON.stringify({
      mcpServers: {
        [`piguard-${task}`]: {
          command: "python3", args: [filename, "--transport", "stdio", "--dry-run"],
        },
      },
    }, null, 2), "proposal-tool-result"),
  );
  section.append(link, config);
  return section;
}
