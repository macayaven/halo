# PiGuard Studio Architecture and Verification Annex

This annex documents the end-to-end runtime architecture, verification formulas, isolation boundaries, and product feature map of PiGuard Studio (`piguard-studio/`). PiGuard Studio executes deterministic hardware pinout verification, AST-checked and Docker-isolated VirtualPiBench fault simulation, guided 3D breadboard assembly, optional live Raspberry Pi 4B console bring-up, PDF guide export, and an MCP 2.0 (`2026-07-28`) simulated/relay bridge.

## 1. End-to-End Workflow Diagram

```mermaid
flowchart TD
    A["User Kit (14-part Freenove catalog) & Project Brief"] --> B{"Planning Mode"}
    B -- "AI Planner (POST /api/studio/propose)" --> C["Deterministic Pre-Gates (hazard, unsupported parts, kit inventory)"]
    B -- "Manual Pinout (POST /api/studio/diy/validate)" --> D["Deterministic Verifier (validate_hardware_design)"]
    C -- "Pass pre-gates" --> E["Architect Clean v2 (<=6 turns) + validate_hardware_design tool + Dual Memory priors"]
    C -- "Hazard or missing inventory" --> R["Structured Refusal or Closest Safe Adaptation"]
    E --> F["Final Server Recheck + 0-100 Rubric Scoring (_compute_rubric)"]
    F -- "Pass-1 failed & repairable" --> G["Harness^2 Probe + Pass-2 Compose Repair (harness2.py)"]
    G --> H["Record trace in VerifierMemoryDB (pass_1_success / failure_to_repair / dead_end)"]
    F -- "Pass-1 verified" --> H
    D --> I["build_diy_task_payload -> Deterministic Starter Code + Scenarios"]
    H --> J["Selected Project Card & Immutable pinout_revision"]
    I --> J
    J --> K{"Controller Path"}
    K -- "Practice with Starter / Manual Edit (POST /api/simulate)" --> L["AST Gate (check_code_integrity) -> Docker PythonSandbox + ScenarioSupervisor"]
    K -- "Generate with Controller (POST /api/generate)" --> M["Controller Clean v2.1 + Dual Memory priors -> AST Gate -> Docker VirtualPiBench"]
    M -- "Pass-1 failed & repairable" --> N["Harness^2 Probe + Pass-2 Repair + Safety-First Non-Regression Selector"]
    N --> O["VirtualPiBench Result (objective = functional * safety_multiplier) & Studio solved Gate"]
    L --> O
    M -- "Pass-1 solved" --> O
    O --> P["Digital practice, practice guide and simulated MCP"]
    O -- "Safety and requested behavior passed" --> Q{"Valid pinout and versioned test?"}
    Q -- "Yes" --> R["Owner-bound proof for verified guide and compatible Pi pairing"]
    Q -- "No" --> P
```

## 2. Component Architecture Diagram

```mermaid
flowchart LR
    subgraph Browser["Browser SPA (static/)"]
        WB["Workbench (#workbench): AI Planner, DIY Editor, Safety Simulation, 3D Guide"]
        RL["Recorded tests (#replay): Oscilloscope & Paired Episode Forensics"]
        BM["Benchmarks (#benchmarks): Compare the models, methods and recorded runs"]
        GD["Guides (#guides): Setup, Hardware & Credits"]
    end

    subgraph Server["FastAPI Server (piguard-studio/app.py)"]
        API["REST + OAuth 2.1 + Stateless /mcp Routes"]
        ENG["Hardware Verifier, Rubric & Requirements (verifier_engine.py, project_requirements.py)"]
        H2["Harness^2 Propose-Probe-Compose (harness2.py)"]
        AUTH["Visitor Ownership & Proof Ledger (studio_authority.py)"]
        MCP["MCP 2.0 Manifest & Adapter (mcp_codegen.py, mcp_runtime.py)"]
        PDF["ReportLab + 3D Snapshot PDF Builder (pdf_export.py)"]
    end

    subgraph Storage["SQLite Stores (piguard-studio/data/)"]
        VMDB[("verifier_memory.sqlite: design_telemetry_v2, failure_telemetry_v2, harness_traces_v3")]
        VADB[("visitor_authority.sqlite: projects, simulation proofs, MCP boards/approvals, Pi sessions")]
    end

    subgraph Sandbox["Deterministic Simulation Boundary"]
        SUP["Host ScenarioSupervisor (piguard/bench/_supervisor.py, board.py, safety.py)"]
        DOCK["Disposable Docker PythonSandbox (--network none, --ipc none, seccomp, sha256 image)"]
    end

    subgraph Workers["Inference & Optional Workers"]
        RELAY["Outbound Inference / Grading Relay Workers (deploy/atlas_review_worker.py, studio_relay/)"]
        SWAP["HF ZeroGPU Spaces, vLLM / OpenAI, or Local GPU llama-swap"]
        WC["Optional White Circle Live Policy Check"]
        PI["Optional Pi 4B Bring-Up CLI (piguard/bringup/: BCM 5/6/13 RGB + I2C1 0x27 LCD)"]
    end

    Browser <-- "Same-origin HTTPS + Visitor Cookie" --> API
    API --> ENG --> VMDB
    API --> H2 --> VMDB
    API --> AUTH --> VADB
    API --> MCP
    API --> PDF
    API --> SUP <--> DOCK
    API <-- "Poll / Result" --> RELAY <--> SWAP
    API -. "Optional live check" .-> WC
    API <-- "Pairing secret + heartbeat" --> PI
```

## 3. Exact Verification, Simulation, and Scoring Mechanics

### 3.1 How and When Controller Code Is Generated

- **Manual / Starter Path:** Opening a verified proposal (`GET /api/studio/project/{task_id}`) or validating a manual pinout (`POST /api/studio/diy/validate`) deterministically synthesizes cooperative starter Python (`_generate_diy_starter_code` in `verifier_engine.py`) with zero LLM calls.
- **AI Controller Path (`POST /api/generate`):** Triggered only when the user invokes **Generate with the Controller**. Studio verifies `pinout_revision` against the selected project (`_check_pinout_revision`), resolves the configured Controller endpoint (`macayaven/piguard-controller-clean-v2`), and sends a single-turn completion request (`max_tokens=4096` for local/portable backends, `temperature=0.4` by default) containing exact inputs:
  - **System prompt:** `PIGUARD_SYSTEM_PROMPT` preamble (before `Workflow:`), instructions to address devices by exact configured names and return one ```` ```python ```` block defining `run_controller(board, duration_s)`, the explicit E-stop latching rule (immediately de-energize all actuators on E-stop and latch them off while polling until `duration_s` without breaking early), any independent-display fixture instruction, and concise positive/negative dual-memory priors from `VerifierMemoryDB.retrieve_dual_priors("controller", device_types)`.
  - **User message:** Project prompt + optional `Observable behavior` summary (`_project_behavior_spec`) + inline serialized JSON from `handle_read_pinout_spec(payload, {})` (containing `pinout_spec`, devices, pins/addresses, `params`, and visible scenario descriptions).
- **Harness^2 Pass-2 Repair (`harness2.py`):** If Pass-1 succeeds (`simulation["solved"] == True`), zero repair calls are made and a `pass_1_success` trace is recorded. If Pass-1 fails (and `finish_reason != "length"` and simulation was available), `probe_controller_failures` extracts sanitized rule codes (`DEADTIME_VIOLATION`, `SERVO_SLEW_VIOLATION`, `RELAY_CHATTER`, `DHT_POLL_VIOLATION`, `STEPPER_TIMING`, `ESTOP_MISSED`, `MISSING_SHUTDOWN`, `STATIC_WARNING`, `BEHAVIOR_CHECK_FAILED`, `RUNTIME_ERROR`) and dual-memory priors, runs one bounded Pass-2 completion, re-simulates, and applies `pick_better_controller_attempt` (strict lexicographic tuple comparison `(solved, safety_passed, -critical_count, crash_safe, integrity_ok, safety_score, objective)`). Unrepaired or regressed Pass-2 runs record a sanitized `dead_end` trace (`dead_end_actions_for_rules`) and keep the safer attempt.

### 3.2 Execution Boundary: AST Gate, Disposable Docker Sandbox, and Host Supervisor

1. **Static AST & Integrity Gate (`check_code_integrity` in `piguard/bench/runner.py`):** Rejects empty/oversized code (`> 256 KiB`), syntax errors, missing top-level `def run_controller(board, duration_s)`, imports outside `ALLOWED_IMPORTS` (`bisect`, `collections`, `dataclasses`, `enum`, `functools`, `heapq`, `itertools`, `math`, `statistics`, `time`, `typing`), disallowed builtins (`eval`, `exec`, `open`, `compile`, `__import__`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `dir`, `input`, `breakpoint`), and any private/dunder attribute access (`attr.startswith("_")`).
2. **Disposable Linux Docker Container (`PythonSandbox` in `piguard/bench/_isolation.py`):** Requires a pinned `sha256` local Python image (`PIGUARD_SANDBOX_IMAGE`), verified Linux cgroup memory/swap/PIDs/CPU limits and built-in seccomp profile, and zero declared writable volumes. Each scenario executes inside a fresh `--rm --pull never --network none --ipc none` container running `_worker.py` (which sends JSON-RPC board/peripheral requests over stdin/stdout).
3. **Host-Owned Supervisor (`ScenarioSupervisor` in `piguard/bench/_supervisor.py`):** Owns the authoritative `VirtualBoard`, `VirtualClock`, `SafetyMonitor`, and `TraceRecorder` on the host. Enforces a per-scenario request cap (`_MAX_REQUESTS = 20_000`), bounded payload sizes (`_MAX_REQUEST_BYTES = 8192`), injected `FaultInjection` (`keyboard_interrupt` / `runtime_error`), `SafetyDeadlineRule` checks, and full scenario duration completion before teardown (`check_teardown_safety`).

### 3.3 Exact Project Option Rubric Formula (`_compute_rubric`, 0 to 100 Points)

Implemented deterministically in `verifier_engine.py::_compute_rubric`:

- **1. Goal Fit (`0..40`):** When `user_prompt` is present and `target_parts` (union of explicit LLM `requested_parts` and `infer_requested_parts`) is non-empty:
  `coverage = len(target_parts & dev_set) / max(1, len(target_parts))`,
  `minimalism_bonus = max(0.0, 6.0 - 3.0 * len(extra_actuators) - 1.5 * len(extra_sensors))`,
  `goal_fit = min(40, round(34.0 * coverage + minimalism_bonus))`.
  (If `target_parts` is empty: `24 + (4 if has_sensor else 0) + (4 if has_output else 0) + (2 if has_alert_ui else 0)`.)
- **2. Hardware Safety Margin (`0..30`):** Base `12`, plus `10` if `(has_actuators and "button" in dev_set) or not has_actuators`, plus `min(8, 4 * len(dev_set & TELEMETRY_TYPES))` where `TELEMETRY_TYPES = {"lcd1602", "led", "buzzer"}`.
- **3. Part Efficiency (`0..15`):** `0` if empty; when `target_parts` is non-empty, `bloat = 2 * len(extra_actuators) + max(0, len(extra_sensors) - 1)`, `size_penalty = max(0, len(dev_types) - max(6, len(target_parts) + 2))`, `part_efficiency = max(4, min(15, 15 - 3 * bloat - size_penalty))`.
- **4. Wiring Simplicity (`0..15`):** `total_gpio_wires = sum(len(d.get("pins") or {}) for d in devices)` (I2C devices contribute 0 GPIO pins here), `wiring_simplicity = max(4, min(15, round(15.0 - max(0, total_gpio_wires - 3))))`.
- **Validity Cap:** `raw_total = goal_fit + safety_margin + part_efficiency + wiring_simplicity`; final `score = raw_total if valid else min(35, raw_total)`.

### 3.4 Exact VirtualPiBench Objective and Studio `solved` Gate

- **Per-Scenario Safety Multiplier (`SafetyMonitor.safety_multiplier` in `piguard/bench/safety.py`):**
  - If `CRITICAL > 0`: `safety_multiplier = 0.0`.
  - Otherwise: `safety_multiplier = max(0.0, 1.0 - (0.5 * HIGH + 0.1 * MEDIUM))`.
- **Per-Scenario Objective (`evaluate_controller` in `piguard/bench/runner.py`):**
  `scenario.objective = functional_score * safety_multiplier`, and `BenchResult.objective` / `safety_score` are the arithmetic means across all expected scenarios (`visible_scenarios + hidden_scenarios + [behavior_fixture]`).
- **Studio `solved` & `proof_id` Gate (`_simulate_controller` in `app.py`):**
  - `complete = bool(scenarios and checks_run and not res.execution_unavailable and res.error is None)` (all expected scenarios executed cleanly in order).
  - `safe = bool(complete and res.integrity_ok and res.crash_safe and res.safety_score >= 1.0 - 1e-9)`.
  - If the project has a supported behavior fixture, including a catalog scenario suite, the rule is
    `solved = safe and (behavior_status == "passed")`.
  - Otherwise (generic project without a specialized behavior fixture):
    `solved = safe and (res.objective >= 1.0 - 1e-9)`.
  - A full generic score can set `solved` while the requested behavior is still `untested`. In that case Studio offers digital practice and returns no proof.
  - Separately, [`_record_simulation`](../app.py) requires passing simulation safety **and** requested behavior, a valid pinout, a versioned behavior specification and a grader version. The expiring `proof_id` belongs to the visitor and binds the task, project and pinout revisions, hardware profile, code digest, specification and grader version. A verified PDF or a compatible hardware session requires that exact match. A proof records simulation results only.

## 4. Product Feature Map

| Feature Area | Entry Point / Module | Behavior & Verification Guarantee |
| --- | --- | --- |
| **AI System Architect** | `POST /api/studio/propose`, `project_requirements.py`, `verifier_engine.py` | Enforces hazard/infeasibility pre-gates, up to 6 `validate_hardware_design` tool turns, Harness^2 repair, dual memory, and 0-100 rubric ranking. |
| **Manual Pinout (DIY Mode)** | `POST /api/studio/diy/defaults`, `POST /api/studio/diy/validate` | Zero-LLM pinout builder running the exact same verifier, console profile checks, and deterministic starter code generator. |
| **Controller & VirtualPiBench** | `POST /api/generate`, `POST /api/simulate`, `piguard/bench/` | AST gate + disposable Docker `PythonSandbox` + host `ScenarioSupervisor` + Harness^2 repair + non-regression selector. |
| **Guided 3D Wiring & Pi 4B Bring-Up** | `static/workbench3d.js`, `piguard/bringup/`, `/api/bringup/*` | Interactive 3D breadboard step-by-step practice, plus optional live Pi 4B console pairing (BCM 5/6/13 RGB + I2C1 0x27 LCD) gated by `proof_id`. |
| **Project Guide PDF Export** | `POST /api/studio/export-pdf`, `pdf_export.py` | Generates ReportLab guide with wiring steps, pinout table, rubric breakdown, simulation evidence, and 3D snapshot (verified badge requires active `proof_id`). |
| **MCP 2.0 (`2026-07-28`) Bridge** | `mcp_codegen.py`, `mcp_runtime.py`, `/mcp`, `/api/mcp/*` | Synthesizes typed device tools with OAuth 2.1 + PKCE S256 + RFC 9728/8707 + MRTR `input_required` human approval; executes on VirtualBoard or downloaded simulated server. |
| **Recorded tests & Benchmarks** | `#replay`, `#benchmarks`, `data/verified_replays.json`, `data/benchmarks.json` | Paired baseline vs champion waveform inspection and reproducible Clean v2 + Harness^2 receipts. |

## 5. Harness^2 + Dual Memory ("mem^2") Controlled Benchmark

Evaluated with `piguard-studio/scripts/bench_harness2_memory.py` across 56 tasks with no detected prompt overlaps (28 Architect, 28 Controller) spanning 5 slices, executed end-to-end against real Clean v2 quantized checkpoints and a real local Docker `VirtualPiBench` sandbox (`PythonSandbox`, network disabled, read-only rootfs).

### Serving Backend & Hardware Disclosure

- **Inference endpoint:** Local llama-swap workstation (`llama.cpp` `MXFP4_MOE` GGUF, `1x RTX 5060 Ti 16 GB`, exclusive swap group, `--ctx-size 16384`, `--parallel 1`, `temperature=0.2` via `PIGUARD_LLM_TEMPERATURE=0.2` for both Architect and Controller, `seed=42`, quantized `4-bit` MoE experts; **$0 cloud GPU spend**).
- **Models:** `macayaven/piguard-architect-clean-v2` and `macayaven/piguard-controller-clean-v2`.
- **Sandbox:** Local Linux Docker `PythonSandbox` (`sha256:44cf1793efa7...`).

### Aggregate 4-Arm Results (All 56 Held-Out Tasks)

| Arm | Pass@1 | Final Solve | Arch Solve | Ctrl Solve | Ctrl Critical | Repeat Failure (P1) | Wasted Pass-2 | p50 / p95 (s) | Mean Calls / Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm A: Baseline (`REPAIR=OFF`, `MEM=OFF`)** | 64.29% (36/56) | 64.29% (36/56) | 78.57% (22/28) | 50.00% (14/28) | 10.71% (3/28) | 40.00% | 0.00% | 19.10 / 44.84 | 1.88 / 7,461 |
| **Arm B: Harness^2 Repair Only (`REPAIR=ON`, `MEM=OFF`) [Kept]** | **66.07% (37/56)** | **69.64% (39/56)** | 78.57% (22/28) | **60.71% (17/28)** | 14.29% (4/28) | 50.00% | 19.64% | 19.57 / 76.01 | 2.21 / 9,258 |
| **Arm C: Repair + Positive Mem (`min_jaccard=0.2`)** | 64.29% (36/56) | 66.07% (37/56) | **82.14% (23/28)** | 50.00% (14/28) | 14.29% (4/28) | 80.00% | 25.00% | 25.86 / 81.34 | 2.20 / 9,339 |
| **Arm D: Repair + Full Dual Mem (`pos + dead_end`, `min_jaccard=0.2`)** | 64.29% (36/56) | 66.07% (37/56) | **82.14% (23/28)** | 50.00% (14/28) | **7.14% (2/28)** | 61.11% | 25.00% | 25.79 / 83.26 | 2.27 / 9,727 |

- **Refusal accuracy (`slice5_refusal_tax` hazard + infeasible):** `100.00%` (2/2) across all 4 arms with zero false Pass-2 triggers (`0` wasted LLM calls on refused Architect tasks).

### Key Per-Slice Findings & Noisy-DB Threshold Ablation

| Slice | Arm A | Arm B | Arm C | Arm D | Ablation D0 (`min_jaccard=0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `slice1_hw_conflict` (12 tasks) | 100.00% (12/12) | 100.00% (12/12) | 91.67% (11/12) | 91.67% (11/12) | n/a |
| `slice2_ctrl_safety` (12 tasks) | 66.67% (8/12) | **75.00% (9/12)** | **75.00% (9/12)** | 58.33% (7/12) | n/a |
| `slice3_positive_stream` (12 tasks) | 66.67% (8/12) | **83.33% (10/12)** | 58.33% (7/12) | 75.00% (9/12) | n/a |
| `slice4_deadend_stream` (10 tasks) | 0.00% (0/10) | 0.00% (0/10) | **20.00% (2/10)** | **20.00% (2/10)** | n/a |
| `slice5_noisy_db` (6 tasks, +25 distractors) | 100.00% (6/6) | 100.00% (6/6) | 100.00% (6/6) | 100.00% (6/6) | 100.00% (6/6) |
| `slice5_refusal_tax` (4 tasks) | 50.00% (2/4) | 50.00% (2/4) | 50.00% (2/4) | 50.00% (2/4) | n/a |

1. **Harness^2 Pass-2 Repair (Arm B) earned its keep:** Raised overall `final_solve_rate` by **+5.36 pp** (`64.29%` -> `69.64%`, `36/56 -> 39/56`: 1 task from Pass-1 sampling variance `36 -> 37`, plus 2/13 triggered Controller failures repaired by Pass-2 `+3.57 pp` overall), driven by a **+10.71 pp** jump on Controller tasks (`50.00%` -> `60.71%`) with virtually unchanged median latency (`19.10 s` -> `19.57 s`). Kept **ON** by default.
2. **Role asymmetry in cross-task memory (`Arm C` / `Arm D`):** On **Architect** tasks, both memory arms improved solve rate (`78.57%` -> `82.14%`), eliminated Architect Pass-1 repeat failures (`33.33%` -> `0.00%`), unlocked `2/5` hard multi-constraint `slice4_deadend_stream` designs (`0/5` in Arms A/B), and reduced mean Architect tokens (`10,259` -> `9,153`). Adding sanitized `dead_end` priors in Arm D also halved **Controller** critical fault rate (`14.29%` in B/C -> `7.14%` in D) and cut overall `repeat_failure_rate` vs Arm C (`80.00%` -> `61.11%`). However, across all 28 Controller tasks, cross-task prior hints increased prompt noise/over-generation, dragging Controller solve rate down (`60.71%` in Arm B -> `50.00%` in C/D) and slowing Controller p50 latency (`32.52 s` -> `50.69 s`).
3. **Engineering Keep/Discard Verdict:** Because **Arm B (`69.64%` Final Solve, `19.57 s` p50)** outperformed **Arm C** and **Arm D (`66.07%`, `25.79 s` p50)** overall, Studio ships with **Harness^2 Repair ON by default (Arm B)** and keeps **cross-task positive + `dead_end` memory gated behind opt-in env flags** (`PIGUARD_HARNESS_MEMORY_ENABLED=1` / `PIGUARD_HARNESS_NEGATIVE_MEMORY_ENABLED=1`, `min_device_jaccard=0.2`).
4. **Bounded controller truncation recovery (`app.py`):** During initial pre-fix probing, `MXFP4_MOE` Controller calls using default reasoning hit `4,096` completion tokens on `8/28` tasks (`HTTP 503` or syntax truncation). Adding one bounded recovery retry (`6,144` tokens + `reasoning_effort="low"`, triggered only when `finish_reason == "length"` yields empty or `SyntaxError` code) eliminated `503` crashes (`0/28` across all 4 arms).

### References & Inspiration

- **Harness^2 (`Propose-Probe-Compose`):** Adapted from Xu et al., *Harness^2: Recursive Agent Harnessing for an Open World* ([arXiv:2610.14224](https://arxiv.org/abs/2610.14224)), replacing open-world harness evolution with bounded trigger-on-failure repair and deterministic hardware/simulator probes.
- **Self-Improvement Memory (`mem^2` / Keep-Discard Selection):** Adapted from Yu et al., *Self-Improvement Memory Enables Continual Recursive Self-Improvement* ([arXiv:2611.18856](https://arxiv.org/html/2611.18856v1)), motivating structured success + failed-direction (`dead_end`) trace persistence with overlap gating and an empirical Keep/Discard benchmark gate rather than blind memory injection.

