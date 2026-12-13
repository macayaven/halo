---
title: PiGuard Studio
emoji: "\U0001F6E1"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

# PiGuard Studio (White Circle Halo Competition, `ft-gpt-oss`)

PiGuard Studio turns a project brief and a selected Raspberry Pi kit into a checked pinout. The System Architect proposes the design. The Controller writes Python for that pinout and VirtualPiBench exercises it under simulated faults. The Workbench also includes manual design, recorded controller replays, an MCP simulator, and a guided Pi bring-up console.

[Design system, entity model and user journeys](docs/design-system.md) · [System architecture, verification mechanics and Harness^2 benchmark annex](docs/architecture-annex.md)

Team lead: `@macayaven`

## Running Studio: Cloud vs. Self-Hosted

PiGuard Studio supports both a hosted cloud Space and a completely self-hosted local/workstation setup:

- **Cloud Studio (Hosted HF Space `macayaven/piguard-studio`)**: Runs the Studio Docker UI and API on CPU with a persistent Hugging Face Storage Bucket mounted at `/data` (`verifier_memory.sqlite` + visitor SQLite DB), dispatches generation to dedicated ZeroGPU specialist Spaces (`macayaven/piguard-architect-pro-review` and `macayaven/piguard-controller-pro-review`), executes sandboxed `VirtualPiBench` simulations over an outbound GCP Docker grading worker (`studio_relay.grade_worker`), and pairs physical Raspberry Pis over outbound HTTPS (`--connect <Space URL>`) without port forwarding.
- **Self-Hosted Studio (Local Machine or Private GPU Workstation)**: Run `uvicorn app:app --host 127.0.0.1 --port 7860` directly from `piguard-studio/`. Simulation runs in local Docker `PythonSandbox`, specialist inference routes to local `llama-swap` / `vLLM` (`ARCHITECT_LLAMACPP_URL` / `CONTROLLER_LLAMACPP_URL` or `ARCHITECT_VLLM_URL` / `CONTROLLER_VLLM_URL`) or external OpenAI-compatible endpoints (`ARCHITECT_OPENAI_URL` / `CONTROLLER_OPENAI_URL`), and Raspberry Pi companions connect over local HTTP or SSH tunneling (`ssh -N -L 17865:127.0.0.1:17865 <host>`).

See the subsections below for exact environment variables, worker flags, and bring-up commands.

## Self-Hosting & Local Dev

### Run PiGuard Studio Locally

```bash
cd piguard-studio
uvicorn app:app --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860` for the Workbench (`#workbench`, also the default), Recorded tests (`#replay`), Benchmarks (`#benchmarks`), or Guides (`#guides`), including Hardware (`#hardware`) and Credits (`#credits`). Legacy aliases still open their corresponding views: `#product` and `#build` open the Workbench, `#replays` opens Recorded tests, and `#research` opens Benchmarks.

On Workbench, **See the conveyor belt safety test** opens `#replay?task=blind_seismic_009&scenario=blind1_hidden_double_quake`. In the recorded simulation, Original GPT-OSS-20B reversed the belt too soon and PiGuard Controller waited before reversing. Use the signal and recorded-time controls to inspect the captured readings. A failed planning request offers **View the recorded conveyor belt test**, which opens the same replay and keeps the conversation and draft in Workbench.

Enter a brief or open **Browse project ideas** to fill in an editable draft. **Send** or Ctrl/Command+Enter submits the draft. If an idea replaces unsent text, use **Previous draft** to restore it before sending. Adjust **Parts for this project** separately from the optional setting under **Let an AI assistant use your finished project**. Ideas marked **Includes assistant controls** turn on that option. The assistant setting and **Project LCD address options** are available in **AI planner**.

In **Manual wiring**, start with an empty circuit or load **Greenhouse fan** or **Motion sensor station**. Open **Parts in this build** to toggle individual parts, **Select all parts**, or load the **Basic 4-part kit**. **Clear parts** empties the circuit and resets its title, pin assignments and wiring check. Use **Edit pin assignments** to set GPIO pins or I²C addresses. **Check wiring and simulate** checks the connections and runs starter Python without an AI model. The AI planner has its own parts selection. Switching modes, including through **Browse AI planner ideas**, keeps both drafts.

Workbench, Recorded tests, Benchmarks, Guides, Hardware & about and Credits use the same original Raspberry Pi and breadboard image, generated with ImageGen. The interactive wiring guide and setup reference share a Pi 4B model with mapped GPIO contacts. The setup reference also includes a labeled diagram for browsers without 3D rendering. [Header image](static/workbench-hero.webp)

### Connect the two specialists

| Workbench action | Checkpoint | Private inference settings |
| --- | --- | --- |
| Send a project brief in the Architect chat | `macayaven/piguard-architect-clean-v2` | `ARCHITECT_LLAMACPP_URL` for local serving or `ARCHITECT_VLLM_URL` and `ARCHITECT_VLLM_KEY` for vLLM |
| Open a verified proposal and select **Generate with the Controller** | `macayaven/piguard-controller-clean-v2` | `CONTROLLER_LLAMACPP_URL` for local serving or `CONTROLLER_VLLM_URL` and `CONTROLLER_VLLM_KEY` for vLLM |

For a single GPU, set both local URLs to the authenticated llama-swap gateway’s HTTPS `/v1` base. Supply `PIGUARD_LLAMACPP_KEY` to the Studio server at runtime. Register the two checkpoint IDs in one swap group. The Architect can finish its verifier turns with one model loaded. Opening a verified proposal loads its editable starter code. **Generate with the Controller** uses the proposal’s devices and pin assignments to write and test Python. Studio carries the pinout revision into simulation, wiring, MCP and PDF export.

The local workstation review workers use a 16,384-token context. If the local Architect reaches its 4,096-token output limit, Studio discards the incomplete reply. It can retry once from the last verified turn at low reasoning effort, with up to 6,144 output tokens.

The local route identifies its weights as quantized. The Research tables report the original evaluation runs. To check a serving build, run `python -m deploy.verify_specialists --studio-url http://127.0.0.1:7860`. It checks model identity and an actual Architect tool call, then exercises the Controller’s generated Python under quiet, motion and shutdown conditions. Studio also supports private Baseten prediction URLs. [Private Baseten deployment guide](deploy/baseten/README.md)

### Switch inference hosts or add a backup

The browser and Pi companion talk to Studio. Each model can run on a different host. To use a Colab runtime or another OpenAI-compatible server, configure the Studio process with the role’s endpoint, credential and served model ID. Restart Studio after changing its process environment. The Architect endpoint must accept chat completions with native tool calls. The Controller endpoint must return a chat completion containing Python.

| Route | Endpoint | Server-side credential | Served model ID |
| --- | --- | --- | --- |
| Architect primary | `ARCHITECT_OPENAI_URL` | `ARCHITECT_OPENAI_KEY` | `ARCHITECT_OPENAI_MODEL_ID` |
| Controller primary | `CONTROLLER_OPENAI_URL` | `CONTROLLER_OPENAI_KEY` | `CONTROLLER_OPENAI_MODEL_ID` |
| Optional Architect backup | `ARCHITECT_FALLBACK_OPENAI_URL` | `ARCHITECT_FALLBACK_OPENAI_KEY` | `ARCHITECT_FALLBACK_OPENAI_MODEL_ID` |
| Optional Controller backup | `CONTROLLER_FALLBACK_OPENAI_URL` | `CONTROLLER_FALLBACK_OPENAI_KEY` | `CONTROLLER_FALLBACK_OPENAI_MODEL_ID` |

Use the authenticated HTTPS address reachable from the Studio server. A base such as `https://inference.example.invalid/v1` or the full chat-completions path works. Loopback HTTP is supported for a local process. Set the ID to the value the endpoint actually reports. Use the two checkpoint IDs in the table above when serving the competition fine-tunes. On Colab the runtime must be running and reachable for it to answer.

Configure a backup only for a role you want to fail over. It can serve the same weights or a general model. For example, an Architect on Colab can use a second planner when its session stops, while the Controller continues on the local gateway. Studio can try the backup once after a connection failure or a retryable provider response. Authentication errors, incomplete or malformed generations, pinout failures and safety refusals keep their own outcomes. The conversation and simulation identify which model answered. The checkpoint qualification command requires both primary endpoints to return the named specialists.

The Architect results at `#benchmarks/benchmark-architect` cover 120 tasks across three decoding seeds. These suites were held out of training and used to select checkpoints. **Benchmarks → Compare both steps** separates the effect of changing the model pair from the effect of revising the stop instruction. The recorded cloud check names the models but does not establish their serving precision. Wiring checks in the current Workbench also enforce the Pi 4B feedback console's reserved GPIOs and LCD address. Physical measurements for the featured build are tracked separately below.

### Rehearse the filmed Freenove shuttle offline

The six-part workstation gate and the Pi 4B shuttle are different projects. The gate passed two generic checks. Its requested behavior remained untested. The shuttle is a catalog project with its own tests. The filmed kit changes the shuttle's physical placement and RGB polarity. It leaves specialist weights and logical pin assignment alone.

With Python dependencies installed and a local Docker socket at `/var/run/docker.sock`, set `PIGUARD_SANDBOX_IMAGE` to an approved local Python image ID. From `piguard-studio/`, run the following command for a loopback-only rehearsal. It starts with fresh local state by default and does not forward cloud credentials.

```sh
sh scripts/freenove-local.sh
```

Open [the first placement](http://127.0.0.1:17867/?assembly=1) or [the LCD](http://127.0.0.1:17867/?assembly=50). The links run the starter simulation and select a view. They submit no wiring observations. **Assembly** shows one placement at a time and **Full bench** shows the accumulated layout. The 53 steps in revision `FNK0025-830-r2` cover the common-anode RGB package, L293D, jumpers and four final LCD leads. This is a power-off placement reference. The model cannot check bus voltage, motor current or the actual stop input.

The kit option is `PIGUARD_KIT=fnk0025` on both Studio and a matching companion. A mismatched profile is rejected. To check the companion locally without a Pi, run the command below. To make a clean companion archive, use `python3 scripts/package-freenove.py` followed by a new output path ending in `.tgz`.

```sh
PIGUARD_KIT=fnk0025 python3 -m piguard.bringup.cli --task-id test_ht1_002_pi4_v1 --dry-run
```

The filmed wiring session finished with drive power disconnected. A separate attended test used a local adapter around `DriveSupervisor`. Forward motion ended on a low range reading. Reverse and a stop-button press during motion remain unverified. The exported MCP worker controls a virtual board. A separate process sent captions to the LCD.

### Rehearse or build the featured Pi 4B shuttle

The following instructions describe the default fixture with `PIGUARD_KIT` unset.

In Studio’s **Guides**, open the Raspberry Pi 4B display and status light setup (`#guides/guides-console-setup`) and expand **3. Project breadboard** to select **Open the Pi 4B shuttle**. The Pi 4B build is `test_ht1_002_pi4_v1`. Its console uses a common-cathode RGB LED on BCM 5/6/13 and an LCD1602 on I²C1 at 0x27. The project reuses that display. The project beacon is on BCM 27.

```bash
python3 -m piguard.bringup.cli --task-id test_ht1_002_pi4_v1 --dry-run
```

For attended wiring, use the same Studio revision on a Raspberry Pi 4 Model B with I²C1 enabled, `pinctrl`, `gpiozero`, `lgpio` and `smbus2`. Follow the guide’s pin table. Disconnect motor power during wiring, pull L293D enable low at boot, and use a motor-rated supply with a common ground. Protect the HC-SR04 echo and keep the I²C pull-ups at Pi-safe levels. The stop button takes BCM 23 high at 3.3 V when pressed.

Run the companion in the Pi terminal. It asks for a visual check of the unpowered bridge, a stop-button press and release, a sonar reading, a beacon blink and a code from the shared LCD. It releases the GPIO and display when the checks finish.

```bash
python3 -m piguard.bringup.cli --task-id test_ht1_002_pi4_v1
python3 -m piguard.bringup.shuttle_runner --hardware
```

The local runner starts disarmed. Secure the drive, keep a motor-power cutoff within reach and type `arm` when ready. `disarm` latches the drive off and `quit` exits. A stop-button press, stale sonar or expired paired connection requires deliberate re-arming.

For a paired run, choose **Live Raspberry Pi** in Guided wiring and use its two commands in order. The Pi must reach the same Studio instance. Use its HTTPS address, or forward the preview port from the Pi with an SSH tunnel, for example `ssh -N -L 17865:127.0.0.1:17865 <studio-host>`. With that tunnel running, both commands can use `http://127.0.0.1:17865`.

Both commands prompt for the Studio pairing credential. Copy it separately from the pairing panel. An unattended companion can read it from `PIGUARD_PAIRING_SECRET`. At a private Hugging Face Space, supply an authorized `HF_TOKEN` to the companion process as well. The companion sends the Hugging Face access token to the Space gateway and the separate pairing credential to Studio. Clients upgrading from bare session handles must send `X-PiGuard-Pairing-Secret` on session reads and heartbeats. Rewind and revocation use the owning Studio browser session. Pair within 10 minutes, then keep the device heartbeat active. Sessions expire after two hours idle or at four hours total.

**Bench qualification is pending.** The 45 ms reversal deadtime, 50 ms stop target and behavior on process or power loss require measurements on a secured drive. The downloaded `run_controller.py` and MCP worker run the simulator. The attended physical controller is `piguard.bringup.shuttle_runner`.

### Private Space review with a workstation GPU

The Docker Space serves Studio on CPU (`sdk: docker`). An optional outbound worker (`deploy/atlas_review_worker.py`) on a local llama-swap workstation (RTX 5060 Ti 16 GB running `llama-swap`) polls Studio over HTTPS and serves quantized GGUF builds of both Clean v2 specialists (`macayaven/piguard-architect-clean-v2` and `macayaven/piguard-controller-clean-v2`), keeping workstation credentials on the workstation. Per-role OpenAI-compatible override endpoints (`ARCHITECT_OPENAI_URL` / `CONTROLLER_OPENAI_URL` and optional backups) work as hot backups alongside the worker relay.

Example `llama-swap` swap-group layout for single-GPU serving:

```yaml
groups:
  piguard-studio:
    swap: true
    exclusive: true
    members:
      - macayaven/piguard-architect-clean-v2
      - macayaven/piguard-controller-clean-v2
```

When an Architect proposal or Controller generation fails deterministic verification or fault simulation, Studio triggers a bounded Harness^2 Propose-Probe-Compose repair pass (`harness2.py`) using only sanitized failure diagnostics (`Arm B`, kept ON by default at `69.64%` Final Solve vs `64.29%` baseline on 56 held-out tasks). Relevance-gated cross-task `VerifierMemoryDB` traces (`harness_traces_v3`, including sanitized `dead_end` avoidance priors) are opt-in via `PIGUARD_HARNESS_MEMORY_ENABLED=1` and `PIGUARD_HARNESS_NEGATIVE_MEMORY_ENABLED=1` (`PIGUARD_HARNESS_MIN_JACCARD=0.2`). Disable repair explicitly with `PIGUARD_HARNESS_REPAIR_DISABLED=1`. Design inspired by *Harness^2: Recursive Agent Harnessing for an Open World* (Xu et al., [arXiv:2610.14224](https://arxiv.org/abs/2610.14224)) and *Self-Improvement Memory Enables Continual Recursive Self-Improvement* (Yu et al., [arXiv:2611.18856](https://arxiv.org/html/2611.18856v1)).

The private deployment sets `ARCHITECT_LLAMACPP_URL` and `CONTROLLER_LLAMACPP_URL` to `http://127.0.0.1:7860/internal/inference/v1`. Their model IDs are the two checkpoint IDs above. The llama.cpp route labels the served weights as quantized. `PIGUARD_LLAMACPP_KEY` and `PIGUARD_RELAY_STUDIO_KEY` share a Studio-only secret. The worker authenticates with a separate `PIGUARD_RELAY_WORKER_KEY` and a Hugging Face credential scoped to the Space. Keep one Uvicorn process per Space. Each request expires, and pending prompts live only in process memory. [Workstation worker](deploy/atlas_review_worker.py) · [User service](deploy/piguard-space-review-worker.service)

### Tests & Benchmark Reproduction

From the PiGuard Studio directory, set up a Python 3.12 environment and install the browser test dependencies. On Linux, add `--with-deps` to the Chromium installation command if system libraries are missing. [Loopback browser fixture](tests/conftest.py)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest httpx playwright
python -m playwright install --only-shell chromium
```

The demo, maker, design system and simulation trace browser tests run against local Studio without provider credentials, a GPU or a physical Pi. With no simulator image configured, the maker journey verifies wiring practice and the practice PDF after Studio reports that simulation is unavailable. The simulation trace suite uses response fixtures for browser states that require a completed simulation.

```bash
python -m pytest -q tests/test_demo_journey_contract.py \
  tests/test_maker_journey_contract.py tests/test_design_system_contract.py \
  tests/test_simulation_traces_browser.py
```

With local Docker and `PIGUARD_SANDBOX_IMAGE` set to an approved local Python image ID, the maker and simulation trace suites also run their real-simulator cases. The following wider suites also exercise real simulator results.

```bash
python -m pytest -q tests/test_app.py tests/test_workbench_browser.py \
  tests/test_replay_browser.py tests/test_preset_and_pdf_browser.py tests/test_render_loading_browser.py
```

To reuse a compatible Chromium binary, set `PIGUARD_TEST_CHROMIUM` to its executable path before running pytest. The PDF content tests use Poppler's `pdftotext` executable and skip when it is unavailable. Set `PIGUARD_TEST_3D_CHROMIUM` to a local Chromium executable with working WebGL to run the accelerated canvas and illustrated PDF tests. These cases use ANGLE Metal on macOS and the browser's default GPU backend elsewhere.

The standalone Studio checkout serves the interface and includes the simulator. To reproduce the published Clean v2 Blind 4049 evaluation, run the command below from a PiGuard training checkout that contains `piguard/cli/repro_eval.py` and its model dependencies (vLLM, Halo parsers, and evaluation dataset `macayaven/piguard-clean-v2-eval`):

```bash
# Clean v2.1 Champion (Blind 4049)
python3 -m piguard.cli.repro_eval --model macayaven/piguard-controller-clean-v2 --revision 41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7 --benchmark blind --generator-seed 4049 --seeds 42,43,44 --out-dir /tmp/piguard_eval_clean_v2

# Stock 20B Baseline (Blind 4049)
python3 -m piguard.cli.repro_eval --model unsloth/gpt-oss-20b-BF16 --revision 5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e --benchmark blind --generator-seed 4049 --seeds 42,43,44 --out-dir /tmp/piguard_eval_stock
```


### Physical Raspberry Pi vs. Simulator & MCP Tools

- **Program execution vs. physical wiring:** Downloaded `run_controller.py` targets `VirtualPiBench` simulation. Arbitrary generated builds receive physical GPIO pin and I²C probing via `python3 -m piguard.bringup.cli --connect <URL> --session <id>` with no automated controller handoff. Only the featured Pi 4B shuttle (`test_ht1_002_pi4_v1`) pairs 5-step unpowered wiring checks with the separate attended `python3 -m piguard.bringup.shuttle_runner --hardware` controller (bench qualification pending).
- **MCP server setup & available actions:** Both Studio `POST /mcp` and the exported `<task_id>_piguard_mcp_server.py` run strictly on simulated devices (`SafePiHardwareAdapter(dry_run=True)`, physical relay disabled by default). Agents connect via local STDIO (`python3 <task_id>_piguard_mcp_server.py --transport stdio --dry-run`), self-hosted Streamable HTTP (`--transport http`), or Studio OAuth 2.1 + PKCE S256 (`POST /mcp?board_handle=<handle>`), calling up to 22 dynamically pinout-bound tools across system/safety (`get_board_status`, `get_safety_state`, `emergency_stop`, `reset_estop`), actuators/outputs (`move_servo`, `drive_motor`, `step_motor`, `set_relay`, `lcd_print`, `set_status_led`, `beep`), read-only sensors (`read_distance_cm`, `read_motion`, `read_climate`, `read_tilt_imu`, `read_rfid_badge`, `read_analog`, `read_estop_button`), and composites (`set_mood`, `scan_brightest_direction`, `radar_sweep`, `trigger_security_alert`), while raw GPIO, I²C, and shell primitives are forbidden.


### Hosted Studio ownership and MCP

Set `PIGUARD_PUBLIC_ORIGIN` to the direct, canonical HTTPS Studio origin. Studio derives the OAuth issuer, resource audience, approval links and metadata from this setting. `PIGUARD_TRUSTED_BROWSER_ORIGINS` optionally lists additional exact HTTPS origins separated by commas. Forwarded host and scheme headers carry no authority for these checks.

Set `PIGUARD_VISITOR_DB_PATH` to a persistent SQLite path, separately from `PIGUARD_VERIFIER_DB_PATH`. Use a mounted persistent volume on a hosted container if you need visitors to resume after a container restart. The visitor browser cookie owns private projects, simulation receipts, MCP board approvals and Pi sessions. Projects and passing simulation receipts are retained for 30 and seven days, respectively. Built-ins and archived pinouts can open in digital practice. Legacy private project handles without an owner must be recreated. The browser may have separate visitor sessions in a third-party iframe and when visiting Studio directly.

The Workbench's agent preview uses a simulated board. It exchanges an owner-authorized code with PKCE S256 for a scoped MCP bearer token. An agent's read token covers reads. For state changes, the Studio owner reviews the exact normalized arguments and records a decision. A matching approval can run once within two minutes. Emergency stop remains immediate for clients granted the stop scope. The downloadable Python worker is a separate simulator. For an external OAuth client, set `PIGUARD_MCP_OAUTH_CLIENTS` to a JSON object mapping client IDs to lists of exact callback URLs and include the selected board handle in the authorization request. A private Space CLI client may send its ingress bearer as `Authorization` and the application bearer as `X-PiGuard-MCP-Authorization`. Keep the physical relay disabled unless it has been qualified separately.

The verified PDF and live hardware pairing require a matching server receipt for passing safety and requested behavior, a valid pinout and a versioned test. A generic simulation can report `solved` while the requested behavior is untested. Such a result provides no hardware proof. Practice PDF and simulated wiring remain available whenever the project is open.


### Independent grading for a hosted Studio

A hosted Studio with no approved local Docker boundary can use the outbound grading worker. Set `PIGUARD_GRADING_WORKER_SECRET` on Studio and on the authorized worker. Use a dedicated credential distinct from the inference-worker key. Leave it unset for local Docker grading. An enabled hosted deployment reports simulation unavailable if the grading worker is absent or its lease expires.

Use the same candidate checkout on the worker host. Set `PIGUARD_SANDBOX_IMAGE` to an approved local image ID and run `python -m studio_relay.grade_worker --studio <canonical Space origin>`. For private Hugging Face ingress, supply a short-lived Space read ticket in `PIGUARD_SPACE_READ_TOKEN`. The worker passes that ticket to the gateway and authenticates separately to Studio. Each job contains only controller source and its Studio-selected VirtualPiBench scenarios. The worker grades inside the existing disposable sandbox and Studio checks complete scenario and expectation coverage before generating a proof.
