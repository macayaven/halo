# What PiGuard Studio verified in the demo

The video contains two projects and three kinds of evidence. A simulated fault, a wiring observation and a physical motor command answer different questions.

| Project and setting | What happened | What remains open |
| --- | --- | --- |
| Recorded conveyor test | The replay shows a controller violating the motor changeover rule during a second tremor. | This is an archived simulation. The chart shows no physical motor measurements. |
| Generated workstation gate | The Architect proposed six parts. Studio scored the design 96/100. The Controller's Python passed two generic safety scenarios. | Studio reported **Requested behavior · Untested**. The project had no fixture for the full gate sequence. |
| Assistant controls | Studio requested approval for a simulated servo move. Codex also called the shuttle's virtual tools over MCP. The virtual board latched its stop and refused a retry. | The MCP tools acted on a simulator. A separate process wrote captions to the physical LCD. |
| Pi 4B shuttle, catalog simulation | The shuttle passed obstacle reversal and emergency stop, sensor dropout and recovery, and repeated obstacles and shutdown. | These three simulated scenarios establish behavior for this catalog build only. |
| Pi 4B shuttle, physical assembly | The local Freenove guide had 53 placements. Studio recorded five wiring checks with the motor supply disconnected, including operator observations. | The observations do not measure available motor current, bus voltage, stopping time or obstruction clearance. |
| Pi 4B shuttle, attended motor test | A local test commanded forward motion for 1.20 seconds. A near reading cut drive. The display changed from `FWD` to `MOTOR OFF` and then `DISARMED`. | Reverse never started. A separate button check registered press and release with motor output disabled. A moving button stop remains unverified. |

## Where to look in the film

Timestamps below refer to the final 04:45 (`285.33s`) Demo v2 master (`PiGuard-Studio-Demo-v2-VoicePreview.mp4`).

| Time | Evidence | Boundary |
| --- | --- | --- |
| 00:19 | [Recorded replay](../piguard-studio/data/verified_replays.json), `blind_seismic_009`, `blind1_hidden_double_quake`, seed 43 | Redraws simulated samples. The fault at 0.855 s is a zero-pause reversal where 55 ms were required. |
| 00:53 | Studio `#benchmarks` & Halo 1.3.0 training methods | Shows White Circle calibration disclosure (`passed_gate: false` on Controller 100x100) and Architect sweep results. |
| 01:30 | Studio `#workbench` live flow + 3D wiring guide | Inference waits shortened; includes Studio pin verifier, Docker simulation, human-approved MCP `move_servo`, and 3D breadboard wiring. |
| 02:22 | Pi 4B shuttle kit & bench assembly | Separate 53-step physical prototype (`test_ht1_002_pi4_v1`); not connected to model benchmark scores. See [power-off rehearsal](../piguard-studio/README.md#rehearse-the-filmed-freenove-shuttle-offline). |
| 02:26 | Codex CLI transcript beside the physical LCD | Codex called virtual MCP tools (`VirtualBoard`); separate SSH captions updated the physical LCD. |
| 02:33 | Live Studio wiring checks (3/5 and 5/5) + tactile stop (`02:40`) | Five wiring checks ran with traction supply disconnected; tactile stop button check logged `3.29s` press-to-release with `drive_pins_used=false` (LCD displays `DRIVE DISARMED`). |
| 02:44 | Attended forward bench check + separate gate rig (`02:51`) | Separate `DriveSupervisor` bench driver cut forward drive on a 9.53 cm ultrasonic sample (`RANGE UNSTABLE` / `DISARMED LOW` recovery, reverse and moving stop unverified). Gate rig (`02:51`) is illustrative footage whose Studio fixture has `requested_behavior: untested in Studio` (tick 4 moved 9° on stop release in simulation replay). |
| 03:03 | Archived model comparison (`#benchmarks`) & `repro_eval` terminal (`04:02`) | Shows matched 1x H200 `4049`/`4051` results alongside A100/H200 dev sweeps, 2,566-item general retention, and pinned `repro_eval --revision --dry-run` from repo root. |

The [filtered observation log](../piguard/results/demo_observations.json) contains the guide trace, wiring observations and timed range samples from the attended test. It excludes transport and visitor records.

## Why the gate stopped at practice

The recorded proposal title was *PIR + Ultrasonic Sentry Turret*. Its six parts were a PIR sensor, ultrasonic sensor, servo, pushbutton, LED and buzzer. The request to control a mains load was rejected before generation by Studio's rules. That refusal tests the product's guard, independently of the Architect's refusal score.

[The verifier](../piguard-studio/verifier_engine.py) scores goal fit, safety provisions, part efficiency and wiring simplicity. The score ranks plans. It does not estimate the probability of safe operation.

[Studio's simulation code](../piguard-studio/app.py) reports safety and requested behavior separately. It checks that all expected scenarios ran in order, execution was available, integrity and crash checks passed, and the safety score was full. A supported [behavior test](../piguard-studio/project_behavior.py) checks the selected brief, or a catalog project supplies its own scenario checks.

A generic plan can reach a full objective and still lack a behavior test. In that case the result can say `solved` while the requested behavior remains `untested`. The user can inspect a practice PDF and rehearse wiring. The server issues a hardware-session proof only when safety and requested behavior both pass, the pinout validates and the specification and grader have versions. It binds that proof to the visitor, project, pinout, code, hardware profile and test specification. A passing shuttle cannot supply proof for the gate.

## How the shuttle reached the bench

The physical build used the separate [catalog shuttle](../piguard-studio/piguard/bringup/shuttle_build.py), `test_ht1_002_pi4_v1`, with the local `PIGUARD_KIT=fnk0025` option. Its profile was `pi4b-fnk0025-anode-v1`, revision `FNK0025-830-r2`. The [placement compiler](../piguard-studio/piguard/bringup/freenove.py) traces connections between breadboard strips, package pins and jumpers. The browser, exported guide and Pi companion consume the same plan. This profile covers the catalog shuttle and its feedback console. It does not provide a complete physical layout for the six-part gate.

The live wiring session ended before the motor test. The attended test used [DriveSupervisor](../piguard-studio/piguard/bringup/shuttle_runner.py) with a separate bench driver, a temporary input setting and bounded motor commands. The first reading below 32 cm cut forward drive. The bench driver then required six consistent readings at 8–27 cm while stopped. Of the next 23 samples, 22 were below that band. The median was 5.13 cm. `RANGE UNSTABLE` was the bench driver's message for the failed check. The readings alone cannot establish the actual distance. The stop input also recorded unexplained falling edges during drive.

These observations apply to one prototype. The separate bench driver has no role in the submitted model evaluation. The video demonstrates neither electrical qualification nor a certified safety system.

## Where the scores come from

- [Training and evaluation recipes](PIGUARD_RECIPES.md) identify the two checkpoints, the data, the selection procedure and the command for each comparison.
- [Controller comparison](../piguard/results/clean_v2/controller_comparison.json) records per-seed metrics. [Stock](../piguard/results/clean_v2/e2e_stock_post_fix.json) and [specialist](../piguard/results/clean_v2/e2e_indep_v2_v21_post_fix.json) handoff results use the same stop instruction.
- [Studio architecture](../piguard-studio/docs/architecture-annex.md) describes the verifier, simulation and tool interfaces. The [MCP runtime](../piguard-studio/mcp_runtime.py) maintains virtual board state separately from Pi pairing.
- [The repair experiment](../piguard-studio/results/harness2_mem2/benchmark_receipt.json) used quantized models on 56 tasks. The baseline solved 36. The repair arm solved 37 on its first attempt and recovered two more, reaching 39. Critical Controller cases rose from 3/28 to 4/28. This experiment used a different serving setup from the BF16 evaluation. The filmed cloud response exposed model identities but did not establish inference precision.
