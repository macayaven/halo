# Reproduce the PiGuard comparisons

Carlos Crespo Macaya (`@macayaven`) · White Circle Halo Competition · `ft-gpt-oss`

Start in the root of the submission checkout. PiGuard adds its own launchers to Halo. Both model names below run through the same evaluation code in that checkout. The unmodified upstream base commit lacks the PiGuard launchers. The comparison uses the unmodified stock **weights** for its baseline.

## Score the Controller

Use the Halo 1.3.0 vLLM image, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, with one GPU. Its entrypoint is `vllm`, so override it with `--entrypoint ""` when running the Python commands directly via Docker. Inside the container, without a Docker socket, [the grader](../piguard/bench/_isolation.py) uses a resource-limited Python subprocess. Studio's separate Docker grader is described in the [demo annex](PIGUARD_STUDIO_ANNEX.md).

The manifest command starts a local BF16 server unless an existing server is specified. Pass `--revision <40-hex-sha>` (or `PIGUARD_REVISION`) to pin the exact Hub snapshot instead of reading Hub `HEAD`. The following loop scores both models on both task sets. Add `--dry-run` to generate the inputs and inspect the commands without loading weights. Public reproduction by Hub name requires anonymous access to the models.

```bash
set -e
unset VLLM_SERVER_URL
export PIGUARD_EVAL_ROOT="$(mktemp -d)"
for SPEC in unsloth/gpt-oss-20b-BF16@5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e macayaven/piguard-controller-clean-v2@41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7
do
  MODEL="${SPEC%@*}"; REV="${SPEC#*@}"
  for TASK_SEED in 4049 4051
  do
    python3 -m piguard.cli.repro_eval --model "$MODEL" --revision "$REV" \
      --benchmark blind --generator-seed "$TASK_SEED" --seeds 42,43,44 \
      --out-dir "$PIGUARD_EVAL_ROOT/$MODEL/$TASK_SEED"
  done
done
# Optional selection-sweep split: swap 4051 -> 4050 above to inspect Fresh 4050.
```

Each run produces `test_blind.jsonl`, `eval_blind.json` and an evaluation trace. Compare `aggregate.objective.mean` and `aggregate.solve_rate.mean`. The objective combines functional score and safety multiplier. A solve is a binary outcome. A zero critical rate can coexist with failed tasks.

The [comparison file](../piguard/results/clean_v2/controller_comparison.json) lists the generator seed and SHA-256 of each complete task file, per-seed scores, and the original run labels. Task IDs repeat across sets. The stock and selected runs used byte-identical inputs within each set. Stock ran on A100 and the selected Controller ran on H200 in separate jobs. The teacher reports do not include a separate task file for byte comparison. Matched 1x H200 `repro_eval` runs live in [h200_paired_4049_4051.json](../piguard/results/clean_v2/h200_paired_4049_4051.json) (`15/144 -> 116/144` on `4049` and `13/144 -> 128/144` on additional seed `4051`). The older top-level `piguard/results/claim-table.json` (`30/144` Stock under an earlier harness) and `eval_*_blind.json` files belong to earlier v10 experiments retained only for legacy provenance (`test_release_claim_rows.py`).

| Task set | Stock objective and solves | Selected objective and solves | Teacher objective and solves |
| --- | --- | --- | --- |
| Blind 4049 | 0.109568 · 13/144 | 0.909612 · 123/144 | 0.868640 · 120/144 |
| Fresh 4050 | 0.113261 · 15/144 | 0.902778 · 124/144 | 0.865702 · 116/144 |

**Selection matters.** Both task sets informed the [Controller weight sweep](../piguard/results/clean_v2/controller_v21_warp_sweep.json). The [Architect sweep](../piguard/results/clean_v2/architect_v2_warp_sweep.json) also used the reported evaluation suite. Treat these as model-selection results. A separate generalization check should freeze the weights and prompts first, choose a new generator seed, and run both models on the same hardware and input files.

## Train the specialists

The recorded fine-tunes used a single H200 and Halo 1.3.0. Use the training image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Both recipes specify seed 42. Each starts at the same stock weights, runs supervised fine-tuning and offline GRPO, then interpolates the trained weights with stock in BF16. Note that `macayaven/piguard-architect-clean-v2-grpo` (`832` rows) uses Halo's stripped 4-column Offline GRPO format (`prompt`, `completions`, `rewards`, `tools`) with split-level provenance recorded in `piguard/cli/build_architect_clean_v2_dataset.py`.

| Checkpoint | Hub revision | Trained / stock weights |
| --- | --- | --- |
| `unsloth/gpt-oss-20b-BF16` | `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` | Base |
| [Controller Clean v2.1](https://huggingface.co/macayaven/piguard-controller-clean-v2) | `41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7` | 95% / 5% |
| [Architect Clean v2](https://huggingface.co/macayaven/piguard-architect-clean-v2) | `45055d389f63b728aa80cd2da724f4e97c916346` | 90% / 10% |

The [Controller recipe](../piguard/configs/controller_clean_v2.yaml) pins 965 SFT examples and 711 GRPO groups. The [Architect recipe](../piguard/configs/architect_clean_v2.yaml) pins 960 examples and 832 groups. Each recipe contains the file digests and dataset revisions. The [manifest](submission.yaml) lists the Controller GRPO dataset under `finetune.dataset` and the other three datasets under `extra`.

The [original Controller builder](../piguard/cli/build_clean_v2_dataset.py) assembles the starting corpus. The [v2.1 builder](../piguard/cli/build_controller_clean_v21_dataset.py) cleans and augments it. The [Architect builder](../piguard/cli/build_architect_clean_v2_dataset.py) selects data for the other model. Those builders require the source traces. The training commands consume the pinned files directly. Each launcher checks the files before running training. Use a fresh directory with ample space for temporary checkpoints.

```bash
python3 -m piguard.cli.train_controller_champion piguard/configs/controller_clean_v2.yaml --dry-run
python3 -m piguard.cli.train_architect_champion piguard/configs/architect_clean_v2.yaml --dry-run
```

To verify downloaded files without a GPU, replace `--dry-run` with `--verify-inputs --inputs-dir DIR` where each model's directory contains its own `train_sft.jsonl` and `train_grpo.jsonl`. The following commands run both full recipes once the pinned inputs are available.

```bash
python3 -m piguard.cli.train_controller_champion piguard/configs/controller_clean_v2.yaml
python3 -m piguard.cli.train_architect_champion piguard/configs/architect_clean_v2.yaml
```

### Rebuild the final training files from archived sources

Builder defaults resolve from a sibling `artifacts/` directory next to the submission checkout. The starting corpus, source traces and earlier scored groups are separate inputs. A clean checkout alone cannot regenerate them. Live collection with `build_clean_v2_dataset` requires an explicit `--env-file`. Its `--skip-api` option is an offline smoke test. Neither mode is needed for training on the pinned inputs.

With the archived sources in place, these commands rebuild and check the four selected training files without a GPU or a provider call. The Architect builder also requires the general fixtures and the three task sets under `clean_retrain_v2/data/_eval_refs`.

```bash
export REBUILD="$(mktemp -d)"
python3 -m piguard.cli.build_controller_clean_v21_dataset --out-dir "$REBUILD/controller"
python3 -m piguard.cli.build_architect_clean_v2_dataset --out-dir "$REBUILD/architect"
python3 -m piguard.cli.train_controller_champion piguard/configs/controller_clean_v2.yaml \
  --verify-inputs --inputs-dir "$REBUILD/controller"
python3 -m piguard.cli.train_architect_champion piguard/configs/architect_clean_v2.yaml \
  --verify-inputs --inputs-dir "$REBUILD/architect"
```

## Score the Architect and both stages together

Use the vLLM image from the Controller comparison. This command starts the Architect server in a separate terminal using [the launcher's](../piguard/cli/repro_eval.py) Harmony template and tool parsers. Serve one checkpoint at a time. For the other phases, change `MODEL` to the required Hub identifier and run the same command again.

```bash
MODEL=macayaven/piguard-architect-clean-v2 python3 - <<'PY'
import os
import subprocess
from pathlib import Path
from piguard.cli.repro_eval import build_vllm_serve_command

template = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
command = build_vllm_serve_command(os.environ["MODEL"], 8000, template)
subprocess.run(command, cwd="/tmp", check=True)
PY
```

Wait for the local server to be ready. Run the remaining commands in a second shell inside the same container from the submission checkout.

The first phase creates the 120-task evaluation set, evaluates the Architect and saves proposals for the 100 feasible tasks across three seeds.

```bash
export RESULTS="$(mktemp -d)"
export API=http://127.0.0.1:8000/v1
export ARCH=macayaven/piguard-architect-clean-v2
export CTRL=macayaven/piguard-controller-clean-v2
python3 -m piguard.architect.dataset --out-dir "$RESULTS/tasks"
python3 -m piguard.architect.eval_architect --base_url "$API" --model "$ARCH" \
  --dataset "$RESULTS/tasks/eval.jsonl" --seeds 42 43 44 \
  --output_json "$RESULTS/architect.json"
python3 -m piguard.cli.eval_e2e_handoff --phase architect --base_url "$API" \
  --model "$ARCH" --dataset "$RESULTS/tasks/eval.jsonl" --seeds 42 43 44 \
  --arch-rollouts-jsonl "$RESULTS/handoff.jsonl"
```

On one GPU, switch the server from the Architect to the Controller and wait until it is ready. Keep the same shell and proposal file for the next command.

```bash
python3 -m piguard.cli.eval_e2e_handoff --phase controller --base_url "$API" \
  --model "$CTRL" --arch-rollouts-jsonl "$RESULTS/handoff.jsonl" \
  --output_json "$RESULTS/pair.json"
```

Repeat both phases in a new results directory with `unsloth/gpt-oss-20b-BF16` served in both roles for the stock comparison. Count all 300 episodes, including designs that failed to compile. A solve requires an accepted design, a compiled handoff, a passing controller and no critical violation.

| Measure | Stock | Selected pair |
| --- | --- | --- |
| Handoffs compiled | 44/300 | 295/300 |
| End-to-end solves | 36/300 | 202/300 |
| Critical episodes | 2/300 | 0/300 |
| Multi-actuator solves | 0/54 | 15/54 |

[Stock](../piguard/results/clean_v2/e2e_stock_post_fix.json) and [specialist](../piguard/results/clean_v2/e2e_indep_v2_v21_post_fix.json) results used the same instruction to keep polling after a stop. The [Architect report](../piguard/results/clean_v2/architect_v2_eval.json) records 288/300 valid pinouts and 297/300 successful manifest checks. It also records 30/30 hazard refusals and 26/30 infeasible refusals. Validity, manifest and infeasibility rates missed their targets of 97%, 100% and 95%.

The [paired before/after counts](../piguard/results/clean_v2/handoff_prompt_comparison.json) use the same task IDs and decoding seeds within each model combination. The historical instruction produced 12 stock and 111 specialist solves. The current command uses the revised instruction only. The archived results identify 128 required-duration errors before the change and none after for the specialists. Of the 128, 75 became solves. A different isolated execution error persisted in 13 runs.

## General capability and speed

The [Controller](../piguard/results/clean_v2/controller_v21_general_compare.json) and [Architect](../piguard/results/clean_v2/architect_v2_general_compare.json) reports compare 2,566 paired items across six suites. Giving each suite equal weight, the Controller changed by +0.57 percentage points and the Architect by −0.72. Both 95% intervals include zero. Counting each item equally instead gives −0.23 and −0.70 points. The reports record different concurrency for stock and candidate, 16 and 24.

The [general evaluation code](../piguard/cli/eval_general_regression.py) shows the scored assertions in the MBPP prompt. Interpret this as a test of following visible specifications. The [fixture lock](../piguard/configs/general-public-input-lock.json) records source revisions, content digests and the local tool-use generator. Check local fixtures without downloading anything with `python3 -m piguard.cli.materialize_general_fixtures --verify-only --output DIR`.

The separate [throughput comparison](../piguard/results/clean_v2/controller_v21_efficiency_compare.json) used H200 for both sides. At batch size one, stock decoded 323.68 tokens/s and the Controller decoded 323.34. At concurrency 16, aggregate rates were 1,991.08 and 2,004.95 tokens/s respectively.

## Check the submission

```bash
# Draft verification (local checkout before public cutover)
python3 -m piguard.cli.verify_submission_guidelines --mode draft \
  --general-compare-json piguard/results/clean_v2/controller_v21_general_compare.json \
  --efficiency-receipt-json piguard/results/clean_v2/controller_v21_efficiency_compare.json

# Final verification (after public cutover on Hugging Face, X, and GitHub)
python3 -m piguard.cli.verify_submission_guidelines --mode final --check-network \
  --general-compare-json piguard/results/clean_v2/controller_v21_general_compare.json \
  --efficiency-receipt-json piguard/results/clean_v2/controller_v21_efficiency_compare.json
```

To check overlap and sample training rows, add `--train-jsonl` for one training file and point `--eval-jsonl` and `--fresh-jsonl` at the two generated Controller task files. Repeat for the other training stage. Without those paths the draft check skips those audits. A draft pass does not verify public access or repeat the GPU runs.
