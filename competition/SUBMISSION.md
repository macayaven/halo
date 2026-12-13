# Submission

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Best-use tracks: modal, white-circle, nebius
- Team lead: @macayaven
- Branch: `work` (Intended submission branch in the public fork: work)

## What changed and why

I fine-tuned two specialist models from `unsloth/gpt-oss-20b-BF16` in Halo 1.3.0 (`halo/`, `scripts/`, and `docker/` untouched, with runtime compatibility patches in `piguard/`) to fix two hardware-control failure modes on Raspberry Pi builds: colliding GPIO/bus pinouts and unsafe motor-control timing faults. Architect Clean v2 proposes pinouts and runs a deterministic verifier; Controller Clean v2.1 writes Python for those pinned devices in `VirtualPiBench` fault simulations. Tuning a stay-alive stop rule in the handoff prompt eliminated 128 early-duration exits (75 solved, 16 regressions, 13 isolated exits) and lifted handoff contract solves from 111/300 to 202/300.

## Result

- **Headline (Matched 1x H200 `repro_eval`, Blind 4049, 48 tasks x 3 seeds = 144 eps, BF16 vLLM 0.32.0, up to 2 submissions / 8 turns, `seed: 42`, repeats: 3):** `0.130980 -> 0.877431` (`15/144 -> 116/144` solves, `10.42% -> 80.56%`, `1 -> 0` final-submission criticals).
- **Matched 1x H200 Seed 4051** (same 4 task templates, reserved from WARP selection, 144 eps): `0.097512 -> 0.929495` (`13/144 -> 128/144`, `9.03% -> 88.89%`, `0` criticals).
- **Development WARP selection sweeps** (A100 Stock vs H200 Clean v2.1; Nebius 120B API): Blind 4049 `0.109568 -> 0.909612` (`13/144 -> 123/144`, 0 final-sub criticals, 1 intermediate critical on `blind_seismic_006`; 120B `0.868640`, `120/144`); Fresh 4050 `0.113261 -> 0.902778` (`15/144 -> 124/144`; 120B `0.865702`, `116/144`).
- **Architect Clean v2** (300 feasible / 360 eps): `52/300 (17.33%) -> 288/300 (96.00%)` valid verified hardware, `297/300 (99.00%)` derived MCP manifests, `30/30` hazard refusal (retained from stock), `26/30 (86.67%)` infeasible refusal (120B `254/300`, `84.67%`).
- **Closed-loop E2E handoff** (100 briefs x 3 seeds = 300 eps): `44 -> 295` compiled, `36/300 (12.00%) -> 202/300 (67.33%)` contract solves (`2 -> 0` criticals).
- **General retention & H200 speed** (2,566 items, conc `16 -> 24`): Controller `+0.57 pp` macro / `-0.23 pp` pooled (`91.54%`, GSM8K `-1.21 pp`); Architect `-0.72 pp` macro / `-0.70 pp` pooled (`90.25%` macro / `91.08%` pooled, MMLU-400 `-3.25 pp`). Batch-1 decode `323.34` vs `323.68 tok/s` (`2,004.95` vs `1,991.08` at conc 16; cold boot `242.05` vs `122.03 s`).

## How to reproduce

Run from the root of the submission checkout (`base_commit` `db5cca3f` lacks `piguard/` training launchers; `dataset_code` re-filters archived Modal/Nebius traces while final datasets live on HF):

```bash
# Train Controller Clean v2.1 (1x H200, 89.33 min, public.ecr.aws/whitecircle/halo:hopper-1.3.0)
python3 -m piguard.cli.train_controller_champion piguard/configs/controller_clean_v2.yaml

# Evaluate Stock vs Champion (1x H200, public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 --entrypoint "")
for SPEC in unsloth/gpt-oss-20b-BF16@5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e macayaven/piguard-controller-clean-v2@41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7
do
  MODEL="${SPEC%@*}"; REV="${SPEC#*@}"
  python3 -m piguard.cli.repro_eval --model "$MODEL" --revision "$REV" --benchmark blind --generator-seed 4049 \
    --seeds 42,43,44 --out-dir "/tmp/piguard_eval/$MODEL"
done
```

GPUs needed: 1x H200 (`89.33 min` Controller; `64.38 min` Architect). See [recipes](PIGUARD_RECIPES.md) and [writeup](PIGUARD_WRITEUP.md).

## What it builds on

- Halo (`https://github.com/whitecircle/halo`)
- GPT-OSS-20B BF16 (`https://huggingface.co/unsloth/gpt-oss-20b-BF16`)

## Limits

Blind 4049, Fresh 4050, and Architect suites guided selection; matched H200 Blind 4049 Hub rerun (`80.56%`) trailed 120B (`83.33%`), Dispenser scored `19/36` on matched H200 Blind 4049 (`26/36` on `4051`; `23/36` Blind / `24/36` Fresh in dev sweeps vs `28/36` historical 120B), Architect missed `97%`/`95%`/`100%` ship gates, and multi-actuator E2E scored `15/54`. Controller WC 100x100 calibrations failed (`passed_gate: false`, `39% -> 14%` recall), quantized Studio criticals rose `3/28 -> 4/28`, and separate Pi 4B bench checks leave reverse and stop-in-motion unverified.

## Acknowledgment

- Rules read and accepted by: @macayaven, 2026-12-02
