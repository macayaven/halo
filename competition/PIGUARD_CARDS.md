# PiGuard model and dataset card drafts

These descriptions cover the nine Hub entries in the [submission manifest](https://github.com/macayaven/halo/blob/work/competition/submission.yaml). The version of the training recipe and the Hub repository name can differ. The Controller repository ends in `clean-v2` and contains the v2.1 selection. The two older v10 and v8 cards describe different models.

## PiGuard Controller Clean v2.1

**White Circle Halo Competition · ft-gpt-oss · Team lead: @macayaven**

`macayaven/piguard-controller-clean-v2` generates Python for an already checked Raspberry Pi design. It uses the project's named devices and the VirtualPiBench interface. Generated code is intended for simulation and review. A passing scenario covers only its specified inputs and checks.

I trained the model from `unsloth/gpt-oss-20b-BF16` (`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`) with Halo 1.3.0, 965 supervised examples and 711 offline GRPO groups, then mixed 95% of the resulting weights with 5% stock (WARP, Rame et al. 2024). The [recipe](https://github.com/macayaven/halo/blob/work/piguard/configs/controller_clean_v2.yaml) pins both input files and the base revision.

| Development suite | Stock solves | Selected solves | Stock objective | Selected objective |
| --- | ---: | ---: | ---: | ---: |
| Blind 4049 | 13/144 | 123/144 | 0.109568 | 0.909612 |
| Fresh 4050 | 15/144 | 124/144 | 0.113261 | 0.902778 |

Each set has 48 tasks and decoding seeds 42, 43 and 44. Both sets informed model selection. Stock ran on A100 and the specialist on H200 in separate BF16 jobs using vLLM 0.32.0. On Blind's dispenser tasks the Controller solved 23/36 against 28/36 for the 120B reference. [Reproduction steps](https://github.com/macayaven/halo/blob/work/competition/PIGUARD_RECIPES.md) and [per-seed results](https://github.com/macayaven/halo/blob/work/piguard/results/clean_v2/controller_comparison.json).

## PiGuard Architect Clean v2

**White Circle Halo Competition · ft-gpt-oss · Team lead: @macayaven**

`macayaven/piguard-architect-clean-v2` proposes components and GPIO assignments for a supported Freenove kit. It calls a deterministic verifier and can refuse unsafe or infeasible requests. The verifier checks the logical design. It cannot observe physical connections, power quality or moving equipment.

I trained this model independently from `unsloth/gpt-oss-20b-BF16` (`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`) with Halo 1.3.0, 960 supervised examples and 832 offline GRPO groups. I kept 90% of the resulting weights and 10% stock. The [recipe](https://github.com/macayaven/halo/blob/work/piguard/configs/architect_clean_v2.yaml) pins the input files and base revision.

Across 100 feasible briefs and three decoding seeds, the model produced 288/300 valid pinouts versus 52/300 for stock. It passed 297/300 manifest checks. On separate refusal cases it rejected 30/30 hazardous and 26/30 infeasible requests. Validity, infeasibility and manifest accuracy fell below the project targets. This suite informed checkpoint selection. [Evaluation results](https://github.com/macayaven/halo/blob/work/piguard/results/clean_v2/architect_v2_eval.json).

## Dataset descriptions

**White Circle Halo Competition · ft-gpt-oss · Team lead: @macayaven**

All names below belong to `macayaven`. The [manifest](https://github.com/macayaven/halo/blob/work/competition/submission.yaml) identifies the intended revisions. The four selected training inputs are distinct from the evaluation set and the two later training experiments. Counts refer to the selected local files. The [builders and recipes](https://github.com/macayaven/halo/blob/work/competition/PIGUARD_RECIPES.md) describe their provenance.

| Dataset | Contents and use |
| --- | --- |
| `piguard-controller-clean-v2-sft` | 965 supervised trajectories for tool use, controller code and submission. Cleaned from 975 source rows. |
| `piguard-controller-clean-v2-grpo` | 711 offline groups with 5,522 completions. Includes examples of submitting a candidate before the turn budget expires. |
| `piguard-architect-clean-v2-sft` | 960 supervised design examples with distinct goals and prompts. |
| `piguard-architect-clean-v2-grpo` | 832 offline groups with 6,656 completions. The mix includes 706 tool groups and 126 general groups. |
| `piguard-clean-v2-eval` | Evaluation data for the specialist comparisons. The two Controller sets use different generated inputs even where task IDs repeat. These suites influenced model selection. |
| `piguard-handoff-cotrain-v3` | Experiment with training both sides of the handoff. The final comparison retained the independently trained pair. |
| `piguard-controller-handoff-v31` | Further Controller training for handoffs. None of the three reported mixtures exceeded the independently trained pair on the revised prompt. |

The historical teacher endpoint served `openai/gpt-oss-120b` via Nebius Token Factory. The record identifies the model by service name, without a provider checkpoint revision. The general evaluation uses [specific versions of six suites](https://github.com/macayaven/halo/blob/work/piguard/configs/general-public-input-lock.json). The simulator and bench evidence have separate [limits](https://github.com/macayaven/halo/blob/work/competition/PIGUARD_STUDIO_ANNEX.md).
