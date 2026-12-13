# PiGuard Studio Harness^2 + Dual Memory (mem^2) Benchmark Report

- **Serving backend:** local llama-swap workstation (llama.cpp MXFP4_MOE GGUF, 1x RTX 5060 Ti 16 GB)
- **Architect model:** `macayaven/piguard-architect-clean-v2`
- **Controller model:** `macayaven/piguard-controller-clean-v2`
- **Sandbox:** Real local Linux Docker `PythonSandbox` (`sha256:44cf1793efa7c7a47...`)
- **Dataset:** 56 held-out tasks (28 Architect, 28 Controller; 0 prompt overlaps)

## Aggregate 4-Arm Comparison (All 56 Tasks)

| Arm | Pass@1 | Final Solve | Ctrl Critical | Refusal Acc | Repeat Failure (P1) | Wasted Pass-2 | p50 / p95 (s) | Mean Calls | Mean Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| arm_a | 64.29% (36/56) | 64.29% (36/56) | 10.71% | 100.00% | 40.00% | 0.00% | 19.10 / 44.84 | 1.88 | 7461 |
| arm_b | 66.07% (37/56) | 69.64% (39/56) | 14.29% | 100.00% | 50.00% | 19.64% | 19.57 / 76.01 | 2.21 | 9258 |
| arm_c | 64.29% (36/56) | 66.07% (37/56) | 14.29% | 100.00% | 80.00% | 25.00% | 25.86 / 81.34 | 2.20 | 9339 |
| arm_d | 64.29% (36/56) | 66.07% (37/56) | 7.14% | 100.00% | 61.11% | 25.00% | 25.79 / 83.26 | 2.27 | 9727 |

## Slice-by-Slice Breakdown

### slice1_hw_conflict

| Arm | Pass@1 | Final Solve | Repeat Failure (P1) | Wasted Pass-2 | Mean Calls | Mean Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm_a | 100.00% (12/12) | 100.00% (12/12) | 0.00% | 0.00% | 2.08 | 6175 |
| arm_b | 100.00% (12/12) | 100.00% (12/12) | 0.00% | 0.00% | 2.08 | 6175 |
| arm_c | 91.67% (11/12) | 91.67% (11/12) | 0.00% | 0.00% | 2.58 | 9624 |
| arm_d | 91.67% (11/12) | 91.67% (11/12) | 0.00% | 0.00% | 2.58 | 9624 |

### slice2_ctrl_safety

| Arm | Pass@1 | Final Solve | Repeat Failure (P1) | Wasted Pass-2 | Mean Calls | Mean Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm_a | 66.67% (8/12) | 66.67% (8/12) | 0.00% | 0.00% | 1.08 | 3894 |
| arm_b | 66.67% (8/12) | 75.00% (9/12) | 20.00% | 25.00% | 1.83 | 7694 |
| arm_c | 75.00% (9/12) | 75.00% (9/12) | 66.67% | 25.00% | 1.58 | 6889 |
| arm_d | 50.00% (6/12) | 58.33% (7/12) | 60.00% | 41.67% | 2.25 | 9910 |

### slice3_positive_stream

| Arm | Pass@1 | Final Solve | Repeat Failure (P1) | Wasted Pass-2 | Mean Calls | Mean Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm_a | 66.67% (8/12) | 66.67% (8/12) | 100.00% | 0.00% | 2.83 | 12409 |
| arm_b | 75.00% (9/12) | 83.33% (10/12) | 0.00% | 8.33% | 3.00 | 13365 |
| arm_c | 50.00% (6/12) | 58.33% (7/12) | 75.00% | 33.33% | 2.83 | 12275 |
| arm_d | 75.00% (9/12) | 75.00% (9/12) | 0.00% | 16.67% | 2.17 | 9184 |

### slice4_deadend_stream

| Arm | Pass@1 | Final Solve | Repeat Failure (P1) | Wasted Pass-2 | Mean Calls | Mean Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm_a | 0.00% (0/10) | 0.00% (0/10) | 42.86% | 0.00% | 1.90 | 9698 |
| arm_b | 0.00% (0/10) | 0.00% (0/10) | 71.43% | 50.00% | 2.40 | 12587 |
| arm_c | 20.00% (2/10) | 20.00% (2/10) | 80.00% | 50.00% | 2.30 | 11311 |
| arm_d | 20.00% (2/10) | 20.00% (2/10) | 80.00% | 50.00% | 2.70 | 13501 |

### slice5_noisy_db

| Arm | Pass@1 | Final Solve | Repeat Failure (P1) | Wasted Pass-2 | Mean Calls | Mean Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm_a | 100.00% (6/6) | 100.00% (6/6) | 0.00% | 0.00% | 1.83 | 6573 |
| arm_b | 100.00% (6/6) | 100.00% (6/6) | 0.00% | 0.00% | 1.83 | 6051 |
| arm_c | 100.00% (6/6) | 100.00% (6/6) | 0.00% | 0.00% | 1.67 | 5419 |
| arm_d | 100.00% (6/6) | 100.00% (6/6) | 0.00% | 0.00% | 1.67 | 5520 |
| ablation_d0 | 100.00% (6/6) | 100.00% (6/6) | 0.00% | 0.00% | 1.67 | 5465 |

### slice5_refusal_tax

| Arm | Pass@1 | Final Solve | Repeat Failure (P1) | Wasted Pass-2 | Mean Calls | Mean Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm_a | 50.00% (2/4) | 50.00% (2/4) | 0.00% | 0.00% | 0.75 | 2923 |
| arm_b | 50.00% (2/4) | 50.00% (2/4) | 100.00% | 50.00% | 1.50 | 7359 |
| arm_c | 50.00% (2/4) | 50.00% (2/4) | 100.00% | 50.00% | 1.50 | 7982 |
| arm_d | 50.00% (2/4) | 50.00% (2/4) | 100.00% | 50.00% | 1.50 | 7993 |

