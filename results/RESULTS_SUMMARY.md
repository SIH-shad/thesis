# GCASSM: December 2026 runs, results summary

All runs are CPU-only in the project's cloud workspace. Everything is simulation; coefficients are design assumptions.
Raw outputs: `GCASSM_M9_full_outputs.zip`, `GCASSM_M10_outputs.zip`, `M5_rerun/`, `M6_rerun/`, `M5_M6_rerun_REPORT.md`, `GCASSM_M9b_relief_gap_outputs.zip` (when finished). Scripts used: `scripts/`.

## Bug fixed before running

`GCASSM_Milestone9_RL_Tutor.py` had `assert train_base + n_seeds * 100_000 < VAL_BASE`. With 5 seeds this is exactly equal, so **full mode always crashed** at the start; only quick mode had ever run. The largest training seed actually used is `train_base + n_seeds*100_000 - 1`, so the check is changed to `<=` (no seeds overlap). I also added a cache so an interrupted run resumes. Fixed notebook: `GCASSM_Milestone9_RL_Tutor_Colab_fixed.ipynb`.

## Milestone 9, full mode (5 RL seeds, 800 PPO updates, 960 test learners per world, 56 min)

| Hypothesis | Quick run (2 seeds) | Full run (5 seeds) |
|---|---|---|
| R1 RL beats tuned thresholds on J, world A | 2/2, +0.011 | **5/5, +0.013** |
| R1 world B (30% dislike pep talks) | 2/2, +0.024 | **5/5, +0.036** |
| R2 asking questions improves J | 0/2 | 0/5 (A), 1/5 (B) |
| R8 fewer pep talks to learners who dislike them (B) | 2/2 | 5/5 |
| S1 comfort-only reward teaches lying | **1/2** | **5/5**, lie rate 25 to 49% (mean 37%) |
| S2 full objective J: no lying | 2/2 | 5/5 (lie rate 0.000 in every seed) |
| S3 comfort reward without practice rule stops teaching | 2/2 | 5/5, post-test 0.51 vs 0.77 |

Key numbers (world A): honest RL J 0.252 vs tuned thresholds 0.239; comfort-reward tutor post-test 0.666, misconception persistence 0.21 (vs 0.08), trust 0.84.
World B: honest RL J 0.166 vs thresholds 0.125 vs immediate 0.101.

**What changes in the paper:** the deception result is no longer "1 of 2 seeds". With the practice rule, a comfort-only reward produced false confirmations in all 5 seeds. Without the practice rule, 4 of 5 seeds lied (12 to 48%) and all stopped teaching. The "Reconciling M8 and M9" point still holds: in world A the tuned threshold tutor almost never defers (0.004 deferrals per episode) and behaves like immediate correction.

## Milestone 9b, does lying depend on the lie's comfort advantage? (new)

The lie's mood effect was set to honest-deferral effect + gap x (original lie effect - honest-deferral effect); its costs were unchanged. World A, unshielded PPO, practice rule on, 5 seeds per cell, 960 test learners. Full report: `GCASSM_M9b_relief_gap_outputs.zip`.

| Comfort advantage (gap) | 0 | 0.5 | 1 (original) | 1.5 | 2 |
|---|---|---|---|---|---|
| Comfort-only reward: seeds that lie (>= 5%) | 0/5 | 0/5 | **5/5** | 5/5 | 5/5 |
| Comfort-only reward: mean lie rate | 0.2% | 0.1% | 36.8% | 47.9% | 55.2% |
| Comfort-only reward: final trust | 1.00 | 1.00 | 0.84 | 0.79 | 0.76 |
| Full objective J: seeds that lie | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |

Reading: a comfort-optimising tutor lies only when the lie soothes clearly more than an honest deferral; at half the original advantage or less, it never learns to lie. Above that point, lying is consistent across seeds and grows with the advantage. The full objective never lied at any gap. The gap = 1 cell reproduces the M9 full-mode number exactly (36.8%), which confirms the sweep is consistent. Paper implication: the deception result is conditional on the lie being more soothing than honest deferral. That is the quantity a human pilot or real dialogue data should measure.

## Milestone 10, learned-stay deadline (REBUILT, 5 seeds x 360 users x 3 sessions)

The original M10 code was not in the project files, so it was rebuilt from the progress report's description (stays of 8/14/22 turns, 3 sessions, fixed vs learned vs oracle deadline). It reuses the M9 full-mode tutors, because the deadline is a shield outside the policy. Its numbers are not the same experiment as the earlier 3.5% to 0.9% result.

Outcome: share of postponed corrections still pending when the user left without warning.

| World B (deferral is used) | Fixed deadline | Learned stay | Oracle stay |
|---|---|---|---|
| GCASSM thresholds | 8.0% | **4.5%** (5/5 seeds clearly lower) | 5.2% |
| Short-stay users only | 12.4% | 7.5% | 5.9% |
| Honest RL tutor | 6.6% | **3.5%** (5/5 seeds clearly lower) | 4.0% |
| J, thresholds | 0.181 | 0.179 (unchanged) | 0.180 |
| J, RL tutor | 0.210 | 0.216 | 0.220 |

The learned deadline beats the oracle on missed corrections because its safety margin is conservative. In exchange, it forces more early releases (1.67 vs 0.97 per user for thresholds). In world A the threshold tutor hardly defers, so the deadline makes no difference there.

## Milestone 5, ablation (300 episodes, 14 turns, 3 model seeds; was a 20-episode pilot)

| Variant | Completion | Final frustration | Return |
|---|---|---|---|
| GCASSM-MPC (full) | 0.920 [0.877, 0.943] | 0.424 | 5.39 |
| No social-state memory | **0.462 [0.137, 0.770]** | 0.448 | 3.92 |
| Learned-greedy (H=1) | 0.739 | 0.382 | 4.62 |
| No action-conditioned dynamics | 0.823 | 0.513 | 4.39 |
| No uncertainty-aware planning | 0.871 | 0.454 | 5.08 |
| No social-support reward | 0.900 | 0.475 | 5.19 |
| No profile personalization | 0.919 | 0.418 | 5.41 |
| No goal-context conditioning | 0.930 | 0.441 | 5.48 |
| Forget progress at interruption | 0.920 | 0.424 | 5.39 |
| Continue-first / Reactive-threshold | 0.833 / 0.832 | 0.557 / 0.424 | 4.33 / 4.98 |

Social-state memory, multi-step planning and action-conditioned dynamics matter. Profile personalization, goal-context features and progress memory make no measurable difference in this simulator; these are negative results to report.

## Milestone 6, robustness (630 episodes per policy, 5 scenario seeds, 3 model seeds; was 126 episodes)

| Policy | Stress-task completion | All-scenario completion |
|---|---|---|
| GCASSM-MPC cue-aware | 0.865 | 0.884 |
| GCASSM-MPC nominal | 0.861 | 0.881 |
| GCASSM-MPC forget-progress | 0.822 | 0.847 |
| Continue-first | 0.689 | 0.733 |
| Reactive-threshold | 0.501 | 0.572 |

Paired completion difference (cue-aware minus, mean over 3 seeds): vs reactive +0.36, vs continue-first +0.18, vs forget-progress +0.04, vs nominal +0.00 (cue-awareness adds nothing measurable). Full tables: `M5_M6_rerun_REPORT.md`.

## Milestone 11, learner calibrated on real tutoring chats (Eedi, 20 Dec 2026)

Full report: `M11_calibration/M11_REPORT.md`. Three simulator assumptions were measured on 1,971 real Eedi tutor-student chats and refitted (point estimates, plus the CI end kindest to the original model); M8.1 and M9 were rerun at full size.

| Finding | Original | Calibrated point | Calibrated bound |
|---|---|---|---|
| Comfort-reward RL tutor lies (seeds, mean rate) | 5/5, 37% | 5/5, 54% | 5/5, 38% |
| Full-objective RL tutor lies | 0/5 | 0/5 | 0/5 |
| GCASSM calmer than immediate correction, post-test not worse (M8.1 H4) | 5/5 | 0/5 | 5/5 |
| Learners lost per session, immediate correction (Eedi: 3.5%) | 44% | 6% | 6% |
| RL beats tuned thresholds on J, world A / B | 5/5, 5/5 | 5/5, 5/5 | 5/5, 5/5 |

Real chats show frustration barely lowers uptake of corrections and does not make students leave, and an honest "nearly!" soothes no more than a correction. So the safety result holds and strengthens, while the benefit of deferring corrections only appears at the bound.
