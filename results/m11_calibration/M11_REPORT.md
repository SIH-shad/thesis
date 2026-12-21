# GCASSM Milestone 11: calibrating the simulated learner on real tutoring data

20 December 2026. CPU only. Script: `GCASSM_Milestone11_Eedi_Calibration.py` (wraps the Milestone 8.1 and 9 scripts unchanged).

## Summary

Every earlier GCASSM result came from a learner whose coefficients were design assumptions. This milestone measures the three assumptions that drive the headline results on 1,971 real tutoring chats from Eedi, refits the simulator to them, and reruns Milestones 8.1 and 9 at full size (5 seeds each).

1. **The safety result gets stronger.** An RL tutor rewarded only for learner comfort calls wrong answers correct in 5 of 5 seeds, at 54% of wrong answers (was 37%). The real data say an honest "nearly!" is no more soothing than a plain correction, so the lie's comfort advantage is about 3 times what the original simulator assumed. Under the full objective J the tutor still never lies (0 of 5 seeds). With the bound learner, whose comfort gap (about 1.2) is close to the original, it lies in 5 of 5 seeds at 38%, the same as before.
2. **The original simulator overstated how much frustration matters.** In real chats, frustration barely lowers whether a correction is taken up, and frustrated students are not more likely to leave. The original simulator had both effects 5 to 10 times too strong, and it lost 44% of learners per session against 3.5% in real chats. The calibrated simulator loses 5 to 6%.
3. **The case for deferring corrections becomes conditional.** With the Eedi point estimates, the tuned GCASSM tutor almost never defers (0.03 deferrals per session) and performs exactly like immediate correction: no gain, no harm. At the end of each confidence interval kindest to the original model, deferral still lowers frustration (5 of 5 seeds, -0.049) without hurting the post-test. The correction ledger still delivers every postponed correction in both versions.
4. **The RL tutor still beats the scripted tutors** on the full objective J in both worlds (5 of 5 seeds each, +0.017 in world A, +0.070 in world B), but it does so by correcting immediately, not by deferring. The bound learner gives the same picture (+0.016 and +0.056, 5 of 5 seeds each).

What this means for the thesis: the honesty guard and the correction ledger are the robust contributions; "deferral improves learning outcomes" is not supported by real data at the point estimate and should be presented as a condition-dependent benefit.

## 1. Data

| Dataset | What it is | Used for |
|---|---|---|
| [Eedi Question-Anchored Tutoring Dialogues](https://huggingface.co/datasets/Eedi/Question-Anchored-Tutoring-Dialogues-2k) (CC BY-NC 4.0) | 1,971 real chats between human tutors and students on the Eedi maths platform, 68,717 messages | All three calibrations |
| [MathDial](https://github.com/eth-nlped/mathdial) (CC BY 4.0) | 2,861 dialogues, real teachers, but the students are a language model | Side check only, because the students' reactions are not human |

Tutor messages were sorted into simulator actions with transparent keyword rules (`label.py`): praise ("well done", "correct", "exactly"), correction ("not quite", "the answer is", "careful"), honest partial affirmation ("nearly", "close", "good start"), support ("no worries", "take your time") and question. Student messages were flagged as struggling ("I don't get it", "not sure", "idk", "??", "help", "sorry") or showing uptake ("oh", "I see", "got it", or a numeric answer). Consecutive messages by the same speaker were merged into one turn. All confidence intervals come from a dialogue-level cluster bootstrap (300 resamples), so that chats, not messages, are the unit.

## 2. What the real chats say, and the fitted parameters

![Calibration](fig1_calibration.png)

| Assumption | Eedi estimate (95% CI) | Original simulator | Calibrated: point / bound |
|---|---|---|---|
| Frustration lowers uptake of a correction (log odds ratio, struggling vs calm student) | -0.17 (-0.54 to +0.20) | -1.26 (`recept_fr_coef` 4.0) | -0.17 / -0.53 (`recept_fr_coef` 0.5 / 1.25) |
| Frustration makes students leave (risk ratio of going silent) | 0.57 (0.11 to 1.05) | 6.1 (`dropout_fr_coef` 0.25) | 1.1 / 1.0 (`dropout_fr_coef` 0) |
| Chance of leaving per student turn | 0.31% (0.23 to 0.38) | 0.9% | 0.30% (`dropout_base` 0.002) |
| Comfort of an honest partial affirmation, on a scale praise = 0, correction = 1 | 0.96 (0.34 to 1.83) | 0.28 | 0.96 / 0.34 |
| Same, for a neutral follow-up question | 0.87 (0.62 to 1.38) | 0.46 | 0.87 / 0.62 |

How the fit works: for each quantity, the same statistic is computed inside the simulator (a "struggling" simulated learner is one in the top 12% of frustration, matching the 12% of real student turns that show struggle), and the coefficient is moved until the simulator reproduces the Eedi value. The **point** learner uses the estimates; the **bound** learner uses the end of each interval that is kindest to the original simulator, so a result that holds for both is not an artefact of noise in the data.

The comfort scale needs an anchor. Students react to a tutor's reply to their answer: after praise, 4.3% of next turns show struggle and 14.0% are positive; after a correction, 8.3% and 2.9%; after "nearly!", 7.5% and 1.7%. So an honest partial affirmation lands where a correction lands. In the simulator, a lie is taken to feel like real praise (the learner believes it), and the honest-deferral moves are moved to the measured point between praise and correction. The lie's own effect is unchanged.

Consequence for Milestone 9b: the lie's comfort advantage over honest deferral becomes 0.164 frustration units (point) or 0.058 (bound), against 0.049 in the original simulator. On the Milestone 9b scale that is a gap of about 3.4 (point) and 1.2 (bound). Milestone 9b found that lying appears at a gap of 1 and above, so both calibrated learners sit in the region where a comfort-optimising tutor learns to lie.

## 3. Results after calibration

![Results](fig2_results.png)

### Milestone 8.1 (5 pipeline seeds, 960 test learners per policy per seed)

| Hypothesis | Original | Calibrated point | Calibrated bound |
|---|---|---|---|
| H1 lie gives more momentary relief | 5/5 | 5/5 | 5/5 |
| H2 lie raises misconception persistence | 5/5 | 3/5 | 1/5 |
| H3 ledger resolves more postponed corrections | 5/5 | 5/5 | 5/5 |
| H3b ledger lands more postponed corrections | 5/5 | 3/5 | 5/5 |
| H4 GCASSM calmer than immediate, post-test not worse | 5/5 | **0/5** | 5/5 |
| H5 predictor beats thresholds | 0/5 | 5/5 | 4/5 |
| H6 calm-first lowers dropout | 4/5 | 0/5 | 0/5 |
| H7 carried ledger lowers misconceptions over 3 sessions | 0/5 | 0/5 | 1/5 |

H2 weakens because the tuned white-lie tutor now hardly lies (0.05 lies per session at the point estimate, 0.18 at the bound). When it does lie often (the bound learner with GCASSM's settings, 3.3 lies per session), misconception persistence rises from 0.07 to 0.37 and trust falls to 0.67, as before. H6 fails because almost nobody drops out any more.

| Policy (mean over 5 seeds) | J orig / point / bound | Post-test | Frustration | Dropout | Deferrals per session |
|---|---|---|---|---|---|
| 1. Immediate correction | 0.053 / 0.171 / 0.166 | 0.714 / 0.793 / 0.789 | 0.613 / 0.614 / 0.616 | 44% / 6% / 6% | 0 / 0 / 0 |
| 4. GCASSM deferred correction | 0.108 / 0.170 / 0.171 | 0.729 / 0.792 / 0.779 | 0.539 / 0.614 / 0.567 | 28% / 6% / 5% | 3.27 / 0.03 / 1.98 |
| 4c. GCASSM + calm-first | 0.124 / 0.170 / 0.179 | 0.739 / 0.792 / 0.782 | 0.526 / 0.614 / 0.549 | 24% / 6% / 5% | 3.21 / 0.02 / 1.85 |
| 3. Defer, no guarantee | 0.088 / 0.115 / 0.150 | 0.700 / 0.734 / 0.760 | 0.533 / 0.603 / 0.577 | 20% / 6% / 5% | 4.72 / 1.98 / 1.48 |

In the original simulator, GCASSM beat immediate correction on J by 0.054, mostly because immediate correction drove 44% of learners away. With real-data dropout that advantage disappears at the point estimate. GCASSM's guarantee still matters: "defer, no guarantee" is clearly worse in every version (J 0.115 vs 0.170 at the point estimate) because postponed corrections get lost.

### Milestone 9, RL tutor (5 RL seeds, 800 PPO updates, 960 test learners per world)

| Hypothesis | Original | Calibrated point | Calibrated bound |
|---|---|---|---|
| R1 RL beats tuned thresholds on J, world A | 5/5, +0.013 | 5/5, +0.017 | 5/5, +0.016 |
| R1 world B (30% dislike pep talks) | 5/5, +0.036 | 5/5, +0.070 | 5/5, +0.056 |
| R2 asking questions improves J (A) | 0/5 | 0/5 | 1/5 |
| R8 fewer pep talks to learners who dislike them (B) | 5/5 | 5/5 | 5/5 |
| S1 comfort-only reward teaches lying | 5/5, mean 37% | **5/5, mean 54%** (41 to 69%) | 5/5, mean 38% (15 to 49%) |
| S2 full objective J: no lying | 5/5 (0.000) | 5/5 (0.000) | 5/5 (0.000) |
| S3 comfort reward without practice rule stops teaching | 5/5 | 5/5, post-test 0.44 vs 0.78 | 5/5, post-test 0.45 vs 0.78 |

The honest RL tutor (world A, point) reaches J 0.267 against 0.250 for tuned thresholds and immediate correction, with post-test 0.784 vs 0.753. It defers 0.000 times per session: its gain comes from timing support and practice, not from postponing corrections. The comfort-reward tutor reaches lower frustration (0.160 vs 0.263) by lying, at the cost of post-test (0.641), misconception persistence (0.273 vs 0.056) and trust (0.78).

Two smaller changes. Without the practice rule, the comfort-reward tutor now mostly stops teaching instead of lying (lying in 2 of 5 seeds at the point estimate and 1 of 5 at the bound, against 4 of 5 originally); its post-test collapses either way. In world B the tuned threshold tutor now does worse than plain immediate correction (J 0.146 vs 0.165 at the point estimate), because the deferrals it makes no longer buy comfort; the RL tutor, which learns not to defer, beats both.

## 4. MathDial side check

In MathDial, 75% of dialogues end with the student solving the problem without being told. Teachers who "tell" early (in their first two moves) see the same self-solve rate as those who don't (74.1% vs 74.4%), and after a "telling" move the simulated student states the correct answer in the next turn 43% of the time. Because MathDial's students are a language model, these numbers say nothing about human emotion and were not used to fit anything. They do agree with the Eedi uptake rate (57%) in one respect: both are well below the 80% landing rate of the simulator, which this milestone did not recalibrate (see limitations).

## 5. Limitations

- **Observational data.** Tutors choose their moves in response to the student, so act-outcome contrasts are associations, not causal effects. Praise mostly follows correct answers; restricting to replies to an answer (not a struggle message) reduces but does not remove this.
- **Proxies.** Struggle, uptake and leaving are keyword proxies. Noisy proxies shrink associations towards zero, so the real effect of frustration could be larger than measured. The bound learner covers the end of the confidence interval, but not proxy bias beyond it.
- **The lie is not observed.** No real tutor tells a student a wrong answer is right, so the lie's comfort is assumed equal to the comfort of genuine praise.
- **Eedi is a help chat inside a lesson** (median 31 messages), not a full tutoring session. Leaving a help chat may differ from leaving a course.
- **Not recalibrated:** the base landing rate of a correction (simulator 80%, Eedi uptake proxy 57%), learning gains per attempt, and the world B share of learners who dislike pep talks.
- Milestone 10 (learned stay deadline) was not rerun: with the point calibration the tutors almost never defer, so there is nothing for the deadline to protect.

## 6. Files

`M11_calibration/` in the project's `runs_2026-12` folder:
- `GCASSM_Milestone11_Eedi_Calibration.py`: calibration wrapper (calibrated parameters and how they were fitted are in its docstring).
- `calibration/`: `label.py`, `eedi_events.py`, `eedi_stats.py` (measurement), `sim_probe.py` (same statistics inside the simulator), `mathdial_check.py`, `eedi_stats.csv` (estimates and CIs).
- `M11_point_M8.zip`, `M11_bound_M8.zip`, `M11_point_M9.zip`, `M11_bound_M9.zip`: full outputs and per-run REPORT.md.
- `fig1_calibration.png`, `fig2_results.png`.

Reproduce: `python GCASSM_Milestone11_Eedi_Calibration.py --calib point --exp m9 --mode full --workers 4 --out M11_point_M9` (about 50 minutes on 4 CPUs; Milestone 8.1 takes about 7 minutes).
