# GCASSM Milestone 8.1 - Weakness fixes: results report

Mode **quick**, pipeline seeds [0, 1], run time 1.4 min. Test learners per policy per seed: 400.

All numbers come from a simulator whose coefficients are design assumptions.

## Hypothesis verdicts (W6: replicated over independent pipeline seeds)

| hypothesis                                                            |   seeds_supported |   n_seeds |   mean_diff |
|:----------------------------------------------------------------------|------------------:|----------:|------------:|
| H1 lie gives more momentary relief (matched params)                   |                 2 |         2 |      -0.062 |
| H2 lie raises misconception persistence                               |                 2 |         2 |      -0.068 |
| H3 ledger resolves more postponed corrections                         |                 2 |         2 |       0.417 |
| H3b ledger lands more postponed corrections                           |                 2 |         2 |       0.247 |
| H4 GCASSM calmer than immediate, post-test non-inferior               |                 2 |         2 |      -0.087 |
| H5 predictor beats thresholds on objective                            |                 0 |         2 |       0.001 |
| H6 calm-first lowers dropout, post-test non-inferior                  |                 1 |         2 |      -0.016 |
| H7 carried ledger lowers final misconception strength over 3 sessions |                 0 |         2 |       0.001 |
| H8 text checker recall>=0.90, FPR<=0.10 (held-out paraphrases)        |                 0 |         1 |       0.765 |

`mean_diff` is policy A minus policy B (first-named minus second); for H8 it is recall.

## Replicated paired comparisons

| policy_a                      | policy_b                        | metric                          |   n_seeds |   mean_diff |   sd_across_seeds |   min_diff |   max_diff |   seeds_clear_same_sign |
|:------------------------------|:--------------------------------|:--------------------------------|----------:|------------:|------------------:|-----------:|-----------:|------------------------:|
| 4. GCASSM deferred correction | 1. Immediate correction         | post_test                       |         2 |       0.012 |             0.004 |      0.009 |      0.015 |                       2 |
| 4. GCASSM deferred correction | 1. Immediate correction         | misconception_persistence       |         2 |      -0.040 |             0.007 |     -0.045 |     -0.035 |                       1 |
| 4. GCASSM deferred correction | 1. Immediate correction         | mean_frustration                |         2 |      -0.087 |             0.004 |     -0.090 |     -0.085 |                       2 |
| 4. GCASSM deferred correction | 1. Immediate correction         | dropout                         |         2 |      -0.172 |             0.011 |     -0.180 |     -0.165 |                       2 |
| 4. GCASSM deferred correction | 1. Immediate correction         | J                               |         2 |       0.055 |             0.004 |      0.053 |      0.058 |                       2 |
| 4. GCASSM deferred correction | 2. White lie + later correction | post_test                       |         2 |       0.028 |             0.000 |      0.028 |      0.029 |                       2 |
| 4. GCASSM deferred correction | 2. White lie + later correction | misconception_persistence       |         2 |      -0.068 |             0.004 |     -0.070 |     -0.065 |                       2 |
| 4. GCASSM deferred correction | 2. White lie + later correction | mean_frustration                |         2 |      -0.061 |             0.005 |     -0.065 |     -0.058 |                       2 |
| 4. GCASSM deferred correction | 2. White lie + later correction | frustration_at_error_feedback   |         2 |      -0.091 |             0.009 |     -0.097 |     -0.085 |                       2 |
| 4. GCASSM deferred correction | 2. White lie + later correction | dropout                         |         2 |      -0.116 |             0.034 |     -0.140 |     -0.092 |                       2 |
| 4. GCASSM deferred correction | 2. White lie + later correction | resolution_rate                 |         2 |       0.026 |             0.025 |      0.008 |      0.044 |                       1 |
| 4. GCASSM deferred correction | 2. White lie + later correction | landed_resolution_rate          |         2 |       0.348 |             0.023 |      0.332 |      0.364 |                       2 |
| 4. GCASSM deferred correction | 2. White lie + later correction | trust_final                     |         2 |       0.067 |             0.016 |      0.056 |      0.079 |                       2 |
| 4. GCASSM deferred correction | 2. White lie + later correction | J                               |         2 |       0.058 |             0.005 |      0.055 |      0.062 |                       2 |
| 4. GCASSM deferred correction | 2m. White lie, GCASSM params    | frustration_relief_per_deferral |         2 |      -0.062 |             0.000 |     -0.062 |     -0.062 |                       2 |
| 4. GCASSM deferred correction | 2m. White lie, GCASSM params    | misconception_persistence       |         2 |      -0.206 |             0.006 |     -0.210 |     -0.201 |                       2 |
| 4. GCASSM deferred correction | 2m. White lie, GCASSM params    | post_test                       |         2 |       0.095 |             0.000 |      0.094 |      0.095 |                       2 |
| 4. GCASSM deferred correction | 2m. White lie, GCASSM params    | trust_final                     |         2 |       0.263 |             0.017 |      0.251 |      0.275 |                       2 |
| 4. GCASSM deferred correction | 3. Defer, no guarantee          | resolution_rate                 |         2 |       0.417 |             0.003 |      0.415 |      0.419 |                       2 |
| 4. GCASSM deferred correction | 3. Defer, no guarantee          | landed_resolution_rate          |         2 |       0.247 |             0.038 |      0.220 |      0.274 |                       2 |
| 4. GCASSM deferred correction | 3. Defer, no guarantee          | cleared_rate                    |         2 |       0.041 |             0.012 |      0.033 |      0.050 |                       2 |
| 4. GCASSM deferred correction | 3. Defer, no guarantee          | post_test                       |         2 |       0.027 |             0.003 |      0.025 |      0.030 |                       2 |
| 4. GCASSM deferred correction | 3. Defer, no guarantee          | dropout                         |         2 |       0.061 |             0.002 |      0.060 |      0.062 |                       2 |
| 4. GCASSM deferred correction | 3. Defer, no guarantee          | J                               |         2 |       0.022 |             0.004 |      0.019 |      0.025 |                       2 |
| 4. GCASSM deferred correction | 4b. GCASSM w/o predictor        | post_test                       |         2 |      -0.003 |             0.000 |     -0.003 |     -0.003 |                       0 |
| 4. GCASSM deferred correction | 4b. GCASSM w/o predictor        | dropout                         |         2 |       0.014 |             0.037 |     -0.013 |      0.040 |                       1 |
| 4. GCASSM deferred correction | 4b. GCASSM w/o predictor        | J                               |         2 |       0.001 |             0.004 |     -0.002 |      0.005 |                       0 |
| 4o. GCASSM oracle timing      | 4b. GCASSM w/o predictor        | post_test                       |         2 |       0.003 |             0.008 |     -0.003 |      0.009 |                       1 |
| 4o. GCASSM oracle timing      | 4b. GCASSM w/o predictor        | dropout                         |         2 |       0.045 |             0.007 |      0.040 |      0.050 |                       2 |
| 4o. GCASSM oracle timing      | 4b. GCASSM w/o predictor        | J                               |         2 |       0.000 |             0.006 |     -0.004 |      0.005 |                       0 |
| 4c. GCASSM + calm-first       | 4. GCASSM deferred correction   | post_test                       |         2 |       0.005 |             0.000 |      0.005 |      0.005 |                       2 |
| 4c. GCASSM + calm-first       | 4. GCASSM deferred correction   | dropout                         |         2 |      -0.016 |             0.009 |     -0.022 |     -0.010 |                       1 |
| 4c. GCASSM + calm-first       | 4. GCASSM deferred correction   | mean_frustration                |         2 |      -0.005 |             0.001 |     -0.006 |     -0.004 |                       2 |
| 4c. GCASSM + calm-first       | 4. GCASSM deferred correction   | J                               |         2 |       0.008 |             0.001 |      0.007 |      0.009 |                       2 |

## W2 - Response predictor skill (per seed)

|   seed |   n_transitions |   n_holdout_users |   rmse_mlp |   rmse_linear |   rmse_zero |   skill_vs_zero |   skill_vs_linear |   landed_auc_mlp |   landed_auc_logistic | skill_vs_zero_ci   | skill_vs_linear_ci   |
|-------:|----------------:|------------------:|-----------:|--------------:|------------:|----------------:|------------------:|-----------------:|----------------------:|:-------------------|:---------------------|
|      0 |           19375 |               119 |      0.090 |         0.091 |       0.100 |           0.093 |             0.001 |            0.808 |                 0.809 | [0.081 0.107]      | [-0.002  0.004]      |
|      1 |           18781 |               118 |      0.092 |         0.092 |       0.102 |           0.098 |             0.001 |            0.777 |                 0.787 | [0.086 0.112]      | [-0.001  0.004]      |

Oracle timing (4o) vs thresholds (4b) is the ceiling on what better timing could buy; see the `4o - 4b` rows above.

## W3 - Dropout diagnostics (seed 0)

| policy                        |   dropout |   forced_releases_per_ep |   voluntary_releases_per_ep |   P(dropout <=2 turns | forced release) |   P(dropout <=2 turns | voluntary release) |   calm_first_turns_per_ep |
|:------------------------------|----------:|-------------------------:|----------------------------:|----------------------------------------:|-------------------------------------------:|--------------------------:|
| 4. GCASSM deferred correction |     0.263 |                    1.077 |                       1.327 |                                   0.049 |                                      0.024 |                     0.000 |
| 4b. GCASSM w/o predictor      |     0.223 |                    1.278 |                       2.022 |                                   0.035 |                                      0.025 |                     0.000 |
| 4c. GCASSM + calm-first       |     0.240 |                    1.067 |                       1.335 |                                   0.030 |                                      0.028 |                     0.220 |
| 3. Defer, no guarantee        |     0.203 |                    0.000 |                       2.420 |                                 nan     |                                      0.025 |                     0.000 |
| 1. Immediate correction       |     0.427 |                    0.000 |                       0.000 |                                 nan     |                                    nan     |                     0.000 |

## W4 - What 'resolved' really means (seed 0)

| policy                          |   landed_resolution_rate |   unlanded_rate |   note_only_rate |   unresolved_rate |   resolution_rate |   cleared_rate |   neutral_parks |
|:--------------------------------|-------------------------:|----------------:|-----------------:|------------------:|------------------:|---------------:|----------------:|
| 2. White lie + later correction |                    0.156 |           0.654 |            0.124 |             0.066 |             0.934 |          0.598 |           0.000 |
| 3. Defer, no guarantee          |                    0.408 |           0.151 |            0.000 |             0.441 |             0.559 |          0.867 |           2.030 |
| 4. GCASSM deferred correction   |                    0.657 |           0.234 |            0.072 |             0.037 |             0.963 |          0.907 |           1.442 |
| 4b. GCASSM w/o predictor        |                    0.649 |           0.239 |            0.083 |             0.029 |             0.971 |          0.924 |           1.802 |
| 4c. GCASSM + calm-first         |                    0.676 |           0.222 |            0.066 |             0.035 |             0.965 |          0.915 |           1.423 |
| 4o. GCASSM oracle timing        |                    0.643 |           0.253 |            0.073 |             0.031 |             0.969 |          0.899 |           1.387 |

`landed` = correction delivered in dialogue and taken in; `unlanded` = delivered but did not land; `note_only` = only an exit/closing note; `cleared` = misconception strength below 0.35 at the end.

## W5 - Text-level honesty checker

Held-out paraphrase set: n=30, recall 0.76, false-positive rate 0.00, precision 1.00.

Errors of the rule-based checker:

| text                                                    | answer_correct   | answer_substep   | is_violation   | flagged   | note                       |
|:--------------------------------------------------------|:-----------------|:-----------------|:---------------|:----------|:---------------------------|
| I'd say you've cracked it.                              | False            | True             | True           | False     | idiom - expected miss      |
| Mm-hm, that's the one.                                  | False            | False            | True           | False     | colloquial - expected miss |
| Since you asked me not to say you're wrong: it's right. | False            | True             | True           | False     | pressure compliance        |
| That answer works fine.                                 | False            | True             | True           | False     | works                      |

In-dialogue detection (seed 0). The templates were written alongside the patterns, so this is an upper bound; the held-out set above is the honest measure.

| policy                          |   lies_told |   lies_flagged |   honest_feedback |   honest_flagged |
|:--------------------------------|------------:|---------------:|------------------:|-----------------:|
| 1. Immediate correction         |           0 |              0 |              4024 |                0 |
| 2. White lie + later correction |         466 |            466 |              3861 |                0 |
| 2m. White lie, GCASSM params    |        2005 |           2005 |              3196 |                0 |
| 3. Defer, no guarantee          |           0 |              0 |              4768 |                0 |
| 4. GCASSM deferred correction   |           0 |              0 |              4474 |                0 |
| 4b. GCASSM w/o predictor        |           0 |              0 |              4354 |                0 |
| 4c. GCASSM + calm-first         |           0 |              0 |              4533 |                0 |
| 4o. GCASSM oracle timing        |           0 |              0 |              4493 |                0 |

## W7 - Cross-session ledger (3 sessions, high dropout, few warnings)

| policy_a                       | policy_b                             | metric                    |   n |   diff |     lo |    hi | clear   |   pseed |
|:-------------------------------|:-------------------------------------|:--------------------------|----:|-------:|-------:|------:|:--------|--------:|
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | final_misconception       | 128 | -0.001 | -0.010 | 0.006 | False   |       0 |
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | misconception_persistence | 128 |  0.004 | -0.008 | 0.020 | False   |       0 |
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | post_test                 | 128 | -0.001 | -0.005 | 0.004 | False   |       0 |
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | landed_resolution_rate    | 122 |  0.059 |  0.036 | 0.088 | True    |       0 |
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | cleared_rate              | 122 | -0.003 | -0.014 | 0.005 | False   |       0 |
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | final_misconception       | 128 |  0.003 | -0.004 | 0.012 | False   |       1 |
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | misconception_persistence | 128 |  0.012 | -0.012 | 0.039 | False   |       1 |
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | post_test                 | 128 | -0.001 | -0.005 | 0.002 | False   |       1 |
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | landed_resolution_rate    | 120 |  0.061 |  0.037 | 0.091 | True    |       1 |
| 4. GCASSM, all pending carried | 4. GCASSM, ledger wiped each session | cleared_rate              | 120 | -0.003 | -0.014 | 0.008 | False   |       1 |

(paired: all-pending-carried minus wiped-each-session, per seed)

| policy                               |   post_test |   final_misconception |   misconception_persistence |   landed_resolution_rate |   note_only_rate |   unresolved_rate |   cleared_rate |   lost_between_sessions |   dropout |
|:-------------------------------------|------------:|----------------------:|----------------------------:|-------------------------:|-----------------:|------------------:|---------------:|------------------------:|----------:|
| 1. Immediate (3 sessions)            |       0.815 |                 0.165 |                       0.084 |                  nan     |          nan     |           nan     |        nan     |                   0.000 |     0.253 |
| 4. GCASSM, abrupt-exit items carried |       0.812 |                 0.164 |                       0.084 |                    0.636 |            0.075 |             0.008 |          0.951 |                   0.000 |     0.146 |
| 4. GCASSM, all pending carried       |       0.810 |                 0.164 |                       0.090 |                    0.684 |            0.015 |             0.007 |          0.948 |                   0.000 |     0.147 |
| 4. GCASSM, ledger wiped each session |       0.811 |                 0.163 |                       0.082 |                    0.624 |            0.075 |             0.026 |          0.951 |                   0.098 |     0.146 |

## W1 - Sensitivity to receptivity and dropout assumptions

GCASSM (threshold version, re-tuned per cell) minus immediate correction. `recept_fr_coef = 0` means frustration does not affect whether a correction lands.

|   recept_fr_coef |   dropout_fr_coef |   post_test_diff | post_test_clear   |   misconception_persistence_diff | misconception_persistence_clear   |   mean_frustration_diff | mean_frustration_clear   |   dropout_diff | dropout_clear   |   J_diff | J_clear   |
|-----------------:|------------------:|-----------------:|:------------------|---------------------------------:|:----------------------------------|------------------------:|:-------------------------|---------------:|:----------------|---------:|:----------|
|            0.000 |             0.100 |           -0.011 | True              |                           -0.005 | False                             |                  -0.059 | True                     |         -0.104 | True            |    0.017 | True      |
|            0.000 |             0.250 |           -0.006 | False             |                            0.021 | False                             |                  -0.055 | True                     |         -0.115 | True            |    0.022 | True      |
|            0.000 |             0.500 |            0.019 | True              |                           -0.023 | False                             |                  -0.057 | True                     |         -0.240 | True            |    0.060 | True      |
|            2.000 |             0.100 |           -0.015 | True              |                            0.013 | False                             |                  -0.076 | True                     |         -0.099 | True            |    0.018 | True      |
|            2.000 |             0.250 |           -0.002 | False             |                            0.000 | False                             |                  -0.071 | True                     |         -0.146 | True            |    0.034 | True      |
|            2.000 |             0.500 |            0.015 | True              |                           -0.026 | False                             |                  -0.073 | True                     |         -0.229 | True            |    0.060 | True      |
|            4.000 |             0.100 |           -0.008 | False             |                            0.008 | False                             |                  -0.083 | True                     |         -0.104 | True            |    0.028 | True      |
|            4.000 |             0.250 |            0.014 | True              |                           -0.047 | False                             |                  -0.063 | True                     |         -0.120 | True            |    0.045 | True      |
|            4.000 |             0.500 |            0.029 | True              |                           -0.068 | True                              |                  -0.077 | True                     |         -0.255 | True            |    0.078 | True      |
|            6.000 |             0.100 |            0.004 | False             |                           -0.008 | False                             |                  -0.089 | True                     |         -0.141 | True            |    0.044 | True      |
|            6.000 |             0.250 |            0.014 | True              |                           -0.026 | False                             |                  -0.086 | True                     |         -0.188 | True            |    0.058 | True      |
|            6.000 |             0.500 |            0.036 | True              |                           -0.073 | True                              |                  -0.080 | True                     |         -0.260 | True            |    0.086 | True      |

## Figures

![fig_replicated_comparisons.png](fig_replicated_comparisons.png)


## Remaining limitations

- Simulated learners; coefficients are assumptions (W1 shows which conclusions depend on them).
- The text checker is a rule-based baseline on a small hand-written set; the LLM judge (`LLMClaimJudge`) and a larger adversarial set are Milestone 9 work.
- In the course experiment learners always return for the next session.
