# GCASSM Milestones 5 and 6 - re-run results (December 2026)

Executed from the original notebooks on CPU. Milestone 5: 300 evaluation episodes, 14 turns, 3 model-training seeds (notebook default was a 20-episode, 10-turn pilot). Milestone 6: 5 scenario seeds, 4 repeats per stressed cell and 2 per calm cell (630 episodes per policy), 3 model-training seeds (default: 2 scenario seeds, 126 episodes). Values are means over the 3 seeds, with the min-max range across seeds in brackets.

## Milestone 5 - ablations: policy metrics

| Variant                         | Completion rate      | Final progress       | Final frustration ↓   | Final confusion ↓    | Mean pause events    | Unnecessary pauses   | Resume success       | Forgotten progress steps   | Mean turns             | Discounted return    |
|:--------------------------------|:---------------------|:---------------------|:----------------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------------|:-----------------------|:---------------------|
| Continue-first                  | 0.833 [0.833, 0.833] | 0.898 [0.898, 0.898] | 0.557 [0.557, 0.557]  | 0.445 [0.445, 0.445] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000]       | 7.760 [7.760, 7.760]   | 4.328 [4.328, 4.328] |
| Forget progress at interruption | 0.920 [0.877, 0.943] | 0.968 [0.939, 0.984] | 0.424 [0.410, 0.445]  | 0.236 [0.199, 0.271] | 0.110 [0.097, 0.123] | 0.000 [0.000, 0.000] | 0.102 [0.088, 0.116] | 0.024 [0.003, 0.057]       | 7.957 [7.677, 8.187]   | 5.393 [5.122, 5.545] |
| GCASSM-MPC (full)               | 0.920 [0.877, 0.943] | 0.971 [0.949, 0.984] | 0.424 [0.410, 0.444]  | 0.236 [0.199, 0.270] | 0.110 [0.097, 0.123] | 0.000 [0.000, 0.000] | 0.102 [0.088, 0.116] | 0.000 [0.000, 0.000]       | 7.952 [7.670, 8.180]   | 5.389 [5.116, 5.539] |
| Learned-greedy (H=1)            | 0.739 [0.720, 0.773] | 0.794 [0.763, 0.832] | 0.382 [0.355, 0.429]  | 0.352 [0.310, 0.382] | 0.202 [0.150, 0.230] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000]       | 8.219 [7.997, 8.333]   | 4.621 [4.583, 4.673] |
| No action-conditioned dynamics  | 0.823 [0.823, 0.823] | 0.886 [0.886, 0.886] | 0.513 [0.513, 0.514]  | 0.441 [0.441, 0.441] | 0.063 [0.063, 0.063] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000]       | 7.770 [7.770, 7.770]   | 4.387 [4.386, 4.388] |
| No goal-context conditioning    | 0.930 [0.930, 0.930] | 0.979 [0.978, 0.980] | 0.441 [0.440, 0.442]  | 0.217 [0.216, 0.218] | 0.060 [0.060, 0.060] | 0.000 [0.000, 0.000] | 0.051 [0.051, 0.051] | 0.000 [0.000, 0.000]       | 7.712 [7.700, 7.727]   | 5.483 [5.475, 5.492] |
| No profile personalization      | 0.919 [0.867, 0.950] | 0.969 [0.937, 0.987] | 0.418 [0.406, 0.442]  | 0.228 [0.209, 0.260] | 0.116 [0.097, 0.127] | 0.000 [0.000, 0.000] | 0.103 [0.086, 0.113] | 0.000 [0.000, 0.000]       | 7.850 [7.513, 8.143]   | 5.407 [5.059, 5.615] |
| No social-state memory          | 0.462 [0.137, 0.770] | 0.807 [0.729, 0.881] | 0.448 [0.354, 0.538]  | 0.318 [0.212, 0.420] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000]       | 10.616 [8.293, 13.027] | 3.916 [3.563, 4.256] |
| No social-support reward        | 0.900 [0.850, 0.937] | 0.954 [0.922, 0.973] | 0.475 [0.462, 0.497]  | 0.319 [0.291, 0.364] | 0.083 [0.077, 0.090] | 0.000 [0.000, 0.000] | 0.074 [0.065, 0.083] | 0.000 [0.000, 0.000]       | 7.657 [7.560, 7.823]   | 5.191 [4.843, 5.394] |
| No uncertainty-aware planning   | 0.871 [0.840, 0.887] | 0.939 [0.905, 0.959] | 0.454 [0.433, 0.477]  | 0.256 [0.225, 0.299] | 0.064 [0.057, 0.070] | 0.000 [0.000, 0.000] | 0.041 [0.032, 0.053] | 0.000 [0.000, 0.000]       | 8.171 [8.010, 8.317]   | 5.075 [4.701, 5.283] |
| Reactive-threshold              | 0.832 [0.827, 0.837] | 0.876 [0.874, 0.877] | 0.424 [0.423, 0.426]  | 0.322 [0.321, 0.323] | 0.344 [0.343, 0.347] | 0.000 [0.000, 0.000] | 0.232 [0.225, 0.238] | 0.000 [0.000, 0.000]       | 8.077 [8.060, 8.100]   | 4.980 [4.965, 4.993] |

## Milestone 6 - robustness: policy summary

| Policy                     | Episodes                   | Stress task completion   | All-scenario completion   | Stress final progress   | Mean detection latency | detected   | Detection not observed by horizon   | Mean recovery turns | recovered   | Recovery not observed by horizon   | Resumption continuity | paused with progress   | Eligible pause episodes    | Progress retained at first pause   | Mean lost progress steps   | Unnecessary interruption rate (calm)   | Mean post-shock frustration   | Mean post-shock confusion   |
|:---------------------------|:---------------------------|:-------------------------|:--------------------------|:------------------------|:------------------------------------|:------------------------------------|:----------------------------------|:-----------------------------------|:-----------------------------------------------|:---------------------------|:-----------------------------------|:---------------------------|:---------------------------------------|:------------------------------|:----------------------------|
| Continue-first             | 630.000 [630.000, 630.000] | 0.689 [0.689, 0.689]     | 0.733 [0.733, 0.733]      | 0.836 [0.836, 0.836]    |                                     | 1.000 [1.000, 1.000]                | 6.000 [6.000, 6.000]              | 0.998 [0.998, 0.998]               |                                                | 0.000 [0.000, 0.000]       |                                    | 0.000 [0.000, 0.000]       | 0.000 [0.000, 0.000]                   | 0.773 [0.773, 0.773]          | 0.765 [0.765, 0.765]        |
| GCASSM-MPC cue-aware       | 630.000 [630.000, 630.000] | 0.865 [0.837, 0.917]     | 0.884 [0.860, 0.929]      | 0.944 [0.933, 0.963]    | 1.373 [0.432, 2.101]                | 0.464 [0.361, 0.543]                | 6.266 [5.657, 6.587]              | 0.477 [0.357, 0.563]               | 0.920 [0.886, 0.987]                           | 201.667 [185.000, 225.000] | 1.000 [1.000, 1.000]               | 0.000 [0.000, 0.000]       | 0.000 [0.000, 0.000]                   | 0.454 [0.367, 0.525]          | 0.544 [0.514, 0.566]        |
| GCASSM-MPC forget-progress | 630.000 [630.000, 630.000] | 0.822 [0.780, 0.880]     | 0.847 [0.811, 0.897]      | 0.899 [0.870, 0.938]    | 1.373 [0.432, 2.101]                | 0.464 [0.361, 0.543]                | 6.199 [5.487, 6.608]              | 0.473 [0.357, 0.561]               | 0.000 [0.000, 0.000]                           | 201.667 [185.000, 225.000] | 0.000 [0.000, 0.000]               | 0.893 [0.817, 1.022]       | 0.000 [0.000, 0.000]                   | 0.455 [0.369, 0.524]          | 0.539 [0.505, 0.563]        |
| GCASSM-MPC nominal         | 630.000 [630.000, 630.000] | 0.861 [0.826, 0.907]     | 0.881 [0.851, 0.921]      | 0.945 [0.930, 0.968]    | 1.872 [0.805, 2.656]                | 0.488 [0.372, 0.580]                | 6.588 [5.701, 7.233]              | 0.489 [0.369, 0.580]               | 0.926 [0.900, 0.969]                           | 197.000 [173.000, 228.000] | 1.000 [1.000, 1.000]               | 0.000 [0.000, 0.000]       | 0.000 [0.000, 0.000]                   | 0.472 [0.377, 0.546]          | 0.549 [0.518, 0.569]        |
| Reactive-threshold         | 630.000 [630.000, 630.000] | 0.501 [0.489, 0.522]     | 0.572 [0.562, 0.590]      | 0.734 [0.729, 0.744]    | 0.683 [0.675, 0.693]                | 0.108 [0.100, 0.113]                | 8.833 [8.766, 8.896]              | 0.261 [0.248, 0.281]               | 0.699 [0.675, 0.724]                           | 334.667 [332.000, 339.000] | 1.000 [1.000, 1.000]               | 0.000 [0.000, 0.000]       | 0.011 [0.011, 0.011]                   | 0.509 [0.507, 0.513]          | 0.574 [0.571, 0.576]        |

## Milestone 5 - paired bootstrap intervals (replicated over model seeds)

| Comparator                      | Metric            |   mean_diff |   seeds |   seeds_clear_positive |   seeds_clear_negative |
|:--------------------------------|:------------------|------------:|--------:|-----------------------:|-----------------------:|
| Continue-first                  | completed         |      0.0867 |       3 |                      3 |                      0 |
| Continue-first                  | discounted_return |      1.0603 |       3 |                      3 |                      0 |
| Continue-first                  | final_confusion   |      0.2091 |       3 |                      3 |                      0 |
| Continue-first                  | final_frustration |      0.1325 |       3 |                      3 |                      0 |
| Continue-first                  | final_progress    |      0.0727 |       3 |                      3 |                      0 |
| Forget progress at interruption | completed         |      0      |       3 |                      0 |                      0 |
| Forget progress at interruption | discounted_return |     -0.0048 |       3 |                      0 |                      0 |
| Forget progress at interruption | final_confusion   |      0.0005 |       3 |                      0 |                      0 |
| Forget progress at interruption | final_frustration |      0.0002 |       3 |                      0 |                      0 |
| Forget progress at interruption | final_progress    |      0.0036 |       3 |                      1 |                      0 |
| Learned-greedy (H=1)            | completed         |      0.1811 |       3 |                      3 |                      0 |
| Learned-greedy (H=1)            | discounted_return |      0.7674 |       3 |                      3 |                      0 |
| Learned-greedy (H=1)            | final_confusion   |      0.1163 |       3 |                      3 |                      0 |
| Learned-greedy (H=1)            | final_frustration |     -0.042  |       3 |                      0 |                      2 |
| Learned-greedy (H=1)            | final_progress    |      0.1769 |       3 |                      3 |                      0 |
| No action-conditioned dynamics  | completed         |      0.0967 |       3 |                      3 |                      0 |
| No action-conditioned dynamics  | discounted_return |      1.0013 |       3 |                      3 |                      0 |
| No action-conditioned dynamics  | final_confusion   |      0.2058 |       3 |                      3 |                      0 |
| No action-conditioned dynamics  | final_frustration |      0.0891 |       3 |                      3 |                      0 |
| No action-conditioned dynamics  | final_progress    |      0.0851 |       3 |                      3 |                      0 |
| No goal-context conditioning    | completed         |     -0.01   |       3 |                      0 |                      1 |
| No goal-context conditioning    | discounted_return |     -0.0947 |       3 |                      0 |                      1 |
| No goal-context conditioning    | final_confusion   |     -0.0181 |       3 |                      1 |                      2 |
| No goal-context conditioning    | final_frustration |      0.0165 |       3 |                      2 |                      0 |
| No goal-context conditioning    | final_progress    |     -0.0079 |       3 |                      0 |                      1 |
| No profile personalization      | completed         |      0.0011 |       3 |                      0 |                      0 |
| No profile personalization      | discounted_return |     -0.0185 |       3 |                      0 |                      0 |
| No profile personalization      | final_confusion   |     -0.0074 |       3 |                      0 |                      1 |
| No profile personalization      | final_frustration |     -0.0062 |       3 |                      0 |                      0 |
| No profile personalization      | final_progress    |      0.0024 |       3 |                      0 |                      0 |
| No social-state memory          | completed         |      0.4578 |       3 |                      3 |                      0 |
| No social-state memory          | discounted_return |      1.4723 |       3 |                      3 |                      0 |
| No social-state memory          | final_confusion   |      0.0825 |       3 |                      2 |                      0 |
| No social-state memory          | final_frustration |      0.024  |       3 |                      1 |                      1 |
| No social-state memory          | final_progress    |      0.1645 |       3 |                      3 |                      0 |
| No social-support reward        | completed         |      0.02   |       3 |                      1 |                      0 |
| No social-support reward        | discounted_return |      0.1978 |       3 |                      3 |                      0 |
| No social-support reward        | final_confusion   |      0.0834 |       3 |                      3 |                      0 |
| No social-support reward        | final_frustration |      0.0509 |       3 |                      3 |                      0 |
| No social-support reward        | final_progress    |      0.0171 |       3 |                      2 |                      0 |
| No uncertainty-aware planning   | completed         |      0.0489 |       3 |                      3 |                      0 |
| No uncertainty-aware planning   | discounted_return |      0.3133 |       3 |                      3 |                      0 |
| No uncertainty-aware planning   | final_confusion   |      0.02   |       3 |                      2 |                      0 |
| No uncertainty-aware planning   | final_frustration |      0.0298 |       3 |                      3 |                      0 |
| No uncertainty-aware planning   | final_progress    |      0.0321 |       3 |                      3 |                      0 |
| Reactive-threshold              | completed         |      0.0878 |       3 |                      2 |                      0 |
| Reactive-threshold              | discounted_return |      0.4085 |       3 |                      2 |                      0 |
| Reactive-threshold              | final_confusion   |      0.0866 |       3 |                      3 |                      0 |
| Reactive-threshold              | final_frustration |     -0.0002 |       3 |                      0 |                      1 |
| Reactive-threshold              | final_progress    |      0.0952 |       3 |                      3 |                      0 |

## Milestone 6 - paired bootstrap intervals (replicated over model seeds)

| policy_a             | policy_b                   | metric    |   mean_diff |   seeds |   seeds_clear_positive |   seeds_clear_negative |
|:---------------------|:---------------------------|:----------|------------:|--------:|-----------------------:|-----------------------:|
| GCASSM-MPC cue-aware | Continue-first             | completed |      0.1759 |       3 |                      3 |                      0 |
| GCASSM-MPC cue-aware | GCASSM-MPC forget-progress | completed |      0.0432 |       3 |                      3 |                      0 |
| GCASSM-MPC cue-aware | GCASSM-MPC nominal         | completed |      0.0037 |       3 |                      0 |                      0 |
| GCASSM-MPC cue-aware | Reactive-threshold         | completed |      0.3636 |       3 |                      3 |                      0 |
