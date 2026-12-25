# GCASSM: Kind but Honest Tutoring

Code, notebooks, run outputs and reports for the RUET CSE 4000 thesis on
**Goal-Conditioned Affective State-Space Model (GCASSM)**: an AI tutor that can
defer a correction while a learner is upset, without ever lying to them
(belief filter + correction ledger + honesty guard, a shielded PPO tutor, and a
comfort-reward deception experiment).

Everything except the M11 Eedi calibration and LLM tutor runs in simulation, on CPU or Google Colab.
The simulator's coefficients are design assumptions, not measured human data.

## Layout

| Folder | What is in it |
|---|---|
| `notebooks/` | One Colab notebook per milestone (M1–M9). `*_executed` notebooks keep their outputs. `GCASSM_Milestone9_RL_Tutor_Colab_fixed.ipynb` fixes the off-by-one seed check that made full mode crash. |
| `scripts/` | Stand-alone Python versions used for the December 2026 runs: M8.1 weakness fixes, M9 RL tutor, M9b relief-gap sweep, M10 learned stay deadline, M11 Eedi calibration. Keep them in one folder: later milestones import `GCASSM_Milestone8_1_Weakness_Fixes.py`. |
| `scripts/m11_calibration/` | Eedi real-tutoring-data statistics, labelling and simulator probe used to calibrate the learner model, plus figure scripts. |
| `scripts/m11_llm_tutor/` | LLM tutor and LLM honesty judge (backends: OpenAI-compatible, Hugging Face, llama.cpp, mock). Needs the M8.1 script alongside (a copy is included). |
| `results/` | Run outputs (zipped CSVs/figures) and reports for each milestone. Start with `results/RESULTS_SUMMARY.md`. |
| `website/` | Animated showcase site (`index.html`, one self-contained page; open it in a browser or serve it with GitHub Pages). `website/source/` has the scripts that replay M8.1 seed 0 to make its per-turn traces. |
| `docs/` | Paper draft, thesis progress reports and journey summary. `docs/drafts_2026-12/` holds the v2 documents with 5-seed numbers and the paper's LaTeX source. |

## Milestones

| # | Topic |
|---|---|
| M1–2 | Controllable simulated learner (profile, transient social state, persistent task goal) |
| M3 | Action-conditioned transition learning |
| M4 | Goal-conditioned decision making |
| M5 | Ablation study (re-run: 300 episodes × 3 seeds) |
| M6 | Robustness benchmark (re-run: 630 episodes × 3 seeds) |
| M7 / M7.1 | Research validation, graded intervention |
| M8 / M8.1 | Deferred correction, and fixes for its seven weaknesses (5-seed full run) |
| M9 / M9b | Shielded PPO tutor (5 seeds); comfort-only reward teaches lying; relief-gap sweep |
| M10 | Learned stay deadline |
| M11 | Calibration on real tutoring data (Eedi); LLM tutor + honesty judge (Qwen2.5 GGUF on CPU) |

## Running

Python 3.10+ with `numpy`, `pandas`, `matplotlib` and `scikit-learn`
(PPO in M9 is written in NumPy). The M11 LLM tutor also needs `openai`, `transformers` or
`llama-cpp-python`, depending on the backend; API keys are read from
environment variables (for example `OPENAI_API_KEY`) and never stored in the repo.

```bash
cd scripts
python GCASSM_Milestone8_1_Weakness_Fixes.py      # see each script's --help for quick/full modes
python GCASSM_Milestone9_RL_Tutor.py
```

The notebooks run as-is on Google Colab.
