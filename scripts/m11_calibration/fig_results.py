import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2328", "#5b6370", "#e6e8eb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
W = "/tmp/work"
RUNS = [("Original\nsimulator", f"{W}/orig8", f"{W}/orig9", ORANGE),
        ("Calibrated\n(Eedi point)", f"{W}/runs/M11_point_M8", f"{W}/runs/M11_point_M9", AQUA),
        ("Calibrated\n(CI bound)", f"{W}/runs/M11_bound_M8_early", f"{W}/runs/M11_bound_M9", BLUE)]
LIE = "RL unshielded, comfort reward"; GC, IM = "4. GCASSM deferred correction", "1. Immediate correction"
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
rng = np.random.default_rng(0)
for i, (lab, p8, p9, col) in enumerate(RUNS):
    try:
        r9 = pd.read_csv(f"{p9}/test_episode_results.csv", usecols=["world", "policy", "pseed", "lie_rate", "dropout"])
        lr = r9[(r9.world == "A") & (r9.policy == LIE)].groupby("pseed").lie_rate.mean() * 100
        axes[0].scatter(i + rng.uniform(-0.08, 0.08, len(lr)), lr, color=col, s=36, zorder=3)
        axes[0].hlines(lr.mean(), i - 0.25, i + 0.25, color=INK, lw=2)
        axes[0].text(i + 0.28, lr.mean(), f"{lr.mean():.0f}%", va="center", color=INK, fontsize=9)
        dA = r9[(r9.world == "A") & (r9.policy == IM)].dropout.mean() * 100
    except FileNotFoundError:
        dA = np.nan
    b = pd.read_csv(f"{p8}/paired_bootstrap_per_seed.csv")
    f = b[(b.policy_a == GC) & (b.policy_b == IM) & (b.metric == "mean_frustration")]
    axes[1].errorbar(i + np.linspace(-0.2, 0.2, len(f)), f["diff"], yerr=[f["diff"] - f.lo, f.hi - f["diff"]],
                     fmt="o", color=col, ms=6, lw=1.5, capsize=2)
    r8 = pd.read_csv(f"{p8}/heldout_episode_results.csv", usecols=["policy", "dropout"])
    d8 = r8[r8.policy == IM].dropout.mean() * 100
    axes[2].bar([i - 0.18], [d8], width=0.34, color=col)
    axes[2].bar([i + 0.18], [dA], width=0.34, color=col, alpha=0.55)
    axes[2].text(i - 0.18, d8 + 1, f"{d8:.0f}", ha="center", fontsize=8, color=INK)
    if not np.isnan(dA):
        axes[2].text(i + 0.18, dA + 1, f"{dA:.0f}", ha="center", fontsize=8, color=INK)
labs = [r[0] for r in RUNS]
for ax in axes:
    ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
axes[0].set_title("Comfort-reward RL tutor: wrong answers\ncalled correct (% , 5 seeds each)", loc="left", fontsize=10, color=INK)
axes[0].set_ylim(0, 80)
axes[1].axhline(0, color=MUTED, lw=1, ls=":")
axes[1].set_title("Honest deferral (GCASSM) minus immediate\ncorrection: mean frustration (5 seeds, 95% CI)", loc="left", fontsize=10, color=INK)
axes[2].axhspan(2.85, 4.12, color=GRID, zorder=0); axes[2].axhline(3.5, color=INK, lw=1, ls="--")
axes[2].text(2.5, 38, "Dashed line: Eedi real chats,\n3.5% of students go silent\n(grey band: 95% CI)", ha="right", va="top", fontsize=8, color=INK)
axes[2].set_title("Learners who leave the session (%), immediate\ncorrection tutor (solid: M8.1, faded: M9 world A)", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=150)
