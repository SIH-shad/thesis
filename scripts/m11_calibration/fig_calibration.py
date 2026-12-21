import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2328", "#5b6370", "#e6e8eb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
# (label, eedi est, lo, hi, default sim, calibrated point, calibrated bound)
P = [("Frustration lowers\ncorrection uptake\n(log odds ratio)", -0.165, -0.544, 0.197, -1.26, -0.167, -0.53),
     ("Frustration raises\nleaving\n(risk ratio)", 0.568, 0.107, 1.055, 6.10, 1.10, 1.01),
     ("Comfort of honest\n\"nearly!\" (0 = praise,\n1 = correction)", 0.956, 0.342, 1.834, 0.28, 0.958, 0.335)]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, (lab, e, lo, hi, d, cp, cb) in zip(axes, P):
    ax.errorbar([e], [2], xerr=[[e - lo], [hi - e]], fmt="o", color=BLUE, ms=8, lw=2, capsize=4)
    ax.plot([d], [1], "s", color=ORANGE, ms=9)
    ax.plot([cp], [0], "D", color=AQUA, ms=8)
    ax.plot([cb], [0], "D", mfc="white", mec=AQUA, mew=2, ms=8)
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["Calibrated sim\n(filled: point, open: bound)", "Original sim", "Eedi real chats\n(95% CI)"] if ax is axes[0] else [])
    ax.set_ylim(-0.6, 2.6); ax.set_title(lab, fontsize=10, color=INK, loc="left")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    if "risk" in lab:
        ax.set_xscale("log"); ax.axvline(1, color=MUTED, lw=1, ls=":")
        ax.set_xticks([0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    elif "log odds" in lab:
        ax.axvline(0, color=MUTED, lw=1, ls=":")
fig.suptitle("Real tutoring chats fall outside the original simulator's three key assumptions", x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=150)
