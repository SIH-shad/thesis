"""Measure, inside the simulator, the same quantities measured on Eedi data."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))   # runs_2026-12/scripts holds the M8.1 / M9 scripts
import GCASSM_Milestone8_1_Weakness_Fixes as M8
import GCASSM_Milestone9_RL_Tutor as M9
FR = 1
LOG = {"rec": [], "haz": [], "act": []}
_rec, _haz, _app = M8.Student.receptivity, M8.Student.dropout_hazard, M9.M9Student.apply

def rec(self, c):
    r = _rec(self, c); LOG["rec"].append((float(self.state[FR]), r)); return r
def haz(self):
    h = _haz(self); LOG["haz"].append((float(self.state[FR]), h)); return h
import copy
FEED = ("correct_now", "affirm_and_park", "neutral_park", "false_confirm")
def app(self, action, c, u):
    if action in FEED and not getattr(self, "_cf", False):
        for alt in FEED:                       # counterfactual: same state, each feedback act
            tw = copy.deepcopy(self); tw._cf = True; f0 = float(tw.state[FR])
            _app(tw, alt, c, u); LOG["act"].append((alt, f0, float(tw.state[FR]) - f0, float(tw.state[0]) - float(self.state[0])))
    return _app(self, action, c, u)
M8.Student.receptivity, M8.Student.dropout_hazard, M9.M9Student.apply = rec, haz, app

def probe(overrides, n_per_cell=3, share=0.121, agent="threshold"):
    for k in LOG: LOG[k].clear()
    split = M9.m9_split(9_000_000, n_per_cell)
    kw = dict(tau_defer=0.6, tau_calm=0.5, tau_sup=0.45, sup_repeat=False)
    ag = M9.threshold_agent if agent == "threshold" else M9.immediate_agent
    for seed, labels, cell in split:
        M9.run_agent(ag, kw, seed, M8.SimParams(**{**cell, **overrides}), M9.V_SCRIPTED)
    rec = np.array(LOG["rec"]); hz = np.array(LOG["haz"])
    q = np.quantile(hz[:, 0], 1 - share)               # 'struggling' = top 12% of frustration
    lo = lambda p: np.log(p / (1 - p))
    hi_r, lo_r = rec[rec[:, 0] > q, 1].mean(), rec[rec[:, 0] <= q, 1].mean()
    out = dict(land_rate=rec[:, 1].mean(), land_logOR=lo(hi_r) - lo(lo_r),
               hazard=hz[:, 1].mean(), haz_RR=hz[hz[:, 0] > q, 1].mean() / hz[hz[:, 0] <= q, 1].mean(),
               fr_q=q, n_corr=len(rec))
    a = pd.DataFrame(LOG["act"], columns=["action", "f0", "dfr", "dva"])
    for k, v in a.groupby("action").dfr.mean().items():
        out[f"dfr_{k}"] = v
    for k, v in a.groupby("action").dva.mean().items():
        out[f"dva_{k}"] = v
    return out

if __name__ == "__main__":
    print(pd.Series(probe({})).round(4).to_string())

def corr_vector(n_per_cell=10):
    """Mean 5-d mood change of correct_now (counterfactual twins, default simulator)."""
    vecs = []
    _a = M9.M9Student.apply
    def app2(self, action, c, u):
        if action in FEED and not getattr(self, "_cf", False):
            tw = copy.deepcopy(self); tw._cf = True; s0 = tw.state.copy(); _app(tw, "correct_now", c, u)
            vecs.append(tw.state - s0)
        return _app(self, action, c, u)
    M9.M9Student.apply = app2
    try:
        probe({}, n_per_cell)
    finally:
        M9.M9Student.apply = _a
    return np.mean(vecs, 0)
