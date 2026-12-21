"""Calibration statistics from Eedi dialogues, with dialogue-cluster bootstrap CIs."""
import sys, json
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
DATA = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("eedi_data")   # folder with the parquet files
OUT = Path(__file__).resolve().parent
import label, eedi_events as E

def logit_fit(X, y, l2=1e-3, it=50):
    X = np.column_stack([np.ones(len(X)), X]); w = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) + l2 * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(len(w)); w -= np.linalg.solve(H, g)
    return w

def stats(ev, ex):
    out = {}
    # reactions to a student answer (pre turn is an answer, not struggle) - like-for-like comparison
    a = ev[ev.pre_answer & ~ev.pre_struggle]
    for act in ["praise", "correction", "partial_affirm", "question"]:
        out[f"ans_{act}_n"] = int((a.act == act).sum())
        out[f"ans_{act}_struggle"] = float(a.loc[a.act == act, "post_struggle"].mean())
        out[f"ans_{act}_positive"] = float(a.loc[a.act == act, "post_pos"].mean())
    # all events: adjusted contrasts via logistic regression on post_struggle
    acts = ["correction", "partial_affirm", "support", "question", "other"]   # praise = reference
    X = np.column_stack([(ev.act == k).values for k in acts] + [ev.pre_struggle.values, ev.pre_answer.values]).astype(float)
    w = logit_fit(X, ev.post_struggle.values.astype(float))
    base = w[0]
    p = lambda z: float(1 / (1 + np.exp(-z)))
    out["adj_p_praise"] = p(base)
    for i, k in enumerate(acts):
        out[f"adj_p_{k}"] = p(base + w[1 + i])
    # receptivity: correction lands (uptake, no struggle next) vs struggle before
    c = ev[ev.act.isin(["correction", "partial_affirm"])]
    land = (c.post_uptake | c.post_answer) & ~c.post_struggle
    out["land_rate"] = float(land.mean())
    out["land_if_calm"] = float(land[~c.pre_struggle].mean())
    out["land_if_struggling"] = float(land[c.pre_struggle].mean())
    out["n_corr_struggling"] = int(c.pre_struggle.sum()); out["n_corr"] = int(len(c))
    lo = lambda q: np.log(q / (1 - q))
    out["land_logOR_struggle"] = lo(out["land_if_struggling"]) - lo(out["land_if_calm"])
    # leaving: per student turn, hazard of being the student's last turn followed by an unanswered tutor
    out["exit_dialogue_share"] = float(ex.groupby("iid").exit.max().mean())
    out["exit_hazard"] = float(ex.exit.mean())
    out["exit_if_struggle"] = float(ex.exit[ex.struggle].mean())
    out["exit_if_calm"] = float(ex.exit[~ex.struggle].mean())
    out["exit_RR_struggle"] = out["exit_if_struggle"] / max(out["exit_if_calm"], 1e-9)
    out["struggle_share_student_turns"] = float(ex.struggle.mean())
    # struggle persistence (next student turn struggling | this one struggling)
    return out

def boot(ev, ex, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    ids = ev.iid.unique(); evg = dict(tuple(ev.groupby("iid"))); exg = dict(tuple(ex.groupby("iid")))
    rows = []
    for b in range(B):
        s = rng.choice(ids, len(ids))
        rows.append(stats(pd.concat([evg[i] for i in s]), pd.concat([exg[i] for i in s if i in exg])))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    d = label.load([DATA / "anchored-dialogues_train.parquet", DATA / "anchored-dialogues_test.parquet"])
    t = E.collapse(d); ev = E.events(t); ex = E.exits(t)
    ev.to_csv(OUT / "eedi_events.csv", index=False); ex.to_csv(OUT / "eedi_exits.csv", index=False)
    pt = stats(ev, ex); bs = boot(ev, ex, B=int(sys.argv[1]) if len(sys.argv) > 1 else 500)
    res = pd.DataFrame({"estimate": pt, "lo": bs.quantile(0.025), "hi": bs.quantile(0.975)})
    bs.to_csv(OUT / "eedi_boot.csv", index=False)
    res.to_csv(OUT / "eedi_stats.csv")
    pd.set_option("display.width", 200); print(res.round(4).to_string())
