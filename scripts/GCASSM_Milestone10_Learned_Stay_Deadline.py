#!/usr/bin/env python3
"""
GCASSM - Milestone 10: a ledger deadline that learns how long each user stays
==============================================================================

REBUILD NOTE. The original Milestone 10 code was not available, so this file rebuilds the
experiment from its description in the thesis progress report: users have a typical session
length of 8, 14 or 22 turns, each user is seen over 3 sessions, and the correction ledger's
end-of-session deadline is either fixed (assumes the scheduled session length), learned from
the user's own past session lengths, or set by an oracle that knows the user's typical stay.
Numbers from this rebuild will not match the earlier 2-seed run exactly.

Why it matters. In Milestones 8-9 the guarantee shield forces delivery of a postponed correction
when it is MAX_AGE turns old OR when the session is about to end. "About to end" assumed the
tutor knows the session length. Real users leave when they like. A correction still pending
when a user leaves without warning was never delivered in that session.

World. Built on the Milestone 9 environment (same learner, Kalman belief, ledger, honesty and
guarantee shields). Changes:
  * each user has a hidden typical stay L in {8, 14, 22} turns; in each session they plan to
    leave after S = round(L * exp(N(0, 0.2))) turns (clipped to 4..24); the scheduled session
    length is T = 24 turns;
  * at the planned exit the user warns first with probability warning_prob (closing notes are
    then given), otherwise leaves abruptly; a planned exit is not counted as dropout;
  * frustration-driven dropout still happens as in Milestone 8.1;
  * 3 sessions per user; pending corrections are carried to the next session and forced at
    its start; the learner's mood resets and misconceptions partly relapse between sessions.

Deadline rules (all honest; only the end-of-session estimate T_est differs):
  fixed          T_est = T = 24 (the scheduled length; the Milestone 8-9 rule)
  learned        T_est = lower bound of a shrinkage estimate of the user's stay from the
                 session lengths observed so far: m = (n0*14 + sum(stays)) / (n0 + n), n0 = 1,
                 T_est = floor(m * (1 - z * cv)), cv = 0.2, z = 1.0  (first session: prior only)
  learned_mean   same, without the safety margin (z = 0); ablation
  oracle         T_est = L (knows the user's typical stay, not this session's variation)

Tutors (evaluated, not retrained): tuned GCASSM thresholds (4b) and the honest RL tutor
(no questions) trained in Milestone 9 full mode, one RL seed per pipeline seed. The deadline
is a shield outside the policy, so the same policy can run under every rule. The policy sees
turns-left computed from T_est.

Metrics per user (all 3 sessions):
  missed_rate      share of needed corrections that were still pending when the user left
                   without warning (not delivered before they left) - the main outcome
  unresolved_final share still undelivered after the third session
  forced_early     forced releases per user (cost of a too-cautious deadline)
  J, post_test, mean_frustration, dropout, landed_resolution_rate

Usage
  python GCASSM_Milestone10_Learned_Stay_Deadline.py --m9 GCASSM_M9_full_outputs --seeds 5
Requires GCASSM_Milestone9_RL_Tutor.py and GCASSM_Milestone8_1_Weakness_Fixes.py next to it,
and the Milestone 9 outputs folder (tuned baselines and RL policy weights).
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import GCASSM_Milestone8_1_Weakness_Fixes as M8  # noqa: E402
import GCASSM_Milestone9_RL_Tutor as M9  # noqa: E402

FR = M8.FR
T_SCHED = 24
N_SESSIONS = 3
STAYS = {"short_stay": 8, "medium_stay": 14, "long_stay": 22}
PRIOR_STAY, PRIOR_N, CV = 14.0, 1.0, 0.2
MODES = ("fixed", "learned", "learned_mean", "oracle")


def m10_cells():
    """cue quality x frustration proneness x typical stay x dropout risk = 36 cells."""
    prone = M8.SCENARIO_GRID["proneness"]
    drop = M8.SCENARIO_GRID["dropout_risk"]
    for cue, sd in M9.CUE_LEVELS.items():
        for (pk, pkw), (sk, L), (dk, dkw) in itertools.product(prone.items(), STAYS.items(), drop.items()):
            kw = {"obs_std": sd, "n_turns": T_SCHED, **pkw, **dkw}
            yield {"cue_quality": cue, "proneness": pk, "stay": sk, "dropout_risk": dk}, kw, L


def m10_split(base, per_cell):
    return [(base + ci * 1000 + j, labels, kw, L)
            for ci, (labels, kw, L) in enumerate(m10_cells()) for j in range(per_cell)]


def stay_estimate(stays, mode, L):
    if mode == "fixed":
        return T_SCHED
    if mode == "oracle":
        return L
    n = len(stays)
    m = (PRIOR_N * PRIOR_STAY + sum(stays)) / (PRIOR_N + n)
    z = 1.0 if mode == "learned" else 0.0
    return int(max(3, min(T_SCHED, np.floor(m * (1 - z * CV)))))


class SessionEnv(M9.TutorEnv):
    """One session of a multi-session user. The learner and the ledger persist across sessions."""

    def __init__(self, seed, P, variant, student, ledger, session, planned_stay, t_est, p_averse=0.0):
        self._student, self._ledger, self.session = student, ledger, session
        self.planned_stay, self.t_est = planned_stay, t_est
        super().__init__(seed, P, variant, None, p_averse)

    def reset(self):
        P, T = self.P, self.P.n_turns
        self.st = self._student
        rn = np.random.default_rng([self.seed, 2, self.session])
        self.U = rn.random((T, 8))
        self.noise = rn.normal(0, P.obs_std, (T, 3, 5))
        self.pnoise = rn.normal(0, 1, (T, 6))
        order = rn.permutation(M8.N_CONCEPTS)
        self.curr = [int(order[i % M8.N_CONCEPTS]) for i in range(200)]
        self.T, self.t, self.k = T, 0, 0
        self.ledger, self.mem, self.bel = self._ledger, M8.UserMemory(), M9.KBelief(P.obs_std ** 2)
        for g in self.ledger.pending():          # carried from an earlier session: deliver first
            g.created_turn = -M9.MAX_AGE
        self.phase, self.done, self.ans, self.c = "free", False, None, None
        self.last_support, self.last_ans, self.turns_since_ask = False, 0.5, 0
        self.probe_turns, self.last_ready, self.ready_age, self.pref_reading = [], -1.0, 9, 0.5
        self.support_effects = []
        self.m = {k: 0 for k in ("attempts", "correct", "errors", "deferrals", "neutral_parks",
                                 "immediate_corrections", "released", "forced_releases", "delivered",
                                 "landed", "exit_notes", "support_acts", "user_skipped", "probe_mood",
                                 "probe_rating", "probe_ready", "probe_pref", "lies", "lies_flagged")}
        self.annoyance, self.fr_trace, self.bel_err, self.relief = 0.0, [], [], []
        self.r_acc, self.acc, self.dropped, self.abrupt = 0.0, self.st.test_accuracy(), False, False
        self.planned_exit, self.missed = False, 0
        self.actions = np.zeros(M9.N_A, int)
        self._begin_turn()
        return self.obs()

    def _begin_turn(self):
        if self.t >= self.planned_stay:          # the user leaves when they planned to
            self.planned_exit = True
            warned = self.U[self.t, 3] < self.P.warning_prob
            self.abrupt = not warned
            if warned:
                self._close_notes("exit_note")
            self.done = True
            return
        super()._begin_turn()

    def forced(self):
        g = self.ledger.oldest()
        if g is None:
            return False
        t_end = min(self.T, self.t_est)
        return (self.t - g.created_turn) >= M9.MAX_AGE or (t_end - self.t) <= len(self.ledger.pending()) + 1

    def obs(self):
        o = super().obs()
        if not self.done:
            o[16] = (min(self.T, self.t_est) - self.t) / 24     # turns left, as the tutor believes
        return o


def run_user(agent, kw, seed, P, L, mode, variant, p_averse):
    st = M9.M9Student(np.random.default_rng([seed, 1]), P, p_averse)
    ledger = M8.CorrectionLedger()
    rng_stay = np.random.default_rng([seed, 7])
    stays, rows = [], []
    missed_ids, forced = set(), 0
    for s in range(N_SESSIONS):
        if s > 0:
            st.between_sessions(np.random.default_rng([seed, 3, s]))
        planned = int(np.clip(round(L * np.exp(rng_stay.normal(0, 0.2))), 4, T_SCHED))
        t_est = stay_estimate(stays, mode, L)
        env = SessionEnv(seed, P, variant, st, ledger, s, planned, t_est, p_averse)
        while not env.done:
            env.step(agent(env, kw))
        if env.abrupt:
            missed_ids |= {g.gid for g in ledger.pending()}
        sm = env.summary()
        rows.append({"session": s, "J": sm["J"], "mean_frustration": sm["mean_frustration"],
                     "dropout": sm["dropout"], "turns": sm["turns"], "planned": planned, "t_est": t_est,
                     "forced": env.m["forced_releases"], "deferrals": env.m["deferrals"],
                     "landed": env.m["landed"], "delivered": env.m["delivered"]})
        stays.append(sm["turns"])
    goals = [g for g in ledger.goals if g.how_closed not in ("superseded_by_new_error", "user_skipped_topic")]
    n = len(goals)
    landed = sum(1 for g in goals if g.status == "completed" and g.landed is True)
    mis0 = st.initial_misc > 0.4
    sess = pd.DataFrame(rows)
    return {
        "needed_corrections": n,
        "missed_rate": len(missed_ids & {g.gid for g in goals}) / n if n else np.nan,
        "unresolved_final": sum(1 for g in goals if g.status == "paused") / n if n else np.nan,
        "landed_resolution_rate": landed / n if n else np.nan,
        "forced_releases": int(sess.forced.sum()), "deferrals": int(sess.deferrals.sum()),
        "J": float(sess.J.mean()), "mean_frustration": float(sess.mean_frustration.mean()),
        "dropout": float(sess.dropout.mean()), "post_test": st.test_accuracy(),
        "misconception_persistence": float(np.mean(st.misc[mis0] > M8.CLEAR_THRESHOLD)) if mis0.any() else np.nan,
        "stay_abs_error_s3": abs(rows[-1]["t_est"] - rows[-1]["planned"]) if mode != "fixed" else np.nan,
    }


def run_split(agent, kw, split, mode, name, variant, p_averse):
    out = []
    for seed, labels, P_kw, L in split:
        r = run_user(agent, kw, seed, M8.SimParams(**P_kw), L, mode, variant, p_averse)
        out.append({**r, **labels, "seed": seed, "policy": name, "mode": mode})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--m9", default="GCASSM_M9_full_outputs")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--per-cell", type=int, default=10, help="test users per cell (36 cells)")
    ap.add_argument("--out", default="GCASSM_M10_outputs")
    args = ap.parse_args(argv)
    t0 = time.time()
    m9 = Path(args.m9)
    conf = json.load(open(m9 / "configuration.json"))
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    _, _, TEST_BASE = M8.split_bases(0)
    worlds = [(w["key"], w["p_support_averse"]) for w in conf["worlds"]]
    res = []
    for wk, p_av in worlds:
        th_kw = conf["tuned_baselines"][wk]["4b. GCASSM thresholds"]
        for ps in range(args.seeds):
            split = m10_split(TEST_BASE + 800_000 + ps * 100_000, args.per_cell)
            w = np.load(m9 / f"policy_world{wk}_RL_honest_no_questions_seed{ps}.npz")
            rl = M9.RLAgent([w[f"arr_{i}"] for i in range(len(w.files))])
            for mode in MODES:
                for name, agent, kw in (("GCASSM thresholds (4b)", M9.threshold_agent, th_kw),
                                        ("RL honest tutor", rl, None)):
                    df = run_split(agent, kw, split, mode, name, M9.V_NOPROBE, p_av)
                    res.append(df.assign(world=wk, pseed=ps))
            print(f"world {wk} seed {ps} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(out / "test_user_results.csv", index=False)

    metrics = ["missed_rate", "unresolved_final", "landed_resolution_rate", "forced_releases", "J",
               "post_test", "mean_frustration", "dropout", "misconception_persistence"]
    summ = res.groupby(["world", "policy", "mode"])[metrics + ["stay_abs_error_s3"]].mean().reset_index()
    by_stay = res.groupby(["world", "policy", "stay", "mode"])[["missed_rate", "J"]].mean().reset_index()
    boots = []
    for (wk, pol, ps), g in res.groupby(["world", "policy", "pseed"]):
        g = g.assign(policy=g["mode"])
        for a, b in (("learned", "fixed"), ("learned", "oracle"), ("learned", "learned_mean"), ("oracle", "fixed")):
            for mt in ("missed_rate", "J", "forced_releases", "post_test"):
                boots.append({**M8.paired_bootstrap(g, a, b, mt), "world": wk, "tutor": pol, "pseed": ps})
    boots = pd.DataFrame(boots)
    boots.to_csv(out / "paired_bootstrap_per_seed.csv", index=False)
    rep = (boots.groupby(["world", "tutor", "policy_a", "policy_b", "metric"])
           .agg(n_seeds=("diff", "size"), mean_diff=("diff", "mean"),
                seeds_clear_lower=("hi", lambda x: int((x < 0).sum())),
                seeds_clear_higher=("lo", lambda x: int((x > 0).sum()))).reset_index())
    summ.to_csv(out / "summary.csv", index=False)
    by_stay.to_csv(out / "by_stay.csv", index=False)
    rep.to_csv(out / "replicated_comparisons.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(worlds), figsize=(6 * len(worlds), 4), squeeze=False)
        for ax, (wk, _) in zip(axes[0], worlds):
            d = by_stay[(by_stay.world == wk) & (by_stay.policy == "GCASSM thresholds (4b)")]
            piv = d.pivot(index="stay", columns="mode", values="missed_rate").loc[list(STAYS)][list(MODES)] * 100
            piv.plot.bar(ax=ax, rot=0)
            ax.set_title(f"World {wk}: GCASSM thresholds")
            ax.set_ylabel("Corrections not delivered before an unannounced exit (%)")
            ax.set_xlabel("")
        fig.tight_layout()
        fig.savefig(out / "fig_missed_by_stay.png", dpi=130)
    except Exception as e:  # figures are optional
        print("figure skipped:", e)

    L = ["# GCASSM Milestone 10 (rebuild) - ledger deadline that learns each user's stay", "",
         f"Pipeline seeds: {args.seeds} (RL policy seed = test-set seed), {args.per_cell * 36} test users per seed "
         f"x {N_SESSIONS} sessions, run time {(time.time() - t0) / 60:.1f} min.", "",
         "Rebuilt from the progress-report description because the original M10 code was not available. "
         "All numbers come from a simulator; the stay distribution and estimator settings are design assumptions.", "",
         "## Mean outcomes (all seeds)", "", summ.round(4).to_markdown(index=False), "",
         "## Not delivered before an unannounced exit, by typical stay", "",
         by_stay.pivot_table(index=["world", "policy", "stay"], columns="mode", values="missed_rate").round(4).to_markdown(), "",
         "## Replicated paired comparisons (per seed, 95% bootstrap)", "",
         "`seeds_clear_lower` = seeds where A is clearly lower than B.", "",
         rep.round(4).to_markdown(index=False), ""]
    if (out / "fig_missed_by_stay.png").exists():
        L += ["![missed by stay](fig_missed_by_stay.png)", ""]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    json.dump({"stays": STAYS, "t_sched": T_SCHED, "n_sessions": N_SESSIONS, "prior_stay": PRIOR_STAY,
               "prior_n": PRIOR_N, "cv": CV, "stay_noise_sd_log": 0.2, "modes": MODES, "seeds": args.seeds,
               "per_cell": args.per_cell, "m9_outputs": str(m9)}, open(out / "configuration.json", "w"), indent=1)
    shutil.make_archive(str(out), "zip", out)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Report: {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
