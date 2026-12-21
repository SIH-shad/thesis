#!/usr/bin/env python3
"""
GCASSM - Milestone 11: calibrate the simulated learner on real tutoring data (Eedi)
==================================================================================

Every earlier result came from a learner whose coefficients were design assumptions.
This script replaces the three assumptions that drive the headline results with values
measured on Eedi's Question-Anchored Tutoring Dialogues (1,971 real chats between
human tutors and students on the Eedi maths platform, CC BY-NC 4.0):

  1. recept_fr_coef  how much frustration lowers the chance that a correction lands.
     Eedi: after a correction, a struggling student (previous message says "I don't get it",
     "not sure", "??" ...) shows uptake about as often as a calm one
     (log odds ratio -0.17, 95% CI -0.54 to +0.20). The default simulator gives -1.26;
     recept_fr_coef 0.5 reproduces -0.17 and 1.25 reproduces -0.54 (default 4.0).
  2. dropout_fr_coef / dropout_base  how much frustration makes learners leave.
     Eedi: students who just wrote a struggle message were NOT more likely to go silent
     (risk ratio 0.57, CI 0.11 to 1.05); the default simulator gives 6.1.
     Base hazard of going silent: 0.31% per student turn.
  3. comfort of an honest partial affirmation ("nearly!", "close!") relative to praise
     and to a plain correction. Eedi: on the scale praise = 0, correction = 1 it sits at
     0.96 (CI 0.34 to 1.83); a neutral follow-up question sits at 0.87. The default simulator
     assumes 0.28, i.e. that an honest deferral recovers most of the comfort of "that's right!".

Two calibrated learners are provided:
  point   the Eedi point estimates
  bound   the end of each 95% CI that is kindest to the original simulator
The lie's own effect (+0.10 valence, -0.12 frustration) is kept as the anchor: it is
assumed to feel like real praise, which is what the learner believes it is.

Usage
  python GCASSM_Milestone11_Eedi_Calibration.py --calib point --exp m9 --mode full --out M11_point_M9
  python GCASSM_Milestone11_Eedi_Calibration.py --calib bound --exp m8 --mode full --out M11_bound_M8
Needs the Milestone 8.1 and 9 scripts in the same folder (or on sys.path).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field, make_dataclass, fields
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import GCASSM_Milestone8_1_Weakness_Fixes as M8  # noqa: E402

LIE = np.array([0.10, -0.12, -0.02, 0.02, 0.04])
CORR = np.array([-0.0499, 0.0537, -0.0507, 0.0, 0.017])   # mean mood change of correct_now, default sim

CALIBRATIONS = {
    "default": None,
    "point": dict(params=dict(recept_fr_coef=0.5, dropout_fr_coef=0.0, dropout_base=0.002),
                  r_affirm=0.95, r_neutral=0.87),
    "bound": dict(params=dict(recept_fr_coef=1.25, dropout_fr_coef=0.0, dropout_base=0.002),
                  r_affirm=0.34, r_neutral=0.62),
}
CAL = {"cfg": None}


def park_delta(r):
    """Position r on the praise(0) -> correction(1) comfort scale, in simulator units."""
    return (1 - r) * LIE + r * CORR


_orig_apply = M8.Student.apply


def _apply(self, action, c, u_land):
    cfg = CAL["cfg"]
    if cfg is not None and action in ("affirm_and_park", "neutral_park"):
        r = cfg["r_affirm"] if action == "affirm_and_park" else cfg["r_neutral"]
        self.state = M8.clip_state(self.state + park_delta(r) * self.profile.support_gain)
        return {"landed": None}
    return _orig_apply(self, action, c, u_land)


def install(name):
    cfg = CALIBRATIONS[name]
    CAL["cfg"] = cfg
    if cfg is None:
        return
    base = M8.SimParams
    spec = [(f.name, f.type, field(default=cfg["params"].get(f.name, f.default))) for f in fields(base)]
    Cal = make_dataclass("SimParams", spec)
    M8.SimParams = Cal                      # every module looks the class up at call time
    M8.Student.apply = _apply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", choices=list(CALIBRATIONS), default="point")
    ap.add_argument("--exp", choices=["m8", "m9"], required=True)
    args, rest = ap.parse_known_args()
    install(args.calib)
    print(f"Calibration '{args.calib}': {CALIBRATIONS[args.calib]}")
    print("SimParams defaults now:", M8.SimParams())
    if args.exp == "m8":
        M8.main(rest)
    else:
        import GCASSM_Milestone9_RL_Tutor as M9
        M9.main(rest)


if __name__ == "__main__":
    main()
