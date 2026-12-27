"""Timing check: BeliefPPG runs (T5, T6) again with the corrected time stamp. Frozen code and output/trust stay untouched.

beliefppg 0.3.1 stamps prediction k as k*2 .. k*2+2 s. The model reads 20 s (7 frames of 8 s, 2-s steps) and is trained on the label
of the last frame (datasets/pipeline_generator.py, prepare_session_labels), so prediction k belongs to k*2+12 .. k*2+20 s: +15 s.
Usage: check_timing_beliefppg.py <galaxyppg_watch | galaxyppg_e4 | wrist_ppg_exercise> <part> <parts>
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_trust as E
from bhr.hr_methods import beliefppg

SHIFT_S = 15.0
NAME = {"galaxyppg_watch": "T5_galaxyppg_watch_beliefppg", "galaxyppg_e4": "T5_galaxyppg_e4_beliefppg", "wrist_ppg_exercise": "T6_wrist_exercise_beliefppg"}

if __name__ == "__main__":
    ds, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    E.OUT = os.path.join(E.HERE, "..", "output", "timing", "beliefppg_fixed"); os.makedirs(E.OUT, exist_ok=True)
    model = E.M.load_model(E.FINAL); res = []
    for sid in E.subjects(ds)[part::parts]:
        s = E.load(ds, sid); rec = beliefppg(s.for_framework("ppg")); rec.hr["t"] += SHIFT_S
        res.append(E.one("T6" if "T6" in NAME[ds] else "T5", s, rec, E.rules_q12(True), model, False)); print(ds, sid, flush=True)
    E.collect(res, f"{NAME[ds]}.part{part}")
