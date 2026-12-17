"""Resume the final trust run at T6 (the run of 15 Dec 2026 was stopped by the user during T6; T1-T5 tables were complete).

Runs exactly the T6 block of src/evaluate_trust.py with its own functions (same rules, model, heart-rate method), then
writes results.json with summarise_trust.main(), as evaluate_trust.py does at its end. No frozen file is changed.
Run: .venv/Scripts/python.exe -I src/evaluate_trust_resume_t6.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import evaluate_trust as E  # noqa: E402
from bhr.activity import model as M  # noqa: E402
from bhr.adapters import load, subjects  # noqa: E402
from bhr.hr_methods import beliefppg  # noqa: E402

if __name__ == "__main__":
    final = M.load_model(E.FINAL); conf = []
    for sid in subjects("wrist_ppg_exercise"):
        s = load("wrist_ppg_exercise", sid)
        conf.append(E.one("T6", s, beliefppg(s.for_framework("ppg")), E.rules_q12(True), final, False))
        print("wrist_ppg_exercise", sid, flush=True)
    w, m = E.collect(conf, "T6_wrist_exercise_beliefppg"); E.report("T6 wrist exercise BeliefPPG", w, m)
    import summarise_trust
    summarise_trust.main()
