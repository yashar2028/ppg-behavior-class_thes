"""Trust evaluation of the framework against a reference heart rate (validation plan, 1 Dec 2026).

T1  PPG-DaLiA, E4's own heart rate, labels from person-held-out classifiers (model never saw the person), Q12 on
T2  same with the researchers' labels (true labels) – cost of recognition errors
T3  same as T1 with Q12 off – effect of the crossover check; tolerance sensitivity from T3 windows
T4  GalaxyPPG, Galaxy Watch and E4 own heart rate, final classifier (dataset never used for training), Q12 on / off
T5  GalaxyPPG, heart rate from raw PPG with BeliefPPG (watch and E4), same rules – heart-rate source comparison
T6  Confirmation dataset (PhysioNet 'Wrist PPG During Exercise', Shimmer3 wrist PPG, never used for any design decision):
    heart rate from raw PPG with BeliefPPG, final classifier, same rules
Output: output/trust/*.parquet (windows, minutes) and output/trust/results.json (written by summarise_trust.main()).
"""
import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bhr import run, load_rules
from bhr.activity import data, model as M
from bhr.activity.features import INVARIANT
from bhr.adapters import load, subjects
from bhr.evaluation import trust as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "output", "trust")
CLF = os.path.join(HERE, "..", "output", "classifier")
FINAL = os.path.join(HERE, "..", "models", "activity_rf_v1.pkl")
TOLS = [0.05, 0.1, 0.15, 0.2]


def rules_q12(on: bool):
    r = load_rules(); r = copy.deepcopy(r); r["quality"]["Q12_crossover"]["enabled"] = on
    return r


def model_dict(clf):
    return {"clf": clf, "features": INVARIANT, "feature_set": "v1"}


def true_epoch_labels(truth, duration_s):
    starts = np.arange(0.0, max(duration_s - 30, 0) + 1e-9, 30.0)
    labs, _ = data.epoch_labels(truth.activity, starts)
    return {float(s): l for s, l in zip(starts, labs) if l is not None}


def one(tag, session, rec, rules, model, aligned, epoch_labels=None):
    res = run(rec, rules, model=model, epoch_labels=epoch_labels, add_to_store=False)
    w, m = T.annotate(res, session.truth, aligned_windows=aligned)
    for df in (w, m): df.insert(0, "subject", session.subject); df.insert(0, "run", tag)
    return w, m


def collect(parts, name):
    w = pd.concat([p[0] for p in parts], ignore_index=True); m = pd.concat([p[1] for p in parts], ignore_index=True)
    w.drop(columns=["rules"]).assign(rules=w.rules.map(lambda r: ",".join(r))).to_parquet(os.path.join(OUT, f"windows_{name}.parquet"))
    m.drop(columns=["rules", "adjustments", "context_flags"], errors="ignore").to_parquet(os.path.join(OUT, f"minutes_{name}.parquet"))
    return w, m


def report(name, w, m):
    r = {"windows": T.summarise(w), "minutes": T.summarise(m)}
    s = r["windows"]
    print(f"{name:26s} win n={s['n_with_hr']:6d} share={s['share']} MAE retain/flag/discard="
          f"{[s['per_decision'].get(k, {}).get('mae') for k in ('retain', 'flag', 'discard')]} caught={s['large_errors_caught']} kept={s['good_values_kept']} "
          f"C1={s['C1_ordering']} C2={s['C2_retained_mape_le_10']} | min C1={r['minutes']['C1_ordering']} C2={r['minutes']['C2_retained_mape_le_10']}", flush=True)
    return r


def main():
    os.makedirs(OUT, exist_ok=True); res = {}
    # ---------------- PPG-DaLiA ----------------
    pooled = M.usable(pd.concat([data.build(d, CLF) for d in ("ppg_dalia", "wisdm2019", "pamap2")], ignore_index=True), INVARIANT)
    t1, t2, t3 = [], [], []
    for sid in subjects("ppg_dalia"):
        t = time.time()
        held = model_dict(M.fit(pooled[pooled.person != f"ppg_dalia:{sid}"], INVARIANT))
        s = load("ppg_dalia", sid); rec = s.for_framework("device")
        t1.append(one("T1", s, rec, rules_q12(True), held, True))
        t2.append(one("T2", s, rec, rules_q12(True), held, True, true_epoch_labels(s.truth, rec.duration_s())))
        t3.append(one("T3", s, rec, rules_q12(False), held, True))
        print(sid, f"{time.time() - t:.0f}s", flush=True)
    w1, m1 = collect(t1, "T1_dalia"); w2, m2 = collect(t2, "T2_dalia_truelabels"); w3, m3 = collect(t3, "T3_dalia_noQ12")
    res["T1_dalia"] = report("T1 DaLiA E4", w1, m1); res["T2_dalia_true_labels"] = report("T2 DaLiA true labels", w2, m2)
    res["T3_dalia_no_Q12"] = report("T3 DaLiA no Q12", w3, m3)
    res["T3_q12_tolerance"] = {str(tol): T.summarise(w3.assign(decision=T.regrade_q12(w3, tol))) for tol in TOLS}
    for tol in TOLS:
        s = res["T3_q12_tolerance"][str(tol)]; print("  Q12 tol", tol, "caught", s["large_errors_caught"], "kept", s["good_values_kept"], "MAE retain", s["per_decision"]["retain"]["mae"])
    res["T1_by_behaviour"] = T.by_behaviour(w1).to_dict()

    # ---------------- GalaxyPPG ----------------
    final = M.load_model(FINAL)
    for dev in ("galaxyppg_watch", "galaxyppg_e4"):
        on, off, bel = [], [], []
        for sid in subjects(dev):
            s = load(dev, sid)
            if s.recording.hr is not None and s.recording.hr.hr.notna().any():
                rec = s.for_framework("device")
                on.append(one("T4", s, rec, rules_q12(True), final, False)); off.append(one("T4off", s, rec, rules_q12(False), final, False))
            from bhr.hr_methods import beliefppg
            bel.append(one("T5", s, beliefppg(s.for_framework("ppg")), rules_q12(True), final, False))
            print(dev, sid, flush=True)
        w, m = collect(on, f"T4_{dev}"); res[f"T4_{dev}"] = report(f"T4 {dev}", w, m)
        res[f"T4_{dev}_by_behaviour"] = T.by_behaviour(w).to_dict()
        w, m = collect(off, f"T4_{dev}_noQ12"); res[f"T4_{dev}_no_Q12"] = report(f"T4 {dev} no Q12", w, m)
        w, m = collect(bel, f"T5_{dev}_beliefppg"); res[f"T5_{dev}_beliefppg"] = report(f"T5 {dev} BeliefPPG", w, m)
        res[f"T5_{dev}_by_behaviour"] = T.by_behaviour(w).to_dict()
    # ---------------- Confirmation dataset (D5) ----------------
    from bhr.hr_methods import beliefppg
    conf = []
    for sid in subjects("wrist_ppg_exercise"):
        s = load("wrist_ppg_exercise", sid)
        conf.append(one("T6", s, beliefppg(s.for_framework("ppg")), rules_q12(True), final, False))
        print("wrist_ppg_exercise", sid, flush=True)
    collect(conf, "T6_wrist_exercise_beliefppg")
    # results.json from the saved tables (one place for the summary; the earlier in-line dump failed on tuple keys)
    sys.path.insert(0, HERE)
    import summarise_trust
    summarise_trust.main()


if __name__ == "__main__":
    main()
