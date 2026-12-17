"""Worked samples for the results report: one person per device, a short span, every stage kept.

For each device the frozen pipeline (same rules, models and heart-rate source as the final trust run) is run on one
recording; a 10-minute span with the most varied behaviours and decisions is kept:
  input_hr.csv     the heart-rate input as the framework received it (device or BeliefPPG), span only
  windows.csv      8-s windows: heart rate, motion, behaviour, every check (passed / failed / not available), grade, decision,
                   chest-strap reference (evaluation only)
  minutes.csv      the 1-min values the record receives, with reference
  records.json     the Open mHealth heart-rate 2.0 records of the span (minimal output, as delivered)
  info.json        dataset, person, device, span, heart-rate source, model
Writes output/final_run/samples/<key>/. Reads only; changes no rule, model or result.
Run: .venv/Scripts/python.exe -I src/build_samples.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from bhr import run, load_rules  # noqa: E402
from bhr.activity import data, model as M  # noqa: E402
from bhr.activity.features import INVARIANT  # noqa: E402
from bhr.adapters import load  # noqa: E402
from bhr.evaluation import trust as T  # noqa: E402

OUT = os.path.join(HERE, "..", "output", "final_run", "samples")
CLF = os.path.join(HERE, "..", "output", "classifier")
FINAL = os.path.join(HERE, "..", "models", "activity_rf_v1.pkl")
SPAN_MIN = 10

SAMPLES = [  # key, dataset, person, heart-rate source, aligned windows (as in evaluate_trust), model
    ("galaxy_watch", "galaxyppg_watch", "P02", "device", False, "final"),
    ("e4_galaxyppg", "galaxyppg_e4", "P02", "device", False, "final"),
    ("e4_dalia", "ppg_dalia", "S1", "device", True, "heldout"),
    ("shimmer_confirmation", "wrist_ppg_exercise", "s1_walk", "ppg", False, "final"),
]


def pick_span(m):
    """Start minute of the SPAN_MIN-minute span with the most distinct behaviour/decision pairs (reference required)."""
    ok = m.ref.notna().to_numpy(); best, best_i = -1, 0
    for i in range(max(len(m) - SPAN_MIN + 1, 1)):
        s = m.iloc[i:i + SPAN_MIN]
        score = len(set(zip(s.label, s.decision))) + len(set(s.true_label.dropna())) + 0.01 * ok[i:i + SPAN_MIN].sum()
        if score > best: best, best_i = score, i
    return best_i


def as_list(v):
    return ",".join(v) if isinstance(v, (list, tuple, np.ndarray)) else ("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))


def main():
    rules = load_rules(); final = M.load_model(FINAL)
    for key, ds, sid, src, aligned, which in SAMPLES:
        s = load(ds, sid)
        rec = s.for_framework(src)
        if src == "ppg":
            from bhr.hr_methods import beliefppg
            rec = beliefppg(rec)
        if which == "heldout":     # as T1: a classifier that never saw this person
            pooled = M.usable(pd.concat([data.build(d, CLF) for d in ("ppg_dalia", "wisdm2019", "pamap2")], ignore_index=True), INVARIANT)
            model = {"clf": M.fit(pooled[pooled.person != f"ppg_dalia:{sid}"], INVARIANT), "features": INVARIANT, "feature_set": "v1"}
        else:
            model = final
        res = run(rec, rules, model=model, add_to_store=False)
        w, m = T.annotate(res, s.truth, aligned_windows=aligned)
        i = pick_span(m); span = m.iloc[i:i + SPAN_MIN]; t0, t1 = float(span.t_start.min()), float(span.t_end.max())
        d = os.path.join(OUT, key); os.makedirs(d, exist_ok=True)
        hr = rec.hr[(rec.hr.t >= t0) & (rec.hr.t < t1)].copy()
        hr.to_csv(os.path.join(d, "input_hr.csv"), index=False)
        ws = w[(w.w_start >= t0) & (w.w_start < t1)].copy()
        for c in ("rules", "failed_checks", "unavailable_checks"):
            if c in ws: ws[c] = ws[c].map(as_list)
        ws.to_csv(os.path.join(d, "windows.csv"), index=False)
        ms = span.copy()
        for c in ("rules", "failed_checks", "unavailable_checks", "adjustments", "context_flags"):
            if c in ms: ms[c] = ms[c].map(as_list)
        ms.to_csv(os.path.join(d, "minutes.csv"), index=False)
        starts = {pd.Timestamp(u).isoformat().replace("+00:00", "Z") for u in span.utc_start}
        recs = [r for r in res.records if r["body"]["effective_time_frame"]["time_interval"]["start_date_time"] in starts]
        json.dump(recs, open(os.path.join(d, "records.json"), "w", encoding="utf8"), indent=1)
        info = {"key": key, "dataset": ds, "person": sid, "device": s.profile.device, "body_site": s.profile.body_site,
                "hr_source": s.profile.hr_source if src == "device" else "BeliefPPG from the raw wrist PPG",
                "model": "final classifier (models/activity_rf_v1.pkl)" if which == "final" else f"held-out classifier (never saw {sid})",
                "span_minutes": [int(i), int(i + len(span))], "span_s": [t0, t1], "recording_minutes": int(len(m)),
                "extension_errors": len(res.extension_errors), "records_in_span": len(recs),
                "minutes_in_span_by_decision": span.decision.value_counts().to_dict()}
        json.dump(info, open(os.path.join(d, "info.json"), "w", encoding="utf8"), indent=1, default=str)
        print(key, sid, "span", info["span_minutes"], info["minutes_in_span_by_decision"], "records", len(recs), flush=True)


if __name__ == "__main__":
    main()
