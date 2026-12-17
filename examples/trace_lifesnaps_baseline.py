"""Stage 4 (personal baseline) on real multi-week data: LifeSnaps, one person, Fitbit Sense (profile C).

Fitbit gives no raw motion, so the framework's own recognition cannot label sleep. Fitbit's own sleep stages are used as
the behaviour label instead (label source 2, 'device label', applied by recognition from 11 Dec 2026 on). Each night (Fitbit main sleep) is run through the framework in date order and
its minutes are added to the person's BaselineStore. From night 4 on (>= 3 earlier nights with >= 30 sleep minutes) the
sleep baseline exists. The last night is also re-run with a hypothetical tag '3 drinks' to show the alcohol adjustment.
Writes output/example_lifesnaps/nights.csv and last_night_minutes.csv.
"""
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from bhr import run, load_rules, BaselineStore
from bhr.adapters import load, subjects
from bhr.adapters.base import crop, label_map
from bhr.adapters.lifesnaps import PREP

OUT = os.path.join(HERE, "..", "output", "example_lifesnaps"); os.makedirs(OUT, exist_ok=True)
PERSON = subjects("lifesnaps")[0]
N_NIGHTS = 32
LMAP = label_map("lifesnaps_device")


def main_sleeps(uid):
    rows = []
    with open(os.path.join(PREP, "sleep.jsonl"), encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] == uid and r["data"].get("mainSleep"):
                d = r["data"]; rows.append((pd.Timestamp(d["startTime"]), pd.Timestamp(d["endTime"]), d.get("type")))
    return pd.DataFrame(rows, columns=["start", "end", "type"]).sort_values("start").reset_index(drop=True)


def epoch_labels_from_device(rec):
    dl = rec.device_labels[rec.device_labels.kind == "sleep_stage"]
    starts = np.arange(0.0, max(rec.duration_s() - 30, 0) + 1e-9, 30.0); out = {}
    for s0 in starts:
        mid = s0 + 15; hit = dl[(dl.t_start <= mid) & (dl.t_end > mid)]
        if len(hit): out[float(s0)] = LMAP.get(f"sleep:{hit.label.iloc[-1]}")       # short wakes come last and win
    return out


def main():
    rules = load_rules(); store = BaselineStore(rules)
    full = load("lifesnaps", PERSON); rec0 = full.recording; t0 = rec0.start_utc.tz_localize(None)
    nights = main_sleeps(PERSON).head(N_NIGHTS); rows = []
    for i, n in nights.iterrows():
        a, b = (n.start - t0).total_seconds(), (n.end - t0).total_seconds()
        rec = crop(rec0, a, b)
        res = run(rec, rules, store=store)
        m = res.minutes; sl = m[m.label == "sleep"]
        rhr = rec0.device_flags[(rec0.device_flags.kind == "resting_hr") & (rec0.device_flags.t >= b - 86400) & (rec0.device_flags.t < b + 86400)]
        src = res.epochs.label_source.value_counts().to_dict()
        rows.append({"night": i + 1, "label_sources": src, "decisions_sleep": sl.decision.value_counts().to_dict(), "start": n.start, "end": n.end, "fitbit_log": n.type, "minutes": len(m),
                     "sleep_minutes": len(sl), "grades_sleep": sl.grade.value_counts().to_dict(),
                     "median_sleep_hr": round(float(sl.hr.median()), 1) if len(sl) else None,
                     "baseline_median": round(float(sl.baseline_bpm.median()), 1) if sl.baseline_bpm.notna().any() else None,
                     "baseline_p10": round(float(sl.baseline_p10.median()), 1) if sl.baseline_p10.notna().any() else None,
                     "baseline_p90": round(float(sl.baseline_p90.median()), 1) if sl.baseline_p90.notna().any() else None,
                     "baseline_days": int(sl.baseline_days.max()) if len(sl) else 0,
                     "comparison": sl.baseline_comparison.value_counts().to_dict(),
                     "fitbit_resting_hr": round(float(rhr.value.iloc[-1]), 1) if len(rhr) else None})
        last_rec, last_res = rec, res
    nd = pd.DataFrame(rows); nd.to_csv(os.path.join(OUT, "nights.csv"), index=False)
    print(nd.drop(columns=["start", "end"]).to_string(index=False))
    m = last_res.minutes
    m.drop(columns=["adjustments", "context_flags"]).to_csv(os.path.join(OUT, "last_night_minutes.csv"), index=False)
    # scenario: the person tagged 3 drinks for the last night (usual: 0) -> alcohol adjustment (Grosicki 2026)
    tag = pd.DataFrame([{"kind": "alcohol_drinks", "t_start": 0.0, "t_end": last_rec.duration_s(), "value": 3}])
    store.minutes = store.minutes[store.minutes.utc_start < last_rec.start_utc]           # forget the untagged run of that night
    res2 = run(replace(last_rec, tags=tag), rules, store=store, add_to_store=False)
    m2 = res2.minutes[res2.minutes.label == "sleep"]
    print("\nlast night with tag '3 drinks':", m2.adjustments.iloc[0], "| expected median", round(m2.expected_bpm.median(), 1),
          "| comparison", m2.baseline_comparison.value_counts().to_dict())
    print("\nlast night, sample minutes:")
    print(m[["t_start", "label", "hr", "grade", "decision", "check_summary", "baseline_bpm", "baseline_p10", "baseline_p90", "deviation_bpm", "baseline_comparison"]]
          .iloc[::40].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
