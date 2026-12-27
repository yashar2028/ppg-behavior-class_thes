"""RQ4: are all records of the final setting valid, and how does the personal baseline develop over the nights of one person?

Usage: evaluate_records.py run <ppg_dalia | galaxyppg_watch | galaxyppg_e4> [workers];  evaluate_records.py baseline
Rules, models and code are those of the frozen run. Records are checked against Open mHealth heart-rate 2.0 (schemas/omh) and
the schema of the extension. 'baseline' repeats examples/trace_lifesnaps_baseline.py without the night that the Fitbit export
lists twice (4 June 2021), so 31 different nights. Output: output/records/<dataset>.json, baseline_nights.csv, baseline_minutes.parquet
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "examples")]
import evaluate_less_context as L
import evaluate_trust as E
from bhr import BaselineStore, load_rules, omh, run
from bhr.adapters import load
from bhr.adapters.base import crop

OUT = os.path.join(HERE, "..", "output", "records"); SCHEMA = os.path.join(HERE, "..", "schemas", "omh")


def check(recs):
    a, b = omh.validate_omh(recs, SCHEMA), omh.validate_extension(recs)
    return {"records": len(recs), "omh_errors": len(a), "extension_errors": len(b), "first": (a + b)[:2]}


def person(a):
    ds, sid = a; s = E.load(ds, sid)
    if s.recording.hr is None or not s.recording.hr.hr.notna().any(): return None
    res = run(s.for_framework("device"), E.rules_q12(True), model=L.models(ds, sid)[0], add_to_store=False); m = res.minutes
    return {"subject": sid, "minutes": len(m), "decisions": m.decision.value_counts().to_dict(), "not_discarded_with_hr": int((m.decision.ne("discard") & m.hr.notna()).sum()), **check(res.records)}


def baseline():
    import trace_lifesnaps_baseline as B
    rules = load_rules(); store = BaselineStore(rules); rec0 = load("lifesnaps", B.PERSON).recording; t0 = rec0.start_utc.tz_localize(None)
    n0 = B.main_sleeps(B.PERSON).head(B.N_NIGHTS); nights = n0.drop_duplicates(["start", "end"]).reset_index(drop=True); rows, mins, recs = [], [], []
    for i, n in nights.iterrows():
        res = run(crop(rec0, (n.start - t0).total_seconds(), (n.end - t0).total_seconds()), rules, store=store); m = res.minutes.assign(night=i + 1); s = m[m.label == "sleep"]
        c = s.baseline_comparison.value_counts(); k = int(s.baseline_bpm.notna().sum()); recs += res.records; mins.append(m[["night", "t_start", "label", "hr", "decision", "baseline_bpm", "baseline_p10", "baseline_p90", "baseline_comparison"]])
        rows.append({"night": i + 1, "start": n.start, "end": n.end, "sleep_minutes": len(s), "median_hr": s.hr.median(), "baseline_median": s.baseline_bpm.median(), "p10": s.baseline_p10.median(), "p90": s.baseline_p90.median(),
                     "days": int(s.baseline_days.max()), "compared": k, "within": int(c.get("within usual range", 0)), "above": int(c.get("above usual range", 0)), "below": int(c.get("below usual range", 0)), "decisions": m.decision.value_counts().to_dict()})
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "baseline_nights.csv"), index=False); pd.concat(mins, ignore_index=True).to_parquet(os.path.join(OUT, "baseline_minutes.parquet"))
    pd.set_option("display.width", 250, "display.max_columns", 30); print("listed", len(n0), "different", len(nights)); print(d.round(1).to_string(index=False)); print(d[["compared", "within", "above", "below"]].sum().to_dict())
    r = check(recs); r["comparison"] = pd.Series([x["body"]["x_behaviour_context"]["baseline_comparison"] for x in recs]).value_counts().to_dict(); json.dump(r, open(os.path.join(OUT, "baseline_records.json"), "w"), indent=1); print(r)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "baseline": baseline()
    else:
        ds = sys.argv[2]
        with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as ex: r = [x for x in ex.map(person, [(ds, s) for s in E.subjects(ds)]) if x is not None]
        json.dump(r, open(os.path.join(OUT, f"{ds}.json"), "w"), indent=1); d = pd.DataFrame(r)
        print(ds, len(d), d[["minutes", "not_discarded_with_hr", "records", "omh_errors", "extension_errors"]].sum().to_dict(), pd.DataFrame(list(d.decisions)).sum().to_dict(), [x["first"] for x in r if x["first"]][:2])
