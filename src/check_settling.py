"""Check the baseline reference conditions (rules.json baseline.settling) on LifeSnaps (Fitbit Sense, 71 people, months).

Two questions, both about physiology at rest (not about device accuracy, so the device's own HR is enough here):
  A. Settling (Speed 2023): after movement stops, how many still minutes until HR stops falling?
  B. Post-exercise (Presby 2023): is HR at rest still raised up to 210 min after a logged exercise, and for which kinds?
Still = 0 steps in the minute (Fitbit per-minute steps; a minute with HR but no step row counts as 0 – see per_minute). Daytime only (08:00-21:59 local), so sleep does not mix in.
Exercise events = Fitbit exercise log (auto-detected or tracker), mapped with label_map 'lifesnaps_device'.
Intensity = Fitbit's own activityLevel minutes: 'vigorous-ish' if >= 10 'very active' minutes in the event (assumption).
Statistics: per person first (mean per bin), then mean and 95% CI across people (no pseudo-replication of minutes).
Writes output/settling/settling_curve.csv, post_exercise.csv and summary.json.
Run: .venv/Scripts/python.exe -I src/check_settling.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from bhr.adapters.base import label_map  # noqa: E402

PREP = os.path.join(ROOT, "..", "Data", "prepared", "lifesnaps")
OUT = os.path.join(ROOT, "output", "settling"); os.makedirs(OUT, exist_ok=True)
LMAP = label_map("lifesnaps_device")
BINS = [0, 30, 60, 90, 120, 150, 180, 210, 240, 300]          # minutes since the exercise ended
REF_MIN = 300                                                    # reference: settled rest > 300 min after (or no) exercise


def per_minute():
    hr = pq.read_table(os.path.join(PREP, "heart_rate.parquet"), columns=["id", "datetime_local", "bpm"]).to_pandas()
    hr["t"] = pd.to_datetime(hr.datetime_local, format="mixed").dt.floor("min")
    hr = hr.groupby(["id", "t"]).bpm.median().rename("hr")
    st = pq.read_table(os.path.join(PREP, "steps.parquet")).to_pandas()
    st["t"] = pd.to_datetime(st.datetime_local, format="mixed").dt.floor("min")
    st = st.groupby(["id", "t"]).steps.sum()
    m = pd.concat([hr, st], axis=1, join="outer").reset_index()
    m = m[m.hr.notna()].copy()                                               # a minute exists if the watch gave HR
    m["steps_row"] = m.steps.notna()
    # LifeSnaps stores per-minute steps sparsely: still minutes mostly have no row. Checked 11 Dec 2026 on 8 people:
    # minutes without a row have the lowest HR (night median 65 vs 78 bpm for explicit zeros, 89 with steps), so a
    # missing row while HR is present is read as 0 steps [assumption, evidence above].
    m["steps"] = m.steps.fillna(0.0)
    return m


def exercises():
    rows = []
    with open(os.path.join(PREP, "exercise.jsonl"), encoding="utf8") as f:
        for line in f:
            r = json.loads(line); d = r["data"]
            start = pd.Timestamp(d["startTime"]).tz_localize(None); dur = float(d.get("duration", 0)) / 60000
            very = sum(a["minutes"] for a in d.get("activityLevel", []) if a.get("name") == "very")
            rows.append({"id": r["id"], "start": start, "end": start + pd.Timedelta(minutes=dur), "name": d.get("activityName"),
                         "label": LMAP.get(f"exercise:{d.get('activityName')}", "unknown"), "very_min": very, "dur_min": dur})
    ex = pd.DataFrame(rows)
    ex["vigorous"] = ex.very_min >= 10
    return ex.sort_values(["id", "end"])


def annotate(m, ex):
    """still run length before each minute, and minutes since the last exercise ended (with its label/intensity)."""
    m = m.sort_values(["id", "t"]).reset_index(drop=True)
    m["still"] = m.steps == 0
    gap = m.groupby("id").t.diff().dt.total_seconds().div(60)
    new_run = (~m.still) | m.still.ne(m.still.shift()) | (gap > 1) | m.id.ne(m.id.shift())
    run_id = new_run.cumsum()
    m["still_before"] = np.where(m.still, m.groupby(run_id).cumcount(), -1)   # full still minutes before this one
    prev_active = (~m.still.shift(fill_value=True)) & (gap <= 1) & m.id.eq(m.id.shift())
    m["run_after_activity"] = m.groupby(run_id).cumcount().eq(0) & prev_active
    m["run_after_activity"] = m.groupby(run_id).run_after_activity.transform("max")
    m["run_len"] = m.groupby(run_id).t.transform("size")
    out = []
    for pid, g in m.groupby("id", sort=False):
        e = ex[ex.id == pid][["end", "label", "vigorous", "name"]].rename(columns={"end": "ex_end"})
        e["ex_end"] = e.ex_end.astype(g.t.dtype)
        if len(e):
            g = pd.merge_asof(g.sort_values("t"), e.sort_values("ex_end"), left_on="t", right_on="ex_end", direction="backward")
        else:
            g = g.assign(ex_end=pd.NaT, label=None, vigorous=None, name=None)
        g["since_ex"] = (g.t - g.ex_end).dt.total_seconds() / 60
        out.append(g)
    m = pd.concat(out, ignore_index=True)
    m["day"] = m.t.dt.hour.between(8, 21)
    return m


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 2: return [np.nan, np.nan]
    h = 1.96 * v.std(ddof=1) / np.sqrt(len(v)); return [float(v.mean() - h), float(v.mean() + h)]


def settling_curve(m):
    """A: still runs of >= 20 min that began right after activity, daytime, > REF_MIN after any exercise.
    HR in still minute k minus the mean HR of minutes 15-19 of the same run."""
    s = m[m.still & m.day & m.run_after_activity & (m.run_len >= 20) & ~(m.since_ex < REF_MIN)].copy()
    s = s[s.still_before <= 19]
    s["run_key"] = s.id + "_" + (s.t - pd.to_timedelta(s.still_before, unit="min")).astype(str)
    ref = s[s.still_before >= 15].groupby("run_key").hr.mean()
    s["rel"] = s.hr - s.run_key.map(ref)
    per_person = s.groupby(["id", "still_before"]).rel.mean().unstack()
    rows = [{"still_minutes_before": k, "people": int(per_person[k].notna().sum()), "runs": int((s.still_before == k).sum()),
             "hr_minus_settled_bpm": round(float(per_person[k].mean()), 2), "ci95": [round(x, 2) for x in ci(per_person[k])]}
            for k in range(0, 16)]
    return pd.DataFrame(rows)


def post_exercise(m, ex_filter, name):
    """B: settled rest (still >= 4 min before), daytime. Deviation from the person's own settled-rest median at the same
    hour of day, taken from minutes > REF_MIN after (or without) exercise. Binned by minutes since the exercise ended."""
    r = m[m.still & m.day & (m.still_before >= 4)].copy()
    ref = r[~(r.since_ex < REF_MIN)].groupby(["id", r.t.dt.hour]).hr.median()
    r["dev"] = r.hr.values - ref.reindex(pd.MultiIndex.from_arrays([r.id, r.t.dt.hour])).values
    sel = r[(r.since_ex >= 0) & (r.since_ex < BINS[-1]) & ex_filter(r)].copy()
    sel["bin"] = pd.cut(sel.since_ex, BINS, right=False)
    pp = sel.groupby(["id", "bin"], observed=False).dev.agg(["mean", "size"])
    pp = pp[pp["size"] >= 5]["mean"].unstack()
    rows = []
    for b in pp.columns:
        v = pp[b].dropna()
        rows.append({"group": name, "minutes_since_exercise": f"{int(b.left)}-{int(b.right)}", "people": int(len(v)),
                     "minutes": int((sel.bin == b).sum()), "hr_above_own_rest_bpm": round(float(v.mean()), 2) if len(v) else None,
                     "ci95": [round(x, 2) for x in ci(v)]})
    return pd.DataFrame(rows)


def main():
    print("loading per-minute HR and steps ..."); m = per_minute(); ex = exercises()
    print(f"{len(m):,} minutes, {m.id.nunique()} people, {len(ex)} exercise events")
    m = annotate(m, ex)
    curve = settling_curve(m); curve.to_csv(os.path.join(OUT, "settling_curve.csv"), index=False)
    print("\nA. HR in still minute k minus settled HR (min 15-19), daytime, runs after activity:\n" + curve.to_string(index=False))
    groups = {
        "running or cycling (framework 'heavy' labels)": lambda r: r.label.isin(["running", "cycling"]),
        "running or cycling, >= 10 very-active min": lambda r: r.label.isin(["running", "cycling"]) & (r.vigorous == True),
        "running or cycling, < 10 very-active min": lambda r: r.label.isin(["running", "cycling"]) & (r.vigorous == False),
        "other_activity (workout, sport, ...)": lambda r: r.label == "other_activity",
        "other_activity, >= 10 very-active min": lambda r: (r.label == "other_activity") & (r.vigorous == True),
        "walking": lambda r: r.label == "walking",
        "walking, >= 10 very-active min": lambda r: (r.label == "walking") & (r.vigorous == True),
    }
    pe = pd.concat([post_exercise(m, f, n) for n, f in groups.items()], ignore_index=True)
    pe.to_csv(os.path.join(OUT, "post_exercise.csv"), index=False)
    print("\nB. Settled daytime rest HR above the person's own rest HR (same hour), by minutes since exercise ended:")
    for n, g in pe.groupby("group", sort=False): print("\n" + n + "\n" + g.drop(columns="group").to_string(index=False))
    summary = {"minutes": int(len(m)), "people": int(m.id.nunique()), "exercise_events": int(len(ex)),
               "events_by_label": ex.label.value_counts().to_dict(),
               "vigorous_share_by_label": ex.groupby("label").vigorous.mean().round(2).to_dict(),
               "settling_curve": curve.to_dict("records"), "post_exercise": pe.to_dict("records")}
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
