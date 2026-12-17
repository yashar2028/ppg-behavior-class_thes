"""Trace one real PPG-DaLiA stretch (S1, lunch break -> walking) through the prototype, keeping every intermediate step."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, r"E:\Thesis\THD Docs\Prototype")
from bhr import run, load_rules
from bhr.recording import Recording

D = r"E:\Thesis\THD Docs\Data\prepared\ppg_dalia"
SID, T0, T1 = "S1", 6650.0, 7250.0
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)


def cut(ch):
    df = pd.read_parquet(f"{D}/{SID}_signals_{ch}.parquet")
    df = df[(df.t >= T0) & (df.t < T1)].copy(); df["t"] -= T0
    return df.reset_index(drop=True)


rec = Recording(person_id=SID, start_utc="2026-11-28 11:00:00", tz="Europe/Berlin",
                ppg=cut("bvp"), acc=cut("acc"), temp=cut("temp"), eda=cut("eda"),
                device={"model": "Empatica E4", "body_site": "left wrist"})
print("INPUT channels:", rec.channels(), "| samples:", {c: len(getattr(rec, c)) for c in rec.channels()})
print(rec.ppg.head(3).to_string(), "\n", rec.acc.head(3).to_string())

rules = load_rules()
res = run(rec, rules, detail=True)
w, e, m = res.windows, res.epochs, res.minutes
print("\nWINDOW columns:", list(w.columns))
print("EPOCH columns:", list(e.columns))
print("MINUTE columns:", list(m.columns))

# truth for evaluation only (never given to the tool)
ref = pd.read_parquet(f"{D}/{SID}_windows.parquet")
ref = ref[(ref.t_start >= T0) & (ref.t_end <= T1)].copy(); ref["w_start"] = ref.t_start - T0
w = w.merge(ref[["w_start", "hr_ref", "activity"]], on="w_start", how="left")

print("\nEPOCHS around the change (truth activity changes at t=301 s):")
cols = [c for c in ["e_start", "worn", "enmo_mg", "sd_mg", "dom_freq_hz", "mad_mg", "mx", "my", "mz", "intensity", "label", "confidence", "stress"] if c in e.columns]
print(e[(e.e_start >= 210) & (e.e_start <= 390)][cols].round(3).to_string(index=False))
print("transitions found at (s):", e.attrs.get("transitions"))

print("\nWINDOWS around the change:")
wc = [c for c in ["w_start", "hr", "coverage", "label", "grade", "rules", "hr_ref", "activity"] if c in w.columns]
print(w[(w.w_start >= 280) & (w.w_start <= 380)][wc].round(2).to_string(index=False))

print("\nMINUTES:")
mc = [c for c in ["t_start", "label", "hr", "grade", "decision", "baseline_comparison"] if c in m.columns]
mm = m[mc].copy()
mm["ecg_ref_median"] = [w[(w.w_start >= r.t_start) & (w.w_start + 8 <= r.t_start + 60)].hr_ref.median() for r in m.itertuples()]
print(mm.round(1).to_string(index=False))

print("\nERROR vs ECG per grade (windows):")
w["abs_err"] = (w.hr - w.hr_ref).abs()
print(w.groupby("grade").abs_err.agg(["count", "median", "mean"]).round(1).to_string())
print("\nSUMMARY:", json.dumps(res.summary(), default=str)[:800])
rec_walk = [r for r in res.records if r["body"]["x_behaviour_context"]["behaviour"] != "rest"]
print("\nONE OPEN mHEALTH RECORD:\n", json.dumps((rec_walk or res.records)[len(rec_walk or res.records) // 2], indent=1))
