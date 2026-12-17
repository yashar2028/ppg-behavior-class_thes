"""Full trace of one real recording through the framework (GalaxyPPG, person P02, Galaxy Watch 5).

Every intermediate table is written to output/example_P02/ so that each stage can be inspected:
  00_raw_*.csv          first rows of the raw files as the dataset ships them
  01_input_*.csv        what the adapter makes of them (framework input)
  02_windows.csv        heart rate per 8-s window, with the grade and the rules that fired
  03_epochs.csv         behaviour recognition per 30-s block (features, class probabilities, label)
  04_minutes.csv        minute values, grade, decision, baseline fields
  05_truth.csv          evaluation only: researchers' session labels and Polar reference per minute
Scenario: the person tagged the two stress tasks themselves (TSST speech, SSST singing) -> user tags.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from bhr import run, load_rules
from bhr.adapters import load
from bhr.adapters.galaxyppg import ROOT
from bhr.activity.features import epoch_features
from bhr.activity.model import load_model
from bhr.evaluation import trust as T

OUT = os.path.join(HERE, "..", "output", "example_P02"); os.makedirs(OUT, exist_ok=True)
SUBJECT = "P02"

# 0 raw files
for dev, name in (("GalaxyWatch", "HR"), ("GalaxyWatch", "ACC"), ("GalaxyWatch", "PPG"), ("PolarH10", "HR")):
    pd.read_csv(os.path.join(ROOT, SUBJECT, dev, f"{name}.csv"), nrows=8).to_csv(os.path.join(OUT, f"00_raw_{dev}_{name}.csv"), index=False)
pd.read_csv(os.path.join(ROOT, SUBJECT, "Event.csv")).to_csv(os.path.join(OUT, "00_raw_Event.csv"), index=False)

# 1 adapter
s = load("galaxyppg_watch", SUBJECT)
rec = s.with_user_tags(("stress",))                      # scenario: the person tagged the stress tasks
from dataclasses import replace
rec = replace(rec, ppg=None, ibi=None)                   # heart-rate policy: device heart rate
rec.hr.head(20).to_csv(os.path.join(OUT, "01_input_hr.csv"), index=False)
rec.acc.head(20).to_csv(os.path.join(OUT, "01_input_acc.csv"), index=False)
rec.tags.to_csv(os.path.join(OUT, "01_input_tags.csv"), index=False)
s.profile.table().to_csv(os.path.join(OUT, "01_profile_channels.csv"), index=False)
info = {"start_utc": str(rec.start_utc), "duration_min": round(rec.duration_s() / 60, 1),
        "hr_samples": int(len(rec.hr)), "hr_missing_share": round(float(rec.hr.hr.isna().mean()), 3),
        "hr_status_counts": rec.device_flags.value.value_counts().to_dict(),
        "acc_samples": int(len(rec.acc)), "acc_magnitude_median_g": round(float(np.sqrt(rec.acc.x ** 2 + rec.acc.y ** 2 + rec.acc.z ** 2).median()), 3),
        "profile": {k: (str(v) if k != "channels" else None) for k, v in s.profile.__dict__.items()}}

# 2-5 framework
rules = load_rules(); model = load_model(os.path.join(HERE, "..", "models", "activity_rf_v1.pkl"))
res = run(rec, rules, model=model, add_to_store=False)
w, m = T.annotate(res, s.truth)
ep = res.epochs.copy()
f = epoch_features(rec.acc, ep.e_start.to_numpy(), 30.0)
ok = f[model["features"]].notna().all(1).to_numpy()
proba = np.full((len(ep), len(model["classes"])), np.nan)
proba[ok] = model["clf"].predict_proba(f.loc[ok, model["features"]].to_numpy())
for k, c in enumerate(model["classes"]): ep[f"p_{c}"] = proba[:, k].round(3)
ep["transition_starts"] = [any(abs(t - s0) < 1e-6 for t in ep.attrs.get("transitions", [])) for s0 in ep.e_start]
labs, _ = T.epoch_labels(s.truth.activity, ep.e_start.to_numpy())
ep["truth_session"] = [None] * len(ep)
for r in s.truth.activity.itertuples():
    ep.loc[(ep.e_start >= r.t_start) & (ep.e_start + 30 <= r.t_end), "truth_session"] = r.original
w["rules"] = w.rules.map(lambda r: ",".join(r))
w.to_csv(os.path.join(OUT, "02_windows.csv"), index=False)
ep.to_csv(os.path.join(OUT, "03_epochs.csv"), index=False)
m["rules"] = m.rules.map(lambda r: ",".join(r))
m.drop(columns=["adjustments", "context_flags"], errors="ignore").to_csv(os.path.join(OUT, "04_minutes.csv"), index=False)
s.truth.activity.to_csv(os.path.join(OUT, "05_truth_sessions.csv"), index=False)
info["transitions_s"] = [round(float(t), 1) for t in ep.attrs.get("transitions", [])]
info["days"] = res.days.to_dict(orient="records")
info["rule_counts_windows"] = pd.Series([r for rs in w.rules for r in rs.split(",") if r]).value_counts().to_dict()
info["grade_counts_windows"] = w.grade.value_counts().to_dict()
info["decision_counts_minutes"] = m.decision.value_counts().to_dict()
info["error_by_decision_minutes"] = T.summarise(m)["per_decision"]
with open(os.path.join(OUT, "00_info.json"), "w", encoding="utf8") as fh: json.dump(info, fh, indent=1, default=str)
print(json.dumps(info, indent=1, default=str)[:4000])
