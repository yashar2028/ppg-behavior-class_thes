"""Sleep recognition check on the Walch 2019 Apple Watch nights against polysomnography (PSG) stages.

For each of the 31 nights the framework's recognition (wrist-angle sleep rule + motion classifier, Apple Watch motion and
heart rate as input) labels every 30-s epoch; the PSG stage (scored by sleep technicians) is the truth: sleep = N1-N4/REM,
wake = 0. Reported per epoch, pooled and per night: accuracy, sleep detected (sensitivity), wake detected (specificity),
Cohen's kappa; compared with Walch 2019 (90 % of epochs, wake 59.6 %, motion + heart rate classifier).
Also reports what the quality stage then does with sleep vs awake-in-night epochs (grade shares).
Writes output/sleep/results.json and epochs.parquet.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from bhr import run, load_rules
from bhr.adapters import load, subjects
from bhr.activity import data
from bhr.activity.model import load_model

OUT = os.path.join(HERE, "..", "output", "sleep")
SLEEPLIKE = {"sleep"}
WAKELIKE = {"awake_in_sleep_period", "rest", "eating", "walking", "stairs", "running", "cycling", "other_activity", "uncertain", "unknown", "light_activity", "active_unknown"}


def main():
    os.makedirs(OUT, exist_ok=True)
    rules = load_rules(); model = load_model(os.path.join(HERE, "..", "models", "activity_rf_v1.pkl"))
    rows = []
    for sid in subjects("walch2019"):
        s = load("walch2019", sid)
        res = run(s.for_framework("device"), rules, model=model, add_to_store=False)
        ep = res.epochs[["e_start", "label", "label_source"]].copy()
        ep["truth"], _ = data.epoch_labels(s.truth.activity, ep.e_start.to_numpy())
        w = res.windows; w["epoch"] = (w.w_start // 30) * 30
        ep = ep.merge(w.groupby("epoch").grade.agg(lambda g: g.mode().iat[0]).rename("grade"), left_on="e_start", right_index=True, how="left")
        ep["subject"] = sid; rows.append(ep)
        print(sid, flush=True)
    df = pd.concat(rows, ignore_index=True); df.to_parquet(os.path.join(OUT, "epochs.parquet"))
    d = df[df.truth.isin(["sleep", "wake"])].copy()
    d["pred"] = np.where(d.label.isin(SLEEPLIKE), "sleep", "wake")
    def sc(x):
        return {"epochs": int(len(x)), "accuracy": round(float((x.pred == x.truth).mean()), 3),
                "sleep_detected": round(float((x.pred[x.truth == "sleep"] == "sleep").mean()), 3),
                "wake_detected": round(float((x.pred[x.truth == "wake"] == "wake").mean()), 3),
                "kappa": round(float(cohen_kappa_score(x.truth, x.pred)), 3)}
    per = d.groupby("subject").apply(sc).apply(pd.Series)
    res = {"pooled": sc(d), "per_night_median": per.median().round(3).to_dict(), "per_night_min": per.min().round(3).to_dict(),
           "label_counts": df.label.value_counts().to_dict(),
           "grades_by_truth": d.groupby("truth").grade.value_counts(normalize=True).round(3).unstack().to_dict(orient="index"),
           "comparison": "Walch 2019: 90 % of epochs correct, wake 59.6 %, sleep 93 % (motion + heart rate classifier)"}
    json.dump(res, open(os.path.join(OUT, "results.json"), "w", encoding="utf8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
