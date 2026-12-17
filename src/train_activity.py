"""Train and evaluate the behaviour classifier (experiments E1-E6), save the final model.

E1  PPG-DaLiA, leave-one-person-out: invariant features vs invariant + orientation features
E2  Pooled PPG-DaLiA + WISDM + PAMAP2, leave-one-person-out (invariant features), per dataset
E3  Leave-one-dataset-out among the three training datasets
E4  External test: trained on all three, tested on GalaxyPPG (Galaxy Watch and E4) – never used for training
E5  Effect of the confidence threshold (0.6, rules.json) on the E2 predictions
E6  Rule-group accuracy (rest group vs active group, the level the quality rules use) for E1-E4
Writes output/classifier/results.json, confusion matrices (CSV), predictions (parquet) and models/activity_rf_v1.pkl.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bhr.activity import data, model as M
from bhr.activity.features import INVARIANT, ORIENTATION
from bhr.rules import load_rules

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "classifier")
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "activity_rf_v1.pkl")
TRAIN = ["ppg_dalia", "wisdm2019", "pamap2"]
TEST = ["galaxyppg_watch", "galaxyppg_e4"]


def summary(name, s, extra=None):
    d = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k not in ("per_class", "confusion")}
    d["per_class"] = s["per_class"].to_dict(orient="index")
    s["confusion"].to_csv(os.path.join(OUT, f"confusion_{name}.csv"))
    if extra: d.update(extra)
    print(f"{name:28s} n={d['n']:5d} acc={d['accuracy']:.3f} macroF1={d['macro_f1']:.3f} balAcc={d['balanced_accuracy']:.3f}")
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    dfs = {ds: M.usable(data.build(ds, OUT), INVARIANT + ORIENTATION) for ds in TRAIN + TEST}
    res = {"settings": M.RF, "features_invariant": INVARIANT, "features_orientation": ORIENTATION,
           "epochs": {k: int(len(v)) for k, v in dfs.items()},
           "classes": {k: v.label.value_counts().to_dict() for k, v in dfs.items()}}

    # E1
    e1 = {}
    for name, feats in (("invariant", INVARIANT), ("invariant+orientation", INVARIANT + ORIENTATION)):
        p = M.loso(dfs["ppg_dalia"], feats); p.to_parquet(os.path.join(OUT, f"pred_E1_{name}.parquet"))
        pp = M.per_person_f1(p)
        e1[name] = summary(f"E1_dalia_{name}", M.scores(p), {"per_person_macro_f1": {"median": round(pp.median(), 3), "min": round(pp.min(), 3), "max": round(pp.max(), 3)}})
    res["E1"] = e1

    # E2
    pooled = pd.concat([dfs[d] for d in TRAIN], ignore_index=True)
    p2 = M.loso(pooled, INVARIANT); p2.to_parquet(os.path.join(OUT, "pred_E2_pooled.parquet"))
    res["E2"] = {"all": summary("E2_pooled_all", M.scores(p2))}
    for d in TRAIN: res["E2"][d] = summary(f"E2_pooled_{d}", M.scores(p2[p2.dataset == d]))

    # E3
    res["E3"] = {}
    for held, (p, tr_classes) in M.lodo({d: dfs[d] for d in TRAIN}, INVARIANT).items():
        p.to_parquet(os.path.join(OUT, f"pred_E3_{held}.parquet"))
        res["E3"][held] = summary(f"E3_heldout_{held}", M.scores(p, tr_classes), {"train_classes": tr_classes})

    # E4 + final model
    clf = M.fit(pooled, INVARIANT)
    M.save_model(clf, INVARIANT, TRAIN, MODEL)
    res["E4"] = {}
    for d in TEST:
        p = M.predict(clf, dfs[d], INVARIANT); p.to_parquet(os.path.join(OUT, f"pred_E4_{d}.parquet"))
        res["E4"][d] = summary(f"E4_external_{d}", M.scores(p, sorted(pooled.label.unique())))

    # E5
    thr = load_rules()["recognition"]["min_confidence"]
    res["E5"] = M.confidence_effect(p2, thr)
    print("E5", res["E5"])
    res["E6"] = {"E1_dalia": M.group_scores(pd.read_parquet(os.path.join(OUT, "pred_E1_invariant.parquet"))),
                 "E2_pooled": M.group_scores(p2),
                 **{f"E3_heldout_{d}": M.group_scores(pd.read_parquet(os.path.join(OUT, f"pred_E3_{d}.parquet"))) for d in TRAIN},
                 **{f"E4_{d}": M.group_scores(pd.read_parquet(os.path.join(OUT, f"pred_E4_{d}.parquet"))) for d in TEST}}
    for k, v in res["E6"].items(): print("E6", k, {a: round(b, 3) for a, b in v.items() if b is not None})
    imp = pd.Series(clf.feature_importances_, index=INVARIANT).sort_values(ascending=False).round(4)
    res["feature_importance"] = imp.to_dict()
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf8") as f:
        json.dump(res, f, indent=1, default=lambda o: o if not isinstance(o, (np.integer, np.floating)) else o.item())


if __name__ == "__main__":
    main()
