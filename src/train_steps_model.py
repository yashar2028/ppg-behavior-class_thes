"""Steps-only behaviour classifier (context level C, Fitbit-like: steps per minute, no raw motion).
Same protocol as the motion classifier (src/train_activity.py): pooled leave-one-person-out on PPG-DaLiA + WISDM + PAMAP2,
external test on GalaxyPPG; steps simulated from the motion with bhr.context.step_counts. Saves models/activity_rf_steps_v1.pkl
and output/classifier/results_steps.json."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bhr.activity import data, model as M
from bhr.activity.features import STEPS

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "output", "classifier")
MODEL = os.path.join(HERE, "..", "models", "activity_rf_steps_v1.pkl")
TRAIN = ["ppg_dalia", "wisdm2019", "pamap2"]; TEST = ["galaxyppg_watch", "galaxyppg_e4"]


def main():
    dfs = {d: M.usable(data.build_steps(d, OUT), STEPS) for d in TRAIN + TEST}
    pooled = pd.concat([dfs[d] for d in TRAIN], ignore_index=True)
    res = {"features": STEPS, "epochs": {k: int(len(v)) for k, v in dfs.items()}}
    p2 = M.loso(pooled, STEPS); p2.to_parquet(os.path.join(OUT, "pred_steps_E2_pooled.parquet"))
    s = M.scores(p2); res["E2_pooled"] = {"accuracy": round(s["accuracy"], 3), "macro_f1": round(s["macro_f1"], 3),
                                         "per_class_recall": s["per_class"].recall.to_dict(), **M.group_scores(p2)}
    clf = M.fit(pooled, STEPS); mdl = M.save_model(clf, STEPS, TRAIN, MODEL)
    mdl_meta = json.load(open(MODEL.replace(".pkl", ".json"), encoding="utf8")); mdl_meta["feature_set"] = "steps_v1"
    json.dump(mdl_meta, open(MODEL.replace(".pkl", ".json"), "w", encoding="utf8"), indent=1)
    import pickle; mdl["feature_set"] = "steps_v1"; pickle.dump(mdl, open(MODEL, "wb"))
    for d in TEST:
        p = M.predict(clf, dfs[d], STEPS); s = M.scores(p, sorted(pooled.label.unique()))
        res[f"E4_{d}"] = {"accuracy": round(s["accuracy"], 3), "macro_f1": round(s["macro_f1"], 3),
                          "per_class_recall": s["per_class"].recall.to_dict(), **M.group_scores(p)}
    json.dump(res, open(os.path.join(OUT, "results_steps.json"), "w", encoding="utf8"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
