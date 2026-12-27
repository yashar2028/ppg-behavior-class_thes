"""U4: the frozen framework on the same recordings with less data (docs/protocol_less_context.md).

Usage: evaluate_less_context.py run <ppg_dalia | galaxyppg_watch | galaxyppg_e4> [workers];  evaluate_less_context.py score
Output: output/less_context/minutes_<dataset>.parquet, results.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_timing as C
import evaluate_trust as E
from bhr.activity.features import STEPS
from bhr.context import reduce
from bhr.rules import REST_GROUP

OUT = os.path.join(E.HERE, "..", "output", "less_context")
STORED = {"ppg_dalia": "T1_dalia", "galaxyppg_watch": "T4_galaxyppg_watch", "galaxyppg_e4": "T4_galaxyppg_e4"}
LEVELS = {"ppg_dalia": ["A_full", "B_motion", "B_hr5s", "C_steps", "D_hr_only"], "galaxyppg_e4": ["A_full", "B_motion", "B_hr5s", "C_steps", "D_hr_only"],
          "galaxyppg_watch": ["B_motion", "B_hr5s", "C_steps", "D_hr_only"]}
SAME = {"ppg_dalia": "A_full", "galaxyppg_e4": "A_full", "galaxyppg_watch": "B_motion"}     # level that equals the final run


def models(ds, sid):
    if ds != "ppg_dalia":
        return E.M.load_model(E.FINAL), E.M.load_model(os.path.join(E.HERE, "..", "models", "activity_rf_steps_v1.pkl"))
    out = []
    for pre, feats in (("epochs_", E.INVARIANT), ("epochs_steps_", STEPS)):              # fitted without the person being scored
        p = E.M.usable(pd.concat([pd.read_parquet(os.path.join(E.CLF, f"{pre}{d}.parquet")) for d in ("ppg_dalia", "wisdm2019", "pamap2")], ignore_index=True), feats)
        out.append(E.M.fit(p[p.person != f"ppg_dalia:{sid}"], feats))
    return E.model_dict(out[0]), {"clf": out[1], "features": STEPS, "feature_set": "steps_v1"}


def person(a):
    ds, sid = a; s = E.load(ds, sid)
    if s.recording.hr is None or not s.recording.hr.hr.notna().any(): return None
    motion, steps = models(ds, sid); rec = s.for_framework("device"); w1 = None
    f = os.path.join(C.OUT, f"clock_offsets_{ds}.csv"); off = {r.subject: r.offset_s for r in pd.read_csv(f).itertuples() if r.determinable}
    o = off.get(sid, off.get(sid.split("_")[0], 0.0)); parts = []
    for lv in LEVELS[ds]:
        w, m = E.one(lv, s, reduce(rec, lv), E.rules_q12(True), steps if lv == "C_steps" else motion, ds == "ppg_dalia")
        m["ref_B"] = C.minute_ref(m, w, C.ref_at(s.truth.reference_hr, ds, w, o))        # chest reference with the clock difference removed
        parts.append(m[["run", "subject", "t_start", "hr", "grade", "decision", "label", "true_label", "check_summary", "ref", "ref_B"]])
    return pd.concat(parts, ignore_index=True)


def boot_diff(a, b, limit, col="ref_B"):
    """Share wrong in minutes a minus share wrong in minutes b; people resampled, both samples together."""
    def per(d):
        w = (d.hr - d[col]).abs() > C.LIMITS[limit](d[col].to_numpy(float)); return pd.DataFrame({"k": w.astype(float), "n": 1.0}).groupby(d.person.to_numpy()).sum()
    A, B = per(a), per(b); ids = sorted(set(A.index) | set(B.index)); A, B = A.reindex(ids, fill_value=0).to_numpy(), B.reindex(ids, fill_value=0).to_numpy()
    W = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), C.N_BOOT)
    x, y = W @ A, W @ B; r = lambda z: z[..., 0] / z[..., 1]
    with np.errstate(invalid="ignore", divide="ignore"): pa, pb, d = r(x), r(y), r(x) - r(y)
    q = lambda v, pt: [round(float(pt), 4)] + [round(float(t), 4) for t in np.nanpercentile(v, [2.5, 97.5])]
    a0, b0 = A.sum(0), B.sum(0)
    return {"a": q(pa, r(a0)), "b": q(pb, r(b0)), "diff": q(d, r(a0) - r(b0)), "n_a": int(a0[1]), "n_b": int(b0[1]), "wrong_a": int(a0[0]), "wrong_b": int(b0[0])}


def score():
    allm, res = [], {}
    for ds, run in STORED.items():
        m = pd.read_parquet(os.path.join(OUT, f"minutes_{ds}.parquet")); m["ds"] = ds
        m["person"] = ("D" if ds == "ppg_dalia" else "G") + m.subject.str.split("_").str[0]
        old = pd.read_parquet(os.path.join(E.OUT, f"minutes_{run}.parquet"))[["subject", "t_start", "decision", "hr"]]
        z = m[m.run == SAME[ds]].merge(old, on=["subject", "t_start"], how="outer", suffixes=("", "_old"))
        diff = int((z.decision != z.decision_old).sum() + (~np.isclose(z.hr.astype(float), z.hr_old.astype(float), equal_nan=True)).sum())
        res[f"check_{ds}"] = {"minutes": len(z), "different_from_final_run": diff}; allm.append(m)
    M = pd.concat(allm, ignore_index=True)
    for name, d in [*((k, M[M.ds == k]) for k in STORED), ("pooled", M)]:
        r = {"levels": {}, "question2": {}}
        for lv in ["A_full", "B_motion", "B_hr5s", "C_steps", "D_hr_only"]:
            x = d[(d.run == lv) & d.ref_B.notna()]
            if not len(x) or (name == "pooled" and lv == "A_full"): continue
            v = x[x.hr.notna()]; o = {"n": len(x), "n_hr": len(v), "share": x.decision.value_counts(normalize=True).round(4).to_dict(), "count": x.decision.value_counts().to_dict(), "wrong": {}}
            for l in ("standard", "10bpm"):
                bad = (v.hr - v.ref_B).abs() > C.LIMITS[l](v.ref_B.to_numpy(float))
                g = v.assign(bad=bad).groupby("decision").bad.agg(["size", "sum", "mean"]); o["wrong"][l] = {k: [int(q["size"]), int(q["sum"]), round(float(q["mean"]), 4)] for k, q in g.iterrows()}
                o["wrong"][l]["all"] = [len(v), int(bad.sum()), round(float(bad.mean()), 4)]
            o["rest_recognised_and_true_rest"] = round(float(v[v.label.isin(REST_GROUP) & v.true_label.notna()].true_label.isin(REST_GROUP).mean()), 4) if v.label.isin(REST_GROUP).any() else None
            r["levels"][lv] = o
        v = d[d.hr.notna() & d.ref_B.notna()]
        nv = v[(v.run == "C_steps") & v.label.isin(REST_GROUP) & (v.decision == "not_verified")]; kept = v[(v.run == "B_motion") & (v.decision == "retain")]
        k5 = v[(v.run == "B_hr5s") & (v.decision == "retain")]
        for l in ("standard", "10bpm"): r["question2"][l] = boot_diff(nv, kept, l); r["question2"][l + "_vs_hr5s"] = boot_diff(nv, k5, l)
        r["question2"]["mae"] = {"steps_rest": round(float((nv.hr - nv.ref_B).abs().mean()), 2), "kept_motion": round(float((kept.hr - kept.ref_B).abs().mean()), 2)}
        res[name] = r
    json.dump(res, open(os.path.join(OUT, "results.json"), "w", encoding="utf8"), indent=1)
    for k, r in res.items():
        if "levels" not in r: print(k, r); continue
        print("\n##", k)
        for lv, o in r["levels"].items(): print(f"  {lv:9s} n={o['n']} count={o['count']} wrong(std)={o['wrong']['standard']} rest-ok={o['rest_recognised_and_true_rest']}")
        print("  Q2", json.dumps(r["question2"]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "run":
        ds = sys.argv[2]
        with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as ex: r = [x for x in ex.map(person, [(ds, s) for s in E.subjects(ds)]) if x is not None]
        pd.concat(r, ignore_index=True).to_parquet(os.path.join(OUT, f"minutes_{ds}.parquet")); print(ds, len(r), "people")
    else: score()
