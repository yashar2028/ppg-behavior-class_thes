"""Timing check, steps 2-3: device delay per person and re-scoring of the stored minutes (docs/protocol_timing_check.md).

Reads output/trust/{windows,minutes}_*.parquet (frozen run) and output/timing/clock_offsets_*.csv; decisions and values are not changed.
Usage: check_timing.py refs <dataset>   cache the chest reference;   check_timing.py score   everything else.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bhr.adapters import load, subjects
from bhr.evaluation.trust import window_reference
from bhr.rules import ACTIVE_GROUP

HERE = os.path.dirname(os.path.abspath(__file__))
TRUST, OUT = os.path.join(HERE, "..", "output", "trust"), os.path.join(HERE, "..", "output", "timing")
RUNS = {"T1_dalia": ("ppg_dalia", "E4 · PPG-DaLiA"), "T4_galaxyppg_watch": ("galaxyppg_watch", "Galaxy Watch 5 · GalaxyPPG"),
        "T4_galaxyppg_e4": ("galaxyppg_e4", "E4 · GalaxyPPG"), "T5_galaxyppg_watch_beliefppg": ("galaxyppg_watch", "Watch PPG + BeliefPPG"),
        "T5_galaxyppg_e4_beliefppg": ("galaxyppg_e4", "E4 PPG + BeliefPPG"), "T6_wrist_exercise_beliefppg": ("wrist_ppg_exercise", "Shimmer3 + BeliefPPG")}
FIXED = {r + "_fixed": (ds, t + " (time stamp corrected)") for r, (ds, t) in RUNS.items() if "beliefppg" in r}   # check_timing_beliefppg.py
LAGS = np.arange(-10, 91); MIN_WIN = 300; MIN_R = 0.3; N_BOOT = 2000
LIMITS = {"standard": lambda ref: np.maximum(0.10 * ref, 5.0), "10bpm": lambda ref: np.full(len(ref), 10.0), "5bpm": lambda ref: np.full(len(ref), 5.0)}


def _ref(a):
    s = load(*a); return s.truth.reference_hr[["t_start", "t_end", "hr"]].assign(subject=s.subject)


def ref_at(ref, ds, win, shift):
    """Chest heart rate for each wrist window, read `shift` seconds earlier on the chest timeline."""
    if ds == "ppg_dalia" and shift != 0:                                 # 8-s means every 2 s: interpolate between them
        return np.interp(win.w_start - shift, ref.t_start, ref.hr, left=np.nan, right=np.nan)
    return window_reference(win.assign(w_start=win.w_start - shift, w_end=win.w_end - shift), ref, ds == "ppg_dalia")


def delay(win, ref, ds, offset):
    hr = win.hr.to_numpy(float); r = np.full(len(LAGS), np.nan)
    for i, lag in enumerate(LAGS):
        x = ref_at(ref, ds, win, offset + lag); ok = np.isfinite(x) & np.isfinite(hr)
        if ok.sum() >= MIN_WIN: r[i] = np.corrcoef(x[ok], hr[ok])[0, 1]
    if not np.isfinite(r).any(): return dict(delay_s=np.nan, r_best=np.nan, r_zero=np.nan, delay_ok=False)
    i = int(np.nanargmax(r))
    return dict(delay_s=float(LAGS[i]), r_best=r[i], r_zero=r[LAGS == 0][0], delay_ok=bool(0 < i < len(LAGS) - 1 and r[i] >= MIN_R))


def minute_ref(m, w, x):
    k = np.floor(w.w_start / 60.0).astype(int); g = pd.Series(x).groupby(k.to_numpy()).median()
    return (m.t_start / 60.0).round().astype(int).map(g).to_numpy(float)


def measures(m, ref, limit):
    """Point estimates with 95 % intervals (people resampled)."""
    d = m.assign(ref=ref); d = d[d.ref.notna() & d.hr.notna()]
    e = (d.hr - d.ref).abs(); bad = e > LIMITS[limit](d.ref.to_numpy(float)); kept = d.decision == "retain"
    ape = 100 * e / d.ref
    c = pd.DataFrame({"n": 1.0, "bad": bad, "kept": kept, "bad_kept": bad & kept, "good": ~bad, "good_kept": ~bad & kept, "e": e, "e_kept": e * kept,
                      "ape_kept": ape * kept}).astype(float).groupby(d.person.to_numpy()).sum()
    def rates(s):
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"wrong_all": s["bad"] / s["n"], "wrong_kept": s["bad_kept"] / s["kept"], "caught": 1 - s["bad_kept"] / s["bad"],
                    "good_kept": s["good_kept"] / s["good"], "kept": s["kept"] / s["n"], "mae_all": s["e"] / s["n"], "mae_kept": s["e_kept"] / s["kept"],
                    "mape_kept": s["ape_kept"] / s["kept"]}
    pt = rates(c.sum()); rng = np.random.default_rng(0)
    W = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), N_BOOT)
    b = rates(pd.DataFrame(W @ c.to_numpy(), columns=c.columns))
    out = {"n": int(len(d)), "people": int(len(c)), "n_wrong": int(bad.sum()), "n_wrong_kept": int((bad & kept).sum())}
    for k, v in pt.items():
        q = np.nanpercentile(b[k], [2.5, 97.5]) if np.isfinite(b[k]).any() else (np.nan, np.nan)
        out[k] = None if not np.isfinite(v) else [round(float(v), 4), round(float(q[0]), 4), round(float(q[1]), 4)]
    mae = e.groupby(d.decision).mean().reindex(["retain", "flag", "discard"]).dropna()
    out["mae_by_decision"] = e.groupby(d.decision).mean().round(2).to_dict()
    out["C1"] = bool(np.all(np.diff(mae) > 0)) if "retain" in mae.index and len(mae) > 1 else None
    out["C2"] = bool(pt["mape_kept"] <= 10) if kept.any() else None
    return out


def score():
    res, people = {}, []
    for run, (ds, title) in {**RUNS, **FIXED}.items():
        path = lambda k: os.path.join(TRUST, f"{k}_{run}.parquet") if run in RUNS else os.path.join(OUT, "beliefppg_fixed", f"{k}_{run[:-6]}.part0.parquet")
        if not os.path.exists(path("minutes")): print("missing", run); continue
        W = pd.read_parquet(path("windows")); M = pd.read_parquet(path("minutes"))
        M["person"] = M.subject.str.split("_").str[0]
        R = pd.read_parquet(os.path.join(OUT, f"ref_{ds}.parquet"))
        f = os.path.join(OUT, f"clock_offsets_{ds}.csv")
        off = {} if not os.path.exists(f) else {r.subject: r.offset_s for r in pd.read_csv(f).itertuples() if r.determinable}
        key = lambda s: s if s in off else s.split("_")[0]
        rows = []
        for sid, w in W.groupby("subject", sort=False):
            ref = R[R.subject == sid]; o = off.get(key(sid), 0.0)
            rows.append(dict(run=run, subject=sid, offset_s=o, offset_known=key(sid) in off, **delay(w, ref, ds, o)))
        P = pd.DataFrame(rows)
        P["delay_used_s"] = [P.delay_s[P.delay_ok & (P.subject != s)].median() if (P.delay_ok & (P.subject != s)).any() else 0.0 for s in P.subject]
        people.append(P); refs = {v: [] for v in "ABC"}; ms = []
        for p in P.itertuples():
            w = W[W.subject == p.subject].reset_index(drop=True); m = M[M.subject == p.subject]; ref = R[R.subject == p.subject]; ms.append(m)
            for v, sh in (("A", 0.0), ("B", p.offset_s), ("C", p.offset_s + p.delay_used_s)): refs[v].append(minute_ref(m, w, ref_at(ref, ds, w, sh)))
        m = pd.concat(ms, ignore_index=True); x = {v: np.concatenate(r) for v, r in refs.items()}
        same = np.nanmax(np.abs(x["A"] - m.ref.to_numpy(float)))
        assert same < 1e-6, (run, same)                                  # variant A reproduces the stored reference
        ok = m.hr.notna().to_numpy() & np.isfinite(x["A"]) & np.isfinite(x["B"]) & np.isfinite(x["C"])
        t = pd.DataFrame({"d": np.abs(x["B"] - x["C"]), "ref": x["B"], "active": m.true_label.isin(ACTIVE_GROUP), "lab": m.true_label.notna()})[ok]
        lim = LIMITS["standard"](t.ref.to_numpy())
        r = {"title": title, "delay_used_median_s": float(P.delay_used_s.median()), "delay_determinable": int(P.delay_ok.sum()), "delay_n": len(P),
             "delay_iqr_s": [float(q) for q in P.delay_s[P.delay_ok].quantile([.25, .5, .75])] if P.delay_ok.any() else None,
             "pure_timing": {g: {"n": int(k.sum()), "mean": round(float(t.d[k].mean()), 2), "p95": round(float(t.d[k].quantile(.95)), 2),
                                 "over_standard": round(float((t.d[k] > lim[k]).mean()), 4), "over_10bpm": round(float((t.d[k] > 10).mean()), 4)}
                             for g, k in (("all", np.ones(len(t), bool)), ("still", (t.lab & ~t.active).to_numpy()), ("active", (t.lab & t.active).to_numpy())) if k.sum()},
             "scores": {l: {v: measures(m, x[v], l) for v in "ABC"} for l in LIMITS}}
        cm = m[ok]; h = cm.hr.to_numpy(float); wrong = {v: np.abs(h - x[v][ok]) > LIMITS["standard"](x[v][ok]) for v in "ABC"}
        r["of_wrong_in_A"] = {"n": int(wrong["A"].sum()), "right_in_B": int((wrong["A"] & ~wrong["B"]).sum()), "right_in_C": int((wrong["A"] & ~wrong["C"]).sum()),
                              "new_wrong_in_B": int((~wrong["A"] & wrong["B"]).sum()), "new_wrong_in_C": int((~wrong["A"] & wrong["C"]).sum())}
        res[run] = r
        for v in "ABC": m[f"ref_{v}"] = x[v]
        m[["subject", "person", "t_start", "hr", "decision", "label", "true_label", "ref_A", "ref_B", "ref_C"]].to_parquet(os.path.join(OUT, f"minutes_{run}.parquet"))
    pd.concat(people).to_csv(os.path.join(OUT, "delays.csv"), index=False)
    main = pd.concat([pd.read_parquet(os.path.join(OUT, f"minutes_{r}.parquet")).assign(person=lambda d: ds + d.person)
                      for r, ds in (("T1_dalia", "D"), ("T4_galaxyppg_watch", "G"), ("T4_galaxyppg_e4", "G"))], ignore_index=True)
    res["pooled_device_hr"] = {"title": "Both devices, both datasets (devices' own heart rate)", "scores": {l: {v: measures(main, main[f"ref_{v}"], l) for v in "ABC"} for l in LIMITS}}
    json.dump(res, open(os.path.join(OUT, "results.json"), "w", encoding="utf8"), indent=1, ensure_ascii=False)
    print(pd.concat(people).round(2).to_string())
    pc = lambda q: "none" if q is None else f"{100*q[0]:.1f} [{100*q[1]:.1f}-{100*q[2]:.1f}]"; nb = lambda q: "none" if q is None else f"{q[0]:.2f} [{q[1]:.2f}-{q[2]:.2f}]"
    for run, r in res.items():
        if "delay_n" not in r: continue
        print("\n##", run, "delay", r["delay_iqr_s"], f"{r['delay_determinable']}/{r['delay_n']}", "\n  pure timing", r["pure_timing"], "\n  wrong in A:", r["of_wrong_in_A"])
        for l in LIMITS:
            for v in "ABC":
                s = r["scores"][l][v]; print(f"  {l:8s} {v} n={s['n']} wrong all {pc(s['wrong_all'])} kept {pc(s['wrong_kept'])} | caught {pc(s['caught'])} goodkept {pc(s['good_kept'])} | MAE all {nb(s['mae_all'])} kept {nb(s['mae_kept'])} C1={s['C1']} C2={s['C2']} {s['mae_by_decision'] if l=='standard' else ''}")


if __name__ == "__main__":
    if sys.argv[1] == "refs":
        ds = sys.argv[2]
        with ProcessPoolExecutor(3) as ex: pd.concat(ex.map(_ref, [(ds, s) for s in subjects(ds)])).to_parquet(os.path.join(OUT, f"ref_{ds}.parquet"))
    else: score()
