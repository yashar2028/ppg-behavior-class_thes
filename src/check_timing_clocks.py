"""Timing check, step 1: clock offset between wrist and chest device from the motion sensors only (docs/protocol_timing_check.md).

Output: output/timing/clock_offsets.csv. Positive offset = the same movement appears later on the wrist clock than on the chest clock.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bhr.adapters import load, subjects
from bhr.adapters import dalia as D, galaxyppg as G

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "timing")
DT, MAX_S, MIN_R = 0.1, 30.0, 0.3


def envelope(t, xyz, t_end):
    """log(1 + mean |‖a‖ - median|) in 0.1-s bins, in g; NaN where no sample."""
    a = np.sqrt((np.asarray(xyz, float) ** 2).sum(1)); a = np.abs(a - np.nanmedian(a))
    n = int(t_end / DT); k = np.floor(np.asarray(t) / DT).astype(int); ok = (k >= 0) & (k < n) & np.isfinite(a)
    s = np.bincount(k[ok], a[ok], n); c = np.bincount(k[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"): return np.log1p(np.where(c > 0, s / np.maximum(c, 1), np.nan))


def best_shift(wrist, chest):
    L = int(MAX_S / DT); r = np.full(2 * L + 1, np.nan)
    for i, k in enumerate(range(-L, L + 1)):                       # chest[j] vs wrist[j + k]
        w = wrist[max(k, 0): len(wrist) + min(k, 0)]; c = chest[max(-k, 0): len(chest) - max(k, 0)]
        n = min(len(w), len(c)); w, c = w[:n], c[:n]; ok = np.isfinite(w) & np.isfinite(c)
        if ok.sum() > 600: r[i] = np.corrcoef(w[ok], c[ok])[0, 1]
    if not np.isfinite(r).any(): return np.nan, np.nan, False
    i = int(np.nanargmax(r)); return (i - L) * DT, float(r[i]), 0 < i < 2 * L and r[i] >= MIN_R


def job(a):
    ds, sid = a
    s = load(ds, sid); acc = s.recording.acc
    if ds == "ppg_dalia":
        c = np.asarray(D._safe_pickle.load(os.path.join(D.ROOT, sid, f"{sid}.pkl"))["signal"]["chest"]["ACC"], float); tc = np.arange(len(c)) / 700.0
    else:
        p = pd.read_csv(os.path.join(G.ROOT, sid.split("_")[0], "PolarH10", "ACC.csv"))
        tc = p.phoneTimestamp.to_numpy(float) / 1000.0 - G.POLAR_TZ_SHIFT_S - s.recording.start_utc.timestamp()
        c = p[["X", "Y", "Z"]].to_numpy(float) / 1000.0
    end = min(acc.t.max(), tc.max())
    w, ch = envelope(acc.t, acc[["x", "y", "z"]], end), envelope(tc, c, end)
    o, r, ok = best_shift(w, ch); h = len(w) // 2
    o1, r1, ok1 = best_shift(w[:h], ch[:h]); o2, r2, ok2 = best_shift(w[h:], ch[h:])
    return dict(dataset=ds, subject=sid, offset_s=o, r=r, determinable=ok, first_half_s=o1 if ok1 else np.nan, r_first=r1,
                second_half_s=o2 if ok2 else np.nan, r_second=r2)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ds = sys.argv[1]; workers = 2 if ds == "ppg_dalia" else 3
    with ProcessPoolExecutor(workers) as ex: d = pd.DataFrame(ex.map(job, [(ds, s) for s in subjects(ds)]))
    d.to_csv(os.path.join(OUT, f"clock_offsets_{ds}.csv"), index=False); print(d.round(2).to_string())
