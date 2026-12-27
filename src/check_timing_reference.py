"""Timing check: how good is the chest reference itself? GalaxyPPG: Polar H10's own heart rate against the R peaks of its raw ECG.

Both come from the same strap and clock, so the difference is averaging and delay only. (Added after the protocol, 22 Dec 2026.)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bhr.adapters import galaxyppg as G, subjects

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "timing"); FS = 130.0


def mean8(t, x, c):
    lo, hi = np.searchsorted(t, c - 4), np.searchsorted(t, c + 4); s = np.r_[0, np.cumsum(x)]
    return np.where(hi - lo >= 3, (s[hi] - s[lo]) / np.maximum(hi - lo, 1), np.nan)


rows = []; allm = []
for sid in subjects("galaxyppg_e4"):
    f = os.path.join(G.ROOT, sid, "PolarH10"); e = pd.read_csv(os.path.join(f, "ECG.csv")); h = pd.read_csv(os.path.join(f, "HR.csv"))
    t0 = e.phoneTimestamp.iloc[0]; te = (e.phoneTimestamp.to_numpy(float) - t0) / 1000; th = (h.phoneTimestamp.to_numpy(float) - t0) / 1000
    b, a = butter(2, [5 / (FS / 2), 25 / (FS / 2)], "band"); x = np.abs(filtfilt(b, a, e.ecg.to_numpy(float)))
    loc = pd.Series(x).rolling(int(4 * FS), center=True, min_periods=1).max().rolling(int(10 * FS), center=True, min_periods=1).median().to_numpy()
    pk, _ = find_peaks(x / np.maximum(loc, 1e-9), height=0.45, distance=int(0.28 * FS)); tp = te[pk]; rr = np.diff(tp)
    med = pd.Series(rr).rolling(9, center=True, min_periods=1).median().to_numpy(); ok = (rr > .3) & (rr < 2) & (np.abs(rr / med - 1) < .2)
    c = np.arange(10, te[-1] - 10, 1.0); r = mean8(tp[1:][ok], 60 / rr[ok], c); r[mean8(tp[1:], ok.astype(float), c) < .8] = np.nan
    best = [(np.corrcoef(*(lambda p, k: (p[k], r[k]))(p, np.isfinite(p) & np.isfinite(r)))[0, 1], L) for L in np.arange(-10, 21) for p in [mean8(th, h.hr.to_numpy(float), c + L)]]
    p0 = mean8(th, h.hr.to_numpy(float), c); m = pd.DataFrame({"m": c // 60, "ecg": r, "polar": p0}).dropna().groupby("m").median(); d = (m.ecg - m.polar).abs()
    allm.append(d); rows.append(dict(subject=sid, polar_delay_s=max(best)[1], r=max(best)[0], minutes=len(d), usable=np.isfinite(r).mean(), mean_diff=d.mean(), p95=d.quantile(.95), max=d.max()))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "reference_check.csv"), index=False); d = pd.concat(allm); print(R.round(2).to_string())
print("all minutes", len(d), "mean", round(d.mean(), 2), "median", round(d.median(), 2), "p95", round(d.quantile(.95), 2), "p99", round(d.quantile(.99), 2), ">5", (d > 5).mean().round(4), ">10", (d > 10).mean().round(4), "delay median", R.polar_delay_s.median())
json.dump({"minutes": len(d), "mean": d.mean(), "p95": d.quantile(.95), "p99": d.quantile(.99), "over_5": (d > 5).mean()}, open(os.path.join(OUT, "reference_check.json"), "w"))
