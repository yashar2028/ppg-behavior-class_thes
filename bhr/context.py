"""Context reduction for the device comparison (RQ4): turn one rich recording into what poorer devices would deliver.

Levels (each keeps the device's own heart rate; only the context changes):
  A_full     heart rate 1 Hz, raw motion, skin temperature, EDA             (research wristband, e.g. Empatica E4)
  B_motion   heart rate 1 Hz, raw motion                                   (smartwatch with raw motion)
  B_hr5s     heart rate every 5 s, raw motion                              (as Apple Watch: heart rate about every 5 s)
  C_steps    heart rate every 5 s, steps per minute (no raw motion)         (consumer tracker without labels, Fitbit-like)
  D_hr_only  heart rate every 5 s                                          (heart rate only)
Steps for C_steps are SIMULATED from the raw motion with a simple step counter (step_counts) – a modelling assumption,
not a validated pedometer; it is checked on WISDM / PAMAP2 activities in tests and docs.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

from .activity.features import FS, resample

LEVELS = ["A_full", "B_motion", "B_hr5s", "C_steps", "D_hr_only"]
STEP_BAND_HZ = (0.5, 3.5)
STEP_MIN_PROMINENCE_G = 0.05
STEP_MIN_DISTANCE_S = 0.25


def step_counts(acc: pd.DataFrame, minute_s: float = 60.0) -> pd.DataFrame:
    """Simulated steps per minute from wrist motion: peaks of the band-passed motion magnitude (0.5-3.5 Hz),
    at least 0.25 s apart and 0.05 g prominent [assumption]. Returns t (minute start, s), steps."""
    grid, xyz = resample(acc)
    vm = np.sqrt(np.nansum(xyz ** 2, axis=1)); valid = np.isfinite(xyz).all(1)
    vm = np.where(valid, vm, 1.0)
    b, a = butter(2, [STEP_BAND_HZ[0] / (FS / 2), STEP_BAND_HZ[1] / (FS / 2)], btype="band")
    y = filtfilt(b, a, vm)
    pk, _ = find_peaks(y, distance=max(1, int(STEP_MIN_DISTANCE_S * FS)), prominence=STEP_MIN_PROMINENCE_G)
    t_pk = grid[pk]
    edges = np.arange(np.floor(grid[0] / minute_s) * minute_s, grid[-1] + minute_s, minute_s)
    counts, _ = np.histogram(t_pk, bins=edges)
    cov, _ = np.histogram(grid[valid], bins=edges)
    out = pd.DataFrame({"t": edges[:-1], "steps": counts.astype(float)})
    out.loc[cov < 0.5 * minute_s * FS, "steps"] = np.nan          # too little motion data in that minute
    return out


def _hr_every(hr: pd.DataFrame, every_s: float) -> pd.DataFrame:
    if hr is None or not len(hr): return hr
    bins = (hr["t"] // every_s).astype(int)
    return hr.groupby(bins).first().reset_index(drop=True)


def reduce(rec, level: str):
    """The recording as a device of the given context level would deliver it (device heart rate kept)."""
    if level not in LEVELS: raise ValueError(level)
    base = replace(rec, ppg=None, ibi=None)
    if level == "A_full": return base
    if level == "B_motion": return replace(base, temp=None, eda=None)
    hr5 = _hr_every(rec.hr, 5.0)
    if level == "B_hr5s": return replace(base, temp=None, eda=None, hr=hr5)
    if level == "C_steps":
        steps = step_counts(rec.acc) if rec.acc is not None and len(rec.acc) else None
        return replace(base, temp=None, eda=None, hr=hr5, acc=None, steps=steps)
    return replace(base, temp=None, eda=None, hr=hr5, acc=None, steps=None)   # D_hr_only
