"""Synthetic recordings with known behaviour, used to test the tool without real data."""
import numpy as np
import pandas as pd
from bhr import Recording

FS_ACC, FS_TEMP = 32, 4


def _segment(kind, minutes, hr, rng):
    n = int(minutes * 60 * FS_ACC); t = np.arange(n) / FS_ACC
    if kind == "walk":
        mag = 1.0 + 0.30 * np.sin(2 * np.pi * 2.0 * t)
        acc = np.c_[0.2 + 0.25 * np.sin(2 * np.pi * 1.0 * t), 0.1 * np.cos(2 * np.pi * 2.0 * t), mag]
    elif kind == "notworn":
        acc = np.tile([0.0, 0.0, 1.0], (n, 1))
    else:
        tilt = np.zeros(n)
        if kind == "rest":                      # awake sitting: arm moves every 3 min
            for k in range(0, n, 3 * 60 * FS_ACC): tilt[k:k + 10 * FS_ACC] = 0.5
        if kind == "awake":                     # awakening in bed: frequent turning
            for k in range(0, n, 40 * FS_ACC): tilt[k:k + 20 * FS_ACC] = 0.6
        noise = 0.003 if kind != "sleep" else 0.001
        acc = np.c_[tilt + rng.normal(0, noise, n), rng.normal(0, noise, n), np.sqrt(np.clip(1 - tilt ** 2, 0, 1)) + rng.normal(0, noise, n)]
    secs = int(minutes * 60)
    hr_v = np.full(secs, np.nan) if kind == "notworn" else hr + rng.normal(0, 1.0, secs)
    temp = np.full(int(minutes * 60 * FS_TEMP), 22.0 if kind == "notworn" else 34.0)
    return acc, hr_v, temp


def make_recording(schedule, start_local="2026-11-01 20:00", tz="Europe/Berlin", person="P1", seed=0, tags=None):
    """schedule: list of (kind, minutes, hr) with kind in rest, walk, sleep, awake, notworn."""
    rng = np.random.default_rng(seed); accs, hrs, temps = [], [], []
    for kind, minutes, hr in schedule:
        a, h, te = _segment(kind, minutes, hr, rng); accs.append(a); hrs.append(h); temps.append(te)
    acc = np.vstack(accs); hr = np.concatenate(hrs); temp = np.concatenate(temps)
    start = pd.Timestamp(start_local).tz_localize(tz).tz_convert("UTC")
    hr_df = pd.DataFrame({"t": np.arange(len(hr), dtype=float), "hr": hr}).dropna()
    return Recording(person_id=person, start_utc=start, tz=tz,
                     hr=hr_df,
                     acc=pd.DataFrame({"t": np.arange(len(acc)) / FS_ACC, "x": acc[:, 0], "y": acc[:, 1], "z": acc[:, 2]}),
                     temp=pd.DataFrame({"t": np.arange(len(temp)) / FS_TEMP, "temp": temp}),
                     tags=tags if tags is not None else pd.DataFrame(columns=["kind", "t_start", "t_end", "value"]),
                     device={"model": "synthetic", "body_site": "left wrist"})


def night(hr_sleep=52.0, awake=True):
    """20:00-07:00: rest, walk, rest, sleep (with a 20-min awakening), rest."""
    sched = [("rest", 60, 65), ("walk", 20, 95), ("rest", 100, 62)]
    if awake: sched += [("sleep", 240, hr_sleep), ("awake", 20, hr_sleep + 8), ("sleep", 220, hr_sleep)]
    else: sched += [("sleep", 480, hr_sleep)]
    return sched + [("rest", 60, 62)]
