"""Heart rate and beat coverage per 8-s window (Step 2 input).

Priority: beat intervals (ibi) > raw PPG (simple peak detector) > device heart rate.
coverage = share of the window covered by valid beat intervals (or by device samples)."""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks


def window_starts(duration_s, window_s=8, shift_s=2):
    if duration_s < window_s: return np.array([])
    return np.arange(0.0, duration_s - window_s + 1e-9, shift_s)


def beats_from_ppg(ppg):
    """Simple beat detection: band-pass 0.5-4 Hz, peaks at least 0.3 s apart. Returns DataFrame t, ibi_s."""
    t = ppg["t"].to_numpy(dtype=float); x = ppg["bvp"].to_numpy(dtype=float)
    fs = 1.0 / np.median(np.diff(t))
    b, a = butter(2, [0.5 / (fs / 2), 4.0 / (fs / 2)], btype="band")
    y = filtfilt(b, a, x)
    peaks, _ = find_peaks(y, distance=max(1, int(0.3 * fs)), prominence=0.3 * np.std(y))
    bt = t[peaks]
    return pd.DataFrame({"t": bt[1:], "ibi_s": np.diff(bt)})


def per_window(rec, rules, starts):
    q = rules["quality"]["Q2_plausibility"]; w = rules["time_base"]["window_s"]
    rows = []
    if rec.ibi is not None and len(rec.ibi) or rec.ppg is not None and len(rec.ppg):
        beats = rec.ibi if rec.ibi is not None and len(rec.ibi) else beats_from_ppg(rec.ppg)
        src = "ibi" if rec.ibi is not None and len(rec.ibi) else "ppg"
        bt = beats["t"].to_numpy(dtype=float); iv = beats["ibi_s"].to_numpy(dtype=float)
        ok = (iv >= q["ibi_s"][0]) & (iv <= q["ibi_s"][1])
        lo = np.searchsorted(bt, starts); hi = np.searchsorted(bt, starts + w)
        for s, a, b in zip(starts, lo, hi):
            v = iv[a:b][ok[a:b]]; n_bad = int((~ok[a:b]).sum())
            hr = 60.0 / v.mean() if len(v) else np.nan
            rows.append((s, s + w, hr, min(1.0, v.sum() / w), n_bad, src))
    elif rec.hr is not None and len(rec.hr):
        t = rec.hr["t"].to_numpy(dtype=float); h = rec.hr["hr"].to_numpy(dtype=float)
        fs = 1.0 / np.median(np.diff(t)) if len(t) > 1 else 1.0
        lo = np.searchsorted(t, starts); hi = np.searchsorted(t, starts + w)
        for s, a, b in zip(starts, lo, hi):
            v = h[a:b]; v = v[np.isfinite(v)]
            expected = max(1.0, w * fs) if fs >= 1 / w else 1.0
            rows.append((s, s + w, v.mean() if len(v) else np.nan, min(1.0, len(v) / expected), 0, "device_hr"))
    else:
        rows = [(s, s + w, np.nan, 0.0, 0, "none") for s in starts]
    return pd.DataFrame(rows, columns=["w_start", "w_end", "hr", "coverage", "n_implausible_ibi", "hr_source"])
