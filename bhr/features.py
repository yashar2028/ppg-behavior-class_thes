"""Motion features from wrist acceleration (g -> mg)."""
import numpy as np
import pandas as pd


def _fs(t):
    d = np.diff(np.asarray(t, dtype=float))
    return 1.0 / float(np.median(d)) if len(d) else np.nan


def magnitude_mg(acc):
    a = acc[["x", "y", "z"]].to_numpy(dtype=float)
    return np.sqrt((a ** 2).sum(axis=1)) * 1000.0


def mad_blocks(acc, block_s=5, step_s=1):
    """Mean absolute deviation of the resultant acceleration (mg) over 5-s blocks every 1 s (Charlton 2023).
    Returns DataFrame block_start, mad_mg."""
    fs = _fs(acc["t"]); r = magnitude_mg(acc); t0 = float(acc["t"].iloc[0])
    n = int(round(block_s * fs)); step = max(1, int(round(step_s * fs)))
    if len(r) < n: return pd.DataFrame(columns=["block_start", "mad_mg"])
    starts = np.arange(0, len(r) - n + 1, step)
    idx = starts[:, None] + np.arange(n)[None, :]
    blocks = r[idx]
    mad = np.abs(blocks - blocks.mean(axis=1, keepdims=True)).mean(axis=1)
    return pd.DataFrame({"block_start": t0 + starts / fs, "mad_mg": mad})


def per_interval(acc, starts, length_s):
    """ENMO (mg), SD (mg), dominant frequency (Hz, 0.5-4 Hz) and mean axes per interval [s, s+length)."""
    fs = _fs(acc["t"]); t = acc["t"].to_numpy(dtype=float); r = magnitude_mg(acc)
    xyz = acc[["x", "y", "z"]].to_numpy(dtype=float)
    lo = np.searchsorted(t, starts); hi = np.searchsorted(t, np.asarray(starts) + length_s)
    out = []
    for a, b in zip(lo, hi):
        if b - a < max(4, 0.5 * length_s * fs):
            out.append((np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)); continue
        seg = r[a:b]; enmo = np.maximum(seg - 1000.0, 0).mean(); sd = seg.std()
        spec = np.abs(np.fft.rfft(seg - seg.mean())); freqs = np.fft.rfftfreq(len(seg), 1 / fs)
        band = (freqs >= 0.5) & (freqs <= 4.0)
        dom = float(freqs[band][spec[band].argmax()]) if band.any() and spec[band].max() > 0 else np.nan
        m = xyz[a:b].mean(axis=0)
        out.append((enmo, sd, dom, *m))
    return pd.DataFrame(out, columns=["enmo_mg", "sd_mg", "dom_freq_hz", "mx", "my", "mz"])


def angle_z(acc, block_s=5):
    """Arm angle (deg) per block from the mean axes: atan(z / sqrt(x^2 + y^2)) (van Hees et al. 2015)."""
    fs = _fs(acc["t"]); n = int(round(block_s * fs)); t0 = float(acc["t"].iloc[0])
    xyz = acc[["x", "y", "z"]].to_numpy(dtype=float); k = len(xyz) // n
    if k == 0: return pd.DataFrame(columns=["block_start", "angle_deg"])
    m = xyz[: k * n].reshape(k, n, 3).mean(axis=1)
    ang = np.degrees(np.arctan2(m[:, 2], np.sqrt(m[:, 0] ** 2 + m[:, 1] ** 2)))
    return pd.DataFrame({"block_start": t0 + np.arange(k) * block_s, "angle_deg": ang})


def motion_freq_windows(acc, starts, length_s, band=(0.5, 4.0), nfft=1024):
    """Dominant frequency (Hz) of the acceleration magnitude per window [s, s+length) within `band` (Q12 crossover check).
    NaN if the window has too few samples or no motion."""
    fs = _fs(acc["t"]); t = acc["t"].to_numpy(dtype=float); r = magnitude_mg(acc)
    lo = np.searchsorted(t, starts); hi = np.searchsorted(t, np.asarray(starts) + length_s)
    out = np.full(len(lo), np.nan)
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b - a < 0.8 * length_s * fs: continue
        seg = r[a:b] - r[a:b].mean()
        if seg.std() < 1e-6: continue
        n = max(nfft, len(seg)); spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n)); fr = np.fft.rfftfreq(n, 1 / fs)
        m = (fr >= band[0]) & (fr <= band[1])
        if m.any(): out[i] = fr[m][spec[m].argmax()]
    return out
