"""Motion features per 30-s epoch for behaviour recognition (feature set 'v1').

Common format first: acceleration (g) is low-pass filtered (8 Hz) and resampled onto a uniform 20-Hz grid – the lowest
rate among the training datasets (WISDM) – so that all devices are described the same way. Grid points more than 0.5 s
from a real sample are marked missing; an epoch needs >= 90 % valid points.

INVARIANT features (do not depend on how a device orients its axes or on which wrist it is worn), from the vector
magnitude VM = |a| and from changes of the gravity direction:
  enmo_mg, vm_sd_mg, vm_mad_mg, vm_p10_mg, vm_p50_mg, vm_p90_mg, vm_iqr_mg, jerk_mg      intensity and its spread
  dom_freq_hz, dom_frac, spec_entropy, band_lo, band_mid, band_hi, log_power            rhythm (0.3-5 Hz spectrum)
  acf_peak                                                                               periodicity (lags 0.25-2 s)
  dangle_mean_deg, dangle_max_deg, gravity_sd                                            wrist posture changes
ORIENTATION features (axis-dependent; only for within-dataset comparison): g_x, g_y, g_z (mean gravity direction).
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

FS = 20.0
EPOCH_S = 30.0
INVARIANT = ["enmo_mg", "vm_sd_mg", "vm_mad_mg", "vm_p10_mg", "vm_p50_mg", "vm_p90_mg", "vm_iqr_mg", "jerk_mg",
             "dom_freq_hz", "dom_frac", "spec_entropy", "band_lo", "band_mid", "band_hi", "log_power", "acf_peak",
             "dangle_mean_deg", "dangle_max_deg", "gravity_sd"]
ORIENTATION = ["g_x", "g_y", "g_z"]


def resample(acc: pd.DataFrame, fs: float = FS):
    """Uniform grid t (s) and xyz (g) at fs; rows far from real samples are NaN."""
    t = acc["t"].to_numpy(float); xyz = acc[["x", "y", "z"]].to_numpy(float)
    ok = np.isfinite(xyz).all(1); t, xyz = t[ok], xyz[ok]
    order = np.argsort(t, kind="stable"); t, xyz = t[order], xyz[order]
    keep = np.r_[True, np.diff(t) > 0]; t, xyz = t[keep], xyz[keep]
    src_fs = 1.0 / np.median(np.diff(t))
    if src_fs > 2.2 * 8.0:                                   # anti-alias before downsampling
        b, a = butter(4, 8.0 / (src_fs / 2), btype="low")
        gaps = np.flatnonzero(np.diff(t) > 1.0) + 1
        parts = np.split(np.arange(len(t)), gaps)
        xyz = xyz.copy()
        for p in parts:
            if len(p) > 3 * 13: xyz[p] = filtfilt(b, a, xyz[p], axis=0)
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    out = np.column_stack([np.interp(grid, t, xyz[:, k]) for k in range(3)])
    idx = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    near = np.minimum(np.abs(t[idx] - grid), np.abs(t[idx - 1] - grid))
    out[near > 0.5] = np.nan
    return grid, out


def _epoch(xyz):
    """Features of one epoch (N x 3, g, uniform 20 Hz, no NaN)."""
    vm = np.sqrt((xyz ** 2).sum(1)) * 1000.0                 # mg
    f = {}
    f["enmo_mg"] = np.maximum(vm - 1000.0, 0).mean()
    f["vm_sd_mg"] = vm.std(); f["vm_mad_mg"] = np.abs(vm - vm.mean()).mean()
    p10, p25, p50, p75, p90 = np.percentile(vm, [10, 25, 50, 75, 90])
    f.update(vm_p10_mg=p10 - 1000, vm_p50_mg=p50 - 1000, vm_p90_mg=p90 - 1000, vm_iqr_mg=p75 - p25)
    f["jerk_mg"] = np.abs(np.diff(vm)).mean()
    x = vm - vm.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2; fr = np.fft.rfftfreq(len(x), 1 / FS)
    band = (fr >= 0.3) & (fr <= 5.0); p = spec[band]; tot = p.sum()
    if tot > 0:
        k = p.argmax(); f["dom_freq_hz"] = fr[band][k]; f["dom_frac"] = p[k] / tot
        q = p / tot; f["spec_entropy"] = float(-(q[q > 0] * np.log(q[q > 0])).sum() / np.log(len(q)))
        fb = fr[band]
        f["band_lo"] = p[(fb < 1.0)].sum() / tot; f["band_mid"] = p[(fb >= 1.0) & (fb < 2.5)].sum() / tot; f["band_hi"] = p[fb >= 2.5].sum() / tot
    else:
        f.update(dom_freq_hz=0.0, dom_frac=0.0, spec_entropy=0.0, band_lo=0.0, band_mid=0.0, band_hi=0.0)
    f["log_power"] = np.log10(tot + 1e-6)
    if x.std() > 1e-9:
        ac = np.correlate(x, x, "full")[len(x) - 1:] / (x.var() * np.arange(len(x), 0, -1))
        f["acf_peak"] = float(ac[int(0.25 * FS): int(2 * FS) + 1].max())
    else:
        f["acf_peak"] = 0.0
    n = int(5 * FS); k = len(xyz) // n
    gm = xyz[: k * n].reshape(k, n, 3).mean(1)
    gu = gm / np.linalg.norm(gm, axis=1, keepdims=True)
    da = np.degrees(np.arccos(np.clip((gu[1:] * gu[:-1]).sum(1), -1, 1))) if k > 1 else np.array([0.0])
    f["dangle_mean_deg"] = da.mean(); f["dangle_max_deg"] = da.max()
    g = xyz.mean(0); gn = g / (np.linalg.norm(g) + 1e-9)
    f["gravity_sd"] = float(np.linalg.norm(xyz - g, axis=1).std())
    f["g_x"], f["g_y"], f["g_z"] = gn
    return f


def epoch_features(acc: pd.DataFrame, starts=None, epoch_s: float = EPOCH_S) -> pd.DataFrame:
    """One row per epoch [s, s+epoch_s): e_start, coverage and all features (NaN if coverage < 0.9)."""
    cols = INVARIANT + ORIENTATION
    if acc is None or len(acc) < 10:
        return pd.DataFrame(columns=["e_start", "coverage"] + cols)
    grid, xyz = resample(acc)
    if starts is None: starts = np.arange(0.0, grid[-1] - epoch_s + 1e-9, epoch_s)
    n = int(epoch_s * FS); rows = []
    lo = np.searchsorted(grid, starts)
    for s, a in zip(starts, lo):
        seg = xyz[a:a + n]; valid = np.isfinite(seg).all(1)
        cov = valid.sum() / n
        if cov < 0.9 or len(seg) < 0.9 * n:
            rows.append({"e_start": s, "coverage": cov}); continue
        r = _epoch(seg[valid]); r.update(e_start=s, coverage=cov); rows.append(r)
    return pd.DataFrame(rows).reindex(columns=["e_start", "coverage"] + cols)


STEPS = ["steps_cur", "steps_prev", "steps_next"]


def steps_features(steps: pd.DataFrame, starts, epoch_s: float = EPOCH_S) -> pd.DataFrame:
    """Feature set 'steps_v1' for devices that only give steps per minute: steps in the minute containing the epoch's
    middle, in the minute before and in the minute after."""
    if steps is None or not len(steps):
        return pd.DataFrame({"e_start": starts, **{k: np.nan for k in STEPS}})
    st = steps.dropna(subset=["steps"]); m = dict(zip((st.t // 60).astype(int), st.steps))
    mid = (np.asarray(starts) + epoch_s / 2) // 60
    return pd.DataFrame({"e_start": starts, "steps_cur": [m.get(int(k), np.nan) for k in mid],
                         "steps_prev": [m.get(int(k) - 1, np.nan) for k in mid], "steps_next": [m.get(int(k) + 1, np.nan) for k in mid]})
