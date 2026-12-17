"""Adapter: PhysioNet 'Wrist PPG During Exercise' 1.0.0 (Jarchi & Casson 2017; ODC-By). Confirmation dataset (D5, 11 Dec):
never used for building, tuning or training anything in the framework. Device: Shimmer3 GSR+ on the left wrist.

Framework input (raw sensors only – the device computes no heart rate):
  ppg  – wrist PPG (green), 256 Hz nominal, at the device's own sample times
  acc  – wide-range wrist accelerometer x/y/z (m/s^2 -> g)
  Heart rate must be computed from the raw PPG (hr_from='ppg', BeliefPPG; BeliefPPG was not trained on this dataset).
Truth (evaluation only): chest-ECG R peaks marked by the dataset authors (.atr) -> reference heart rate per second;
activity of the whole record from its name (walk / run / low or high resistance bike).

Format: WFDB, 16-bit samples, 15 interleaved channels; physical = (digital - baseline) / gain (header). The R-peak
annotations use the MIT format, read here without extra packages.
"""
import os

import numpy as np
import pandas as pd

from ..recording import Recording
from .base import DATA_ROOT, G, CapabilityProfile, ChannelInfo, Session, Truth

ROOT = os.path.join(DATA_ROOT, "wrist_ppg_exercise", "wrist-ppg-during-exercise-1.0.0")
BEATS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 25, 30, 34, 35, 38}   # MIT beat annotation codes
ACTIVITY = {"walk": "walking", "run": "running", "low_resistance_bike": "cycling", "high_resistance_bike": "cycling"}

PROFILE = CapabilityProfile(
    dataset="wrist_ppg_exercise", device="Shimmer3 GSR+", body_site="left wrist", profile="A",
    channels={"ppg": ChannelInfo(256.0, "a.u. (raw PPG)", "raw sensor"), "acc": ChannelInfo(256.0, "g", "raw sensor")},  # row clock
    hr_source="computed from raw PPG with BeliefPPG (no device heart rate)", clock="relative (no absolute date)", tz="UTC",
    notes=("Confirmation dataset: not used for any design decision.", "Cycling PPG is low-pass filtered at 15 Hz by the dataset authors.",
           "Activity truth is per record (record name); each record may begin with a short rest.",
           "During walking and running the wrist PPG is dominated by motion (strongest PPG rhythm 75-191 bpm vs ECG 56-75 bpm "
           "in s1_walk, s8_walk; checked 11 Dec 2026): a hard case for active behaviour."))


def subjects():
    with open(os.path.join(ROOT, "RECORDS"), encoding="utf8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def _header(rec):
    with open(os.path.join(ROOT, rec + ".hea"), encoding="utf8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    n_sig, fs, n = lines[0].split()[1:4]
    sigs = []
    for ln in lines[1:1 + int(n_sig)]:
        parts = ln.split(); gain_s = parts[2]
        gain = float(gain_s.split("(")[0]); base = float(gain_s.split("(")[1].split(")")[0]) if "(" in gain_s else 0.0
        sigs.append({"name": parts[-1], "gain": gain, "baseline": base})
    comments = [ln[1:].strip() for ln in lines if ln.startswith("#")]
    return int(n_sig), float(fs), int(n), sigs, comments


def _read_atr(rec):
    """MIT annotation format: 16-bit words, top 6 bits type, low 10 bits time step; 59 = SKIP (32-bit step follows)."""
    b = np.fromfile(os.path.join(ROOT, rec + ".atr"), dtype="<u2")
    t, out, i = 0, [], 0
    while i < len(b):
        w = int(b[i]); typ, val = w >> 10, w & 0x3FF
        if typ == 0 and val == 0: break
        if typ == 59:                                    # SKIP: signed 32-bit interval, high word first
            v = (int(b[i + 1]) << 16) | int(b[i + 2])
            t += v - (1 << 32) if v >= (1 << 31) else v; i += 3; continue
        if typ in (60, 61, 62):
            i += 1; continue
        if typ == 63:
            i += 1 + (val + 1) // 2; continue
        t += val
        if typ in BEATS: out.append((t, typ))
        i += 1
    return np.array([x for x, _ in out], dtype=float)


def load(subject: str) -> Session:
    n_sig, fs, n, sigs, comments = _header(subject)
    raw = np.fromfile(os.path.join(ROOT, subject + ".dat"), dtype="<i2")[: n * n_sig].reshape(-1, n_sig).astype(float)
    phys = {s["name"]: (raw[:, k] - s["baseline"]) / s["gain"] for k, s in enumerate(sigs)}
    # Timeline: the WFDB record stores all 15 signals row by row at one rate (header: 256 Hz), so row k is at k/256 s for
    # the wrist signals as for the ECG. The device's own sample-time channel (16 bit, wraps every ~60 s) is not used:
    # its unwrapped clock runs 2-9 % off the row clock and no documentation says which one the authors aligned to.
    t_dev = np.arange(n) / fs
    ok = np.ones(n, bool)
    t_ecg = np.arange(n) / fs
    rec = Recording(
        person_id=f"wrist_{subject.split('_')[0]}", start_utc=pd.Timestamp("2000-01-01 12:00", tz="UTC"), tz="UTC",
        ppg=pd.DataFrame({"t": t_dev[ok], "bvp": phys["wrist_ppg"][ok]}),
        acc=pd.DataFrame({"t": t_dev[ok], "x": phys["wrist_wide_range_accelerometer_x"][ok] / G,
                          "y": phys["wrist_wide_range_accelerometer_y"][ok] / G, "z": phys["wrist_wide_range_accelerometer_z"][ok] / G}),
        device={"model": PROFILE.device, "body_site": PROFILE.body_site})
    rp = _read_atr(subject) / fs
    ibi = np.diff(rp); tm = rp[1:]
    good = (ibi > 0.3) & (ibi < 2.0)
    hr = pd.Series(60.0 / ibi[good], index=tm[good])
    sec = np.arange(0, int(t_ecg[-1]))
    ref_hr = [hr[(hr.index >= s0) & (hr.index < s0 + 1)].mean() for s0 in sec]
    ref = pd.DataFrame({"t_start": sec.astype(float), "t_end": sec + 1.0, "hr": ref_hr}).dropna().reset_index(drop=True)
    key = subject.split("_", 1)[1]
    act = pd.DataFrame([{"t_start": 0.0, "t_end": float(t_ecg[-1]), "label": ACTIVITY.get(key), "original": key}])
    truth = Truth(activity=act, reference_hr=ref, reference_source="chest ECG, R peaks marked by the dataset authors (.atr)",
                  notes=tuple(comments))
    return Session("wrist_ppg_exercise", subject, rec, PROFILE, truth)
