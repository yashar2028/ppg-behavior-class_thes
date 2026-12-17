"""Adapter: PPG-DaLiA (Reiss et al. 2019; UCI, CC BY 4.0). Device profile A (research wristband, Empatica E4).

Framework input (what the E4 delivered):
  ppg 64 Hz, acc 32 Hz (g), eda 4 Hz, temp 4 Hz           – synchronised signals from SX.pkl (wrist)
  hr 1 Hz, ibi                                            – the E4's own output (HR.csv, IBI.csv in SX_E4.zip)
Truth (evaluation only):
  reference_hr per 8-s window (2-s shift) from the chest ECG (SX.pkl 'label'); activity at 4 Hz (protocol labels).

Alignment: the pkl signals are a synchronised excerpt of the raw E4 export. The excerpt's position in BVP.csv is found
by exact sample matching; HR.csv and IBI.csv are shifted by the same offset (their own start times are in their headers).
"""
import io
import os
import zipfile

import numpy as np
import pandas as pd

from ..recording import Recording
from . import _safe_pickle
from .base import DATA_ROOT, CapabilityProfile, ChannelInfo, Session, Truth, map_labels, segments

ROOT = os.path.join(DATA_ROOT, "ppg_dalia", "extracted", "PPG_FieldStudy")
SUBJECTS = [f"S{k}" for k in range(1, 16)]
FS = {"BVP": 64, "ACC": 32, "EDA": 4, "TEMP": 4}

PROFILE = CapabilityProfile(
    dataset="ppg_dalia", device="Empatica E4", body_site="non-dominant wrist", profile="A",
    channels={"hr": ChannelInfo(1.0, "beats/min", "computed by device"), "ibi": ChannelInfo(None, "s", "computed by device"),
              "ppg": ChannelInfo(64.0, "a.u. (BVP)", "raw sensor"), "acc": ChannelInfo(32.0, "g", "raw sensor"),
              "eda": ChannelInfo(4.0, "microsiemens", "raw sensor"), "temp": ChannelInfo(4.0, "deg C", "raw sensor")},
    hr_source="device: Empatica E4, closed algorithm ('average heart rate extracted from the BVP signal', HR.csv)",
    device_labels=(), device_values=(), clock="absolute UTC", tz="Europe/Berlin",
    notes=("Body site per dataset readme: E4 on the non-dominant wrist (to verify per subject).",
           "Lunch break (activity 6) is mixed and excluded from scoring.",
           "E4 heart rate responds late: correlation with the ECG peaks at a +40-60 s shift with little gain (S1, S5, S9; "
           "checked 1 Dec 2026). Clocks are aligned exactly (BVP sample match), so this is a property of the device "
           "algorithm and is not corrected."))


def _read_e4_csv(z, name):
    lines = z.read(name).decode("utf8").strip().splitlines()
    start = float(lines[0].split(",")[0]); fs = float(lines[1].split(",")[0])
    vals = np.array([[float(x) for x in ln.split(",")] for ln in lines[2:]])
    return start, fs, vals


def _offset_s(bvp_csv, bvp_pkl, fs=64.0, n=256):
    w = bvp_pkl[:n]
    for i in np.flatnonzero(np.isclose(bvp_csv, w[0], atol=1e-6)):
        if i + n <= len(bvp_csv) and np.allclose(bvp_csv[i:i + n], w, atol=1e-6):
            return i / fs
    raise ValueError("PPG-DaLiA: pkl excerpt not found in BVP.csv")


def load(subject: str) -> Session:
    folder = os.path.join(ROOT, subject)
    d = _safe_pickle.load(os.path.join(folder, f"{subject}.pkl"))
    w = d["signal"]["wrist"]
    bvp = np.asarray(w["BVP"], float).ravel(); acc = np.asarray(w["ACC"], float)
    eda = np.asarray(w["EDA"], float).ravel(); temp = np.asarray(w["TEMP"], float).ravel()
    with zipfile.ZipFile(os.path.join(folder, f"{subject}_E4.zip")) as z:
        bvp_start, _, bvp_csv = _read_e4_csv(z, "BVP.csv")
        hr_start, hr_fs, hr = _read_e4_csv(z, "HR.csv")
        ibi_lines = z.read("IBI.csv").decode("utf8").strip().splitlines()
    t0_unix = bvp_start + _offset_s(bvp_csv.ravel(), bvp)            # pkl t = 0
    ibi_start = float(ibi_lines[0].split(",")[0])
    ibi = pd.DataFrame([[float(x) for x in ln.split(",")] for ln in ibi_lines[1:]], columns=["t", "ibi_s"])
    ibi["t"] += ibi_start - t0_unix
    dur = len(bvp) / FS["BVP"]
    hr_df = pd.DataFrame({"t": hr_start - t0_unix + np.arange(len(hr)) / hr_fs, "hr": hr.ravel()})
    keep = lambda df: df[(df.t >= 0) & (df.t < dur)].reset_index(drop=True)
    rec = Recording(
        person_id=f"dalia_{subject}", start_utc=pd.Timestamp(t0_unix, unit="s", tz="UTC"), tz=PROFILE.tz,
        hr=keep(hr_df), ibi=keep(ibi),
        ppg=pd.DataFrame({"t": np.arange(len(bvp)) / FS["BVP"], "bvp": bvp}),
        acc=pd.DataFrame({"t": np.arange(len(acc)) / FS["ACC"], "x": acc[:, 0], "y": acc[:, 1], "z": acc[:, 2]}),
        eda=pd.DataFrame({"t": np.arange(len(eda)) / FS["EDA"], "eda": eda}),
        temp=pd.DataFrame({"t": np.arange(len(temp)) / FS["TEMP"], "temp": temp}),
        device={"model": PROFILE.device, "body_site": PROFILE.body_site})
    label = np.asarray(d["label"], float).ravel()
    ref = pd.DataFrame({"t_start": 2.0 * np.arange(len(label)), "t_end": 2.0 * np.arange(len(label)) + 8.0, "hr": label})
    act = np.asarray(d["activity"]).ravel().astype(int)
    seg = segments(np.arange(len(act)) / 4.0, act, end_t=len(act) / 4.0)
    truth = Truth(activity=map_labels(seg, "ppg_dalia"), reference_hr=ref,
                  reference_source="chest ECG (RespiBAN, 700 Hz), heart rate per 8-s window, from the dataset")
    return Session("ppg_dalia", subject, rec, PROFILE, truth)
