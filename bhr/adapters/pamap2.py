"""Adapter: PAMAP2 Physical Activity Monitoring (UCI 231, CC BY 4.0). Motion only (profile M), used for classifier
training and testing; adds running, cycling and lying.

Framework input: acc x/y/z of the IMU on the dominant wrist ('hand' IMU, +-16 g accelerometer, columns 5-7, m/s^2 -> g),
100 Hz. The IMU temperature is the sensor's temperature, not skin temperature, and is not used.
Truth (evaluation only): activity ID per sample (researchers' protocol labels, mapped in label_map.json) and the heart
rate of the PAMAP2 heart-rate monitor (about 9 Hz; type not stated in the readme), kept as a reference.

Subject ids: "101".."109" (Protocol folder); optional activities ("Optional" folder) via load(subject, part="optional").
Clock: seconds from the start of the file; no calendar time.
"""
import os

import numpy as np
import pandas as pd

from ..recording import Recording
from .base import DATA_ROOT, G, CapabilityProfile, ChannelInfo, Session, Truth, map_labels, segments

ROOT = os.path.join(DATA_ROOT, "pamap2", "extracted", "PAMAP2_Dataset")
COLS = {"t": 0, "activity": 1, "hr": 2, "ax": 4, "ay": 5, "az": 6}

PROFILE = CapabilityProfile(
    dataset="pamap2", device="Colibri wireless IMU (Trivisio)", body_site="dominant wrist", profile="M",
    channels={"acc": ChannelInfo(100.0, "g", "raw sensor")}, hr_source="none",
    clock="relative (seconds from file start)", tz=None,
    notes=("Scripted protocol; used only for training and testing behaviour recognition.",
           "Heart rate from the separate heart-rate monitor is kept as truth, not as framework input."))


def subjects(part="protocol"):
    folder = os.path.join(ROOT, "Protocol" if part == "protocol" else "Optional")
    return sorted(f[7:10] for f in os.listdir(folder) if f.startswith("subject") and f.endswith(".dat"))


def load(subject: str, part: str = "protocol") -> Session:
    path = os.path.join(ROOT, "Protocol" if part == "protocol" else "Optional", f"subject{subject}.dat")
    x = np.loadtxt(path, usecols=list(COLS.values()))
    t = x[:, 0] - x[0, 0]
    ok = np.isfinite(x[:, 3:6]).all(1)
    rec = Recording(person_id=f"pamap2_{subject}", start_utc=pd.Timestamp("2000-01-01 12:00", tz="UTC"), tz="UTC",
                    acc=pd.DataFrame({"t": t[ok], "x": x[ok, 3] / G, "y": x[ok, 4] / G, "z": x[ok, 5] / G}),
                    device={"model": PROFILE.device, "body_site": PROFILE.body_site})
    hr_ok = np.isfinite(x[:, 2])
    ref = pd.DataFrame({"t_start": t[hr_ok], "t_end": t[hr_ok] + 0.1, "hr": x[hr_ok, 2]})
    seg = segments(t, x[:, 1].astype(int), end_t=t[-1] + 0.01)
    truth = Truth(activity=map_labels(seg, "pamap2"), reference_hr=ref,
                  reference_source="PAMAP2 heart-rate monitor (about 9 Hz; device type not stated)")
    return Session("pamap2", f"{subject}{'' if part == 'protocol' else '_optional'}", rec, PROFILE, truth)
