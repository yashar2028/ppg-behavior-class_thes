"""Adapter: WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (UCI 507, 2019, CC BY 4.0).
Motion only (profile M): smartwatch accelerometer on the dominant hand, 20 Hz, used for classifier training and testing.

Framework input: acc x/y/z (m/s^2 -> g). No heart rate.
Truth (evaluation only): the scripted activity of each 3-minute block (activity_key.txt, mapped in label_map.json).

Clock: each activity block has its own stretch of the watch clock (nanoseconds, not a calendar time) and blocks are not
recorded in alphabetical order. Blocks are placed one after another in the order they were recorded, separated by a
60-s gap, so that no 30-s epoch mixes two activities. Duplicate time stamps are dropped.
"""
import os

import numpy as np
import pandas as pd

from ..recording import Recording
from .base import DATA_ROOT, G, CapabilityProfile, ChannelInfo, Session, Truth, map_labels

ROOT = os.path.join(DATA_ROOT, "wisdm", "extracted", "wisdm-dataset", "raw", "watch", "accel")
GAP_S = 60.0

PROFILE = CapabilityProfile(
    dataset="wisdm2019", device="LG G Watch (smartwatch)", body_site="dominant wrist", profile="M",
    channels={"acc": ChannelInfo(20.0, "g", "raw sensor")}, hr_source="none",
    clock="relative (activity blocks placed one after another)", tz=None,
    notes=("Scripted 3-minute activities; used only for training and testing behaviour recognition.",))


def subjects():
    return sorted(f.split("_")[1] for f in os.listdir(ROOT) if f.startswith("data_") and f.endswith("_accel_watch.txt"))


def load(subject: str) -> Session:
    d = pd.read_csv(os.path.join(ROOT, f"data_{subject}_accel_watch.txt"), header=None,
                    names=["subject", "activity", "ts", "x", "y", "z"], dtype={"activity": str, "z": str})
    d["z"] = d["z"].str.rstrip(";").astype(float)
    blocks = sorted(((g.ts.min(), a, g) for a, g in d.groupby("activity")), key=lambda b: b[0])
    parts, segs, t_next = [], [], 0.0
    for _, a, g in blocks:
        g = g.sort_values("ts").drop_duplicates("ts")
        t = (g.ts.to_numpy(float) - g.ts.min()) / 1e9 + t_next
        parts.append(pd.DataFrame({"t": t, "x": g.x / G, "y": g.y / G, "z": g.z / G}))
        segs.append((t[0], t[-1], a)); t_next = t[-1] + GAP_S
    rec = Recording(person_id=f"wisdm_{subject}", start_utc=pd.Timestamp("2000-01-01 12:00", tz="UTC"), tz="UTC",
                    acc=pd.concat(parts, ignore_index=True), device={"model": PROFILE.device, "body_site": PROFILE.body_site})
    truth = Truth(activity=map_labels(pd.DataFrame(segs, columns=["t_start", "t_end", "original"]), "wisdm2019"))
    return Session("wisdm2019", subject, rec, PROFILE, truth)
