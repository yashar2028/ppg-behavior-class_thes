"""Adapter: Walch et al. 2019 Apple Watch sleep set (PhysioNet sleep-accel 1.0.0, ODC-By). Device profile B.

Framework input (what the Apple Watch delivered; raw motion via the researchers' watch app):
  hr   – Apple Watch heart rate, about every 5 s (computed by the watch)
  acc  – raw acceleration x/y/z in g, about 50 Hz
  steps – step counts (only from the days before the night; outside the cropped window, so usually absent)
Truth (evaluation only): polysomnography stage per 30-s epoch (-1 unscored, 0 wake, 1-4 NREM, 5 REM).

Clock: all times are seconds relative to the start of polysomnography; there is no absolute date. The recording is cropped
to the scored night (first to last labelled epoch). start_utc is a PLACEHOLDER (22:00) so that the framework's day/night
stratum treats the recording as night; it carries no real date.
"""
import os

import numpy as np
import pandas as pd

from ..recording import Recording
from .base import DATA_ROOT, CapabilityProfile, ChannelInfo, Session, Truth, map_labels, segments

ROOT = os.path.join(DATA_ROOT, "sleep_accel", "motion-and-heart-rate-from-a-wrist-worn-wearable-and-labeled-sleep-from-polysomnography-1.0.0")
PLACEHOLDER_START = pd.Timestamp("2000-01-01 22:00", tz="UTC")

PROFILE = CapabilityProfile(
    dataset="walch2019", device="Apple Watch (Series 2/3)", body_site="wrist", profile="B",
    channels={"hr": ChannelInfo(0.2, "beats/min", "computed by device"), "acc": ChannelInfo(50.0, "g", "raw sensor")},
    hr_source="device: Apple Watch, closed algorithm (heart rate about every 5 s)",
    clock="relative (no absolute date; placeholder start 22:00)", tz="UTC",
    notes=("Raw motion was recorded with the researchers' own watch app; a normal Apple Watch export does not contain it.",
           "Recording cropped to the scored polysomnography night."))


def subjects():
    return sorted(f.split("_")[0] for f in os.listdir(os.path.join(ROOT, "labels")) if f.endswith("_labeled_sleep.txt"))


def load(subject: str) -> Session:
    lab = np.loadtxt(os.path.join(ROOT, "labels", f"{subject}_labeled_sleep.txt"))
    hr = np.loadtxt(os.path.join(ROOT, "heart_rate", f"{subject}_heartrate.txt"), delimiter=",")
    acc = np.loadtxt(os.path.join(ROOT, "motion", f"{subject}_acceleration.txt"))
    t_lo, t_hi = lab[:, 0].min(), lab[:, 0].max() + 30.0
    inwin = lambda t: (t >= t_lo) & (t < t_hi)
    hr = hr[inwin(hr[:, 0])]; acc = acc[inwin(acc[:, 0])]
    acc = acc[np.r_[True, np.diff(acc[:, 0]) > 0]]                     # drop repeated time stamps
    rec = Recording(
        person_id=f"walch_{subject}", start_utc=PLACEHOLDER_START, tz="UTC",
        hr=pd.DataFrame({"t": hr[:, 0] - t_lo, "hr": hr[:, 1]}),
        acc=pd.DataFrame({"t": acc[:, 0] - t_lo, "x": acc[:, 1], "y": acc[:, 2], "z": acc[:, 3]}),
        device={"model": PROFILE.device, "body_site": PROFILE.body_site})
    seg = segments(lab[:, 0] - t_lo, lab[:, 1].astype(int), end_t=t_hi - t_lo)
    truth = Truth(activity=map_labels(seg, "walch2019"), reference_source="none (polysomnography stages only)",
                  notes=("Sleep stages scored by sleep technicians; label 'sleep' covers N1-N4 and REM.",))
    return Session("walch2019", subject, rec, PROFILE, truth)
