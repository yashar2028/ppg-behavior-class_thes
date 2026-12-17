"""Adapter: PhysioNet 'Wearable Device Dataset from Induced Stress and Structured Exercise Sessions' v1.0.1 (ODC-By).
Device profile A (Empatica E4). No reference heart rate.

Framework input: hr 1 Hz and ibi (E4 output), ppg 64 Hz, acc 32 Hz (1/64 g -> g), eda 4 Hz, temp 4 Hz.
Truth (evaluation only): STRESS sessions – protocol phases from the button presses (mapping from the dataset notebook;
baseline ASSUMED to be presses 1-2) with stress tasks as context episodes and self-rated stress (1-10);
AEROBIC / ANAEROBIC sessions – one session-level label, excluded from scoring.

Subject ids: "<SESSION>/<id>", e.g. "STRESS/S05", "AEROBIC/S03".
Clock: E4 start times as recorded (device clock; the dates are from 2013 and may not be set correctly). Time zone unknown.
"""
import os

import numpy as np
import pandas as pd

from ..recording import Recording
from .base import DATA_ROOT, CapabilityProfile, ChannelInfo, Session, Truth, label_map_meta, map_labels

ROOT = os.path.join(DATA_ROOT, "stress_exercise", "extracted",
                    "wearable-device-dataset-from-induced-stress-and-structured-exercise-sessions-1.0.1")
PHASES = {"V1": [("baseline", 1, 2), ("stroop", 3, 4), ("first_rest", 4, 5), ("tmct", 5, 6), ("second_rest", 6, 7),
                 ("real_opinion", 7, 8), ("opposite_opinion", 9, 10), ("subtract", 11, 12)],
          "V2": [("baseline", 1, 2), ("tmct", 2, 3), ("first_rest", 3, 4), ("real_opinion", 4, 5),
                 ("opposite_opinion", 6, 7), ("second_rest", 7, 8), ("subtract", 8, 9)]}
EXCLUDE = {"STRESS/S02": "duplicated signals (data_constraints.txt)", "STRESS/f07": "PPG and temperature covered by the dock"}

PROFILE = CapabilityProfile(
    dataset="stress_exercise", device="Empatica E4", body_site="wrist", profile="A",
    channels={"hr": ChannelInfo(1.0, "beats/min", "computed by device"), "ibi": ChannelInfo(None, "s", "computed by device"),
              "ppg": ChannelInfo(64.0, "a.u. (BVP)", "raw sensor"), "acc": ChannelInfo(32.0, "g", "raw sensor"),
              "eda": ChannelInfo(4.0, "microsiemens", "raw sensor"), "temp": ChannelInfo(4.0, "deg C", "raw sensor")},
    hr_source="device: Empatica E4, closed algorithm", clock="device clock (dates may be unset)", tz=None,
    notes=("No reference heart rate.", "Known problems per data_constraints.txt; S02 and f07 excluded."))


def subjects(session="STRESS"):
    return [f"{session}/{s}" for s in sorted(os.listdir(os.path.join(ROOT, "Wearable_Dataset", session))) if f"{session}/{s}" not in EXCLUDE]


def _read(path):
    with open(path, encoding="utf8") as f:
        start = pd.Timestamp(f.readline().split(",")[0].strip(), tz="UTC"); fs = float(f.readline().split(",")[0])
    x = pd.read_csv(path, header=None, skiprows=2).to_numpy(dtype=float)
    return start, fs, x


def load(subject: str) -> Session:
    session, sid = subject.split("/")
    folder = os.path.join(ROOT, "Wearable_Dataset", session, sid)
    sig = {ch: _read(os.path.join(folder, f"{ch}.csv")) for ch in ("BVP", "ACC", "EDA", "TEMP", "HR")}
    t0 = min(v[0] for v in sig.values())
    ser = lambda ch: (sig[ch][0] - t0).total_seconds() + np.arange(len(sig[ch][2])) / sig[ch][1]
    ibi = None
    try:
        with open(os.path.join(folder, "IBI.csv"), encoding="utf8") as f: istart = pd.Timestamp(f.readline().split(",")[0].strip(), tz="UTC")
        ib = pd.read_csv(os.path.join(folder, "IBI.csv"), header=None, skiprows=1, names=["t", "ibi_s"])
        ib["t"] += (istart - t0).total_seconds(); ibi = ib
    except (pd.errors.EmptyDataError, ValueError, IndexError):
        pass
    a = sig["ACC"][2] / 64.0
    rec = Recording(
        person_id=f"stress_{sid}", start_utc=t0, tz="UTC",
        hr=pd.DataFrame({"t": ser("HR"), "hr": sig["HR"][2][:, 0]}), ibi=ibi,
        ppg=pd.DataFrame({"t": ser("BVP"), "bvp": sig["BVP"][2][:, 0]}),
        acc=pd.DataFrame({"t": ser("ACC"), "x": a[:, 0], "y": a[:, 1], "z": a[:, 2]}),
        eda=pd.DataFrame({"t": ser("EDA"), "eda": sig["EDA"][2][:, 0]}),
        temp=pd.DataFrame({"t": ser("TEMP"), "temp": sig["TEMP"][2][:, 0]}),
        device={"model": "Empatica E4", "body_site": "wrist"})
    end = float(rec.duration_s())
    if session == "STRESS":
        try:
            tags = [0.0] + [(pd.Timestamp(x, tz="UTC") - t0).total_seconds()
                            for x in pd.read_csv(os.path.join(folder, "tags.csv"), header=None)[0]]
        except pd.errors.EmptyDataError:
            tags = [0.0]
        version = "V1" if sid.startswith("S") else "V2"
        need = max(e for _, _, e in PHASES[version])
        rows = [(tags[s], tags[e], name) for name, s, e in PHASES[version]] if len(tags) > need else []
        seg = pd.DataFrame(rows, columns=["t_start", "t_end", "original"])
        stress = set(label_map_meta("stress_exercise", "_stress"))
        ctx = seg[seg.original.isin(stress)].assign(kind="stress", value=1)[["kind", "t_start", "t_end", "value"]].reset_index(drop=True)
        notes = () if rows else (f"only {len(tags) - 1} button presses; phases not assigned",)
    else:
        seg = pd.DataFrame([(0.0, end, session)], columns=["t_start", "t_end", "original"])
        ctx = pd.DataFrame(columns=["kind", "t_start", "t_end", "value"]); notes = ()
    truth = Truth(activity=map_labels(seg, "stress_exercise"), context=ctx, reference_source="none", notes=notes)
    return Session("stress_exercise", subject, rec, PROFILE, truth)
