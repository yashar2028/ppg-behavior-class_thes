"""Adapter: GalaxyPPG (Sci Data 2025; Zenodo 14635823, CC BY 4.0). Two devices per person, loaded separately:

  device="galaxywatch"  Samsung Galaxy Watch 5, consumer watch with raw access through a research logger app:
                        hr 1 Hz (watch algorithm; values with hrStatus != 1 set to missing, status kept as device flag),
                        ppg 25 Hz (raw green, inverted as the paper instructs), acc 25 Hz (m/s^2 -> g).
  device="e4"           Empatica E4 on the other wrist, profile A: hr 1 Hz, ibi, ppg 64 Hz, acc 32 Hz (1/64 g -> g), temp 4 Hz.
Truth (evaluation only): Polar H10 chest-strap heart rate (1 Hz) as reference; researcher-tagged sessions from Event.csv;
stress tasks (TSST, SSST) as context episodes.

Clocks: E4 timestamps are UTC (microseconds), Galaxy Watch and Event.csv UTC (milliseconds), Polar phone timestamps are
local time UTC+09:00 (paper, 'Data Records') and are shifted by -9 h.
"""
import os

import numpy as np
import pandas as pd

from ..recording import Recording
from .base import DATA_ROOT, G, CapabilityProfile, ChannelInfo, Session, Truth, label_map_meta, map_labels

ROOT = os.path.join(DATA_ROOT, "galaxyppg", "extracted", "Dataset")
SUBJECTS = [f"P{k:02d}" for k in range(2, 25)]   # P01 excluded: no Galaxy Watch data and no Event.csv (no activity truth)
POLAR_TZ_SHIFT_S = 9 * 3600

PROFILES = {
    "galaxywatch": CapabilityProfile(
        dataset="galaxyppg", device="Samsung Galaxy Watch 5", body_site="wrist (left or right, Meta.csv)", profile="B",
        channels={"hr": ChannelInfo(1.0, "beats/min", "computed by device"),
                  "ppg": ChannelInfo(25.0, "a.u. (raw green, inverted)", "raw sensor"),
                  "acc": ChannelInfo(25.0, "g", "raw sensor")},
        hr_source="device: Galaxy Watch 5, closed algorithm (Samsung Health Sensor SDK)",
        device_values=("hr_status",), clock="absolute UTC", tz="Asia/Seoul",
        notes=("Heart-rate values with hrStatus != 1 are set to missing; hrStatus is kept in device_flags.",
               "Watch inter-beat intervals are not used (timing within a data batch is not documented).",
               "Raw PPG and motion come through the researchers' logger app; a normal user export would not contain them.",
               "P07 and P08 have no watch heart rate (motion and PPG only).")),
    "e4": CapabilityProfile(
        dataset="galaxyppg", device="Empatica E4", body_site="wrist opposite the watch", profile="A",
        channels={"hr": ChannelInfo(1.0, "beats/min", "computed by device"), "ibi": ChannelInfo(None, "s", "computed by device"),
                  "ppg": ChannelInfo(64.0, "a.u. (BVP)", "raw sensor"), "acc": ChannelInfo(32.0, "g", "raw sensor"),
                  "temp": ChannelInfo(4.0, "deg C", "raw sensor")},
        hr_source="device: Empatica E4, closed algorithm", clock="absolute UTC", tz="Asia/Seoul"),
}


def _csv(subject, device, name):
    p = os.path.join(ROOT, subject, device, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def _watch_side(subject):
    m = pd.read_csv(os.path.join(ROOT, "Meta.csv")).set_index("UID")
    return {"L": "left wrist", "R": "right wrist"}.get(str(m.loc[subject, "GalaxyWatch"]), "unknown")


def _events(subject, t0):
    path = os.path.join(ROOT, subject, "Event.csv")
    if not os.path.exists(path): return pd.DataFrame(columns=["t_start", "t_end", "original"])
    ev = pd.read_csv(path)
    ev["t"] = ev["timestamp"] / 1000.0 - t0
    rows = []
    for name, g in ev.groupby("session", sort=False):
        enters = g[g.status == "ENTER"].t.to_list(); exits = g[g.status == "EXIT"].t.to_list()
        rows += [(a, b, name) for a, b in zip(enters, exits)]
    return pd.DataFrame(rows, columns=["t_start", "t_end", "original"]).sort_values("t_start").reset_index(drop=True)


def load(subject: str, device: str = "galaxywatch") -> Session:
    if device == "galaxywatch":
        hr = _csv(subject, "GalaxyWatch", "HR.csv"); ppg = _csv(subject, "GalaxyWatch", "PPG.csv"); acc = _csv(subject, "GalaxyWatch", "ACC.csv")
        if ppg is None or acc is None: raise FileNotFoundError(f"GalaxyPPG {subject}: no Galaxy Watch data")
        t0 = min([df.timestamp.min() for df in (hr, ppg, acc) if df is not None]) / 1000.0
        ts = lambda df: df["timestamp"].to_numpy(float) / 1000.0 - t0
        rec = Recording(
            person_id=f"galaxyppg_{subject}", start_utc=pd.Timestamp(t0, unit="s", tz="UTC"), tz="Asia/Seoul",
            hr=pd.DataFrame({"t": ts(hr), "hr": np.where(hr["hrStatus"] == 1, hr["hr"].astype(float), np.nan)}) if hr is not None else None,
            ppg=pd.DataFrame({"t": ts(ppg), "bvp": -ppg["ppg"].astype(float)}),
            acc=pd.DataFrame({"t": ts(acc), "x": acc.x / G, "y": acc.y / G, "z": acc.z / G}),
            device_flags=pd.DataFrame({"t": ts(hr), "kind": "hr_status", "value": hr["hrStatus"]}) if hr is not None else pd.DataFrame(columns=["t", "kind", "value"]),
            device={"model": PROFILES[device].device, "body_site": _watch_side(subject)})
    elif device == "e4":
        hr = _csv(subject, "E4", "HR.csv"); bvp = _csv(subject, "E4", "BVP.csv"); acc = _csv(subject, "E4", "ACC.csv")
        tmp = _csv(subject, "E4", "TEMP.csv"); ibi = _csv(subject, "E4", "IBI.csv")
        t0 = min(bvp.timestamp.min(), acc.timestamp.min(), hr.timestamp.min()) / 1e6
        ts = lambda df: df["timestamp"].to_numpy(float) / 1e6 - t0
        side = _watch_side(subject)
        rec = Recording(
            person_id=f"galaxyppg_{subject}", start_utc=pd.Timestamp(t0, unit="s", tz="UTC"), tz="Asia/Seoul",
            hr=pd.DataFrame({"t": ts(hr), "hr": hr["value"].astype(float)}),
            ibi=pd.DataFrame({"t": ts(ibi), "ibi_s": ibi["duration"] / 1e6}) if ibi is not None else None,
            ppg=pd.DataFrame({"t": ts(bvp), "bvp": bvp["value"].astype(float)}),
            acc=pd.DataFrame({"t": ts(acc), "x": acc.x / 64.0, "y": acc.y / 64.0, "z": acc.z / 64.0}),
            temp=pd.DataFrame({"t": ts(tmp), "temp": tmp["value"].astype(float)}) if tmp is not None else None,
            device={"model": "Empatica E4", "body_site": {"left wrist": "right wrist", "right wrist": "left wrist"}.get(side, "unknown")})
    else:
        raise ValueError(device)
    pol = _csv(subject, "PolarH10", "HR.csv")
    ref = pd.DataFrame(columns=["t_start", "t_end", "hr"])
    if pol is not None:
        tp = pol["phoneTimestamp"].to_numpy(float) / 1000.0 - POLAR_TZ_SHIFT_S - t0
        ref = pd.DataFrame({"t_start": tp, "t_end": tp + 1.0, "hr": pol["hr"].astype(float)})
    seg = _events(subject, t0)
    stress = set(label_map_meta("galaxyppg", "_stress"))
    ctx = seg[seg.original.isin(stress)].assign(kind="stress", value=1)[["kind", "t_start", "t_end", "value"]].reset_index(drop=True)
    truth = Truth(activity=map_labels(seg, "galaxyppg"), reference_hr=ref, context=ctx,
                  reference_source="Polar H10 chest strap heart rate, 1 Hz (phone clock UTC+9 shifted to UTC)")
    return Session("galaxyppg", f"{subject}_{device}", rec, PROFILES[device], truth)
