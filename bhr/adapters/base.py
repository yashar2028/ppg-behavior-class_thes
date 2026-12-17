"""Common structures for dataset adapters (Stage 0 of the framework).

An adapter reads one dataset in its own format and returns a Session with three strictly separated parts:

  recording  – the framework INPUT: only what the device delivered (signals in common units, device labels,
               device quality flags), on one timeline (seconds since recording.start_utc).
  profile    – the CAPABILITY PROFILE: which channels exist, at which rate and unit, where the heart rate comes
               from, which labels and values the device itself computes, and how the clock is defined.
  truth      – EVALUATION ONLY: researcher labels and reference heart rate. Never passed to the framework.

Common units: acceleration in g, temperature in deg C, EDA in microsiemens, heart rate in beats/min, time in s.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

from ..recording import Recording

G = 9.80665  # standard gravity, m/s^2 -> g
DATA_ROOT = os.environ.get("BHR_DATA_ROOT", r"E:\Thesis\THD Docs\Data\raw")
_LABEL_MAP_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "label_map.json")


@dataclass(frozen=True)
class ChannelInfo:
    rate_hz: Optional[float]   # nominal sampling rate; None = irregular / event-based
    unit: str
    origin: str                # "raw sensor" or "computed by device"


@dataclass(frozen=True)
class CapabilityProfile:
    dataset: str
    device: str
    body_site: str
    profile: str                            # A research wristband, B smartwatch with raw motion, C consumer tracker with labels, D heart rate only, M motion only
    channels: dict                          # name -> ChannelInfo (framework input channels only)
    hr_source: str                          # where the heart rate in the recording comes from
    device_labels: tuple = ()               # kinds of labels the device itself delivers
    device_values: tuple = ()               # other device-computed values (e.g. hr_status, resting_hr)
    clock: str = "absolute UTC"             # or "relative (no absolute date)"
    tz: Optional[str] = None
    notes: tuple = ()

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{"channel": k, "rate_hz": v.rate_hz, "unit": v.unit, "origin": v.origin} for k, v in self.channels.items()])


@dataclass
class Truth:
    """Evaluation only. activity: t_start, t_end, label (common class or None), original. reference_hr: t_start, t_end, hr."""
    activity: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["t_start", "t_end", "label", "original"]))
    reference_hr: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["t_start", "t_end", "hr"]))
    reference_source: str = "none"
    context: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["kind", "t_start", "t_end", "value"]))
    notes: tuple = ()


@dataclass
class Session:
    dataset: str
    subject: str
    recording: Recording
    profile: CapabilityProfile
    truth: Truth

    def for_framework(self, hr_from: str = "device") -> Recording:
        """The Recording the framework sees.
        hr_from="device": heart rate as computed by the device (policy of 1 Dec 2026); raw PPG and beat intervals are not used for heart rate.
        hr_from="beats":  device beat intervals.
        hr_from="ppg":    raw PPG (to be processed by a published method)."""
        r = self.recording
        if hr_from == "device":
            if r.hr is None or not len(r.hr): raise ValueError(f"{self.dataset}: device delivers no heart rate")
            return replace(r, ppg=None, ibi=None)
        if hr_from == "beats":
            if r.ibi is None or not len(r.ibi): raise ValueError(f"{self.dataset}: device delivers no beat intervals")
            return replace(r, ppg=None, hr=None)
        if hr_from == "ppg":
            if r.ppg is None or not len(r.ppg): raise ValueError(f"{self.dataset}: device delivers no raw PPG")
            return replace(r, hr=None, ibi=None)
        raise ValueError(hr_from)

    def with_user_tags(self, kinds=("stress",)) -> Recording:
        """Scenario in which the person tagged these contexts themselves: copies them from the truth into the input tags."""
        c = self.truth.context
        add = c[c["kind"].isin(kinds)] if len(c) else c
        tags = pd.concat([self.recording.tags, add], ignore_index=True) if len(add) else self.recording.tags
        return replace(self.recording, tags=tags)


def label_map(dataset: str) -> dict:
    with open(_LABEL_MAP_PATH, encoding="utf8") as f:
        m = json.load(f)[dataset]
    return {k: v for k, v in m.items() if not k.startswith("_")}


def label_map_meta(dataset: str, key: str):
    with open(_LABEL_MAP_PATH, encoding="utf8") as f:
        return json.load(f)[dataset].get(key)


def segments(t, values, end_t=None) -> pd.DataFrame:
    """Turn a sampled label series into segments t_start, t_end, original."""
    t = np.asarray(t, dtype=float); v = np.asarray(values)
    if not len(t): return pd.DataFrame(columns=["t_start", "t_end", "original"])
    change = np.r_[True, v[1:] != v[:-1]]
    idx = np.flatnonzero(change)
    ends = np.r_[t[idx[1:]], end_t if end_t is not None else t[-1] + (np.median(np.diff(t)) if len(t) > 1 else 0)]
    return pd.DataFrame({"t_start": t[idx], "t_end": ends, "original": v[idx]})


def map_labels(seg: pd.DataFrame, dataset: str) -> pd.DataFrame:
    m = label_map(dataset)
    out = seg.copy()
    out["original"] = out["original"].astype(str)
    unknown = sorted(set(out["original"]) - set(m))
    if unknown: raise KeyError(f"{dataset}: labels not in label_map.json: {unknown}")
    out["label"] = out["original"].map(m)
    return out[["t_start", "t_end", "label", "original"]]


def est_rate(t) -> float:
    t = np.asarray(t, dtype=float)
    return float(1.0 / np.median(np.diff(t))) if len(t) > 2 else float("nan")


def crop(rec: Recording, t0: float, t1: float) -> Recording:
    """Copy of a recording restricted to [t0, t1) seconds, re-based so that t0 becomes 0 (start_utc shifted accordingly)."""
    def cut(df, tcol="t"):
        if df is None or not len(df): return df
        d = df[(df[tcol] >= t0) & (df[tcol] < t1)].copy(); d[tcol] -= t0
        return d.reset_index(drop=True)
    tags = rec.tags.copy()
    if len(tags): tags["t_start"] -= t0; tags["t_end"] -= t0
    labels = rec.device_labels.copy()
    if len(labels): labels["t_start"] -= t0; labels["t_end"] -= t0
    return replace(rec, start_utc=rec.start_utc + pd.Timedelta(seconds=t0), hr=cut(rec.hr), ibi=cut(rec.ibi), ppg=cut(rec.ppg),
                   acc=cut(rec.acc), temp=cut(rec.temp), eda=cut(rec.eda), steps=cut(rec.steps), tags=tags,
                   device_labels=labels, device_flags=cut(rec.device_flags))
