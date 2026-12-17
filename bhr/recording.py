"""Data contract (Tool_Specification_v0.1, Section 3).

All signals are pandas DataFrames with a column `t` = seconds since `start_utc`.
  hr   : t, hr (bpm)                 device heart rate, e.g. 1 Hz or per minute
  ibi  : t, ibi_s                    beat time and inter-beat interval (s)
  ppg  : t, bvp                      raw PPG (any unit), sampling rate from t
  acc  : t, x, y, z (g)              wrist acceleration
  temp : t, temp (deg C)             skin temperature
  eda  : t, eda (uS)                 electrodermal activity
  steps: t, steps                    step count per interval (e.g. per minute, consumer trackers)
  tags : kind, t_start, t_end, value user tags: stress, alcohol_drinks, illness, cycle_phase, room_temp_c,
                                     altitude_m (value = altitude, t_start = arrival), caffeine
  device_labels: kind, label, t_start, t_end   labels the DEVICE made (e.g. auto-detected workout, sleep stage)
  device_flags : t, kind, value      device-provided quality information (e.g. Galaxy Watch hrStatus)
device: dict with model, firmware, body_site, and optionally home_altitude_m.

Researcher labels and reference heart rate are NOT part of a Recording: they live in adapters.Truth
(evaluation only), so the framework cannot see them.
"""
from dataclasses import dataclass, field, replace
from typing import Optional
import pandas as pd

CHANNELS = ["hr", "ibi", "ppg", "acc", "temp", "eda", "steps"]


def _empty_tags():
    return pd.DataFrame(columns=["kind", "t_start", "t_end", "value"])


def _empty_device_labels():
    return pd.DataFrame(columns=["kind", "label", "t_start", "t_end"])


def _empty_flags():
    return pd.DataFrame(columns=["t", "kind", "value"])


@dataclass
class Recording:
    person_id: str
    start_utc: pd.Timestamp
    tz: str = "UTC"
    hr: Optional[pd.DataFrame] = None
    ibi: Optional[pd.DataFrame] = None
    ppg: Optional[pd.DataFrame] = None
    acc: Optional[pd.DataFrame] = None
    temp: Optional[pd.DataFrame] = None
    eda: Optional[pd.DataFrame] = None
    steps: Optional[pd.DataFrame] = None
    tags: pd.DataFrame = field(default_factory=_empty_tags)
    device_labels: pd.DataFrame = field(default_factory=_empty_device_labels)
    device_flags: pd.DataFrame = field(default_factory=_empty_flags)
    device: dict = field(default_factory=dict)

    def __post_init__(self):
        self.start_utc = pd.Timestamp(self.start_utc)
        if self.start_utc.tzinfo is None:
            self.start_utc = self.start_utc.tz_localize("UTC")

    def channels(self):
        return [c for c in CHANNELS if getattr(self, c) is not None and len(getattr(self, c))]

    def duration_s(self):
        ends = [getattr(self, c)["t"].max() for c in self.channels()]
        return float(max(ends)) if ends else 0.0

    def reduced(self, keep):
        """Copy with only the channels in `keep` (device classes C1-C4, Section 8)."""
        return replace(self, **{c: (getattr(self, c) if c in keep else None) for c in CHANNELS})

    def tags_of(self, kind):
        t = self.tags
        return t[t["kind"] == kind] if len(t) else t
