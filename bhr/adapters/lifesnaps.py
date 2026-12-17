"""Adapter: LifeSnaps (Yfantidou et al. 2022, Sci Data; Zenodo 7229547, CC BY 4.0). Device profile C: consumer
tracker (Fitbit Sense) with device labels and months of data per person. No reference and no researcher labels.

Reads the files written by src/prepare_lifesnaps.py (Data/prepared/lifesnaps).
Framework input (all computed by Fitbit):
  hr     – intraday heart rate (mostly every 5-15 s)
  steps  – steps per minute
  device_labels – sleep stages (kind 'sleep_stage': deep/light/rem/wake from 'stages' logs, asleep/restless/awake from
                  'classic' logs, short wakes included) and exercises (kind 'exercise': activityName, with logType
                  auto_detected / tracker / manual in the label as 'Walk|auto_detected')
  device_flags  – hr_confidence (0-3, per heart-rate sample), resting_hr (daily Fitbit value, t = local midnight)
Truth: none.

Clock: Fitbit delivers local times without a UTC offset. They are used as they are (start_utc holds the LOCAL time,
tz 'UTC'), so that local day/night is correct; absolute UTC is unknown.
"""
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from ..recording import Recording
from .base import DATA_ROOT, CapabilityProfile, ChannelInfo, Session, Truth

PREP = os.path.join(os.path.dirname(DATA_ROOT.rstrip("\\/")), "prepared", "lifesnaps")

PROFILE = CapabilityProfile(
    dataset="lifesnaps", device="Fitbit Sense", body_site="wrist", profile="C",
    channels={"hr": ChannelInfo(0.2, "beats/min", "computed by device"), "steps": ChannelInfo(1 / 60, "steps/min", "computed by device")},
    hr_source="device: Fitbit, closed algorithm (intraday heart rate with confidence 0-3)",
    device_labels=("sleep_stage", "exercise"), device_values=("hr_confidence", "resting_hr"),
    clock="local time without UTC offset", tz="UTC",
    notes=("No raw PPG and no raw motion: motion-based rules (Q5) and own motion recognition cannot run.",
           "Wrist temperature is delivered only relative to the person's baseline and is not used as temperature.",
           "No reference heart rate and no researcher labels."))


@lru_cache(maxsize=1)
def _hr_index():
    return pd.read_parquet(os.path.join(PREP, "heart_rate.parquet"), columns=["id"])["id"].value_counts()


def subjects():
    return sorted(_hr_index().index)


@lru_cache(maxsize=4)
def _jsonl(name):
    with open(os.path.join(PREP, f"{name}.jsonl"), encoding="utf8") as f:
        return [json.loads(line) for line in f]


def _sleep_labels(uid):
    rows = []
    for r in _jsonl("sleep"):
        if r["id"] != uid: continue
        lv = r["data"].get("levels", {})
        for short, part in ((0, "data"), (1, "shortData")):
            for e in lv.get(part, []):
                t = pd.Timestamp(e["dateTime"]); rows.append(("sleep_stage", e["level"], t, t + pd.Timedelta(seconds=e["seconds"]), short))
    df = pd.DataFrame(rows, columns=["kind", "label", "start", "end", "short"])
    if not len(df): return df
    # short wakes overwrite the long segments they fall into: put them last so that later processing can prefer them
    return df.sort_values(["short", "start"]).drop(columns="short").reset_index(drop=True)


def _exercise_labels(uid):
    rows = []
    for r in _jsonl("exercise"):
        if r["id"] != uid: continue
        d = r["data"]; t = pd.Timestamp(d["startTime"])
        rows.append(("exercise", f"{d.get('activityName')}|{d.get('logType')}", t, t + pd.Timedelta(milliseconds=d.get("duration", 0))))
    return pd.DataFrame(rows, columns=["kind", "label", "start", "end"])


def _resting_hr(uid):
    rows = [(pd.to_datetime(r["data"]["dateTime"], format="%m/%d/%y %H:%M:%S"), r["data"]["value"].get("value"))
            for r in _jsonl("resting_heart_rate") if r["id"] == uid and r["data"].get("value", {}).get("value")]
    return pd.DataFrame(rows, columns=["start", "value"])


def load(subject: str, start: str = None, end: str = None) -> Session:
    """One person, optionally limited to [start, end) local time (e.g. '2021-06-01', '2021-06-08')."""
    import pyarrow.dataset as ds
    filt = ds.field("id") == subject
    hr = ds.dataset(os.path.join(PREP, "heart_rate.parquet")).to_table(filter=filt).to_pandas()
    st = ds.dataset(os.path.join(PREP, "steps.parquet")).to_table(filter=filt).to_pandas()
    hr["ts"] = pd.to_datetime(hr["datetime_local"]); st["ts"] = pd.to_datetime(st["datetime_local"])
    lo = pd.Timestamp(start) if start else hr["ts"].min(); hi = pd.Timestamp(end) if end else hr["ts"].max() + pd.Timedelta(seconds=1)
    hr = hr[(hr.ts >= lo) & (hr.ts < hi)].sort_values("ts"); st = st[(st.ts >= lo) & (st.ts < hi)].sort_values("ts")
    if not len(hr): raise ValueError(f"LifeSnaps {subject}: no heart rate in {lo}..{hi}")
    t0 = hr["ts"].iloc[0]
    sec = lambda s: (s - t0).dt.total_seconds().to_numpy() if isinstance(s, pd.Series) else (s - t0).total_seconds()
    labels = pd.concat([_sleep_labels(subject), _exercise_labels(subject)], ignore_index=True)
    if len(labels):
        labels = labels[(labels.end > lo) & (labels.start < hi)]
        labels = pd.DataFrame({"kind": labels.kind, "label": labels.label, "t_start": sec(labels.start), "t_end": sec(labels.end)})
    rhr = _resting_hr(subject); rhr = rhr[(rhr.start >= lo.normalize()) & (rhr.start < hi)]
    flags = pd.concat([pd.DataFrame({"t": sec(hr.ts), "kind": "hr_confidence", "value": hr.confidence.to_numpy()}),
                       pd.DataFrame({"t": sec(rhr.start), "kind": "resting_hr", "value": rhr.value.to_numpy()})], ignore_index=True)
    rec = Recording(
        person_id=f"lifesnaps_{subject}", start_utc=pd.Timestamp(t0).tz_localize("UTC"), tz="UTC",
        hr=pd.DataFrame({"t": sec(hr.ts), "hr": hr.bpm.astype(float).to_numpy()}),
        steps=pd.DataFrame({"t": sec(st.ts), "steps": st.steps.astype(float).to_numpy()}),
        device_labels=labels.reset_index(drop=True) if len(labels) else Recording.__dataclass_fields__["device_labels"].default_factory(),
        device_flags=flags, device={"model": PROFILE.device, "body_site": PROFILE.body_site, "label_map": "lifesnaps_device"})
    truth = Truth(reference_source="none", notes=("LifeSnaps has no reference heart rate and no researcher labels.",))
    return Session("lifesnaps", subject, rec, PROFILE, truth)
