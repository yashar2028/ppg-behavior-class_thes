"""Dataset adapters (Stage 0). Each returns a Session: recording (framework input), profile (capability profile),
truth (evaluation only). See base.py for the contract and docs/adapters.md for the per-dataset details.

    from bhr.adapters import load, subjects
    s = load("ppg_dalia", "S1")
    rec = s.for_framework(hr_from="device")      # what the framework sees
"""
from . import dalia, galaxyppg, lifesnaps, pamap2, stress_exercise, walch, wisdm, wrist_exercise
from .base import CapabilityProfile, ChannelInfo, Session, Truth

_LOADERS = {
    "ppg_dalia": (dalia.load, lambda: list(dalia.SUBJECTS)),
    "galaxyppg_watch": (lambda s: galaxyppg.load(s, "galaxywatch"), lambda: list(galaxyppg.SUBJECTS)),
    "galaxyppg_e4": (lambda s: galaxyppg.load(s, "e4"), lambda: list(galaxyppg.SUBJECTS)),
    "walch2019": (walch.load, walch.subjects),
    "stress_exercise": (stress_exercise.load, lambda: stress_exercise.subjects("STRESS")),
    "wisdm2019": (wisdm.load, wisdm.subjects),
    "pamap2": (pamap2.load, pamap2.subjects),
    "lifesnaps": (lifesnaps.load, lifesnaps.subjects),
    "wrist_ppg_exercise": (wrist_exercise.load, wrist_exercise.subjects),   # confirmation dataset (D5)
}
DATASETS = tuple(_LOADERS)


def load(dataset: str, subject: str, **kw) -> Session:
    """kw are passed to the dataset's loader (e.g. start/end for lifesnaps)."""
    return _LOADERS[dataset][0](subject, **kw)


def subjects(dataset: str) -> list:
    return _LOADERS[dataset][1]()


__all__ = ["load", "subjects", "DATASETS", "Session", "Truth", "CapabilityProfile", "ChannelInfo"]
