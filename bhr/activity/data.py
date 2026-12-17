"""Epoch tables for training and evaluating behaviour recognition.

For each session: features per 30-s epoch from the framework input (motion only) and, SEPARATELY, the truth label of
the epoch from the researchers' labels: the common class that covers >= 80 % of the epoch, otherwise excluded.
Truth is used here only to train and score; it never enters the framework.
"""
import os

import numpy as np
import pandas as pd

from .. import adapters
from .features import EPOCH_S, epoch_features

MIN_LABEL_SHARE = 0.8


def epoch_labels(activity: pd.DataFrame, starts, epoch_s=EPOCH_S):
    labs, shares = [], []
    a = activity.dropna(subset=["label"])
    for s in starts:
        e = s + epoch_s
        ov = (np.minimum(a.t_end, e) - np.maximum(a.t_start, s)).clip(lower=0)
        if not len(ov) or ov.sum() == 0: labs.append(None); shares.append(0.0); continue
        by = ov.groupby(a.label).sum(); best = by.idxmax(); sh = by.max() / epoch_s
        labs.append(best if sh >= MIN_LABEL_SHARE else None); shares.append(sh)
    return labs, shares


def session_epochs(session) -> pd.DataFrame:
    f = epoch_features(session.recording.acc)
    if not len(f): return f
    f["label"], f["label_share"] = epoch_labels(session.truth.activity, f.e_start.to_numpy())
    f.insert(0, "subject", session.subject); f.insert(0, "dataset", session.dataset)
    f.insert(2, "person", f"{session.dataset}:{session.subject.split('_')[0]}")
    return f


def build(dataset: str, cache_dir: str = None, subjects=None) -> pd.DataFrame:
    """All epochs of a dataset (cached as parquet if cache_dir is given)."""
    if cache_dir:
        p = os.path.join(cache_dir, f"epochs_{dataset}.parquet")
        if os.path.exists(p): return pd.read_parquet(p)
    subs = subjects or adapters.subjects(dataset)
    parts = [session_epochs(adapters.load(dataset, s)) for s in subs]
    if dataset == "pamap2":                                   # optional activities of the same people
        from ..adapters import pamap2
        parts += [session_epochs(pamap2.load(s, part="optional")) for s in pamap2.subjects("optional")]
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True); df.to_parquet(p, index=False)
    return df



def session_epochs_steps(session) -> pd.DataFrame:
    """Epochs with the steps-only features (steps simulated from the motion, bhr.context.step_counts) and truth labels."""
    from ..context import step_counts
    from .features import steps_features
    acc = session.recording.acc
    if acc is None or not len(acc): return pd.DataFrame()
    starts = np.arange(0.0, acc.t.max() - EPOCH_S + 1e-9, EPOCH_S)
    f = steps_features(step_counts(acc), starts)
    f["label"], f["label_share"] = epoch_labels(session.truth.activity, starts)
    f.insert(0, "subject", session.subject); f.insert(0, "dataset", session.dataset)
    f.insert(2, "person", f"{session.dataset}:{session.subject.split('_')[0]}")
    return f


def build_steps(dataset: str, cache_dir: str = None) -> pd.DataFrame:
    if cache_dir:
        p = os.path.join(cache_dir, f"epochs_steps_{dataset}.parquet")
        if os.path.exists(p): return pd.read_parquet(p)
    parts = [session_epochs_steps(adapters.load(dataset, s)) for s in adapters.subjects(dataset)]
    if dataset == "pamap2":
        from ..adapters import pamap2
        parts += [session_epochs_steps(pamap2.load(s, part="optional")) for s in pamap2.subjects("optional")]
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    if cache_dir: os.makedirs(cache_dir, exist_ok=True); df.to_parquet(p, index=False)
    return df
