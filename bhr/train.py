"""Train the activity classifier for Step 1c (random forest on wrist-motion features per 30-s epoch).

Used later with labelled data (e.g. PPG-DaLiA activity labels mapped to rest / walking / cycling / other).
The tool runs without it (intensity fallback, labels rest / light_activity / active_unknown)."""
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from . import recognition

FEATURES = ["enmo_mg", "sd_mg", "dom_freq_hz", "mad_mg", "mx", "my", "mz"]


def epoch_features(rec, rules):
    ep = recognition.recognise(rec, rules, model=None)
    return ep


def fit(X, y, seed=0):
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=-1)
    clf.fit(np.nan_to_num(X), y)
    return {"clf": clf, "features": FEATURES}


def save(model, path):
    with open(path, "wb") as f: pickle.dump(model, f)


def load(path):
    """Only load models you trained yourself (pickle)."""
    with open(path, "rb") as f: return pickle.load(f)
