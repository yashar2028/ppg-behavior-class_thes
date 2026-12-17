"""Tests for behaviour recognition (bhr.activity)."""
import os
import numpy as np
import pandas as pd
import pytest

from bhr import run, load_rules
from bhr.activity.features import INVARIANT, ORIENTATION, epoch_features
from synth import make_recording, night

MODEL = os.path.join(os.path.dirname(__file__), "..", "models", "activity_rf_v1.pkl")


def _walk(seconds=120, fs=32.0, seed=0):
    rng = np.random.default_rng(seed); t = np.arange(0, seconds, 1 / fs)
    x = 0.3 * np.sin(2 * np.pi * 1.8 * t) + rng.normal(0, 0.03, len(t))
    y = 0.2 * np.sin(2 * np.pi * 0.9 * t) + rng.normal(0, 0.03, len(t))
    z = 1.0 + 0.25 * np.sin(2 * np.pi * 1.8 * t + 0.5) + rng.normal(0, 0.03, len(t))
    return pd.DataFrame({"t": t, "x": x, "y": y, "z": z})


def test_invariant_features_ignore_device_orientation():
    """Rotating the device axes (another device, other wrist) must not change the invariant features."""
    a = _walk(); th = np.radians([30, -50, 80])
    Rx = np.array([[1, 0, 0], [0, np.cos(th[0]), -np.sin(th[0])], [0, np.sin(th[0]), np.cos(th[0])]])
    Ry = np.array([[np.cos(th[1]), 0, np.sin(th[1])], [0, 1, 0], [-np.sin(th[1]), 0, np.cos(th[1])]])
    Rz = np.array([[np.cos(th[2]), -np.sin(th[2]), 0], [np.sin(th[2]), np.cos(th[2]), 0], [0, 0, 1]])
    b = a.copy(); b[["x", "y", "z"]] = a[["x", "y", "z"]].to_numpy() @ (Rz @ Ry @ Rx).T
    fa, fb = epoch_features(a), epoch_features(b)
    assert np.allclose(fa[INVARIANT].to_numpy(), fb[INVARIANT].to_numpy(), rtol=1e-6, atol=1e-6)
    assert not np.allclose(fa[ORIENTATION].to_numpy(), fb[ORIENTATION].to_numpy(), atol=1e-3)


def test_resampling_to_common_rate():
    """The same movement recorded at 20, 32 and 100 Hz gives similar features after resampling to 20 Hz."""
    f = {fs: epoch_features(_walk(fs=fs)).iloc[0] for fs in (20.0, 32.0, 100.0)}
    for k in ("enmo_mg", "dom_freq_hz", "vm_sd_mg"):
        vals = [f[fs][k] for fs in f]
        assert max(vals) - min(vals) <= 0.1 * max(abs(np.mean(vals)), 1.0), (k, vals)


def test_framework_with_trained_model():
    if not os.path.exists(MODEL): pytest.skip("model not trained (run src/train_activity.py)")
    from bhr.activity.model import load_model
    m = load_model(MODEL)
    assert m["features"] == INVARIANT and m["feature_set"] == "v1"
    res = run(make_recording(night()), load_rules(), model=m)
    allowed = set(m["classes"]) | {"uncertain", "unknown", "not_worn", "sleep", "awake_in_sleep_period"}
    assert set(res.epochs.label) <= allowed
    assert res.extension_errors == []
