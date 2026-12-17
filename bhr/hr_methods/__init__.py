"""Published heart-rate methods for devices that deliver raw PPG but no heart rate (policy of 1 Dec 2026).

beliefppg(rec) -> Recording whose `hr` comes from BeliefPPG (Bieri et al. 2023) applied to the raw PPG and motion.
BeliefPPG runs in a separate environment (.venv_beliefppg) through a subprocess; see beliefppg_runner.py.
Its shipped model may have been trained on PPG-DaLiA: evaluate it only on data it was not trained on (e.g. GalaxyPPG).
"""
import os
import subprocess
import tempfile
from dataclasses import replace

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROTO = os.path.abspath(os.path.join(_HERE, "..", ".."))
BELIEFPPG_PYTHON = os.environ.get("BHR_BELIEFPPG_PYTHON", os.path.join(_PROTO, ".venv_beliefppg", "Scripts", "python.exe"))


def beliefppg_hr(rec) -> pd.DataFrame:
    """Heart rate per window from raw PPG (+ motion if present): DataFrame t, hr, uncertainty (t = window midpoint, s)."""
    if rec.ppg is None or not len(rec.ppg): raise ValueError("BeliefPPG needs raw PPG")
    with tempfile.TemporaryDirectory() as d:
        rec.ppg[["t", "bvp"]].to_parquet(os.path.join(d, "ppg.parquet"), index=False)
        if rec.acc is not None and len(rec.acc): rec.acc[["t", "x", "y", "z"]].to_parquet(os.path.join(d, "acc.parquet"), index=False)
        out = os.path.join(d, "hr.parquet")
        env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3")
        r = subprocess.run([BELIEFPPG_PYTHON, os.path.join(_HERE, "beliefppg_runner.py"), d, out], capture_output=True, text=True, env=env)
        if r.returncode != 0: raise RuntimeError("BeliefPPG failed:\n" + r.stderr[-3000:])
        return pd.read_parquet(out)


def beliefppg(rec):
    """Recording with heart rate from BeliefPPG; raw PPG and beat intervals removed (they are now used up)."""
    hr = beliefppg_hr(rec)
    return replace(rec, hr=hr[["t", "hr"]].reset_index(drop=True), ppg=None, ibi=None)
