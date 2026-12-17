"""Runs BeliefPPG (Bieri et al. 2023, MIT licence, pip 'beliefppg' 0.3.1) in its own environment (.venv_beliefppg),
because TensorFlow needs different package versions than the main prototype.

Usage (called by bhr.hr_methods.beliefppg): python beliefppg_runner.py <in_dir> <out_parquet>
  in_dir contains ppg.parquet (t, bvp) and optionally acc.parquet (t, x, y, z).
Both signals are interpolated onto a uniform 64-Hz grid (the rate BeliefPPG was trained at; the default band-pass of
0.1-18 Hz also needs a sampling rate above 36 Hz). Output: t (s, window midpoint), hr (bpm), uncertainty (entropy).
"""
import os
import sys

import numpy as np
import pandas as pd

FS = 64


def uniform(df, cols, t_end):
    t = np.arange(0.0, t_end, 1.0 / FS)
    return np.column_stack([np.interp(t, df["t"].to_numpy(float), df[c].to_numpy(float)) for c in cols])


def main(in_dir, out_path):
    from beliefppg import infer_hr_uncertainty
    ppg = pd.read_parquet(os.path.join(in_dir, "ppg.parquet")).dropna()
    acc_path = os.path.join(in_dir, "acc.parquet")
    acc = pd.read_parquet(acc_path).dropna() if os.path.exists(acc_path) else None
    t_end = float(ppg["t"].max()) if acc is None else float(min(ppg["t"].max(), acc["t"].max()))
    p = uniform(ppg, ["bvp"], t_end)
    a = uniform(acc, ["x", "y", "z"], t_end) if acc is not None else None
    hr, unc, t = infer_hr_uncertainty(p, FS, acc=a, acc_freq=FS if a is not None else None)
    t = np.asarray(t, dtype=float)
    if t.ndim == 2: t = t.mean(axis=1)
    pd.DataFrame({"t": t.ravel(), "hr": np.asarray(hr, float).ravel(), "uncertainty": np.asarray(unc, float).ravel()}).to_parquet(out_path, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
