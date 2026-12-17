"""Trust evaluation: compare the framework's decisions with a reference heart rate (evaluation only).

Windows (8 s) and minutes get the reference heart rate and the researchers' label; errors are summarised per decision
(retain / flag / discard), per grade and per behaviour. Criteria fixed in the validation plan (1 Dec 2026):
  C1  error ordering: mean absolute error retained < flagged < discarded
  C2  retained values meet an accuracy criterion: MAPE <= 10 %
plus descriptive measures: share of large errors (> 10 bpm) caught (flagged or discarded), share of good values kept,
share of data retained.
"""
import numpy as np
import pandas as pd

from ..activity.data import epoch_labels
from ..rules import ACTIVE_GROUP

DECISION = {"high": "retain", "medium": "not_verified", "low": "flag", "invalid": "discard"}   # D1, 11 Dec 2026
LARGE_ERR_BPM = 10.0
MAPE_CRITERION = 10.0


def window_reference(win: pd.DataFrame, ref: pd.DataFrame, aligned_windows: bool = False) -> np.ndarray:
    """Reference heart rate per framework window. aligned_windows: the reference is itself given per identical window
    (PPG-DaLiA: 8 s, 2-s shift from t = 0); otherwise the mean of reference samples whose centre lies in the window."""
    if aligned_windows:
        m = dict(zip(ref.t_start.round(3), ref.hr))
        return np.array([m.get(round(s, 3), np.nan) for s in win.w_start])
    c = ((ref.t_start + ref.t_end) / 2).to_numpy(); h = ref.hr.to_numpy(float)
    order = np.argsort(c); c, h = c[order], h[order]
    lo = np.searchsorted(c, win.w_start.to_numpy()); hi = np.searchsorted(c, win.w_end.to_numpy())
    cs = np.r_[0, np.cumsum(np.nan_to_num(h))]; cn = np.r_[0, np.cumsum(np.isfinite(h))]
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)


def annotate(res, truth, aligned_windows=False, t_offset=0.0):
    """Windows and minutes of a framework Result with reference, error, decision and true label."""
    w = res.windows.copy()
    w["ref"] = window_reference(w.assign(w_start=w.w_start + t_offset, w_end=w.w_end + t_offset), truth.reference_hr, aligned_windows)
    w["err"] = w.hr - w.ref; w["abs_err"] = w.err.abs(); w["ape"] = 100 * w.abs_err / w.ref
    w["decision"] = w.grade.map(DECISION)
    labs, _ = epoch_labels(truth.activity, (w.w_start + t_offset).to_numpy(), epoch_s=8.0)
    w["true_label"] = labs
    m = res.minutes.copy()
    m["ref"] = [w.ref[(w.w_start >= a) & (w.w_start < b)].median() for a, b in zip(m.t_start, m.t_end)]
    m["err"] = m.hr - m.ref; m["abs_err"] = m.err.abs(); m["ape"] = 100 * m.abs_err / m.ref
    mlabs, _ = epoch_labels(truth.activity, (m.t_start + t_offset).to_numpy(), epoch_s=60.0)
    m["true_label"] = mlabs
    return w, m


def summarise(df: pd.DataFrame) -> dict:
    """Errors per decision and the criteria. df: windows or minutes with hr, ref, abs_err, ape, decision."""
    d = df[df.ref.notna()]
    comp = d[d.hr.notna()]
    per = comp.groupby("decision").agg(n=("abs_err", "size"), mae=("abs_err", "mean"), median_ae=("abs_err", "median"),
                                       mape=("ape", "mean"), share_large=("abs_err", lambda x: float((x > LARGE_ERR_BPM).mean())))
    share = d.decision.value_counts(normalize=True).reindex(["retain", "not_verified", "flag", "discard"]).fillna(0)
    large = comp.abs_err > LARGE_ERR_BPM
    mae = per["mae"].reindex(["retain", "flag", "discard"])
    out = {"n": int(len(d)), "n_with_hr": int(len(comp)),
           "share": share.round(3).to_dict(),
           "per_decision": per.round(2).to_dict(orient="index"),
           "all_values_mae": round(float(comp.abs_err.mean()), 2) if len(comp) else None,
           "large_errors_caught": round(float((comp.decision[large] != "retain").mean()), 3) if large.any() else None,
           "wrong_among_retained": round(float((comp.abs_err[comp.decision == "retain"] > LARGE_ERR_BPM).mean()), 3) if (comp.decision == "retain").any() else None,
           "wrong_among_all": round(float(large.mean()), 3) if len(comp) else None,
           "good_values_kept": round(float((comp.decision[~large] == "retain").mean()), 3) if (~large).any() else None,
           "C1_ordering": bool(np.all(np.diff(mae.dropna().to_numpy()) > 0)) if mae.notna().sum() >= 2 else None,
           "C2_retained_mape_le_10": bool(per.loc["retain", "mape"] <= MAPE_CRITERION) if "retain" in per.index else None}
    return out


def by_behaviour(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.ref.notna() & df.hr.notna() & df.true_label.notna()]
    g = d.groupby(["true_label", "decision"]).agg(n=("abs_err", "size"), mae=("abs_err", "mean")).round(2).unstack("decision")
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g


def regrade_q12(win_q12_off: pd.DataFrame, tolerance_hz: float, harmonics=(1, 2)) -> pd.Series:
    """Window decisions if Q12 were applied with another tolerance (from a run with Q12 switched off)."""
    w = win_q12_off
    hit = w.label.isin(ACTIVE_GROUP) & w.motion_freq_hz.notna() & w.hr.notna()
    cond = np.zeros(len(w), bool)
    for k in harmonics:
        cond |= (np.abs(w.hr / 60.0 - k * w.motion_freq_hz) <= tolerance_hz).to_numpy()
    rank = {"invalid": 0, "low": 1, "medium": 2, "high": 3}
    g = w.grade.copy()
    lower = hit.to_numpy() & cond & (w.grade.map(rank) > 1).to_numpy()
    g[lower] = "low"
    return g.map(DECISION)
