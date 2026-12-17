"""Run all steps on one recording (Tool_Specification_v0.1)."""
from dataclasses import dataclass, field
import pandas as pd
from .rules import load_rules
from . import heartrate, recognition, quality, calibration, omh, features


@dataclass
class Result:
    epochs: pd.DataFrame
    windows: pd.DataFrame
    minutes: pd.DataFrame
    days: pd.DataFrame
    records: list = field(default_factory=list)
    extension_errors: list = field(default_factory=list)

    def summary(self):
        m = self.minutes
        return {"minutes": len(m), "labels": m.label.value_counts().to_dict(), "grades": m.grade.value_counts().to_dict(),
                "with_baseline": int(m.baseline_bpm.notna().sum()), "decisions": m.decision.value_counts().to_dict(), "baseline_comparison": m.baseline_comparison.value_counts().to_dict(), "records": len(self.records),
                "extension_errors": len(self.extension_errors)}


def run(rec, rules=None, model=None, store=None, add_to_store=True, detail=False, epoch_labels=None):
    """Steps 1-4. `store` (BaselineStore) holds the person's earlier days; the result is added to it afterwards.
    epoch_labels: EVALUATION ONLY – {epoch start (s): label} replacing recognised labels (true-label runs)."""
    rules = rules or load_rules()
    store = store if store is not None else calibration.BaselineStore(rules)
    epochs = recognition.recognise(rec, rules, model, epoch_labels)                     # step 1
    starts = heartrate.window_starts(rec.duration_s(), rules["time_base"]["window_s"], rules["time_base"]["shift_s"])
    win = heartrate.per_window(rec, rules, starts)
    mad = features.mad_blocks(rec.acc) if rec.acc is not None and len(rec.acc) else None
    mf = features.motion_freq_windows(rec.acc, win.w_start.to_numpy(), rules["time_base"]["window_s"]) if rec.acc is not None and len(rec.acc) else None
    win = quality.grade_windows(win, epochs, rules, mad, mf)                            # step 2
    mins = calibration.to_minutes(rec, win, rules)
    if len(mins):
        mins = calibration.calibrate(rec, mins, rules, store)                           # step 3
    days = quality.day_completeness(mins, rules)
    conf = dict(zip(epochs.e_start, epochs.confidence)) if "confidence" in epochs else None
    recs = omh.records(rec, mins, rules, conf, detail) if len(mins) else []             # step 4 (minimal unless detail)
    res = Result(epochs, win, mins, days, recs, omh.validate_extension(recs))
    if add_to_store and len(mins): store.add(mins)
    return res
