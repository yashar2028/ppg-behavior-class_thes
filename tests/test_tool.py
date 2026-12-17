"""Synthetic tests of the five steps (run: python -m pytest tests -q)."""
import numpy as np
import pandas as pd
import pytest
from bhr import run, load_rules, BaselineStore
from synth import make_recording, night

RULES = load_rules()


def label_at(res, t):
    m = res.minutes; r = m[(m.t_start <= t) & (m.t_end > t)]
    return r.label.iat[0]


@pytest.fixture(scope="module")
def one_night():
    sched = night() + [("notworn", 40, 0)]
    tags = pd.DataFrame([{"kind": "stress", "t_start": 30 * 60, "t_end": 40 * 60, "value": 1}])
    rec = make_recording(sched, tags=tags)
    rec.hr.loc[(rec.hr.t >= 10 * 60) & (rec.hr.t < 11 * 60), "hr"] = 230.0      # implausible minute at rest
    return run(rec, RULES)


def test_step1_labels(one_night):
    r = one_night; h = 60
    assert label_at(r, 45 * h) == "rest"
    assert label_at(r, 70 * h) == "active_unknown"            # walking, no trained model -> intensity fallback
    assert label_at(r, 300 * h) == "sleep"
    assert label_at(r, 430 * h) == "awake_in_sleep_period"
    assert label_at(r, (720 + 20) * h) == "not_worn"


def test_step2_quality(one_night):
    w = one_night.windows
    assert set(w.loc[(w.w_start >= 600) & (w.w_end <= 660), "grade"]) == {"invalid"}           # Q2
    walk = w[(w.w_start >= 62 * 60) & (w.w_end <= 78 * 60)]
    assert walk.grade.isin(["medium", "low"]).all() and walk.rules.map(lambda r: "Q6" in r).all()  # Q6
    onset = w[(w.w_start >= 60 * 60) & (w.w_start <= 60 * 60 + 50)]
    assert onset.rules.map(lambda r: "Q7" in r).any()                                              # Q7
    stress = w[(w.w_start >= 31 * 60) & (w.w_end <= 39 * 60)]
    assert stress.rules.map(lambda r: "Q8" in r).all() and not (stress.grade == "high").any()      # Q8
    awake = w[(w.w_start >= 425 * 60) & (w.w_end <= 435 * 60)]
    assert awake.rules.map(lambda r: "Q9" in r).all()                                              # Q9
    assert set(w.loc[w.w_start >= 725 * 60, "grade"]) == {"invalid"}                               # Q1
    sleep = w[(w.w_start >= 250 * 60) & (w.w_end <= 300 * 60)]
    assert (sleep.grade == "high").mean() > 0.9


def test_step3_baseline_and_alcohol():
    rules = RULES; store = BaselineStore(rules)
    for d in range(3):
        rec = make_recording(night(52.0, awake=False), start_local=f"2026-11-0{d + 1} 20:00", seed=d)
        run(rec, rules, store=store)
    tags = pd.DataFrame([{"kind": "alcohol_drinks", "t_start": 0, "t_end": 13 * 3600, "value": 3}])
    rec4 = make_recording(night(56.0, awake=False), start_local="2026-11-04 20:00", seed=9, tags=tags)
    res = run(rec4, rules, store=store)
    s = res.minutes[(res.minutes.label == "sleep") & res.minutes.baseline_bpm.notna()]
    assert len(s) > 300
    assert abs(s.baseline_bpm.median() - 52.0) < 0.5
    delta = s.adjustments.iat[0][0]["delta_bpm"]
    assert abs(delta - 3 * 1.3) < 1e-6                                 # 3 drinks above usual x 1.3 bpm
    assert abs(s.expected_bpm.median() - (52.0 + delta)) < 0.5
    assert abs(s.calibrated_bpm.median() - (56.0 - delta)) < 0.5
    assert abs(s.deviation_bpm.median() - (56.0 - 52.0 - delta)) < 0.5


def test_step3_no_baseline_without_history(one_night):
    assert one_night.minutes.baseline_bpm.isna().all()
    assert all(r["body"]["x_behaviour_context"]["baseline_comparison"] in ("baseline not yet available", "no baseline for this behaviour")
               for r in one_night.records)


def test_decision_from_quality_only_and_unusual_kept():
    """Reliable but unusual values (sleep HR +25 bpm over baseline) are retained and annotated, never discarded."""
    rules = RULES; store = BaselineStore(rules)
    for d in range(3):
        run(make_recording(night(52.0, awake=False), start_local=f"2026-11-0{d + 1} 20:00", seed=d), rules, store=store)
    res = run(make_recording(night(77.0, awake=False), start_local="2026-11-04 20:00", seed=9), rules, store=store)
    s = res.minutes[res.minutes.label == "sleep"]
    assert (s.decision == "retain").mean() > 0.95
    assert (s.baseline_comparison == "above usual range").mean() > 0.95
    assert abs(s.deviation_bpm.median() - 25.0) < 1.0
    ext = [r["body"]["x_behaviour_context"] for r in res.records if r["body"]["x_behaviour_context"]["behaviour"] == "sleep"]
    assert ext and set(ext[0]) - {"flags"} == {"behaviour", "decision", "quality_grade", "baseline_comparison", "deviation_bpm", "checks"}  # minimal output (+ flags if any)
    m = res.minutes
    assert set(m.loc[m.grade == "low", "decision"]) <= {"flag"} and set(m.loc[m.grade == "invalid", "decision"]) <= {"discard"}


def test_step4_open_mhealth(one_night):
    assert one_night.extension_errors == []
    by = {r["body"]["x_behaviour_context"]["behaviour"]: r["body"] for r in one_night.records}
    assert by["sleep"]["temporal_relationship_to_sleep"] == "during sleep"
    assert by["rest"]["temporal_relationship_to_physical_activity"] == "at rest"
    assert by["rest"]["heart_rate"]["unit"] == "beats/min"
    assert not any(r["body"]["x_behaviour_context"]["quality_grade"] == "invalid" for r in one_night.records)


def test_step5_device_classes():
    rec = make_recording(night())
    c1 = run(rec.reduced(RULES["device_classes"]["C1"]), RULES)
    assert set(c1.minutes.label) <= {"unknown", "not_worn"}
    assert not (c1.windows.grade == "high").any()                     # Q11: behaviour unknown -> at most low
    c2 = run(rec.reduced(RULES["device_classes"]["C2"]), RULES)
    assert "sleep" in set(c2.minutes.label)


def test_wear_motion_only():
    rec = make_recording([("rest", 30, 65), ("notworn", 40, 0), ("rest", 30, 65)])
    res = run(rec.reduced(["hr", "acc"]), RULES)
    nw = res.epochs[(res.epochs.e_start >= 35 * 60) & (res.epochs.e_end <= 65 * 60)]
    assert (nw.label == "not_worn").all()
