"""Q12 crossover check and trust metrics."""
import numpy as np
import pandas as pd

from bhr import load_rules
from bhr.quality import grade_windows
from bhr.evaluation import trust as T


def _win(hr, motion_hz, label="walking"):
    win = pd.DataFrame({"w_start": [0.0], "w_end": [8.0], "hr": [hr], "coverage": [1.0], "n_implausible_ibi": [0], "hr_source": ["device_hr"]})
    ep = pd.DataFrame({"e_start": [0.0], "e_end": [30.0], "label": [label], "stress": [False], "worn": [True]}); ep.attrs["transitions"] = []
    return grade_windows(win, ep, load_rules(), None, np.array([motion_hz]))


def test_q12_flags_heart_rate_locked_on_motion_rhythm():
    assert "Q12" in _win(108.0, 1.80).rules.iat[0] and _win(108.0, 1.80).grade.iat[0] == "low"      # 1.80 Hz = 108 bpm
    assert "Q12" in _win(108.0, 0.90).rules.iat[0]                                                   # double of the arm swing
    w = _win(80.0, 1.80)
    assert "Q12" not in w.rules.iat[0] and w.grade.iat[0] == "medium"                                # no lock-on: Q6 only
    assert "Q12" not in _win(108.0, 1.80, label="rest").rules.iat[0]                                 # only for active behaviour


def test_regrade_matches_rule():
    w = _win(108.0, 1.80); r = load_rules(); r["quality"]["Q12_crossover"]["enabled"] = False
    win = pd.DataFrame({"w_start": [0.0], "w_end": [8.0], "hr": [108.0], "coverage": [1.0], "n_implausible_ibi": [0], "hr_source": ["device_hr"]})
    ep = pd.DataFrame({"e_start": [0.0], "e_end": [30.0], "label": ["walking"], "stress": [False], "worn": [True]}); ep.attrs["transitions"] = []
    off = grade_windows(win, ep, r, None, np.array([1.80]))
    assert T.regrade_q12(off, 0.1).iat[0] == T.DECISION[w.grade.iat[0]]


def test_summary_criteria():
    df = pd.DataFrame({"hr": [60, 61, 70, 90, np.nan], "ref": [60, 60, 60, 60, 60.0], "decision": ["retain", "retain", "flag", "discard", "discard"]})
    df["abs_err"] = (df.hr - df.ref).abs(); df["ape"] = 100 * df.abs_err / df.ref
    s = T.summarise(df)
    assert s["C1_ordering"] and s["C2_retained_mape_le_10"]
    assert s["large_errors_caught"] == 1.0 and s["share"]["discard"] == 0.4


def test_transition_across_uncertain_blocks():
    """rest -> uncertain -> walking is a transition; the marked span covers the uncertain stretch (user proposal 11 Dec)."""
    from bhr.recognition import recognise
    from synth import make_recording
    rec = make_recording([("rest", 10, 65)])
    labels = {0.0: "rest", 30.0: "rest", 60.0: "uncertain", 90.0: "walking", 120.0: "walking",
              150.0: "uncertain", 180.0: "uncertain", 210.0: "walking", 240.0: "not_worn", 270.0: "rest"}
    ep = recognise(rec, load_rules(), epoch_labels=labels)
    assert ep.attrs["transition_spans"] == [(60.0, 90.0)]          # walking -> uncertain -> walking: no change; not_worn breaks
    win = pd.DataFrame({"w_start": [40.0, 50.0, 100.0, 149.0, 151.0], "w_end": [48.0, 58.0, 108.0, 157.0, 159.0], "hr": [70.0] * 5,
                        "coverage": [1.0] * 5, "n_implausible_ibi": [0] * 5, "hr_source": ["device_hr"] * 5})
    g = grade_windows(win, ep, load_rules(), None, None)
    q7 = g.rules.map(lambda r: "Q7" in r).tolist()
    assert q7 == [False, True, True, True, False]                  # 60-10 = 50 ... 90+60 = 150


def test_not_verified_decision_and_missing_motion():
    """D1: medium -> not_verified. D3: rest without motion data -> Q5 cannot run -> at most medium."""
    r = load_rules()
    assert r["decision"]["medium"] == "not_verified" and r["decision"]["high"] == "retain"
    g = _win(70.0, np.nan, label="rest")                      # no motion information in the window
    assert "Q5_not_run" in g.rules.iat[0] and g.grade.iat[0] == "medium"


def test_label_source_order():
    """User tag > device label (only if trusted) > own recognition."""
    from bhr.recognition import recognise
    from synth import make_recording
    rec = make_recording([("rest", 6, 65)])
    rec.device["label_map"] = "lifesnaps_device"
    rec.device_labels = pd.DataFrame([{"kind": "sleep_stage", "label": "deep", "t_start": 0.0, "t_end": 120.0},
                                      {"kind": "exercise", "label": "Bike|auto_detected", "t_start": 120.0, "t_end": 240.0}])
    rec.tags = pd.DataFrame([{"kind": "behaviour", "t_start": 60.0, "t_end": 90.0, "value": "rest"}])
    ep = recognise(rec, load_rules())
    src = dict(zip(ep.e_start, ep.label_source)); lab = dict(zip(ep.e_start, ep.label))
    assert lab[0.0] == "sleep" and src[0.0] == "device_label"           # Fitbit sleep: trusted
    assert lab[60.0] == "rest" and src[60.0] == "user_tag"              # the person's tag wins
    assert src[150.0] == "own_recognition"                              # Fitbit cycling: not trusted -> own recognition



def test_official_open_mhealth_schema():
    """Output validates against the official heart-rate-2.0 schema (schemas/omh, from openmhealth/schemas)."""
    import os, pytest
    from bhr import run
    from bhr.omh import validate_omh
    from synth import make_recording, night
    sdir = os.path.join(os.path.dirname(__file__), "..", "schemas", "omh")
    if not os.path.exists(os.path.join(sdir, "heart-rate-2.0.json")): pytest.skip("schemas not downloaded")
    res = run(make_recording(night()), load_rules(), detail=True)
    assert res.records and validate_omh(res.records, sdir) == []
    broken = {"body": {**res.records[0]["body"], "heart_rate": {"value": "fast", "unit": "beats/min"}}}
    assert validate_omh([broken], sdir)



def test_check_lists_and_counts():
    """Restructure (11 Dec): each behaviour group has its own check list; grade follows the counts."""
    r = load_rules(); groups = r["rule_sets"]["groups"]
    assert groups["rest_group"]["checks"] == ["Q1", "HR", "Q2", "Q3", "Q5", "Q7"]
    assert "Q6" in groups["active_group"]["checks"] and "Q5" not in groups["active_group"]["checks"]
    w = _win(80.0, 1.80, label="rest")                      # rest, still (mad NaN here -> Q5 not available)
    assert w.n_checks.iat[0] == 6 and w.n_not_available.iat[0] == 1 and w.grade.iat[0] == "medium"
    w = _win(108.0, 1.80)                                    # walking, heart rate locked onto the rhythm
    assert w.failed_checks.iat[0] == ["Q12"] and "Q6" in w.unavailable_checks.iat[0] and w.grade.iat[0] == "low"
    assert w.check_summary.iat[0].startswith("7 checks: 5 passed, 1 failed (Q12), 1 not available (Q6)")
