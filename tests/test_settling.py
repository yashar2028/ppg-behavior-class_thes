"""Reference conditions for rest-type baselines (rules.json baseline.settling; Speed 2023, Presby 2023)."""
import numpy as np
import pandas as pd
from bhr import load_rules, BaselineStore
from bhr.calibration import activity_history

RULES = load_rules()
ST = RULES["baseline"]["settling"]
T0 = pd.Timestamp("2026-11-02 08:00", tz="UTC")


def minutes(labels, start=T0, person="P1", hr=60.0, skip=()):
    """One row per minute with the given labels; minute indices in `skip` are left out (data gap)."""
    rows = [{"t_start": i * 60.0, "t_end": (i + 1) * 60.0, "utc_start": start + pd.Timedelta(minutes=i), "label": lab,
             "person_id": person, "hr": hr, "grade": "high", "stress": False, "alcohol_drinks": None, "illness": None,
             "stratum": "day", "local_date": str((start + pd.Timedelta(minutes=i)).date())}
            for i, lab in enumerate(labels) if i not in skip]
    return pd.DataFrame(rows)


def test_still_minutes_count_time_before_the_minute():
    m = activity_history(minutes(["walking"] * 3 + ["rest"] * 6), RULES)
    rest = m[m.label == "rest"]
    assert list(rest.minutes_still) == [0, 1, 2, 3, 4, 5]                 # full still minutes before each minute
    assert rest.settling_after_activity.all()                              # run began right after an active minute


def test_gap_ends_a_still_run():
    m = activity_history(minutes(["rest"] * 10, skip={4, 5, 6}), RULES)    # 3-min gap > max_gap_min (2)
    assert list(m.minutes_still) == [0, 1, 2, 3, 0, 1, 2]
    assert not m.settling_after_activity.any()                             # data start / gap: history unknown, no flag


def test_minutes_since_moderate_vigorous_activity():
    m = activity_history(minutes(["running"] * 30 + ["rest"] * 240), RULES)
    rest = m[m.label == "rest"]
    assert rest.minutes_since_heavy_activity.iloc[0] == 0
    assert rest.minutes_since_heavy_activity.iloc[-1] == 239
    assert np.isinf(activity_history(minutes(["walking"] * 30 + ["rest"] * 5), RULES).minutes_since_heavy_activity).all()  # walking is not counted
    assert activity_history(minutes(["other_activity"] * 30 + ["rest"] * 5), RULES).minutes_since_heavy_activity.iloc[-1] == 4  # workouts count


def test_reference_excludes_unsettled_and_post_exercise_rest():
    store = BaselineStore(RULES)
    store.add(minutes(["running"] * 30 + ["rest"] * 300))
    ref = store.reference("P1", T0 + pd.Timedelta(days=1))
    rest = ref[ref.label == "rest"]
    assert rest.minutes_since_heavy_activity.min() >= ST["post_exercise_exclusion_min"]
    assert len(rest) == 300 - ST["post_exercise_exclusion_min"]
    store2 = BaselineStore(RULES); store2.add(minutes(["walking"] * 5 + ["rest"] * 20))
    r2 = store2.reference("P1", T0 + pd.Timedelta(days=1))
    assert len(r2[r2.label == "rest"]) == 20 - ST["min_still_min"]           # first 4 still minutes excluded
    assert len(r2[r2.label == "walking"]) == 5                                # active baselines are not affected


def test_activity_history_spans_recordings():
    store = BaselineStore(RULES)
    store.add(minutes(["running"] * 30))                                      # recording 1 ends with a run
    store.add(minutes(["rest"] * 60, start=T0 + pd.Timedelta(minutes=40)))     # recording 2 starts 10 min later
    rest = store.minutes[store.minutes.label == "rest"]
    assert rest.minutes_since_heavy_activity.iloc[0] == 10
    assert store.last_heavy_end("P1", T0 + pd.Timedelta(hours=2)) == T0 + pd.Timedelta(minutes=30)
