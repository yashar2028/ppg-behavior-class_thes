r"""Adapter tests on the real datasets (skipped when a dataset is not on this machine).
Run: .venv\Scripts\python -m pytest tests -q -p no:cacheprovider --rootdir . -o pythonpath=". tests" """
import os
import numpy as np
import pytest

from bhr import run, load_rules
from bhr.adapters import DATASETS, load, subjects
from bhr.adapters.base import DATA_ROOT, est_rate, crop
from bhr.recording import CHANNELS

FOLDER = {"ppg_dalia": "ppg_dalia", "galaxyppg_watch": "galaxyppg", "galaxyppg_e4": "galaxyppg", "walch2019": "sleep_accel",
          "stress_exercise": "stress_exercise", "wisdm2019": "wisdm", "pamap2": "pamap2", "lifesnaps": "../prepared/lifesnaps", "wrist_ppg_exercise": "wrist_ppg_exercise"}
have = lambda ds: os.path.isdir(os.path.join(DATA_ROOT, FOLDER[ds]))
NO_TRUTH = {"lifesnaps"}
NO_MOTION = {"lifesnaps"}
_cache = {}


def first(ds):
    if not have(ds): pytest.skip(f"{ds} not available")
    if ds not in _cache:
        kw = {"start": "2021-06-01", "end": "2021-06-08"} if ds == "lifesnaps" else {}
        _cache[ds] = load(ds, subjects(ds)[0], **kw)
    return _cache[ds]


@pytest.mark.parametrize("ds", DATASETS)
def test_profile_matches_data(ds):
    s = first(ds); r = s.recording
    assert set(r.channels()) <= set(s.profile.channels), "every input channel is declared in the profile"
    for c in r.channels():
        nominal = s.profile.channels[c].rate_hz
        if nominal: assert abs(est_rate(getattr(r, c)["t"]) - nominal) / nominal < 0.05, c


@pytest.mark.parametrize("ds", DATASETS)
def test_units_in_g(ds):
    if ds in NO_MOTION: pytest.skip("device delivers no raw motion")
    a = first(ds).recording.acc
    assert 0.95 < np.sqrt(a.x ** 2 + a.y ** 2 + a.z ** 2).median() < 1.05


@pytest.mark.parametrize("ds", DATASETS)
def test_truth_separate_from_input(ds):
    s = first(ds); r = s.recording
    assert not hasattr(r, "activity") and not hasattr(r, "reference_hr")
    assert set(s.truth.activity.columns) == {"t_start", "t_end", "label", "original"}
    assert (len(s.truth.activity) == 0) if ds in NO_TRUTH else (len(s.truth.activity) > 0)
    if r.hr is not None:
        fr = s.for_framework("device")
        assert fr.ppg is None and fr.ibi is None and fr.hr is not None


@pytest.mark.parametrize("ds,lo", [("ppg_dalia", 0.5), ("galaxyppg_watch", 0.85), ("galaxyppg_e4", 0.6)])
def test_clock_alignment_with_reference(ds, lo):
    """Device heart rate and reference heart rate must correlate at zero shift (clocks aligned)."""
    s = first(ds); h = s.recording.hr.dropna(); ref = s.truth.reference_hr
    c = (ref.t_start + ref.t_end) / 2
    assert np.corrcoef(np.interp(c, h.t, h.hr), ref.hr)[0, 1] > lo


def test_framework_runs_on_adapter_output():
    s = first("ppg_dalia")
    rec = crop(s.for_framework("device"), 0, 20 * 60)
    res = run(rec, load_rules())
    assert len(res.minutes) == 20 and res.extension_errors == []
    assert set(res.windows.hr_source) == {"device_hr"}


def test_device_labels_lifesnaps():
    """Fitbit's own labels arrive as device labels (input), mapped names exist in label_map.json."""
    from bhr.adapters.base import label_map
    r = first("lifesnaps").recording; m = label_map("lifesnaps_device")
    assert len(r.device_labels) > 0
    for kind, lab in zip(r.device_labels.kind, r.device_labels.label):
        key = f"{kind.split('_')[0]}:{lab.split('|')[0]}"
        assert key in m, key


def test_beliefppg_route():
    from bhr.hr_methods import BELIEFPPG_PYTHON, beliefppg_hr
    if not os.path.exists(BELIEFPPG_PYTHON): pytest.skip("BeliefPPG environment not installed")
    s = first("galaxyppg_e4")
    b = beliefppg_hr(crop(s.for_framework("ppg"), 1000, 1300))
    assert len(b) > 100 and b.hr.between(35, 220).all()
