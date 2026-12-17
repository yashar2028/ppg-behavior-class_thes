# bhr – behaviour-aware heart rate

Prototype of the bachelor thesis *A Behaviour-Aware Framework for Trustworthy Wearable PPG Heart Rate Data: Quality
Assessment, Personal Baseline Alignment and Labelled Open mHealth Output* (THD, 2026).

Wearable heart rate in → one Open mHealth `heart-rate 2.0` record per minute out. Each value keeps its number and gets a
behaviour label, the result of behaviour-specific quality checks and one decision:

| Decision | Meaning |
|---|---|
| Keep | every check the behaviour needs ran and passed |
| Not verified | nothing failed, but a needed check has no tested limit or could not run – delivered, not vouched for |
| Flag | at least one check failed |
| Discard | not worn, no heart rate or impossible value – not delivered |

A personal baseline is added as annotation only; it never changes a decision. Values are never changed.

## Results

Open **`report/index.html`** in a browser: overview, all rules, one page per dataset (with a worked sample from input to
Open mHealth record), sleep check, behaviour recognition and the freeze record. Final run with frozen rules, December 2026,
one-minute values against a chest reference:

| | All values a device delivers | Values marked Keep |
|---|---|---|
| More than 10 bpm off | 20 % | 4 % |
| Within 3 bpm | 56 % | 80 % |
| Mean error | 7.4 bpm | 2.2 bpm |

Pooled over Galaxy Watch 5, Empatica E4 (GalaxyPPG and PPG-DaLiA) and Shimmer3 (about 5,000 minutes). Price: 39 % of
minutes are marked Keep, and they are essentially rest minutes – no tested limit exists for activity (check Q6).
Per-device numbers and limits are in the report.

## Structure

| Path | Content |
|---|---|
| `bhr/config/rules.json` | All rules: check lists per behaviour, thresholds, decisions, baseline – each with its source |
| `bhr/config/label_map.json` | Dataset labels → common behaviour classes |
| `bhr/adapters/` | One adapter per dataset → `Session` (framework input / capability profile / truth for evaluation only) |
| `bhr/recognition.py`, `bhr/activity/` | Behaviour per 30-s epoch (user tag > device label > own classifier > unknown) |
| `bhr/heartrate.py`, `bhr/features.py` | Heart rate per 8-s window, wrist-motion features |
| `bhr/quality.py` | Check lists Q1–Q12 → grade → decision |
| `bhr/calibration.py` | Minute values and personal baseline (annotation) |
| `bhr/omh.py` | Open mHealth records with the extension `x_behaviour_context` |
| `bhr/pipeline.py` | `run(recording, rules, model, store)` chains all steps |
| `bhr/context.py` | Reduces a recording to poorer data levels (for the use-case test) |
| `bhr/evaluation/trust.py` | Errors per decision against the reference, criteria C1/C2 |
| `bhr/hr_methods/` | BeliefPPG (heart rate from raw PPG), run in its own environment |
| `models/` | Frozen behaviour classifiers (random forest; motion features, and steps-only) |
| `schemas/omh/` | Open mHealth schema files used for validation |
| `src/` | Dataset preparation, training, evaluation and report scripts |
| `examples/` | Traces of single recordings through every step |
| `tests/` | Synthetic recordings and tests of every step |
| `output/` | Result summaries (`trust/results.json`, `sleep/results.json`, `classifier/results*.json`, `final_run/freeze.json`) |
| `docs/adapters.md` | Adapter details and checks |

## Reproduce

Python 3 with `requirements.txt`; BeliefPPG needs a second environment with `requirements_beliefppg.txt` in `.venv_beliefppg`.
Datasets are not included. Download PPG-DaLiA, GalaxyPPG, Walch 2019 (sleep-accel), PhysioNet Wrist PPG During Exercise,
WISDM 2019, PAMAP2, LifeSnaps and the PhysioNet stress/exercise set from their publishers, and set `BHR_DATA_ROOT` to the
folder that holds them (`bhr/adapters/base.py` and `docs/adapters.md` list the expected layout; the preparation scripts
in `src/` still carry the author's paths).

```
.venv\Scripts\python -m pytest tests -q -p no:cacheprovider --rootdir . -o pythonpath=". tests"
.venv\Scripts\python -I src\evaluate_trust.py      # trust runs T1–T6 → output/trust/
.venv\Scripts\python -I src\evaluate_sleep.py      # Walch sleep check → output/sleep/
.venv\Scripts\python -I src\build_samples.py       # worked samples → output/final_run/samples/
.venv\Scripts\python -I src\build_report.py        # report/ from the outputs
```

`output/final_run/freeze.json` holds the SHA-256 checksums of the rules, models and code used for the final run.
The final run was stopped during T6 and resumed with `src/evaluate_trust_resume_t6.py` (same functions).

```python
from bhr import run, load_rules, BaselineStore
rules = load_rules(); store = BaselineStore(rules)
res = run(recording, rules, store=store)      # res.windows, res.minutes, res.records (Open mHealth)
```
