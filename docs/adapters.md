# Dataset adapters (Stage 0)

Each adapter reads one dataset in its own format. It returns a `Session` with three strictly separated parts:

| Part | Content | Seen by the framework? |
|---|---|---|
| `recording` | What the device delivered, in common units on one timeline (seconds since `start_utc`): signals, device labels, device quality flags | Yes, via `session.for_framework(hr_from=...)` |
| `profile` | Capability profile: channels with rate, unit and origin; heart-rate source; device labels and values; clock and time zone; notes | Describes the route |
| `truth` | Researcher labels (mapped to common classes), reference heart rate, context episodes (e.g. stress tasks) | **No**, evaluation only |

Common units: acceleration in g, temperature in °C, EDA in µS, heart rate in beats/min, time in s.

The label mapping for every dataset is in `bhr/config/label_map.json`, with the original label names. The common classes are rest, walking, stairs, running, cycling, eating, other_activity, sleep and wake. Labels that are transient, mixed or unclear map to `null` and are excluded from training and scoring.

**Heart-rate policy (1 Dec 2026).** `for_framework(hr_from="device")` uses the device's own heart rate and hides raw PPG and beat intervals. `hr_from="ppg"` gives raw PPG instead, to be processed by a published method (BeliefPPG). `hr_from="beats"` gives the device's beat intervals.

**User-tag scenario.** `session.with_user_tags(("stress",))` copies context episodes from the truth into the input tags. This models a person who tagged the context themselves.

## Datasets

| Key | Device (profile) | Framework input | Truth | Clock | People |
|---|---|---|---|---|---|
| `ppg_dalia` | Empatica E4 (A) | E4 heart rate 1 Hz + beat intervals; PPG 64 Hz; motion 32 Hz; EDA, temperature 4 Hz | ECG heart rate per 8-s window; protocol activities | UTC, exact (PPG sample match) | 15 |
| `galaxyppg_watch` | Galaxy Watch 5 (B) | Watch heart rate 1 Hz (hrStatus ≠ 1 → missing; status kept as device flag); raw PPG 25 Hz (inverted); motion 25 Hz | Polar H10 heart rate 1 Hz; tagged sessions; stress tasks | UTC; Polar phone clock shifted −9 h | 23 (P01 excluded) |
| `galaxyppg_e4` | Empatica E4 (A), other wrist | E4 heart rate, beat intervals, PPG 64 Hz, motion 32 Hz, temperature 4 Hz | As above | UTC | 23 |
| `walch2019` | Apple Watch (B) | Watch heart rate about every 5 s; raw motion 50 Hz (research app) | Sleep-lab stage per 30 s | Relative; placeholder start 22:00 | 31 |
| `stress_exercise` | Empatica E4 (A) | E4 heart rate, beat intervals, PPG, motion, EDA, temperature | Protocol phases (baseline assumed = presses 1–2), stress tasks, self-rated stress; no reference | Device clock (dates may be unset) | 35 stress sessions (S02, f07 excluded) |
| `wisdm2019` | Smartwatch (M, motion only) | Motion 20 Hz | Scripted 3-min activities (incl. eating) | Blocks placed in recording order, 60-s gaps | 51 |
| `lifesnaps` | Fitbit Sense (C) | Fitbit heart rate (mostly every 5–15 s) with confidence 0–3; steps per minute; **device labels**: sleep stages and exercises (auto-detected / tracker / manual); daily resting heart rate (device flag) | None | Local time without offset (used as is) | 71 (months each; load by date range) |
| `pamap2` | Wrist IMU (M, motion only) | Motion 100 Hz (±16 g sensor) | Protocol activities; heart-rate monitor kept as reference | Relative | 9 (subject 109 only 1.4 min) |

## Checks (1 Dec 2026, `tests/test_adapters.py`: 25 tests; whole suite 33 tests pass)

- **Every input channel is declared in the profile.** The measured sampling rate is within 5 % of the declared rate.
- **Units:** at rest the median acceleration magnitude lies between 0.95 and 1.05 g for every dataset.
- **Separation:** truth is separate from input, and the device heart-rate route hides PPG and beat intervals.
- **Clock alignment against the reference, at zero shift:**

  | Device | Correlation with reference | Average error |
  |---|---|---|
  | PPG-DaLiA E4 (S1) | r = 0.72 | 8.3 bpm |
  | Galaxy Watch (P02) | r = 0.95 | 2.9 bpm |
  | GalaxyPPG E4 (P02) | r = 0.91 | 5.0 bpm |

- **The framework runs on adapter output:** 20 minutes of PPG-DaLiA, device heart rate, no schema errors.

Observation: the E4's own heart rate responds late. Its correlation with the reference peaks at a shift of about 30–60 s, while the Galaxy Watch peaks at 3–5 s. The clocks are verified, so this is a property of the device algorithm and is not corrected.

**Update 22 Dec 2026** (`docs/protocol_timing_check.md`, results in `output/timing`, report page *Timing and error limit*):

- Measured for every person from the motion sensors: PPG-DaLiA clocks agree within 0.9 s; GalaxyPPG clocks differ by up to 3.2 s, one watch (P15) by 8.5 s. The paper describes no synchronisation for GalaxyPPG.
- Middle delay of the device's heart rate after removing the clock difference: Galaxy Watch 6 s, E4 42–45 s.
- Wrist PPG During Exercise: the device's sample-time channel and the row clock agree within 0.3 %. The "2–9 %" in the comment of `bhr/adapters/wrist_exercise.py` (frozen file) is wrong; it included the padding at the end of the records.
- BeliefPPG 0.3.1 stamps its values 15 s too early (`src/check_timing_beliefppg.py`). The frozen runs T5 and T6 contain this shift.

## LifeSnaps preparation

`src/prepare_lifesnaps.py` converts `fitbit.bson` (9.7 GB, 71.3 million records, 33 record types) once into `Data/prepared/lifesnaps`. It writes `heart_rate.parquet` (48.7 million rows), `steps.parquet`, one JSON-lines file per other type, and `types.json` with counts and examples. Wrist temperature is delivered only as a deviation from the person's baseline, so it is not used as a temperature channel. The device-label mapping (e.g. `exercise:Walk` → walking, `sleep:deep` → sleep) is in `label_map.json` under `lifesnaps_device`. These are **input** labels from the device, not truth.

## Heart rate from raw PPG: BeliefPPG

`bhr.hr_methods.beliefppg(rec)` replaces the heart rate by BeliefPPG (Bieri et al. 2023, MIT licence, version 0.3.1). The input is raw PPG plus motion, interpolated onto 64 Hz; the output is heart rate every 2 s with an uncertainty value.

BeliefPPG runs in its own environment, `.venv_beliefppg` (TensorFlow 2.21; packages in `requirements_beliefppg.txt`), through a subprocess. This keeps the main environment (`requirements.txt`) unchanged. Its shipped model may include PPG-DaLiA in training, so it is evaluated only on GalaxyPPG.

First check (GalaxyPPG P02, average error against the Polar chest strap):

| Device | Source | Overall | Rest | Walking | Running |
|---|---|---|---|---|---|
| Galaxy Watch (25-Hz PPG) | BeliefPPG | 6.2 bpm | 5.5 | 2.4 | 13.7 |
| Galaxy Watch | Watch's own heart rate | 2.8 bpm | 2.1 | 1.1 | 12.9 |
| E4 (64-Hz PPG) | BeliefPPG | 4.5 bpm | 4.0 | 2.5 | 8.0 |
| E4 | E4's own heart rate | 4.7 bpm | 3.7 | 3.5 | 15.8 |

These are figures for one person, not results.

## Tests

The whole suite has 37 tests passing and 1 skipped: LifeSnaps has no raw motion, so its unit check doesn't apply. The adapter and method tests cover:
- profiles;
- units;
- truth separation;
- clock alignment;
- the Fitbit device-label mapping;
- the BeliefPPG route;
- a framework run on adapter output.
