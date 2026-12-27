# Protocol: timing and error-limit check of the final evaluation (fixed 22 Dec 2026, before computing)

**Question.** How much of the difference between wrist and chest heart rate is (a) a clock difference between the
recording devices, (b) the wrist device answering late, and (c) a wrong value? And from which size is a difference an error?

**What does not change.** Rules, models, decisions and heart-rate values are those of the frozen run
(output/final_run/freeze.json). Only the comparison with the reference is recomputed, from output/trust/minutes_*.parquet
and windows_*.parquet.

**Known before writing this (so this is not a blind test).** The final results of 17 Dec with the 10-bpm limit; single-person
delays seen on 1 Dec (Galaxy Watch 3-5 s, E4 30-60 s).

## Definitions
1. **Clock offset**: from the motion sensors only (no heart rate). Motion strength |‖a‖ - median| of the wrist and the chest
   device, 0.1-s means, log(1+x), cross-correlated within +/-30 s. Accepted if the peak correlation is >= 0.3 and the peak is not at the
   edge; otherwise "not determinable" and 0 is used. First and last half are also estimated separately (drift).
   PPG-DaLiA: check of the authors' synchronisation. Wrist PPG During Exercise: no chest motion sensor, not possible.
2. **Device delay**: after removing the clock offset, the shift (-10 to +90 s, 1-s steps) with the highest correlation
   between the device's window heart rate and the chest heart rate (8-s means), whole recording, at least 10 min overlap.
   A best shift at the edge of the range or a best correlation < 0.3 counts as "not determinable".
   Positive = the wrist device is late.
3. **Pure timing difference**: the chest reference compared with itself, shifted by the device delay (minute medians). It contains no
   device error at all: this difference would exist even with a perfect but late device.

## Error limit
- **Main limit: more than 10 % of the reference or more than 5 bpm, whichever is greater.** Accuracy definition of the American
  National Standards Institute standard for cardiac monitors, heart rate meters and alarms, as quoted in "Methodological Shortcomings of
  Wrist-Worn Heart Rate Monitors Validations", J Med Internet Res 2018;20(7):e10108. (The standard itself was not read.)
- Kept for comparison: the earlier 10 bpm (our assumption, no source) and a flat 5 bpm.
- C2 (MAPE of kept values <= 10 %) stays; the same criterion is used in Reece et al., Technologies 2021;9(3):46.

## Scoring variants (minutes)
| | Clock offset | Device delay | Meaning |
|---|---|---|---|
| A | no | no | as reported on 17 Dec |
| **B (main)** | removed | not removed | clock differences are a fault of the recording set-up; a late value is what the receiver really gets |
| C | removed | removed | is the value right, apart from being late? |

The delay used in C for a person is the median delay of the *other* people with the same device and dataset, so nobody's own
result chooses their shift. B equals A where no clock offset can be determined.
Reported per dataset: share of wrong values among all and among kept, wrong values not kept, good values kept, MAE of all and
kept values, C1, C2; 95 % intervals by resampling people (2,000 times, seed 0).
All variants and limits are reported, whatever they show.

## Wrist PPG During Exercise (Shimmer3), separate look
The authors (Jarchi & Casson 2017, Data 2(1):1) aligned a separate ECG unit by start and stop times, report up to 1.21 s
difference, and advise ignoring the device's sample-time channel. Checked here: row clock against that channel, padding at the
end of records, and whether the marked R peaks sit on real ECG peaks (own peak detection), because some references looked low.
