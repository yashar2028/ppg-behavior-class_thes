# Protocol: does it hold when less data arrives? (U4, fixed 24 Dec 2026, before running)

**Question (RQ3).** The framework is meant to sit in front of a hospital record. What can it still vouch for when the platform
passes on less than the raw motion signal?

**Unchanged.** Rules, models and code of the frozen run (output/final_run/freeze.json). The levels are those of bhr/context.py (frozen).

## Levels
| Level | What the framework receives |
|---|---|
| A_full | heart rate every second, raw motion, skin temperature and skin conductance (E4 only) |
| B_motion | heart rate every second, raw motion |
| B_hr5s | heart rate every 5 s, raw motion (separates the effect of fewer heart-rate values from the loss of motion) |
| C_steps | heart rate every 5 s, steps per minute |
| D_hr_only | heart rate every 5 s |

Steps are **simulated** from the wrist motion with a simple step counter; no real vendor steps exist in these datasets.

## Data and scoring
- Devices' own heart rate: Galaxy Watch and E4 (GalaxyPPG), E4 (PPG-DaLiA). Not Shimmer3: exercise only, nothing can be kept at any level.
- PPG-DaLiA: the behaviour models (motion and steps) are fitted without the person being scored. GalaxyPPG: frozen final models.
- One-minute values against the chest reference, clocks corrected, device delay left in, as the main result of
  docs/protocol_timing_check.md. Wrong = more than 10 % or 5 bpm off, whichever is greater; also reported with 10 bpm.
- 95 % intervals by resampling people (2,000 times, seed 0).
- Check of the set-up: A_full (E4) and B_motion (watch) must reproduce the stored decisions of the final run exactly.

## Known in advance, from the rules
- C_steps: no value can be kept, because the hand-movement check at rest (Q5) needs raw motion; at best "Not verified".
- D_hr_only: no value can be kept, behaviour is unknown (Q11); every value is Flag or Discard. This is criterion C3 of the walkthrough
  (no false trust when context is missing). It tests that the code does what the rules say, not an open question.

## Open questions, answered by the run
1. At C_steps, how often are the minutes wrong that are recognised as rest-type (rest, eating, sleep) and "Not verified"?
2. Compared with the minutes kept at B_motion: difference in the share of wrong values, with its interval.
   Interval above zero: the motion check adds something that steps cannot replace. Interval including zero: no difference shown,
   which is not proof that steps are enough.
3. How many minutes does each level leave per decision?

All levels and devices are reported, whatever they show. No rule is changed because of the result.
