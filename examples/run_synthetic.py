"""Example: three ordinary nights build the personal sleep baseline; the fourth night has 3 drinks and a stress tag.
Writes the Open mHealth records of night 4 to output/example_records.json and prints a summary."""
import json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "tests")]
from bhr import run, load_rules, BaselineStore
from synth import make_recording, night

rules = load_rules(); store = BaselineStore(rules)
for d in range(3):
    run(make_recording(night(52.0), start_local=f"2026-11-0{d + 1} 20:00", seed=d), rules, store=store)
tags = pd.DataFrame([{"kind": "alcohol_drinks", "t_start": 0, "t_end": 13 * 3600, "value": 3},
                     {"kind": "stress", "t_start": 30 * 60, "t_end": 40 * 60, "value": 1}])
res = run(make_recording(night(56.0), start_local="2026-11-04 20:00", seed=9, tags=tags), rules, store=store, detail=True)
print(json.dumps(res.summary(), indent=1))
out = os.path.join(HERE, "..", "output"); os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "example_records.json"), "w", encoding="utf8") as f:
    json.dump(res.records, f, indent=1)
sleep = [r for r in res.records if r["body"]["x_behaviour_context"]["behaviour"] == "sleep"]
print("example sleep record:\n" + json.dumps(sleep[len(sleep) // 2], indent=1))
