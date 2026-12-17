"""Summarise the trust evaluation from the saved window/minute tables (output/trust) into results.json."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bhr.evaluation import trust as T

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "trust")
RUNS = {"T1_dalia": "T1 PPG-DaLiA, E4 heart rate, predicted labels, Q12 on", "T2_dalia_truelabels": "T2 PPG-DaLiA, true labels",
        "T3_dalia_noQ12": "T3 PPG-DaLiA, Q12 off",
        "T4_galaxyppg_watch": "T4 GalaxyPPG, Galaxy Watch heart rate", "T4_galaxyppg_watch_noQ12": "T4 Galaxy Watch, Q12 off",
        "T4_galaxyppg_e4": "T4 GalaxyPPG, E4 heart rate", "T4_galaxyppg_e4_noQ12": "T4 E4, Q12 off",
        "T5_galaxyppg_watch_beliefppg": "T5 Galaxy Watch PPG -> BeliefPPG", "T5_galaxyppg_e4_beliefppg": "T5 E4 PPG -> BeliefPPG",
        "T6_wrist_exercise_beliefppg": "T6 confirmation: PhysioNet wrist PPG during exercise (Shimmer3) -> BeliefPPG"}


def main():
    res = {}
    for k, desc in RUNS.items():
        w = pd.read_parquet(os.path.join(OUT, f"windows_{k}.parquet")); m = pd.read_parquet(os.path.join(OUT, f"minutes_{k}.parquet"))
        res[k] = {"description": desc, "windows": T.summarise(w), "minutes": T.summarise(m),
                  "by_behaviour_windows": T.by_behaviour(w).to_dict(orient="index"),
                  "people": int(w.subject.nunique())}
    w3 = pd.read_parquet(os.path.join(OUT, "windows_T3_dalia_noQ12.parquet"))
    res["T3_q12_tolerance"] = {str(t): T.summarise(w3.assign(decision=T.regrade_q12(w3, t))) for t in (0.05, 0.1, 0.15, 0.2)}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf8") as f:
        json.dump(res, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return res


if __name__ == "__main__":
    r = main()
    for k in RUNS:
        print("\n==", k); print(pd.DataFrame(r[k]["by_behaviour_windows"]).T.to_string())
