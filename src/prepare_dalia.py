"""WP3: prepare PPG-DaLiA for the prototype.

Reads each subject's SX.pkl with the restricted loader (safe_pickle) and writes, per subject, to Data/prepared/ppg_dalia/:
  SX_signals_<channel>.parquet  wrist signals at native rate with a time column in seconds
                                (bvp 64 Hz, acc 32 Hz x/y/z, eda 4 Hz, temp 4 Hz)
  SX_activity.parquet           activity ID at 4 Hz
  SX_windows.parquet            8-s windows shifted by 2 s (the dataset's convention):
                                start/end time, ECG reference heart rate, majority activity ID, share of that activity
plus subjects.csv (questionnaire data, kept separate: the tool does not use the patient profile).

Activity IDs (readme): 0 transient, 1 sitting, 2 stairs, 3 table soccer, 4 cycling, 5 driving, 6 lunch break, 7 walking, 8 working.
"""
import sys, os
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_pickle

RAW = r"E:\Thesis\THD Docs\Data\raw\ppg_dalia\extracted\PPG_FieldStudy"
OUT = r"E:\Thesis\THD Docs\Data\prepared\ppg_dalia"
FS = {"BVP": 64, "ACC": 32, "EDA": 4, "TEMP": 4}
ACT_FS = 4
WIN, SHIFT = 8, 2
ACTIVITY = {0: "transient", 1: "sitting", 2: "stairs", 3: "table soccer", 4: "cycling", 5: "driving", 6: "lunch break", 7: "walking", 8: "working"}


def prepare(sid):
    d = safe_pickle.load(os.path.join(RAW, sid, f"{sid}.pkl"))
    w = d["signal"]["wrist"]
    for ch, fs in FS.items():
        x = np.asarray(w[ch], dtype=float)
        df = pd.DataFrame(x, columns=["x", "y", "z"] if ch == "ACC" else [ch.lower()])
        df.insert(0, "t", np.arange(len(df)) / fs)
        df.to_parquet(os.path.join(OUT, f"{sid}_signals_{ch.lower()}.parquet"), index=False)
    act = np.asarray(d["activity"], dtype=float).ravel().astype(int)
    pd.DataFrame({"t": np.arange(len(act)) / ACT_FS, "activity": act}).to_parquet(os.path.join(OUT, f"{sid}_activity.parquet"), index=False)
    hr = np.asarray(d["label"], dtype=float).ravel()
    rows = []
    for i, h in enumerate(hr):
        t0 = i * SHIFT; a = act[int(t0 * ACT_FS): int((t0 + WIN) * ACT_FS)]
        if len(a) == 0: maj, share = -1, 0.0
        else:
            vals, cnt = np.unique(a, return_counts=True); maj = int(vals[cnt.argmax()]); share = cnt.max() / len(a)
        rows.append((sid, i, t0, t0 + WIN, h, maj, ACTIVITY.get(maj, "none"), round(share, 3)))
    win = pd.DataFrame(rows, columns=["subject", "window", "t_start", "t_end", "hr_ref", "activity_id", "activity", "activity_share"])
    win.to_parquet(os.path.join(OUT, f"{sid}_windows.parquet"), index=False)
    q = d["questionnaire"]
    meta = {"subject": sid, "age": q.get("AGE"), "gender": str(q.get("Gender")).strip(), "height_cm": q.get("HEIGHT"), "weight_kg": q.get("WEIGHT"),
            "skin_type_fitzpatrick": q.get("SKIN"), "sport_level_1_6": q.get("SPORT"),
            "duration_h": round(len(act) / ACT_FS / 3600, 2), "n_windows": len(win)}
    return meta, win


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    metas, wins = [], []
    for k in range(1, 16):
        m, w = prepare(f"S{k}"); metas.append(m); wins.append(w); print(m)
    pd.DataFrame(metas).to_csv(os.path.join(OUT, "subjects.csv"), index=False)
    allw = pd.concat(wins); allw.to_parquet(os.path.join(OUT, "all_windows.parquet"), index=False)
    print("windows:", len(allw))
