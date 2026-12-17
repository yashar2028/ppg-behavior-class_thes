"""WP3: prepare the PhysioNet 'Wearable Device Dataset from Induced Stress and Structured Exercise Sessions' (v1.0.1).

Empatica E4 CSVs: row 1 = start time (UTC), row 2 = sampling rate (Hz), then samples. All times are converted to seconds
from the session reference (start of EDA.csv, as in the dataset's own notebook).

Output (Data/prepared/stress_exercise/<SESSION>/):
  <id>_<channel>.parquet   t (s) + values; channels bvp 64 Hz, acc 32 Hz (x,y,z in 1/64 g), eda 4 Hz, temp 4 Hz, hr 1 Hz (E4 output), ibi
  <id>_tags.parquet        button presses (s)
plus sessions.csv (one row per recording, with known data problems) and stress_phases.parquet
(protocol phases of the stress sessions with the self-reported stress level, 1-10).

Phase mapping from the dataset notebook (tag index i = i-th button press, index 0 = session start):
  V1 (Sxx): Stroop 3-4, TMCT 5-6, real opinion 7-8, opposite opinion 9-10, subtract 11-12
  V2 (fxx): TMCT 2-3, real opinion 4-5, opposite opinion 6-7, subtract 8-9
Rest phases lie between these; baseline is ASSUMED to be presses 1-2 (not stated in the notebook).
"""
import os, sys
import numpy as np
import pandas as pd

RAW = r"E:\Thesis\THD Docs\Data\raw\stress_exercise\extracted\wearable-device-dataset-from-induced-stress-and-structured-exercise-sessions-1.0.1"
OUT = r"E:\Thesis\THD Docs\Data\prepared\stress_exercise"
CH = {"BVP": ["bvp"], "ACC": ["x", "y", "z"], "EDA": ["eda"], "TEMP": ["temp"], "HR": ["hr"]}
PHASES = {"V1": [("baseline", 1, 2), ("stroop", 3, 4), ("first_rest", 4, 5), ("tmct", 5, 6), ("second_rest", 6, 7),
                 ("real_opinion", 7, 8), ("opposite_opinion", 9, 10), ("subtract", 11, 12)],
          "V2": [("baseline", 1, 2), ("tmct", 2, 3), ("first_rest", 3, 4), ("real_opinion", 4, 5),
                 ("opposite_opinion", 6, 7), ("second_rest", 7, 8), ("subtract", 8, 9)]}
RATING_COL = {"baseline": "Baseline", "stroop": "Stroop", "first_rest": "First Rest", "tmct": "TMCT", "second_rest": "Second Rest",
              "real_opinion": "Real Opinion", "opposite_opinion": "Opposite Opinion", "subtract": "Subtract"}
KNOWN = {("STRESS", "S02"): "duplicated signals (data_constraints.txt); exclude",
         ("STRESS", "f07"): "PPG and temperature covered by the dock; only EDA and ACC valid",
         ("STRESS", "f14_a"): "split recording: baseline only", ("STRESS", "f14_b"): "split recording: rest of protocol",
         ("AEROBIC", "S03"): "ended early (90 rpm)", ("AEROBIC", "S07"): "ended early (95 rpm)",
         ("AEROBIC", "S11_a"): "split recording, part a", ("AEROBIC", "S11_b"): "split recording, part b",
         ("ANAEROBIC", "S01"): "IBI file empty", ("ANAEROBIC", "S06"): "ended early (last sprint missing)",
         ("ANAEROBIC", "S16_a"): "split recording, part a", ("ANAEROBIC", "S16_b"): "split recording, part b"}


def read_e4(path):
    with open(path, encoding="utf8") as f:
        start = pd.Timestamp(f.readline().split(",")[0].strip()); fs = float(f.readline().split(",")[0])
    x = pd.read_csv(path, header=None, skiprows=2).to_numpy(dtype=float)
    return start, fs, x


def prepare_session(session, sid):
    folder = os.path.join(RAW, "Wearable_Dataset", session, sid); out = os.path.join(OUT, session); os.makedirs(out, exist_ok=True)
    ref, _, _ = read_e4(os.path.join(folder, "EDA.csv"))
    info = {"session": session, "id": sid, "protocol": "V1" if sid.startswith("S") else "V2", "reference_utc": ref, "note": KNOWN.get((session, sid), "")}
    for ch, cols in CH.items():
        start, fs, x = read_e4(os.path.join(folder, f"{ch}.csv"))
        off = (start - ref).total_seconds()
        df = pd.DataFrame(x, columns=cols); df.insert(0, "t", off + np.arange(len(df)) / fs)
        df.to_parquet(os.path.join(out, f"{sid}_{ch.lower()}.parquet"), index=False)
        info[f"{ch.lower()}_minutes"] = round(len(df) / fs / 60, 1)
    ibi_path = os.path.join(folder, "IBI.csv")
    try:
        with open(ibi_path, encoding="utf8") as f: istart = pd.Timestamp(f.readline().split(",")[0].strip())
        ibi = pd.read_csv(ibi_path, header=None, skiprows=1, names=["t", "ibi_s"])
        ibi["t"] = ibi["t"] + (istart - ref).total_seconds()
    except (pd.errors.EmptyDataError, ValueError, IndexError):
        ibi = pd.DataFrame(columns=["t", "ibi_s"])
    ibi.to_parquet(os.path.join(out, f"{sid}_ibi.parquet"), index=False); info["ibi_beats"] = len(ibi)
    try:
        tags = pd.read_csv(os.path.join(folder, "tags.csv"), header=None)[0].map(pd.Timestamp)
        tsec = [(t - ref).total_seconds() for t in tags]
    except pd.errors.EmptyDataError:
        tsec = []
    pd.DataFrame({"press": range(1, len(tsec) + 1), "t": tsec}).to_parquet(os.path.join(out, f"{sid}_tags.parquet"), index=False)
    info["n_tags"] = len(tsec)
    return info, [0.0] + tsec


def stress_phases(sid, version, tags, ratings):
    rows = []
    need = max(e for _, _, e in PHASES[version])
    if len(tags) <= need: return rows, f"only {len(tags) - 1} tags, {need} needed"
    for name, a, b in PHASES[version]:
        r = ratings.loc[sid, RATING_COL[name]] if sid in ratings.index and RATING_COL[name] in ratings.columns else np.nan
        rows.append({"id": sid, "protocol": version, "phase": name, "stress_task": name not in ("baseline", "first_rest", "second_rest"),
                     "t_start": tags[a], "t_end": tags[b], "minutes": round((tags[b] - tags[a]) / 60, 2), "stress_rating": r})
    return rows, ""


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rat = pd.concat([pd.read_csv(os.path.join(RAW, f"Stress_Level_v{v}.csv"), index_col=0) for v in (1, 2)])
    rat.columns = [c.strip() for c in rat.columns]
    infos, phases = [], []
    for session in ("STRESS", "AEROBIC", "ANAEROBIC"):
        for sid in sorted(os.listdir(os.path.join(RAW, "Wearable_Dataset", session))):
            info, tags = prepare_session(session, sid)
            if session == "STRESS" and sid not in ("S02", "f14_a", "f14_b"):
                rows, problem = stress_phases(sid, info["protocol"], tags, rat)
                phases += rows; info["phase_problem"] = problem
            infos.append(info)
    s = pd.DataFrame(infos); s.to_csv(os.path.join(OUT, "sessions.csv"), index=False)
    p = pd.DataFrame(phases); p.to_parquet(os.path.join(OUT, "stress_phases.parquet"), index=False)
    print(s.groupby("session").size().to_dict(), "| phases:", len(p), "| phase problems:", s.loc[s.get("phase_problem", pd.Series(dtype=str)).fillna("") != "", ["id", "phase_problem"]].values.tolist())
