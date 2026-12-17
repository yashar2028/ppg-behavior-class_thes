"""Step 3 – calibrate (Tool_Specification_v0.1, Section 6).

expected  = personal_baseline(person, behaviour, stratum) + sum(delta_k * c_k)
deviation = measured - expected
calibrated heart rate = measured - sum(delta_k * c_k)
"""
import numpy as np
import pandas as pd
from .rules import ACTIVE_GROUP, GRADES, REST_GROUP, grade_rank

BASELINE_GROUP = {"sleep": "sleep", "rest": "rest", "eating": "eating", "stairs": "stairs", "light_activity": "light_activity", "walking": "walking",
                  "running": "running", "cycling": "cycling", "other_activity": "other_activity", "active_unknown": "active_unknown"}


def _minute_grade(gs):
    """Highest grade reached by at least half of the windows in the minute."""
    ranks = np.array([grade_rank(g) for g in gs])
    for g in reversed(GRADES):
        if (ranks >= grade_rank(g)).mean() >= 0.5: return g
    return "invalid"


def to_minutes(rec, wins, rules):
    """Aggregate graded 8-s windows to 1-min values (median of valid windows) with label and context."""
    out_s = rules["time_base"]["output_s"]
    w = wins.assign(minute=(wins.w_start // out_s).astype(int))
    rows = []
    for m, g in w.groupby("minute"):
        valid = g[g.grade != "invalid"]; mg = _minute_grade(g.grade)
        row = {"t_start": m * out_s, "t_end": (m + 1) * out_s,
               "hr": float(valid.hr.median()) if len(valid) else np.nan,
               "grade": mg, "label": g.label.mode().iat[0], "stress": bool(g.stress.any()),
               "rules": sorted({r for rs in g.rules for r in rs})}
        if "check_summary" in g:      # the most common check result among the windows that carry the minute's grade
            gg = g[g.grade == mg] if (g.grade == mg).any() else g
            if (gg.label == row["label"]).any(): gg = gg[gg.label == row["label"]]          # same behaviour as the minute
            prof = gg[gg.check_summary == gg.check_summary.mode().iat[0]].iloc[0]
            row.update(check_summary=prof.check_summary, n_checks=int(prof.n_checks), n_passed=int(prof.n_passed),
                       n_failed=int(prof.n_failed), n_not_available=int(prof.n_not_available),
                       failed_checks=list(prof.failed_checks), unavailable_checks=list(prof.unavailable_checks))
        rows.append(row)
    mins = pd.DataFrame(rows)
    if not len(mins): return mins
    ts = rec.start_utc + pd.to_timedelta(mins.t_start, unit="s")
    local = ts.dt.tz_convert(rec.tz)
    mins["utc_start"] = ts; mins["local_date"] = local.dt.date.astype(str)
    mins["stratum"] = np.where((local.dt.hour >= 8) & (local.dt.hour < 22), "day", "night")
    mins["person_id"] = rec.person_id
    mins = activity_history(mins, rules)
    # context from tags
    for kind in ("alcohol_drinks", "room_temp_c", "cycle_phase", "altitude_m", "illness", "caffeine"):
        tg = rec.tags_of(kind); vals = []
        for s, e in zip(mins.t_start, mins.t_end):
            hit = tg[(tg.t_start <= e) & (tg.t_end >= s)] if len(tg) else tg
            vals.append(hit["value"].iloc[-1] if len(hit) else None)
        mins[kind] = vals
    return mins


def activity_history(m, rules):
    """Per minute, from the labels of this person's minutes in time order (rules.json baseline.settling):
    minutes_still        full minutes the person was already still (rest-type label) before this minute started;
    settling_after_activity  True if that still run began right after an observed active minute (not at a data start/gap);
    minutes_since_heavy_activity  minutes since the last moderate/vigorous minute ended (inf if none seen).
    Time-based: a gap longer than max_gap_min ends a still run (what happened in the gap is unknown)."""
    st = rules["baseline"]["settling"]; heavy = set(st["heavy_activity_labels"]); gap = float(st["max_gap_min"])
    if not len(m): return m
    m = m.sort_values(["person_id", "utc_start"]).copy()
    t = m.groupby("person_id").utc_start.transform(lambda x: (x - x.iloc[0]).dt.total_seconds() / 60).to_numpy()
    dur = ((m.t_end - m.t_start) / 60).to_numpy(); lab = m.label.to_numpy(); pid = m.person_id.to_numpy()
    still, after_act, since = np.zeros(len(m)), np.zeros(len(m), bool), np.full(len(m), np.inf)
    prev_pid, prev_end, prev_rest, prev_active, run_start, run_after, heavy_end = None, None, False, False, 0.0, False, -np.inf
    for i in range(len(m)):
        if pid[i] != prev_pid: prev_end, prev_rest, prev_active, heavy_end = None, False, False, -np.inf
        contiguous = prev_end is not None and t[i] - prev_end <= gap
        rest = lab[i] in REST_GROUP
        if rest:
            if not (prev_rest and contiguous): run_start, run_after = t[i], bool(prev_active and contiguous)
            still[i], after_act[i] = t[i] - run_start, run_after
        since[i] = t[i] - heavy_end
        if lab[i] in heavy: heavy_end = t[i] + dur[i]
        prev_pid, prev_end, prev_rest, prev_active = pid[i], t[i] + dur[i], rest, lab[i] in ACTIVE_GROUP
    m["minutes_still"] = still; m["settling_after_activity"] = after_act; m["minutes_since_heavy_activity"] = since
    return m.sort_index()


class BaselineStore:
    """Holds a person's minute values over days; returns the personal baseline per behaviour and stratum."""

    def __init__(self, rules):
        self.rules = rules; self.minutes = pd.DataFrame()

    def add(self, mins):
        """Add minutes; the activity history is recomputed over all of the person's minutes, so a run at the end of one
        recording still counts for rest at the start of the next."""
        self.minutes = activity_history(pd.concat([self.minutes, mins], ignore_index=True), self.rules)

    def last_heavy_end(self, person, before_utc):
        """End time (UTC) of the person's last moderate/vigorous minute before `before_utc`, or None."""
        m = self.minutes
        if not len(m): return None
        heavy = set(self.rules["baseline"]["settling"]["heavy_activity_labels"])
        h = m[(m.person_id == person) & m.label.isin(heavy) & (m.utc_start < before_utc)]
        if not len(h): return None
        r = h.loc[h.utc_start.idxmax()]
        return r.utc_start + pd.Timedelta(seconds=float(r.t_end - r.t_start))

    def usual_drinks(self, person):
        m = self.minutes
        if not len(m) or "alcohol_drinks" not in m: return 0.0
        v = pd.to_numeric(m.loc[m.person_id == person, "alcohol_drinks"], errors="coerce").dropna()
        return float(v.mean()) if len(v) else 0.0

    def reference(self, person, at_utc):
        """Minutes that count as reference conditions (Section 6.1)."""
        b = self.rules["baseline"]; m = self.minutes
        if not len(m): return m
        m = m[(m.person_id == person) & (m.utc_start < at_utc) & (m.utc_start >= at_utc - pd.Timedelta(days=b["window_days"]))]
        m = m[m.grade.map(grade_rank) >= grade_rank(b["min_grade"])]
        m = m[~m.stress & m.alcohol_drinks.isna() & m.illness.isna()]
        st = b["settling"]; rest = m.label.isin(st["applies_to"])
        settled = (m.minutes_still >= st["min_still_min"]) & (m.minutes_since_heavy_activity >= st["post_exercise_exclusion_min"])
        return m[~rest | settled]

    def baseline(self, person, behaviour, stratum, at_utc):
        b = self.rules["baseline"]; group = BASELINE_GROUP.get(behaviour)
        if group is None: return None
        m = self.reference(person, at_utc)
        if not len(m): return None
        m = m[(m.label == group) & (m.stratum == stratum)]
        per_day = m.groupby("local_date").size()
        days = per_day[per_day >= b["min_minutes_per_day"]].index
        if len(days) < b["min_days"]: return None
        v = m[m.local_date.isin(days)].hr.dropna()
        lo, hi = np.percentile(v, b["spread"])
        return {"median": float(np.median(v)), "p10": float(lo), "p90": float(hi), "n_days": int(len(days)), "n_minutes": int(len(v))}


def adjustments(row, rules, usual_drinks=0.0, home_altitude_m=0.0, arrival_t=None):
    """Context deltas for one minute (Section 6.2). Returns list of dicts and list of flags."""
    applied, flags = [], []
    for a in rules["adjustments"]:
        if "all" not in a["behaviours"] and row["label"] not in a["behaviours"]: continue
        ctx = a["context"]; val = None
        if ctx == "room_temp_c": val = row.get("room_temp_c")
        elif ctx == "alcohol_drinks_above_usual":
            d = row.get("alcohol_drinks"); val = None if d is None else max(0.0, float(d) - usual_drinks)
        elif ctx == "cycle_phase": val = row.get("cycle_phase")
        elif ctx == "altitude_gain_m_first_24h":
            alt = row.get("altitude_m")
            if alt is not None and arrival_t is not None and row["t_start"] - arrival_t <= 24 * 3600:
                val = max(0.0, float(alt) - home_altitude_m)
        elif ctx in ("illness", "stress"):
            if (ctx == "stress" and row.get("stress")) or (ctx == "illness" and row.get("illness") is not None): flags.append(ctx)
            continue
        elif ctx == "caffeine" and row.get("caffeine") is not None:
            flags.append("caffeine_logged_not_adjusted"); continue
        if val is None or not a.get("apply", False): continue
        if a["rule"] == "step":
            delta = next((d for lo, hi, d in a["steps"] if lo <= float(val) <= hi), 0.0)
        elif a["rule"] == "linear":
            delta = a["delta_per_unit"] * float(val)
        elif a["rule"] == "category":
            delta = a["values"].get(str(val), 0.0)
        else: delta = 0.0
        if delta:
            applied.append({"context": ctx, "amount": val, "delta_bpm": round(delta, 2), "source": a["source"], "evidence": a["evidence"]})
    return applied, flags


def calibrate(rec, mins, rules, store):
    """Add baseline, adjustments, expected, deviation and calibrated heart rate to each minute."""
    usual = store.usual_drinks(rec.person_id)
    st = rules["baseline"]["settling"]
    if len(mins):     # a run in an earlier recording also counts (Presby 2023: up to 210 min)
        prior = store.last_heavy_end(rec.person_id, mins.utc_start.min())
        if prior is not None:
            mins["minutes_since_heavy_activity"] = np.minimum(mins.minutes_since_heavy_activity,
                                                              (mins.utc_start - prior).dt.total_seconds() / 60)
    home_alt = float(rec.device.get("home_altitude_m", 0.0))
    alt_tags = rec.tags_of("altitude_m"); arrival = float(alt_tags.t_start.min()) if len(alt_tags) else None
    cols = {k: [] for k in ("baseline_bpm", "baseline_p10", "baseline_p90", "baseline_days", "adjustments", "context_flags",
                            "expected_bpm", "deviation_bpm", "calibrated_bpm")}
    for _, r in mins.iterrows():
        bl = store.baseline(rec.person_id, r.label, r.stratum, r.utc_start) if np.isfinite(r.hr) and r.grade != "invalid" else None
        adj, flags = adjustments(r, rules, usual, home_alt, arrival)
        if st.get("flag_in_output") and r.label in st["applies_to"]:      # explains an 'above usual range' that is expected
            if r.minutes_since_heavy_activity < st["post_exercise_exclusion_min"]: flags.append("recent_moderate_vigorous_activity")
            if r.settling_after_activity and r.minutes_still < st["min_still_min"]: flags.append("settling_after_activity")
        total = sum(a["delta_bpm"] for a in adj)
        cols["baseline_bpm"].append(bl["median"] if bl else np.nan); cols["baseline_p10"].append(bl["p10"] if bl else np.nan)
        cols["baseline_p90"].append(bl["p90"] if bl else np.nan); cols["baseline_days"].append(bl["n_days"] if bl else 0)
        cols["adjustments"].append(adj); cols["context_flags"].append(flags)
        exp = bl["median"] + total if bl else np.nan
        cols["expected_bpm"].append(exp); cols["deviation_bpm"].append(r.hr - exp if bl else np.nan)
        cols["calibrated_bpm"].append(r.hr - total if np.isfinite(r.hr) else np.nan)
    for k, v in cols.items(): mins[k] = v
    # Two separate questions: (1) reliable? -> decision from quality only; (2) unusual for this person? -> annotation only
    mins["decision"] = mins.grade.map(rules["decision"])
    comp = []
    for _, r in mins.iterrows():
        if BASELINE_GROUP.get(r.label) is None: comp.append("no baseline for this behaviour"); continue
        if not np.isfinite(r.baseline_bpm) or not np.isfinite(r.hr): comp.append("baseline not yet available"); continue
        shift = sum(a["delta_bpm"] for a in r.adjustments)
        lo, hi = r.baseline_p10 + shift, r.baseline_p90 + shift
        comp.append("below usual range" if r.hr < lo else ("above usual range" if r.hr > hi else "within usual range"))
    mins["baseline_comparison"] = comp
    return mins
