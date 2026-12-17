"""Stage 3 – quality check per 8-s window: the check list of the window's behaviour group (rules.json rule_sets),
with the result of every check (passed / failed / not available) and the grade derived from the counts (spec v0.3)."""
import numpy as np
import pandas as pd
from .rules import REST_GROUP, ACTIVE_GROUP, cap


def grade_windows(win, epochs, rules, mad_blocks=None, motion_freq=None):
    """win: heart-rate windows (heartrate.per_window); epochs: recognition output. Adds label, grade, rules."""
    q = rules["quality"]; p = q["Q2_plausibility"]; rc = rules["recognition"]; e = rules["time_base"]["epoch_s"]
    centre = (win.w_start + win.w_end) / 2
    k = np.clip((centre // e).astype(int), 0, len(epochs) - 1) if len(epochs) else np.zeros(len(win), int)
    out = win.copy()
    out["label"] = epochs["label"].to_numpy()[k] if len(epochs) else "unknown"
    out["stress"] = epochs["stress"].to_numpy()[k] if len(epochs) else False
    out["worn"] = epochs["worn"].to_numpy()[k] if len(epochs) else True
    if mad_blocks is not None and len(mad_blocks):
        bs = mad_blocks.block_start.to_numpy(); bm = mad_blocks.mad_mg.to_numpy()
        lo = np.searchsorted(bs, win.w_start.to_numpy()); hi = np.searchsorted(bs, win.w_end.to_numpy() - 5 + 1e-9)
        out["mad_mg"] = [bm[a:b].max() if b > a else np.nan for a, b in zip(lo, hi)]
    else:
        out["mad_mg"] = np.nan
    out["motion_freq_hz"] = motion_freq if motion_freq is not None else np.nan
    q12 = q.get("Q12_crossover", {"enabled": False})
    spans = epochs.attrs.get("transition_spans") if len(epochs) else []
    if spans is None: spans = [(t, t) for t in epochs.attrs.get("transitions", [])]
    rs = rules["rule_sets"]; group_of = {b: g for g, gd in rs["groups"].items() for b in gd["behaviours"]}
    cols = {k: [] for k in ("grade", "rules", "check_group", "n_checks", "n_passed", "n_failed", "n_not_available",
                            "failed_checks", "unavailable_checks", "check_summary")}
    for r in out.itertuples(index=False):
        res = check_window(r, rules, group_of, q12, spans, rc)
        for k, v in res.items(): cols[k].append(v)
    for k, v in cols.items(): out[k] = v
    return out


def check_window(r, rules, group_of, q12, spans, rc):
    """Run the check list of the window's behaviour group (rules.json rule_sets). Returns grade, counts and a summary."""
    q = rules["quality"]; p = q["Q2_plausibility"]; rs = rules["rule_sets"]
    lab = r.label
    group = "not_worn" if (not r.worn or lab == "not_worn") else group_of.get(lab, "unknown")
    rest = group in ("rest_group", "night_awake"); active = group == "active_group"
    status, reason = {}, {}
    for c in rs["groups"][group]["checks"]:
        if c == "Q1": status[c] = "failed" if group == "not_worn" else "passed"
        elif c == "HR": status[c] = "passed" if np.isfinite(r.hr) else "failed"
        elif c == "Q2":
            bad = r.hr >= p["hr_max"] or (rest and r.hr >= p["hr_high_low_activity"][0]) or (active and r.hr < p["hr_min_high_activity"])
            status[c] = "failed" if bad else "passed"
        elif c == "Q3": status[c] = "passed" if r.coverage >= q["Q3_coverage_min_rest"] else "failed"
        elif c == "Q4": status[c] = "passed" if r.coverage >= q["Q4_coverage_min_active"] else "failed"
        elif c == "Q5":
            if not np.isfinite(r.mad_mg): status[c], reason[c] = "not_available", "Q5_not_run"          # D3: input missing
            elif r.mad_mg > q["Q5_mad_max_mg"]: status[c] = "failed"
            elif r.stress: status[c], reason[c] = "not_available", "Q8"                                 # not valid under stress
            else: status[c] = "passed"
        elif c in ("Q6", "Q9"): status[c], reason[c] = "not_available", c                              # no tested limit
        elif c == "Q7":
            inside = any(a - rc["transition_before_s"] <= r.w_start <= b + rc["transition_after_s"] for a, b in spans)
            status[c] = "failed" if inside else "passed"
        elif c == "Q11": status[c] = "failed"
        elif c == "Q12":
            if not q12.get("enabled"): continue
            if not np.isfinite(r.motion_freq_hz): status[c], reason[c] = "not_available", "Q12_not_run"
            else:
                lock = any(abs(r.hr / 60.0 - k * r.motion_freq_hz) <= q12["tolerance_hz"] for k in q12["harmonics"])
                status[c] = "failed" if lock else "passed"
        if c in ("Q1", "HR", "Q2") and status[c] == "failed": break                                   # hard stop
    failed = [c for c, v in status.items() if v == "failed"]
    unavailable = [c for c, v in status.items() if v == "not_available"]
    hard = any(c in ("Q1", "HR", "Q2") for c in failed)
    grade = "invalid" if hard else ("low" if failed else ("medium" if unavailable else "high"))
    if r.stress and active and "Q8" not in reason.values(): reason["Q8"] = "Q8"        # stress noted for every behaviour
    compat = [{"HR": "no_hr"}.get(c, c) for c in failed] + sorted(set(reason.values()))
    n = len(status); n_pass = n - len(failed) - len(unavailable)
    summ = f"{n} checks: {n_pass} passed" + (f", {len(failed)} failed ({', '.join(failed)})" if failed else "") + \
           (f", {len(unavailable)} not available ({', '.join(unavailable)})" if unavailable else "")
    return {"grade": grade, "rules": compat, "check_group": group, "n_checks": n, "n_passed": n_pass, "n_failed": len(failed),
            "n_not_available": len(unavailable), "failed_checks": failed, "unavailable_checks": unavailable, "check_summary": summ}


def day_completeness(minutes, rules):
    """Q10 – share of valid minutes per local calendar day."""
    if not len(minutes): return pd.DataFrame(columns=["date", "valid_share", "complete"])
    d = minutes.assign(valid=minutes.grade != "invalid").groupby("local_date").valid.mean().rename("valid_share").reset_index()
    d["complete"] = d.valid_share >= rules["quality"]["Q10_day_valid_share"]
    return d.rename(columns={"local_date": "date"})
