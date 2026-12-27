"""Build the results report (a small static site) from the final run's files – no number is typed in by hand.

Reads output/trust/minutes_*.parquet and results.json (trust runs), output/sleep/results.json, output/classifier/results*.json,
output/final_run/freeze.json, output/final_run/samples/* and bhr/config/rules.json. Writes report/*.html.
All heart-rate results are per one-minute value (what the record receives). Every table has a legend above it.
Run: .venv/Scripts/python.exe -I src/build_report.py
"""
import html
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
O = lambda *p: os.path.join(ROOT, "output", *p)
OUT = os.path.join(ROOT, "report")
DEC = ["retain", "not_verified", "flag", "discard"]
DEC_TXT = {"retain": "Keep", "not_verified": "Not verified", "flag": "Flag", "discard": "Discard"}
LARGE = 10.0
e = lambda x: html.escape(str(x))


def load(p, default=None):
    try: return json.load(open(p, encoding="utf8"))
    except FileNotFoundError: return default


SL = load(O("sleep", "results.json"), {}); CL = load(O("classifier", "results.json"), {})
CS = load(O("classifier", "results_steps.json"), {}); FR = load(O("final_run", "freeze.json"), {})
RULES = json.load(open(os.path.join(ROOT, "bhr", "config", "rules.json"), encoding="utf8"))
CHECKS = RULES["rule_sets"]["checks"]; GROUPS = RULES["rule_sets"]["groups"]; Q = RULES["quality"]; P2 = Q["Q2_plausibility"]
HARD = ("Q1", "HR", "Q2")


def f(x, d=1):
    return "–" if x is None or x != x else f"{x:.{d}f}"


def fv(x, d=1):
    return "<span class='muted'>no value</span>" if x is None or x != x else f"{x:.{d}f}"


def pc(x):
    return "–" if x is None or x != x else f"{100 * x:.0f} %"


def badge(dec):
    return f'<span class="b {e(dec)}">{e(DEC_TXT.get(dec, dec))}</span>' if dec in DEC_TXT else e(dec)


def table(head, rows, cls=""):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw {cls}"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def legend(*items):
    """Legend above a table: (term, meaning) pairs."""
    return "<p class='lg'>" + " · ".join(f"<b>{t}</b> {m}" for t, m in items) + "</p>"


def S(id_, title, body="", children=None):
    return {"id": id_, "title": title, "html": body, "children": children or []}


NONE = "<span class='muted'>none</span>"
L_NONE = ("none", "no minute received this decision")
L_ERR = ("Error", "mean absolute difference from the chest reference, in bpm")


# ---------------- results computed from the minute tables ----------------
def minutes(key):
    p = O("trust", f"minutes_{key}.parquet")
    if not os.path.exists(p): return None
    m = pd.read_parquet(p)
    return m[m.ref.notna()].copy()     # minutes the reference covers


def stats(m):
    """Everything the tables show, from one minute table."""
    v = m[m.hr.notna()]; large = v.abs_err > LARGE
    per = {d: {"n": int((m.decision == d).sum()), "share": float((m.decision == d).mean()),
               "n_val": int((v.decision == d).sum()),
               "mae": v.abs_err[v.decision == d].mean() if (v.decision == d).any() else None,
               "med": v.abs_err[v.decision == d].median() if (v.decision == d).any() else None,
               "mape": v.ape[v.decision == d].mean() if (v.decision == d).any() else None,
               "large": float((v.abs_err[v.decision == d] > LARGE).mean()) if (v.decision == d).any() else None} for d in DEC}
    subj = m.subject.unique()
    persons = len({s.split("_")[0] for s in subj}) if m.run.iloc[0] == "T6" else len(subj)
    return {"per": per, "n": len(m), "people": persons, "records": len(subj),
            "n_large": int(large.sum()), "caught": int((v.decision[large] != "retain").sum()),
            "n_good": int((~large).sum()), "kept_good": int((v.decision[~large] == "retain").sum())}


def c1(s):
    seq = [(DEC_TXT[d], s["per"][d]["mae"]) for d in ("retain", "flag", "discard") if s["per"][d]["mae"] is not None]
    if len(seq) < 2 or s["per"]["retain"]["mae"] is None: return None, "no minute was kept"
    ok = all(a[1] < b[1] for a, b in zip(seq, seq[1:]))
    return ok, " &lt; ".join(f"{n.lower()} {v:.1f}" for n, v in seq) + " bpm"


def c2(s):
    mp = s["per"]["retain"]["mape"]
    if mp is None: return None, "no minute was kept"
    return bool(mp <= 10), f"kept minutes {mp:.1f} % (limit 10 %)"


def met(ok):
    return "<span class='ok'>met</span>" if ok is True else ("<span class='no'>not met</span>" if ok is False else "<span class='muted'>not testable</span>")


def err_cell(s, d):
    p = s["per"][d]
    if p["n"] == 0: return NONE
    return f(p["mae"]) if p["mae"] is not None else "<span class='muted'>no value</span>"


SUM_HEAD = ["", "People", "Minutes", "Kept", "Error kept", "Error not verified", "Error flagged", "Error discarded",
            "Bad values caught", "Good values kept", "C1", "C2"]
SUM_LEGEND = legend(
    ("Minutes", "one-minute values the chest reference covers, including discarded minutes without a value"), ("Kept", "share of those minutes with the decision Keep"), L_ERR,
    ("Bad values caught", "of the minutes more than 10 bpm off, the share that was <i>not</i> kept (Not verified, Flag and Discard all count)"),
    ("Good values kept", "of the minutes within 10 bpm, the share that was kept"),
    ("C1", "mean error Keep &lt; Flag &lt; Discard"), ("C2", "mean % error of kept minutes ≤ 10 %"), L_NONE,
    ("not testable", "no minute was kept, so C1 and C2 cannot be computed"))


def sum_row(label, key):
    m = minutes(key)
    if m is None or not len(m): return [label, "not run"] + [""] * 10
    s = stats(m)
    ppl = f"{s['people']} ({s['records']} records)" if s["records"] != s["people"] else str(s["people"])
    return [label, ppl, f"{s['n']:,}", pc(s["per"]["retain"]["share"])] + [err_cell(s, d) for d in DEC] + \
           [pc(s["caught"] / s["n_large"]) if s["n_large"] else "–", pc(s["kept_good"] / s["n_good"]) if s["n_good"] else "–", met(c1(s)[0]), met(c2(s)[0])]


def decision_block(key):
    m = minutes(key)
    if m is None: return "<p class='muted'>Not run.</p>"
    s = stats(m)
    rows = [[badge(d), f"{s['per'][d]['n']:,}", pc(s["per"][d]["share"]), err_cell(s, d), (f(s["per"][d]["med"]) if s["per"][d]["med"] is not None else "<span class='muted'>no value</span>") if s["per"][d]["n"] else NONE,
             (f(s["per"][d]["mape"]) + " %") if s["per"][d]["mape"] is not None else (NONE if not s["per"][d]["n"] else "<span class='muted'>no value</span>"),
             pc(s["per"][d]["large"]) if s["per"][d]["large"] is not None else (NONE if not s["per"][d]["n"] else "<span class='muted'>no value</span>")] for d in DEC]
    ok1, t1 = c1(s); ok2, t2 = c2(s)
    crit = table(["Measure", "Result", "Value"], [
        ["Bad values caught", pc(s["caught"] / s["n_large"]) if s["n_large"] else "–", f"{s['caught']} of {s['n_large']} minutes more than 10 bpm off were not kept"],
        ["Good values kept", pc(s["kept_good"] / s["n_good"]) if s["n_good"] else "–", f"{s['kept_good']} of {s['n_good']} minutes within 10 bpm were kept"],
        ["C1 order", met(ok1), t1], ["C2 accuracy of kept", met(ok2), t2]], "narrow")
    lg = legend(("One row", "one decision"), ("Minutes", "one-minute values with that decision (chest reference available)"), L_ERR,
                ("Median error", "the middle error – half the minutes are closer than this"), ("Mean % error", "error as a share of the reference heart rate"),
                ("&gt; 10 bpm off", "share of minutes more than 10 bpm away from the reference"), L_NONE,
                ("no value", "discarded minutes without a heart-rate value have no error"))
    return lg + table(["Decision", "Minutes", "Share", "Error (bpm)", "Median error (bpm)", "Mean % error", "&gt; 10 bpm off"], rows) + "<h4>Criteria</h4>" + crit


BEH_ORDER = ["rest", "eating", "sleep", "walking", "stairs", "running", "cycling", "other_activity"]


def behaviour_block(key):
    m = minutes(key)
    if m is None: return "<p class='muted'>Not run.</p>"
    m["tl"] = m.true_label.fillna("no label")
    labs = [b for b in BEH_ORDER if b in set(m.tl)] + sorted(set(m.tl) - set(BEH_ORDER))
    rows = []
    for b in labs:
        x = m[m.tl == b]; v = x[x.hr.notna()]; cells = [e(b.replace("_", " ")), f"{len(x):,}"]
        for d in DEC:
            n = int((x.decision == d).sum())
            if not n: cells.append(NONE); continue
            err = v.abs_err[v.decision == d]
            cells.append(f"{pc(n / len(x))} · {f(err.mean()) if len(err) else 'no value'}")
        rows.append(cells)
    lg = legend(("One row", "the true behaviour, as labelled by the researchers (the framework never sees this label)"),
                ("Minutes", "one-minute values of that behaviour"),
                ("Each cell", "share of that behaviour's minutes that got the decision · their mean error in bpm"), L_NONE,
                ("no label", "minutes between labelled protocol activities"))
    return lg + table(["True behaviour", "Minutes", "Keep", "Not verified", "Flag", "Discard"], rows)


def variants_block(base, variants):
    rows = [sum_row("Main run", base)] + [sum_row(e(t), k) for k, t in variants]
    return ("<p class='lg'>The same recordings run again with one thing changed. Columns as in the <a href='index.html#results'>overview table</a>.</p>" +
            table(["Run"] + SUM_HEAD[1:], rows))


# ---------------- checks ----------------
LIMIT = {"Q1": "device worn (a minute with heart-rate output counts as worn)", "HR": "a heart-rate value exists",
         "Q2": f"&lt; {P2['hr_max']} bpm; rest-type &lt; {P2['hr_high_low_activity'][0]} bpm; active ≥ {P2['hr_min_high_activity']} bpm",
         "Q3": f"heart-rate coverage ≥ {Q['Q3_coverage_min_rest']:.0%} of the window", "Q4": f"heart-rate coverage ≥ {Q['Q4_coverage_min_active']:.0%} of the window",
         "Q5": f"wrist motion ≤ {Q['Q5_mad_max_mg']} mg", "Q6": "no tested limit exists – always not available",
         "Q7": "not within 10 s before to 60 s after a change of behaviour", "Q9": "no tested limit exists – always not available",
         "Q11": "behaviour recognised (not unknown / uncertain)",
         "Q12": f"heart rate not within ±{Q['Q12_crossover']['tolerance_hz']} Hz of the motion rhythm (×1, ×2)"}
L_CHECKS = [("Passed / Failed", "check result"), ("Not available", "no tested limit exists (Q6, Q9) or the input is missing"),
            ("Not run", "skipped because a hard check (Q1, HR, Q2) failed first")]


def check_status(group, failed, na):
    lst = GROUPS.get(group, {}).get("checks", []) if isinstance(group, str) else []
    failed = failed.split(",") if isinstance(failed, str) and failed else []
    na = na.split(",") if isinstance(na, str) and na else []
    out, stop = {}, False
    for c in lst:
        if stop: out[c] = "not run"
        elif c in failed: out[c] = "failed"; stop = c in HARD
        elif c in na: out[c] = "not available"
        else: out[c] = "passed"
    return out


def check_cells(group, failed, na):
    st = check_status(group, failed, na)
    j = lambda s: " ".join(c for c, v in st.items() if v == s)
    return [e(j("passed")), f"<b>{e(j('failed'))}</b>", e(j("not available")), e(j("not run"))]


# ---------------- worked sample ----------------
def sample_section(pref, key):
    d = O("final_run", "samples", key)
    if not os.path.isdir(d): return S(f"{pref}-sample", "Worked sample", "<p class='muted'>No sample.</p>")
    info = json.load(open(os.path.join(d, "info.json"), encoding="utf8"))
    hr = pd.read_csv(os.path.join(d, "input_hr.csv")); w = pd.read_csv(os.path.join(d, "windows.csv")); m = pd.read_csv(os.path.join(d, "minutes.csv"))
    recs = json.load(open(os.path.join(d, "records.json"), encoding="utf8"))
    t0 = info["span_s"][0]
    steps = [("input", "1 · Input"), ("windows", "2 · Windows"), ("minutes", "3 · Minutes"), ("rules", "4 · Rules applied"), ("omh", "5 · Open mHealth")]
    intro = (f"<p>Person {e(info['person'])}, minutes {info['span_minutes'][0]}–{info['span_minutes'][1]} of the recording, "
             f"followed through every step.</p><div class='steps'>" + "".join(f'<a href="#{pref}-s-{i}">{t}</a>' for i, t in steps) + "</div>")
    tl = lambda v: e(v.replace("_", " ")) if isinstance(v, str) else "<span class='muted'>no label</span>"
    inp = (legend(("t (s)", "seconds from the start of the sample"), ("Heart rate", "value delivered to the framework, in bpm")) +
           f"<p class='muted'>First 12 of {len(hr)} values.</p>" +
           table(["t (s)", "Heart rate (bpm)"], [[f(t - t0), f(h)] for t, h in zip(hr.t.head(12), hr.hr.head(12))], "narrow"))
    rows = [[f(r.w_start - t0, 0), fv(r.hr), tl(r.label), fv(r.mad_mg), fv(r.motion_freq_hz, 2)] + check_cells(r.check_group, r.failed_checks, r.unavailable_checks) +
            [e(r.grade), badge(r.decision), fv(r.ref), fv(r.abs_err), tl(r.true_label)] for r in w.itertuples()]
    win = (legend(("One row", "one 8-s window; a new window starts every 2 s"), ("t (s)", "window start, seconds from the start of the sample"),
                  ("Behaviour", "recognised by the framework"), ("Motion", "wrist motion, mg"), ("Motion rhythm", "main frequency of wrist motion, Hz (used by Q12)"),
                  *L_CHECKS, ("Reference / Error", "chest heart rate and the difference, bpm – evaluation only"),
                  ("True behaviour", "researchers' label – evaluation only; 'no label' between protocol activities")) +
           f"<details><summary>Show all {len(w)} windows</summary>" +
           table(["t (s)", "Heart rate", "Behaviour", "Motion", "Motion rhythm", "Passed", "Failed", "Not available", "Not run",
                  "Grade", "Decision", "Reference", "Error", "True behaviour"], rows, "scroll") + "</details>")
    grp = {lab: k for k, v in GROUPS.items() if isinstance(v, dict) for lab in v.get("behaviours", [])}
    rows = [[f(r.t_start - t0, 0), fv(r.hr), tl(r.label)] + check_cells(grp.get(r.label), r.failed_checks, r.unavailable_checks) +
            [e(r.grade), badge(r.decision), fv(r.ref), fv(r.abs_err), tl(r.true_label)] for r in m.itertuples()]
    mins = (legend(("One row", "one minute – what the record receives"), ("Heart rate", "median of the minute's valid windows"),
                   ("Grade", "highest grade reached by at least half of the minute's windows; checks shown are those of its most common window"),
                   *L_CHECKS, ("Reference / Error / True behaviour", "evaluation only")) +
            table(["t (s)", "Heart rate", "Behaviour", "Passed", "Failed", "Not available", "Not run", "Grade", "Decision", "Reference", "Error", "True behaviour"], rows))
    counts = {}
    for r in w.itertuples():
        for c, st in check_status(r.check_group, r.failed_checks, r.unavailable_checks).items():
            counts.setdefault(c, {}).setdefault(st, 0); counts[c][st] += 1
    used = w.groupby("check_group").size()
    rows = [[f"<b>{e(c)}</b>", e(CHECKS[c].get("name", "")), LIMIT.get(c, "")] + [str(counts[c].get(st, 0)) for st in ("passed", "failed", "not available", "not run")]
            for c in CHECKS if c in counts]
    rules = (table(["Check list", "Behaviours", "Windows in sample"], [[e(g), e(", ".join(GROUPS.get(g, {}).get("behaviours", []))), str(n)] for g, n in used.items()], "narrow") +
             legend(("One row", "one check of the check lists above"), ("Numbers", "how many of the sample's windows got each result"), *L_CHECKS) +
             table(["Check", "What it tests", "Limit", "Passed", "Failed", "Not available", "Not run"], rows))
    summ = lambda rr: (f"{e(rr['body']['effective_time_frame']['time_interval']['start_date_time'][11:16])} UTC · {e(rr['body']['heart_rate']['value'])} bpm · "
                       f"{e(rr['body']['x_behaviour_context']['behaviour'])} · {e(DEC_TXT.get(rr['body']['x_behaviour_context']['decision']))}")
    omh = (f"<p>One heart-rate 2.0 record per minute that was not discarded ({len(recs)} here). Our additions sit in <code>x_behaviour_context</code>. Click a line to open it.</p>" +
           "".join(f"<details{' open' if i == 0 else ''}><summary>{summ(rr)}</summary><pre>{e(json.dumps(rr, indent=1))}</pre></details>" for i, rr in enumerate(recs)))
    body = {"input": inp, "windows": win, "minutes": mins, "rules": rules, "omh": omh}
    return S(f"{pref}-sample", "Worked sample", intro, [S(f"{pref}-s-{i}", t, body[i]) for i, t in steps])


# ---------------- devices and datasets ----------------
DEVICES = {
    "galaxy": {"name": "Samsung Galaxy Watch 5", "hr": "the watch's own heart rate", "ref": "Polar H10 chest strap", "main": "T4_galaxyppg_watch",
               "sample": "galaxy_watch",
               "variants": [("T4_galaxyppg_watch_noQ12", "Q12 switched off"), ("T5_galaxyppg_watch_beliefppg", "heart rate from the raw PPG (BeliefPPG)")]},
    "e4g": {"name": "Empatica E4", "hr": "the E4's own heart rate", "ref": "Polar H10 chest strap", "main": "T4_galaxyppg_e4", "sample": "e4_galaxyppg",
            "variants": [("T4_galaxyppg_e4_noQ12", "Q12 switched off"), ("T5_galaxyppg_e4_beliefppg", "heart rate from the raw PPG (BeliefPPG)")]},
    "e4d": {"name": "Empatica E4", "hr": "the E4's own heart rate", "ref": "chest ECG", "main": "T1_dalia", "sample": "e4_dalia",
            "variants": [("T2_dalia_truelabels", "researchers' behaviour labels instead of recognised ones"), ("T3_dalia_noQ12", "Q12 switched off")]},
    "shimmer": {"name": "Shimmer3", "hr": "computed from the raw PPG (BeliefPPG; the sensor has no heart rate of its own)", "ref": "chest ECG",
                "main": "T6_wrist_exercise_beliefppg", "sample": "shimmer_confirmation", "variants": []},
}
DATASETS = [
    ("dalia.html", "PPG-DaLiA", ["e4d"], "Daily-life protocol, 15 people, about 2.5 h each. The behaviour model never saw the person it scores."),
    ("galaxyppg.html", "GalaxyPPG", ["galaxy", "e4g"], "Galaxy Watch 5 and Empatica E4 worn at the same time. Never used to build the framework."),
    ("wrist_exercise.html", "Wrist PPG during exercise", ["shimmer"],
     "Confirmation dataset: walking, running and cycling only; never used for any design decision. Because every minute is exercise and no tested limit "
     "exists for activity (Q6), no minute can be kept here: this dataset shows whether bad values stay out of Keep, not how accurate kept values are."),
]


def per_record_block(key):
    m = minutes(key)
    g = m.groupby("subject").agg(n=("ref", "size"), ref=("ref", "median"), hr=("hr", "median"), err=("abs_err", "median"),
                                 nv=("decision", lambda x: int((x == "not_verified").sum())), fl=("decision", lambda x: int((x == "flag").sum())))
    rows = [[e(i), str(int(r.n)), f(r.ref), f(r.hr), f(r.err), str(int(r.nv)), str(int(r.fl))] for i, r in g.iterrows()]
    return (legend(("One row", "one recording (person_activity)"), ("Reference / Heart rate / Error", "medians over the recording's minutes, bpm"),
                   ("Not verified / Flag", "number of minutes with that decision")) +
            "<p>Cycling records are close to the reference. Walking and running records are often far off. The low reference in s1_walk "
            "(57 bpm at 2 km/h) was checked in the ECG on 22 Dec and is correct.</p>" +
            table(["Record", "Minutes", "Reference", "Heart rate", "Error", "Not verified", "Flag"], rows))


BANDS = [(0, 1, "≤ 1 bpm"), (1, 3, "1–3 bpm"), (3, 5, "3–5 bpm"), (5, 10, "5–10 bpm"), (10, 1e9, "&gt; 10 bpm")]


def band_block(key):
    """How far each decision's minutes are from the chest reference, in error bands."""
    m = minutes(key)
    if m is None: return "<p class='muted'>Not run.</p>"
    rows = []
    for d in DEC:
        x = m[m.decision == d]; v = x[x.hr.notna()]; n = len(v)
        if not len(x): rows.append([badge(d), "0"] + [NONE] * (len(BANDS) + 1)); continue
        cells = [badge(d), f"{n:,}"]
        for lo, hi, _ in BANDS:
            k = int(((v.abs_err > lo) & (v.abs_err <= hi)).sum()) if lo > 0 else int((v.abs_err <= hi).sum())
            cells.append(f"{pc(k / n)} <span class='muted'>({k})</span>" if n else "<span class='muted'>no value</span>")
        cells.append(str(len(x) - n) if len(x) - n else "0")
        rows.append(cells)
    lg = legend(("One row", "one decision"), ("Minutes with a value", "minutes the framework delivered (or would have) with a heart-rate value"),
                ("Bands", "how far the delivered value is from the chest reference: share of the row's minutes (count)"),
                ("No value", "discarded minutes without any heart-rate value"), L_NONE)
    ex = examples(m)
    return (lg + table(["Decision", "Minutes with a value"] + [b for *_, b in BANDS] + ["No value"], rows) +
            "<h4>Typical minute per decision</h4>" +
            legend(("Delivered", "the device's heart rate for that minute (median of its readings) – the framework never changes it"),
                   ("Typical", "the minute whose difference is closest to the decision's median difference"),
                   ("Chest reference", "evaluation only")) + ex)


def examples(m):
    rows = []
    for d in DEC:
        v = m[(m.decision == d) & m.hr.notna()]
        if not len(v): rows.append([badge(d), NONE, "", "", "", "", ""]); continue
        r = v.iloc[(v.abs_err - v.abs_err.median()).abs().to_numpy().argmin()]
        fc = r.failed_checks; fc = " ".join(fc) if hasattr(fc, "__len__") and not isinstance(fc, str) else (fc or "")
        na = r.unavailable_checks; na = " ".join(na) if hasattr(na, "__len__") and not isinstance(na, str) else (na or "")
        why = (f"failed {fc}" if fc else "") + ("; " if fc and na else "") + (f"not available {na}" if na else "") or "all checks passed"
        rows.append([badge(d), e(f"{r.subject}, minute {int(r.t_start // 60)}"), e(str(r.label).replace("_", " ")), e(why),
                     f"{r.hr:.0f} bpm", f"{r.ref:.0f} bpm", f"{r.abs_err:.1f} bpm"])
    return table(["Decision", "Person, minute", "Behaviour (recognised)", "Why this decision", "Delivered", "Chest reference", "Difference"], rows)


def overview_bands():
    rows = []
    for fn, t, ks, _ in DATASETS:
        for k in ks:
            m = minutes(DEVICES[k]["main"]); v = m[m.hr.notna()]
            def sh(d, test):
                x = v[v.decision == d]
                return f"{pc(test(x.abs_err).mean())} <span class='muted'>of {len(x)}</span>" if len(x) else NONE
            rows.append([f'<a href="{fn}#{k}-bands">{e(t)} · {e(DEVICES[k]["name"])}</a>',
                         sh("retain", lambda a: a <= 3), sh("retain", lambda a: a > LARGE), sh("not_verified", lambda a: a > LARGE),
                         sh("flag", lambda a: a > LARGE), sh("discard", lambda a: a > LARGE)])
    return (legend(("Within 3 bpm", "share of the decision's minutes no more than 3 bpm from the chest reference"),
                   ("&gt; 10 bpm off", "share more than 10 bpm away"), ("of n", "minutes with a value that got the decision"), L_NONE) +
            table(["Dataset · device", "Keep: within 3 bpm", "Keep: &gt; 10 bpm off", "Not verified: &gt; 10 bpm off", "Flag: &gt; 10 bpm off", "Discard: &gt; 10 bpm off"], rows))


def device_sections(k, nested):
    d = DEVICES[k]
    facts = f"<p class='facts'>Heart rate: {e(d['hr'])} · reference: {e(d['ref'])}</p>"
    secs = [S(f"{k}-bands", "How far off, per decision", (facts if not nested else "") + band_block(d["main"])),
            S(f"{k}-results", "Result per decision", decision_block(d["main"])),
            S(f"{k}-behaviour", "Result by behaviour", behaviour_block(d["main"]))]
    if d["main"].startswith("T6"): secs.append(S(f"{k}-records", "Per record", per_record_block(d["main"])))
    if d["variants"]: secs.append(S(f"{k}-variants", "Variants", variants_block(d["main"], d["variants"])))
    secs.append(sample_section(k, d["sample"]))
    return [S(k, d["name"], facts, secs)] if nested else secs


# ---------------- other pages ----------------
def overview_sections():
    dec = table(["Decision", "Meaning"], [[badge("retain"), "every check the behaviour needs ran and passed"],
                                          [badge("not_verified"), "nothing failed, but a needed check has no tested limit or could not run – delivered, not vouched for"],
                                          [badge("flag"), "at least one check failed"], [badge("discard"), "not worn, no heart rate or impossible value – not delivered"]], "narrow")
    note = ("<p class='note'>Only rest-type minutes can be kept: for activity no tested limit exists (Q6), so active minutes are at best Not verified. "
            "Much of 'bad values caught' comes from that, not from spotting single bad values during activity.</p>")
    rows = [sum_row(f'<a href="{fn}#{k}-results">{e(t)} · {e(DEVICES[k]["name"])}</a>', DEVICES[k]["main"]) for fn, t, ks, _ in DATASETS for k in ks]
    nvf = ("<p class='lg'>Not verified and Flag are not a ranking: Not verified holds active minutes that no tested check covers (Q6); Flag holds minutes, mostly at rest, "
           "where a check failed. Where the device is poor during activity (E4), Not verified can be further off than Flag.</p>")
    two = ("<p class='note'>Two error limits are reported. This page and the dataset pages use a flat 10 bpm (our assumption), without timing correction. "
           "<a href='timing.html#rescored'>Timing and error limit</a> uses the published standard (10 % or 5 bpm, whichever is greater) with the clocks corrected.</p>")
    return [S("decisions", "Decisions", dec + two), S("bands", "How far off, per decision", overview_bands() + nvf),
            S("results", "Results by dataset", SUM_LEGEND + table(["Dataset · device"] + SUM_HEAD[1:], rows) + note)]


def rules_sections():
    grades = table(["Grade", "When", "Decision"], [["high", "every check of the list ran and passed", badge("retain")],
                                                   ["medium", "none failed, at least one not available", badge("not_verified")],
                                                   ["low", "at least one check failed", badge("flag")],
                                                   ["invalid", "a hard check failed (Q1 worn, HR present, Q2 plausible)", badge("discard")]], "narrow")
    rows = [[f"<b>{e(k)}</b>", e(v.get("name", "")), LIMIT.get(k, ""), "yes" if v.get("hard") else "", e(v.get("source", ""))]
            for k, v in CHECKS.items() if isinstance(v, dict)]
    g = [[e(k), e(", ".join(v["behaviours"])), e(" · ".join(v["checks"]))] for k, v in GROUPS.items() if isinstance(v, dict)]
    st = RULES["baseline"]["settling"]; bl = RULES["baseline"]
    bls = [["Which minutes count", f"rest-type minutes ({', '.join(st['applies_to'])}) after ≥ {st['min_still_min']} still minutes and ≥ {st['post_exercise_exclusion_min']} min after heavy activity",
            "Speed 2023; Presby 2023"],
           ["Baseline", f"{bl['statistic']} of the last {bl['window_days']} days, range p{bl['spread'][0]}–p{bl['spread'][1]}, needs ≥ {bl['min_days']} days", "assumption"],
           ["Effect", "annotation only – never changes a decision", "25 Nov 2026"]]
    return [S("grades", "Grade and decision", "<p>Each 8-s window is checked against the list for its behaviour; the results give the grade, the grade gives the decision.</p>" + grades),
            S("checks", "The checks", legend(("Limit", "what the check requires to pass"), ("Hard", "if it fails, the value is discarded and later checks are not run")) +
              table(["Check", "What it tests", "Limit", "Hard", "Source"], rows)),
            S("lists", "Check list per behaviour", table(["Check list", "Behaviours", "Checks"], g)),
            S("baseline", "Personal baseline", table(["Rule", "Value", "Source"], bls))]


def sleep_sections():
    if not SL: return [S("none", "No results", "")]
    names = {"pooled": "All nights together", "per_night_median": "Median night", "per_night_min": "Worst night"}
    rows = [[names.get(k, k), f"{v['epochs']:,.0f}", pc(v["accuracy"]), pc(v["sleep_detected"]), pc(v["wake_detected"]), f(v["kappa"], 2)]
            for k, v in SL.items() if isinstance(v, dict) and "accuracy" in v]
    g = [[e(k)] + [pc(v.get(x)) for x in ("high", "medium", "low", "invalid")] for k, v in SL.get("grades_by_truth", {}).items()]
    return [S("result", "Sleep and wake",
              legend(("Epoch", "30 seconds"), ("Correct", "share of epochs where the framework's sleep/wake agrees with the sleep lab"),
                     ("Sleep / Wake detected", "share of true sleep (wake) epochs the framework labelled sleep (awake)"),
                     ("Kappa", "agreement beyond chance: 0 = chance, 1 = perfect")) +
              table(["", "Epochs", "Correct", "Sleep detected", "Wake detected", "Kappa"], rows) +
              "<p class='muted'>Walch 2019 report 90 % correct, wake 60 %, sleep 93 % with their own motion + heart-rate classifier.</p>"),
            S("grades", "Grade by true sleep stage", legend(("One row", "true stage from the sleep lab"), ("Cells", "share of its epochs with each grade")) +
              table(["True stage", "high", "medium", "low", "invalid"], g, "narrow"))]


def recognition_sections():
    if not CL: return [S("none", "No results", "")]
    exp = {"E1": "PPG-DaLiA, each person left out", "E2": "DaLiA + WISDM + PAMAP2, each person left out", "E3": "each dataset left out", "E4": "GalaxyPPG, never seen"}
    sub = {"invariant": "PPG-DaLiA", "invariant+orientation": "PPG-DaLiA, with wrist orientation features", "all": "all three",
           "ppg_dalia": "PPG-DaLiA", "wisdm2019": "WISDM", "pamap2": "PAMAP2", "galaxyppg_watch": "Galaxy Watch", "galaxyppg_e4": "Empatica E4"}
    rows = [[e(exp[k]), e(sub.get(s, s)), f"{r['n']:,}", pc(r["accuracy"]), f(r.get("macro_f1"), 2)]
            for k in ("E1", "E2", "E3", "E4") for s, r in CL.get(k, {}).items() if isinstance(r, dict) and "accuracy" in r]
    g6 = {"E1_dalia": "PPG-DaLiA, each person left out", "E2_pooled": "three datasets, each person left out", "E3_heldout_ppg_dalia": "PPG-DaLiA left out",
          "E3_heldout_wisdm2019": "WISDM left out", "E3_heldout_pamap2": "PAMAP2 left out", "E4_galaxyppg_watch": "Galaxy Watch (never seen)", "E4_galaxyppg_e4": "Empatica E4 (never seen)"}
    g = [[e(g6.get(k, k)), pc(v.get("group_accuracy")), pc(v.get("rest_as_active")), pc(v.get("active_as_rest"))] for k, v in CL.get("E6", {}).items() if isinstance(v, dict)]
    sn = {"E2_pooled": "three datasets, each person left out", "E4_galaxyppg_watch": "Galaxy Watch (never seen)", "E4_galaxyppg_e4": "Empatica E4 (never seen)"}
    st = [[e(sn.get(k, k)), pc(v.get("accuracy")), pc(v.get("group_accuracy")), pc(v.get("rest_as_active")), pc(v.get("active_as_rest"))]
          for k, v in CS.items() if isinstance(v, dict) and "accuracy" in v]
    e5 = CL.get("E5", {})
    return [S("behaviours", "Behaviour labels",
              legend(("Epoch", "30 seconds of wrist motion"), ("Correct", "share of epochs with the right behaviour"),
                     ("Macro F1", "average over behaviours of how well each is found without false labels: 0 to 1, 1 = perfect")) +
              table(["Test", "Data scored", "Epochs", "Correct", "Macro F1"], rows)),
            S("restactive", "Rest or active", "<p>This decides which check list is used.</p>" +
              legend(("Correct", "rest/active group right"), ("Rest as active / Active as rest", "share of true rest (active) epochs put in the other group")) +
              table(["Test", "Correct", "Rest as active", "Active as rest"], g)),
            S("confidence", "Uncertain labels", f"<p>Below {e(e5.get('threshold'))} confidence a label counts as uncertain: {pc(e5.get('share_uncertain'))} of epochs. "
              f"Correct when confident {pc(e5.get('accuracy_confident'))}, when uncertain {pc(e5.get('accuracy_uncertain'))}.</p>" if e5 else ""),
            S("steps", "From step counts only", "<p>For devices that give only steps (no raw motion).</p>" +
              table(["Test", "Correct", "Rest/active correct", "Rest as active", "Active as rest"], st))]


# ---------------- timing and error limit (check of 22 Dec 2026, docs/protocol_timing_check.md) ----------------
TI = load(O("timing", "results.json"), {})
T_MAIN = [("T4_galaxyppg_watch", "GalaxyPPG · Galaxy Watch 5"), ("T4_galaxyppg_e4", "GalaxyPPG · Empatica E4"), ("T1_dalia", "PPG-DaLiA · Empatica E4")]


def ci(x, k=100, d=0, u=" %"):
    return NONE if x is None else f"{k * x[0]:.{d}f}{u} <span class='muted'>({k * x[1]:.{d}f}–{k * x[2]:.{d}f})</span>"


def timing_sections():
    import pandas as pd
    off = {k: pd.read_csv(O("timing", f"clock_offsets_{k}.csv")) for k in ("galaxyppg_watch", "galaxyppg_e4", "ppg_dalia")}
    rf = pd.read_csv(O("timing", "reference_check.csv")); rng = lambda d: f"{d.offset_s.abs().median():.1f} s <span class='muted'>(largest {d.offset_s.abs().max():.1f} s)</span>"
    sync = (legend(("Authors' synchronisation", "what the dataset's paper or readme says"), ("Clock difference left", "measured here from the motion sensors of wrist and chest, without heart rate; middle value over the people"),
                   ("Reference", "where the chest heart rate comes from")) +
            table(["Dataset", "Authors' synchronisation", "Clock difference left", "Reference"], [
                ["PPG-DaLiA", "Yes: double tap on the chest at start and end, drift corrected (readme)", rng(off["ppg_dalia"]), "ECG beats, checked by hand, mean per 8 s"],
                ["GalaxyPPG · Galaxy Watch", "None described: every device logs its own UTC time (paper)", rng(off["galaxyppg_watch"]), "Polar H10's own heart rate, once per second"],
                ["GalaxyPPG · E4", "None described: every device logs its own UTC time (paper)", rng(off["galaxyppg_e4"]), "Polar H10's own heart rate, once per second"],
                ["Wrist PPG during exercise", "Start and stop times, checked by eye; up to 1.2 s off (paper)", "not measurable <span class='muted'>(no motion sensor on the chest)</span>", "ECG beats marked by hand"]]))
    rows = []
    for k, t in T_MAIN:
        r = TI[k]; q = r["delay_iqr_s"]; p = r["pure_timing"]
        rows.append([t, f"{q[1]:.0f} s <span class='muted'>({q[0]:.0f}–{q[2]:.0f})</span>", f"{r['delay_determinable']} of {r['delay_n']}", f(p["still"]["mean"]), f(p["active"]["mean"]), pc(p["all"]["over_standard"])])
    late = (legend(("Delay", "how many seconds the wrist heart rate follows the chest heart rate, after removing the clock difference; middle person (middle half of the people)"),
                   ("Measurable", "people whose delay could be determined"),
                   ("Difference from delay alone", "the chest reference compared with itself, shifted by the delay: what a perfect but late device would show, in bpm per minute"),
                   ("Counted as wrong", "share of minutes where that alone passes the error limit below")) +
            table(["Dataset · device", "Delay", "Measurable", "Difference from delay alone, still", "Difference from delay alone, active", "Counted as wrong"], rows) +
            f"<p>The chest strap is late too: Polar's own heart rate follows its raw ECG by {rf.polar_delay_s.median():.0f} s. Minute by minute the two differ by "
            f"{REFD['mean']:.1f} bpm on average and by at most {REFD['p95']:.1f} bpm in 95 % of minutes, although nothing is wrong.</p>")
    lim = ("<p><b>A value counts as wrong when it is off by more than 10 % of the chest heart rate or more than 5 bpm, whichever is greater.</b> This is the accuracy definition of the "
           "US standard for heart-rate meters (ANSI), as quoted in J Med Internet Res 2018;20(7):e10108; the standard itself was not read. At 60 bpm the limit is 6 bpm, at 100 bpm it is 10, at 150 bpm it is 15. "
           "It lies above the difference seen between two correct readings of the same strap. The flat 10 bpm on the other pages was our own assumption.</p>")
    def score_rows(l, vs):
        out = []
        for k, t in T_MAIN + [("pooled_device_hr", "<b>All three together</b>")]:
            for v, vt in vs:
                x = TI[k]["scores"][l][v]
                out.append([t, vt, str(x["n"]), ci(x["wrong_all"]), ci(x["wrong_kept"], d=1), ci(x["caught"]), ci(x["good_kept"]), ci(x["mae_kept"], 1, 1, ""), met(x["C1"]), met(x["C2"])])
        return out
    head = ["Dataset · device", "Comparison", "Minutes", "Wrong, all values", "Wrong, kept values", "Wrong values not kept", "Good values kept", "Error kept (bpm)", "C1", "C2"]
    lg = legend(("As delivered", "clock difference removed, device delay left in: what a receiver gets (main result)"), ("Delay removed", "is the value right, apart from being late?"),
                ("Brackets", "95 % interval over people"), ("C1", "error rises from Keep to Flag to Discard"), ("C2", "mean error of kept values at most 10 %"))
    res = lg + table(head, score_rows("standard", [("B", "As delivered"), ("C", "Delay removed")]))
    old = lg + "<p>The same comparison with the earlier flat limit of 10 bpm.</p>" + table(head, score_rows("10bpm", [("B", "As delivered"), ("C", "Delay removed")]))
    bp = []
    for k, t in (("T5_galaxyppg_watch_beliefppg", "Galaxy Watch PPG"), ("T5_galaxyppg_e4_beliefppg", "E4 PPG"), ("T6_wrist_exercise_beliefppg", "Shimmer3 PPG")):
        for kk, vt in ((k, "as reported"), (k + "_fixed", "time stamp corrected")):
            if kk in TI: x = TI[kk]["scores"]["standard"]["B"]; bp.append([t, vt, str(x["n"]), ci(x["mae_all"], 1, 1, ""), ci(x["wrong_all"]), ci(x["wrong_kept"], d=1), ci(x["mae_kept"], 1, 1, "")])
    bel = ("<p>Found in this check: the published package BeliefPPG stamps each value 15 s too early. It affects only the runs where heart rate was computed from raw PPG "
           "(two variants and the Shimmer3 dataset), not the results above. These runs were repeated with the corrected stamp; the other pages still show the frozen run.</p>" +
           legend(("As reported / corrected", "before and after the 15-s correction"), ("Brackets", "95 % interval over people"), ("none", "no value was kept")) +
           table(["Heart rate from", "Run", "Minutes", "Error, all (bpm)", "Wrong, all values", "Wrong, kept values", "Error kept (bpm)"], bp))
    return [S("sync", "Were the devices synchronised?", sync), S("delay", "How late is the wrist device?", late), S("limit", "From when is a difference an error?", lim),
            S("rescored", "Result with timing and the standard limit", res), S("old-limit", "Same, with the earlier 10 bpm", old), S("beliefppg", "Time-stamp mistake in BeliefPPG", bel)]


REFD = load(O("timing", "reference_check.json"), {})


# ---------------- less data (U4, 24 Dec 2026, docs/protocol_less_context.md) ----------------
LC = load(O("less_context", "results.json"), {})


def less_sections():
    names = [("galaxyppg_watch", "GalaxyPPG · Galaxy Watch 5"), ("galaxyppg_e4", "GalaxyPPG · Empatica E4"), ("ppg_dalia", "PPG-DaLiA · Empatica E4"), ("pooled", "<b>All three together</b>")]
    lv = [("B_motion", "Heart rate + raw motion"), ("C_steps", "Heart rate + steps per minute"), ("D_hr_only", "Heart rate only")]
    def cell(o, d):
        n = o["count"].get(d, 0)
        if not n: return NONE
        w = o["wrong"]["standard"].get(d)
        return f"{pc(n / o['n'])} <span class='muted'>· {pc(w[2]) if w else 'no value'} wrong</span>"
    rows = [[t, lt, str(o["n"]), pc(o["wrong"]["standard"]["all"][2])] + [cell(o, d) for d in DEC] for k, t in names for l, lt in lv for o in [LC[k]["levels"][l]]]
    lg = legend(("What arrives", "the data the framework receives; the heart-rate values are the same device's in all three"), ("Wrong", "more than 10 % or 5 bpm off, whichever is greater, clocks corrected"),
                ("Decision columns", "share of all minutes · how many of them are wrong"), L_NONE)
    main = lg + table(["Dataset · device", "What arrives", "Minutes", "Wrong, all values", "Keep", "Not verified", "Flag", "Discard"], rows) + (
        "<p class='note'>That nothing is kept without raw motion follows from the rules: at rest the hand-movement check (Q5) needs it, and with heart rate only the behaviour is unknown (Q11). "
        "Steps are simulated from the wrist motion; these datasets contain no steps counted by a vendor. With steps and with heart rate only, one heart-rate value per 5 s is used.</p>")
    c = lambda x: f"{100 * x[0]:.1f} % <span class='muted'>({100 * x[1]:.1f}–{100 * x[2]:.1f})</span>"
    pts = lambda x: f"+{100 * x[0]:.1f} points <span class='muted'>({100 * x[1]:.1f}–{100 * x[2]:.1f})</span>"
    r2 = [[t, lt, f"{c(q['b'])} <span class='muted'>of {q['n_b']}</span>", f"{c(q['a'])} <span class='muted'>of {q['n_a']}</span>", pts(q["diff"])]
          for k, t in names for l, lt in (("standard", "10 % or 5 bpm"), ("10bpm", "10 bpm")) for q in [LC[k]["question2"][l]]]
    sec = (legend(("Kept, with raw motion", "wrong values among the minutes marked Keep"), ("Resting, with steps only", "wrong values among the minutes recognised as rest, eating or sleep where no check failed (Not verified)"),
                  ("Brackets", "95 % interval over people"), ("of n", "minutes")) +
           table(["Dataset · device", "Error limit", "Wrong: kept, with raw motion", "Wrong: resting, with steps only", "Difference"], r2) +
           "<p>With steps only, resting values are wrong more often than kept values, but less often than all values taken together. A Keep rule based on steps would therefore be weaker than the present one; it is not part of the framework.</p>")
    return [S("levels", "What can be kept when less data arrives", main), S("steps-rest", "Are resting values good enough with steps only?", sec)]


def freeze_sections():
    return [S("freeze", "Checksums", f"<p>Frozen {e(FR.get('frozen_at', '–'))}, before the final run. Combined SHA-256 <code>{e(FR.get('combined_sha256', '–'))}</code>. "
              "A changed file would give a different checksum.</p>" + table(["File", "SHA-256"], [[e(k), f"<code>{e(v)}</code>"] for k, v in FR.get("files", {}).items()]))]


PAGES = [("index.html", "Start", "Overview", "Final evaluation results", "Device datasets, frozen rules, one-minute values against a chest reference.", overview_sections),
         ("rules.html", "Start", "All rules", "All rules", "From bhr/config/rules.json.", rules_sections)] + \
        [(fn, "Datasets", t, t, txt, (lambda ks=ks: [s for k in ks for s in device_sections(k, len(ks) > 1)])) for fn, t, ks, txt in DATASETS] + \
        [("walch.html", "Datasets", "Walch 2019 (sleep)", "Walch 2019 · Apple Watch at night",
          "31 nights against the sleep lab. No reference heart rate: this checks sleep/wake recognition only.", sleep_sections),
         ("timing.html", "Method checks", "Timing and error limit", "Timing and error limit",
          "Added 22 Dec 2026. How much of the wrist-chest difference is timing, and from when it is an error. Decisions and values are those of the frozen run.", timing_sections),
         ("less_data.html", "Method checks", "When less data arrives", "When less data arrives",
          "Added 24 Dec 2026. The same recordings and the same frozen rules, but the framework receives less than the raw motion signal.", less_sections),
         ("recognition.html", "Method checks", "Behaviour recognition", "Behaviour recognition", "The behaviour picks the check list. Frozen model, not retrained.", recognition_sections),
         ("freeze.html", "Method checks", "Freeze record", "Freeze record", "What was locked before the final run.", freeze_sections)]


def render(sec, depth=2):
    h = min(depth, 4)
    return f'<section id="{sec["id"]}" class="d{depth}"><h{h}>{e(sec["title"])}</h{h}>{sec["html"]}' + "".join(render(c, depth + 1) for c in sec["children"]) + "</section>"


def nav(current, secs):
    out, group = ['<div class="brand">Behaviour-aware heart rate<br><span>final evaluation</span></div>'], None
    for fn, g, menu, *_ in PAGES:
        if g != group: out.append(f'<div class="navh">{e(g)}</div>'); group = g
        out.append(f'<a class="pg{" on" if fn == current else ""}" href="{fn}">{e(menu)}</a>')
        if fn == current:
            out.append('<div class="sub">' + "".join(f'<a class="s1" href="#{s["id"]}">{e(s["title"])}</a>' +
                       "".join(f'<a class="s2" href="#{c["id"]}">{e(c["title"])}</a>' for c in s["children"]) for s in secs) + "</div>")
    return "".join(out)


def write_page(i):
    fn, g, menu, title, intro, build = PAGES[i]
    secs = build()
    prev = f'<a href="{PAGES[i - 1][0]}">← {e(PAGES[i - 1][2])}</a>' if i > 0 else "<span></span>"
    nxt = f'<a href="{PAGES[i + 1][0]}">{e(PAGES[i + 1][2])} →</a>' if i + 1 < len(PAGES) else "<span></span>"
    toc = "<div class='toc'>" + "".join(f'<a href="#{s["id"]}">{e(s["title"])}</a>' for s in secs) + "</div>"
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}</title><style>{CSS}</style></head><body><nav>{nav(fn, secs)}</nav>
<main><div class="crumb">{e(g)} › {e(menu)}</div><header><h1>{e(title)}</h1><p class="meta">{e(intro)}</p>{toc}</header>
{''.join(render(s) for s in secs)}<div class="pager">{prev}{nxt}</div></main></body></html>"""
    open(os.path.join(OUT, fn), "w", encoding="utf8").write(doc)
    return fn


CSS = """
:root{--ink:#1B2A33;--mut:#5B6B73;--line:#D5E0E2;--bg:#FFFFFF;--soft:#F1F6F6;--teal:#0F7C7C;--deep:#0F4C5C}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:12px}
body{margin:0;font:15px/1.5 Calibri,'Segoe UI',Arial,sans-serif;color:var(--ink);background:var(--bg);display:flex}
nav{position:sticky;top:0;height:100vh;overflow:auto;width:235px;flex:none;background:var(--soft);padding:20px 14px;border-right:1px solid var(--line)}
nav a{display:block;color:var(--ink);text-decoration:none;border-radius:6px}nav a:hover{background:#E2EEEE}
nav a.pg{padding:5px 8px;font-size:14.5px}nav a.pg.on{background:var(--deep);color:#fff;font-weight:600}
.sub{margin:4px 0 8px 10px;border-left:2px solid #C6D9DA;padding-left:6px}
nav a.s1{padding:3px 8px;font-size:13.5px;color:var(--deep)}nav a.s2{padding:2px 8px 2px 20px;font-size:12.5px;color:var(--mut)}
.brand{font-weight:700;color:var(--deep);margin:0 8px 16px;font-size:16px}.brand span{font-weight:400;color:var(--mut);font-size:13px}
.navh{margin:16px 8px 4px;font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut)}
main{flex:1;min-width:0;padding:22px 32px 80px;max-width:1400px}.crumb{color:var(--mut);font-size:13px}
h1{color:var(--deep);margin:2px 0 6px;font-size:30px}h2{color:var(--deep);font-size:24px;margin:0 0 8px}
h3{font-size:18px;margin:4px 0 8px;color:var(--deep)}h4{font-size:15.5px;margin:14px 0 6px}
section.d2{padding:24px 0;border-top:1px solid var(--line)}section.d3{padding:16px 0 4px}section.d4{padding:12px 0 2px}
section.d3>h3{border-bottom:1px solid var(--line);padding-bottom:4px}header{padding-bottom:12px}
.meta,.muted{color:var(--mut)}.facts{color:var(--mut);margin:0 0 8px}
.note{background:#FFF6EC;border:1px solid #F0D9BF;padding:8px 12px;border-radius:8px}
p.lg{font-size:13px;color:var(--mut);margin:4px 0 6px;line-height:1.55}p.lg b{color:var(--ink);font-weight:600}
.toc{margin-top:10px;display:flex;flex-wrap:wrap;gap:6px}
.toc a,.steps a{font-size:13px;text-decoration:none;color:var(--deep);background:var(--soft);border:1px solid var(--line);padding:3px 10px;border-radius:14px}
.toc a:hover,.steps a:hover{background:#E2EEEE}.steps{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.tw{overflow:auto;margin:4px 0 10px}.tw.scroll{max-height:460px}.tw.narrow table{width:auto}
table{border-collapse:collapse;width:100%;font-size:13.5px}th{background:var(--deep);color:#fff;text-align:left;padding:6px 8px;position:sticky;top:0;font-weight:600}
td{padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}tbody tr:nth-child(even){background:#FAFCFC}td a{color:var(--teal)}
.b{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600;white-space:nowrap}
.b.retain{background:#D6EFEF;color:#0B5E5E}.b.not_verified{background:#E4E9F2;color:#33445E}.b.flag{background:#FBE7CF;color:#7A4108}.b.discard{background:#F6D9D9;color:#7D1F1F}
.ok{color:#0B5E5E;font-weight:600}.no{color:#7D1F1F;font-weight:600}
pre{background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:10px;font-size:12px;overflow:auto;max-height:360px;margin:4px 0 8px}
details{margin:4px 0}details summary{cursor:pointer;color:var(--teal);font-weight:600}code{font-size:12px}
.pager{display:flex;justify-content:space-between;border-top:1px solid var(--line);margin-top:30px;padding-top:14px}.pager a{color:var(--teal);text-decoration:none;font-weight:600}
@media(max-width:700px){body{display:block}nav{position:static;width:auto;height:auto}main{padding:16px}}
"""

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print("written", [write_page(i) for i in range(len(PAGES))])
