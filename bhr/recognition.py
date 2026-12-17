"""Step 1 – recognise the behaviour per 30-s epoch (Tool_Specification_v0.1, Section 4).

Labels: not_worn, sleep, awake_in_sleep_period, rest, light_activity, active_unknown (fallback),
        walking, stairs, running, cycling, eating, other_activity (trained model, bhr.activity), uncertain, unknown.
"""
import numpy as np
import pandas as pd
from . import features as F
from .rules import REST_GROUP, ACTIVE_GROUP


def wear_per_minute(rec, rules):
    """1a – worn status per minute. Returns DataFrame m_start, worn (bool), wear_basis."""
    cfg = rules["wear"]; dur = rec.duration_s(); mins = np.arange(0, max(dur, 1), 60.0)
    have_te = rec.temp is not None or rec.eda is not None
    hr_src = rec.ibi if rec.ibi is not None and len(rec.ibi) else rec.hr
    hr_present = None
    if hr_src is not None and len(hr_src):
        # heart-rate output present in the minute = worn (devices report heart rate only with skin contact;
        # HR as wear proxy: Bailey 2025, abstract only)
        cnt = pd.Series(1, index=(hr_src["t"].to_numpy() // 60).astype(int)).groupby(level=0).size()
        hr_present = cnt.reindex(range(len(mins)), fill_value=0).to_numpy() > 0
    if rec.acc is None and not have_te:
        if hr_present is not None:
            return pd.DataFrame({"m_start": mins, "worn": hr_present, "wear_basis": "hr_presence"})
        return pd.DataFrame({"m_start": mins, "worn": True, "wear_basis": "unknown"})
    if have_te:
        sec = np.arange(0, max(dur, 1), 1.0); worn = np.zeros(len(sec), bool)
        if rec.temp is not None:
            tt = np.interp(sec, rec.temp["t"], rec.temp["temp"], left=np.nan, right=np.nan)
            lo, hi = cfg["temp_range_c"]
            worn |= (tt >= cfg["temp_min_c"]) & (tt >= lo) & (tt <= hi)
        if rec.eda is not None:
            ee = np.interp(sec, rec.eda["t"], rec.eda["eda"], left=np.nan, right=np.nan)
            worn |= ee >= cfg["eda_min_us"]
        if rec.acc is not None:
            a = rec.acc; s = np.floor(a["t"].to_numpy()).astype(int)
            sdx = pd.Series(a["x"].to_numpy()).groupby(s).std()
            sd_sec = np.zeros(len(sec)); valid = sdx.index[(sdx.index >= 0) & (sdx.index < len(sec))]
            sd_sec[valid] = sdx.loc[valid].to_numpy()
            worn |= sd_sec >= cfg["acc_sd_min_g"]
        m = (sec // 60).astype(int)
        share = pd.Series(worn.astype(float)).groupby(m).mean().reindex(range(len(mins)), fill_value=0)
        return pd.DataFrame({"m_start": mins, "worn": share.to_numpy() >= cfg["min_worn_share"], "wear_basis": "temp/eda/acc"})
    # motion only (weak): SD of magnitude < 13 mg per minute, runs >= 30 min = not worn
    c = cfg["acc_only"]; r = F.magnitude_mg(rec.acc); m = (rec.acc["t"].to_numpy() // 60).astype(int)
    sd = pd.Series(r).groupby(m).std().reindex(range(len(mins)), fill_value=0).to_numpy()
    still = sd < c["sd_max_mg"]; worn = np.ones(len(mins), bool); i = 0
    while i < len(still):
        if still[i]:
            j = i
            while j < len(still) and still[j]: j += 1
            if j - i >= c["min_nonwear_min"]: worn[i:j] = False
            i = j
        else: i += 1
    if hr_present is not None:   # motion-only rule mistakes quiet sleep for non-wear (Pagnamenta 2022); heart rate overrides
        return pd.DataFrame({"m_start": mins, "worn": worn | hr_present, "wear_basis": "acc_only+hr_presence"})
    return pd.DataFrame({"m_start": mins, "worn": worn, "wear_basis": "acc_only"})


def sleep_motion_only(rec, rules, epoch_starts):
    """1b fallback – van Hees-type rule: arm angle changes <= 5 deg for >= 5 min = sustained inactivity;
    main sleep period = longest inactivity run (gaps <= 30 min joined). Returns per-epoch 'sleep'/'awake_in_sleep_period'/None."""
    c = rules["sleep_motion_only"]; e = rules["time_base"]["epoch_s"]
    ang = F.angle_z(rec.acc, c["angle_block_s"])
    if len(ang) < 2: return [None] * len(epoch_starts)
    still_block = np.r_[True, np.abs(np.diff(ang["angle_deg"].to_numpy())) <= c["angle_change_max_deg"]]
    need = int(c["min_duration_min"] * 60 / c["angle_block_s"]); inactive = np.zeros(len(still_block), bool); i = 0
    while i < len(still_block):
        if still_block[i]:
            j = i
            while j < len(still_block) and still_block[j]: j += 1
            if j - i >= need: inactive[i:j] = True
            i = j
        else: i += 1
    bt = ang["block_start"].to_numpy()
    # join inactivity runs separated by short gaps, keep the longest as main sleep period
    runs, i = [], 0
    while i < len(inactive):
        if inactive[i]:
            j = i
            while j < len(inactive) and inactive[j]: j += 1
            runs.append([bt[i], bt[j - 1] + c["angle_block_s"]]); i = j
        else: i += 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= c["main_period_max_gap_min"] * 60: merged[-1][1] = r[1]
        else: merged.append(r)
    if not merged: return [None] * len(epoch_starts)
    main = max(merged, key=lambda r: r[1] - r[0])
    if main[1] - main[0] < 60 * 60:  # shorter than 1 h: not treated as a sleep period (assumption)
        return [None] * len(epoch_starts)
    out = []
    for s in epoch_starts:
        if main[0] <= s and s + e <= main[1]:
            k = (bt >= s) & (bt < s + e)
            out.append("sleep" if k.any() and inactive[k].mean() >= 0.5 else "awake_in_sleep_period")
        else: out.append(None)
    return out


def recognise(rec, rules, model=None, epoch_labels=None):
    """Return one row per 30-s epoch with label, confidence and motion features."""
    e = rules["time_base"]["epoch_s"]; dur = rec.duration_s()
    starts = np.arange(0.0, max(dur - e, 0) + 1e-9, e)
    ep = pd.DataFrame({"e_start": starts, "e_end": starts + e})
    wear = wear_per_minute(rec, rules)
    ep["worn"] = np.interp(starts, wear["m_start"], wear["worn"].astype(float)) >= 0.5
    ep["wear_basis"] = wear["wear_basis"].iloc[0] if len(wear) else "unknown"
    if rec.acc is None or not len(rec.acc):
        ep["label"] = np.where(ep["worn"], "unknown", "not_worn"); ep["confidence"] = np.nan
        ep["intensity"] = "unknown"; ep[["enmo_mg", "mad_mg"]] = np.nan
        if model is not None and model.get("feature_set") == "steps_v1" and rec.steps is not None and len(rec.steps):
            # steps-only device (profile C): classifier on steps per minute (bhr.activity, feature set steps_v1)
            from .activity.features import steps_features
            fv = steps_features(rec.steps, starts, e)[model["features"]]
            ok = fv.notna().all(1).to_numpy() & ep["worn"].to_numpy()
            if ok.any():
                proba = model["clf"].predict_proba(fv[ok].to_numpy()); thr = rules["recognition"]["min_confidence"]
                lab = model["clf"].classes_[proba.argmax(1)]; conf = proba.max(1)
                ep.loc[ok, "label"] = np.where(conf >= thr, lab, "uncertain"); ep.loc[ok, "confidence"] = conf
    else:
        feats = F.per_interval(rec.acc, starts, e); ep = pd.concat([ep, feats], axis=1)
        mad = F.mad_blocks(rec.acc)
        ep["mad_mg"] = [mad.loc[(mad.block_start >= s) & (mad.block_start + 5 <= s + e), "mad_mg"].mean() for s in starts]
        th = rules["intensity_enmo_mg"]
        ep["intensity"] = np.select([ep.enmo_mg < th["rest_max"], ep.enmo_mg < th["walking_level_min"]], ["rest", "light"], "walking_level_or_more")
        ep.loc[ep.enmo_mg.isna(), "intensity"] = "unknown"
        sleep = sleep_motion_only(rec, rules, starts)
        if model is not None and model.get("feature_set", "v1") == "v1":
            # trained classifier (feature set v1, bhr.activity): features from the motion of each 30-s epoch
            from .activity.features import epoch_features
            fv = epoch_features(rec.acc, starts, e)[model["features"]]
            ok = fv.notna().all(1).to_numpy()
            lab = np.full(len(ep), "unknown", dtype=object); conf = np.full(len(ep), np.nan)
            if ok.any():
                proba = model["clf"].predict_proba(fv[ok].to_numpy())
                lab[ok] = model["clf"].classes_[proba.argmax(1)]; conf[ok] = proba.max(1)
            thr = rules["recognition"]["min_confidence"]
            ep["label"] = np.where(ok & (conf >= thr), lab, np.where(ok, "uncertain", "unknown")); ep["confidence"] = conf
        else:
            ep["label"] = ep["intensity"].map({"rest": "rest", "light": "light_activity", "walking_level_or_more": "active_unknown", "unknown": "unknown"})
            ep["confidence"] = np.nan
        for i, s in enumerate(sleep):
            if s is not None and ep.at[i, "label"] in REST_GROUP | {"light_activity", "uncertain", "unknown"}:
                ep.at[i, "label"] = s
        ep.loc[~ep["worn"], "label"] = "not_worn"
    # Label source order (spec v0.3): 1 user tag > 2 device label (if the literature supports it) > 3 own recognition > unknown
    ep["label_source"] = np.where(ep["label"].isin(["unknown", "not_worn"]), ep["label"], "own_recognition")
    _apply_device_labels(ep, rec, rules)
    _apply_user_behaviour_tags(ep, rec)
    if epoch_labels:      # EVALUATION ONLY: true labels replace all others
        for i, s0 in enumerate(ep.e_start):
            lab = epoch_labels.get(float(s0))
            if lab is not None and ep.at[i, "label"] != "not_worn":
                ep.at[i, "label"] = lab; ep.at[i, "confidence"] = 1.0; ep.at[i, "label_source"] = "given"
    # 1f transitions: change between rest group and active group (Van Oost 2025), also across uncertain blocks.
    #    rest -> active: span = (start of the new block, start of the new block)
    #    rest -> uncertain/unknown ... -> active: the change happened somewhere in the uncertain stretch, so the span covers
    #    it: (start of the first uncertain block, start of the first block of the new group). Q7 then marks 10 s before the
    #    span to 60 s after it. Other labels (e.g. not_worn) break the sequence. (Proposed by the user, 11 Dec 2026.)
    grp = ep["label"].map(lambda l: "rest" if l in REST_GROUP else ("active" if l in ACTIVE_GROUP else
                                    ("gap" if l in ("uncertain", "unknown") else "other"))).to_numpy()
    starts_e = ep.e_start.to_numpy(); spans, last, gap_from = [], None, None
    for i, g_ in enumerate(grp):
        if g_ in ("rest", "active"):
            if last is not None and g_ != last:
                spans.append((float(gap_from if gap_from is not None else starts_e[i]), float(starts_e[i])))
            last, gap_from = g_, None
        elif g_ == "gap":
            if gap_from is None: gap_from = starts_e[i]
        else:
            last, gap_from = None, None
    ep.attrs["transition_spans"] = spans
    ep.attrs["transitions"] = [b for _, b in spans]
    # 1g stress flag from tags
    st = rec.tags_of("stress")
    ep["stress"] = [bool(((st.t_start <= s + e) & (st.t_end >= s)).any()) if len(st) else False for s in starts]
    return ep

def _label_at(segs, s0, e):
    """Label of the segment covering the middle of the epoch (later rows win, e.g. Fitbit short wakes)."""
    mid = s0 + e / 2
    hit = segs[(segs.t_start <= mid) & (segs.t_end > mid)]
    return hit.iloc[-1] if len(hit) else None


def _apply_device_labels(ep, rec, rules):
    """Source 2: labels the device made, used only where rules.json (recognition.device_labels) marks them as supported
    by the literature for that device and behaviour. The mapping to framework labels comes from label_map.json."""
    dl = rec.device_labels
    cfg = rules["recognition"].get("device_labels", {}); key = rec.device.get("label_map")
    if dl is None or not len(dl) or key is None or key not in cfg: return
    from .adapters.base import label_map
    m = label_map(key); trusted = set(cfg[key]["trusted"]); e = rules["time_base"]["epoch_s"]
    for i, s0 in enumerate(ep.e_start):
        if ep.at[i, "label"] == "not_worn": continue
        seg = _label_at(dl, s0, e)
        if seg is None: continue
        lab = m.get(f"{seg.kind.split('_')[0]}:{str(seg.label).split('|')[0]}")
        if lab in trusted:
            ep.at[i, "label"] = lab; ep.at[i, "confidence"] = np.nan; ep.at[i, "label_source"] = "device_label"


def _apply_user_behaviour_tags(ep, rec):
    """Source 1: the person's own behaviour tags (tag kind 'behaviour', value = label) override everything else."""
    tg = rec.tags_of("behaviour")
    if not len(tg): return
    for i, s0 in enumerate(ep.e_start):
        if ep.at[i, "label"] == "not_worn": continue
        hit = tg[(tg.t_start <= s0 + 15) & (tg.t_end > s0 + 15)]
        if len(hit): ep.at[i, "label"] = str(hit["value"].iloc[-1]); ep.at[i, "confidence"] = 1.0; ep.at[i, "label_source"] = "user_tag"
