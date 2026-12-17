"""Step 4 – Open mHealth heart-rate-2.0 data points with the proposed extension x_behaviour_context."""
import json
import os
import uuid
import numpy as np
import pandas as pd

EXTENSION_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "x_behaviour_context (proposed extension, Framework_Specification_v0.3)",
    "type": "object",
    "required": ["behaviour", "decision", "quality_grade", "baseline_comparison"],
    "properties": {
        "decision": {"type": "string", "enum": ["retain", "not_verified", "flag"]},
        "baseline_comparison": {"type": "string", "enum": ["within usual range", "above usual range", "below usual range", "baseline not yet available", "no baseline for this behaviour"]},
        "checks": {"type": "object", "required": ["total", "passed", "failed", "not_available"],
                   "properties": {"total": {"type": "integer"}, "passed": {"type": "integer"},
                                  "failed": {"type": "array", "items": {"type": "string"}},
                                  "not_available": {"type": "array", "items": {"type": "string"}}}},
        "label_source": {"type": "string", "enum": ["user_tag", "device_label", "own_recognition", "given", "unknown", "not_worn"]},
        "behaviour": {"type": "string", "enum": ["sleep", "awake_in_sleep_period", "rest", "eating", "light_activity", "walking", "stairs", "running",
                                                  "cycling", "other_activity", "active_unknown", "uncertain", "unknown", "not_worn"]},
        "label_confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
        "stress_tag": {"type": "boolean"},
        "quality_grade": {"type": "string", "enum": ["invalid", "low", "medium", "high"]},
        "quality_rules": {"type": "array", "items": {"type": "string"}},
        "personal_baseline_bpm": {"type": ["number", "null"]},
        "personal_baseline_range_bpm": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "baseline_status": {"type": "string", "enum": ["available", "not yet available"]},
        "adjustments": {"type": "array", "items": {"type": "object", "required": ["context", "delta_bpm", "source"],
                        "properties": {"context": {"type": "string"}, "amount": {}, "delta_bpm": {"type": "number"},
                                       "source": {"type": "string"}, "evidence": {"type": "string"}}}},
        "flags": {"type": "array", "items": {"type": "string"}},
        "expected_bpm": {"type": ["number", "null"]},
        "deviation_bpm": {"type": ["number", "null"]},
        "calibrated_heart_rate_bpm": {"type": ["number", "null"]},
        "device": {"type": "object", "properties": {"model": {"type": "string"}, "body_site": {"type": "string"},
                                                     "channels": {"type": "array", "items": {"type": "string"}}}},
    },
    "additionalProperties": False,
}


def _num(x, nd=1):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def records(rec, mins, rules, ep_conf=None, detail=False):
    """One Open mHealth data point per retained or flagged minute (discarded minutes are not reported).
    Minimal by default: heart rate + behaviour, decision, quality grade, baseline comparison and deviation (plus context
    flags when there are any, so that an expected 'above usual range' after exercise is explained).
    detail=True adds rules, baseline values, adjustments with sources, expected/calibrated values and device."""
    out = []
    for _, r in mins.iterrows():
        if r.decision == "discard" or not np.isfinite(r.hr): continue
        start = r.utc_start; end = start + pd.Timedelta(seconds=float(r.t_end - r.t_start))
        body = {"heart_rate": {"value": _num(r.hr), "unit": "beats/min"},
                "effective_time_frame": {"time_interval": {"start_date_time": start.isoformat().replace("+00:00", "Z"),
                                                           "end_date_time": end.isoformat().replace("+00:00", "Z")}},
                "descriptive_statistic": "median"}
        body.update(rules["omh_mapping"].get(r.label, {}))
        has_bl = np.isfinite(r.baseline_bpm)
        ext = {"behaviour": r.label, "decision": r.decision, "quality_grade": r.grade,
               "baseline_comparison": r.baseline_comparison, "deviation_bpm": _num(r.deviation_bpm) if has_bl else None}
        if "n_checks" in r and pd.notna(r["n_checks"]):
            ext["checks"] = {"total": int(r["n_checks"]), "passed": int(r["n_passed"]),
                             "failed": list(r["failed_checks"]), "not_available": list(r["unavailable_checks"])}
        if len(r["context_flags"]): ext["flags"] = list(r["context_flags"])     # e.g. recent_moderate_vigorous_activity
        if detail: ext.update({
            "label_confidence": _num(ep_conf.get(r.t_start) if ep_conf else None, 2),
            "stress_tag": bool(r.stress), "quality_grade": r.grade, "quality_rules": list(r.rules),
            "personal_baseline_bpm": _num(r.baseline_bpm) if has_bl else None,
            "personal_baseline_range_bpm": [_num(r.baseline_p10), _num(r.baseline_p90)] if has_bl else None,
            "baseline_status": "available" if has_bl else "not yet available",
            "adjustments": list(r.adjustments), "flags": list(r["context_flags"]),
            "expected_bpm": _num(r.expected_bpm) if has_bl else None,
            "calibrated_heart_rate_bpm": _num(r.calibrated_bpm),
            "device": {"model": str(rec.device.get("model", "unknown")), "body_site": str(rec.device.get("body_site", "unknown")),
                       "channels": rec.channels()}})
        body["x_behaviour_context"] = ext
        out.append({"header": {"uuid": str(uuid.uuid4()),
                               "schema_id": {"namespace": "omh", "name": "heart-rate", "version": "2.0"},
                               "source_creation_date_time": end.isoformat().replace("+00:00", "Z"),
                               "acquisition_provenance": {"source_name": str(rec.device.get("model", "unknown")), "modality": "sensed"}},
                    "body": body})
    return out


def validate_extension(records_):
    """Check every record's x_behaviour_context against EXTENSION_SCHEMA. Returns list of error messages."""
    import jsonschema
    v = jsonschema.Draft7Validator(EXTENSION_SCHEMA); errs = []
    for i, d in enumerate(records_):
        errs += [f"record {i}: {e.message}" for e in v.iter_errors(d["body"]["x_behaviour_context"])]
    return errs


def validate_omh(records_, schema_dir):
    """Validate bodies against the official Open mHealth heart-rate-2.0 schema stored in schema_dir
    (downloaded from github.com/openmhealth/schemas, Apache-2.0; '*.x.json' files are the repository's version links,
    resolved to the version they point to – see SOURCE.txt). Our extension x_behaviour_context is an additional property,
    which heart-rate-2.0 allows. Returns a list of error messages (empty = valid)."""
    path = os.path.join(schema_dir, "heart-rate-2.0.json")
    if not os.path.exists(path): return ["Open mHealth schema files not present: " + schema_dir]
    import jsonschema
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT4
    resources = []
    for f in os.listdir(schema_dir):
        if f.endswith(".json"):
            with open(os.path.join(schema_dir, f), encoding="utf8") as fh: sch = json.load(fh)
            resources.append((f, Resource.from_contents(sch, default_specification=DRAFT4)))
    reg = Registry().with_resources(resources)
    with open(path, encoding="utf8") as fh: schema = json.load(fh)
    cls = jsonschema.validators.validator_for(schema, default=jsonschema.Draft4Validator)
    v = cls({**schema, "$id": "heart-rate-2.0.json"} if "$id" not in schema and "id" not in schema else schema, registry=reg)
    return [f"record {i}: {e.message}" for i, d in enumerate(records_) for e in v.iter_errors(d["body"])]
