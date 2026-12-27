"""Validate the records of the example recording (PPG-DaLiA, S7) against the IEEE 1752.1 schemas for the data point and the header.

The schemas are read online from the public IEEE repository (w3id.org/ieee/ieee-1752-schema).
Control: a record without its uuid must fail.
Run: .venv/Scripts/python.exe -I src/validate_ieee.py
"""
import copy, json, os, sys, time
import jsonschema
import requests
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT7

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import evaluate_less_context as L  # noqa: E402
import evaluate_trust as E  # noqa: E402
from bhr import run  # noqa: E402

BASE = "https://w3id.org/ieee/ieee-1752-schema/"


def get(name):
    for _ in range(4):
        try:
            r = requests.get(BASE + name + ".json", headers={"User-Agent": "schema-check"}, timeout=10); r.raise_for_status()
            return r.json()
        except Exception as e:
            err = e; time.sleep(1)
    raise err


S = {n: get(n) for n in ("header", "data-point", "schema-id", "date-time", "frequency-unit-value", "unit-value")}
reg = Registry().with_resources([(u, Resource.from_contents(s, default_specification=DRAFT7))
                                 for n, s in S.items() for u in (BASE + n + ".json", BASE + n + "-1.0.json")])
v = jsonschema.Draft7Validator(S["data-point"], registry=reg, format_checker=jsonschema.FormatChecker())
print("header fields:", list(S["header"]["properties"]), "| other fields allowed:", S["header"].get("additionalProperties", True))
s = E.load("ppg_dalia", "S7")   # the example of Section 4.8, classifier fitted without S7
R = run(s.for_framework("device"), E.rules_q12(True), model=L.models("ppg_dalia", "S7")[0], add_to_store=False).records
R = json.loads(json.dumps(R, default=str))
print("records", len(R), "with errors", sum(1 for r in R if next(v.iter_errors(r), None) is not None))
x = copy.deepcopy(R[0]); del x["header"]["uuid"]
print("control without uuid fails:", bool(list(v.iter_errors(x))))
