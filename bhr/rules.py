"""Load the rule base (config/rules.json). All thresholds live there, each with its source."""
import json
import os

_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "rules.json")
GRADES = ["invalid", "low", "medium", "high"]
REST_GROUP = {"sleep", "awake_in_sleep_period", "rest", "eating"}   # eating: seated; arm motion is caught by Q5
ACTIVE_GROUP = {"light_activity", "walking", "stairs", "running", "cycling", "other_activity", "active_unknown"}


def load_rules(path=None):
    with open(path or _DEFAULT, encoding="utf8") as f:
        return json.load(f)


def grade_rank(g):
    return GRADES.index(g)


def cap(grade, limit):
    """Lower a grade to at most `limit`."""
    return GRADES[min(grade_rank(grade), grade_rank(limit))]
