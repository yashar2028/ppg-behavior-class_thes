"""Random-forest behaviour classifier: training and evaluation protocols (fixed settings, no tuning on test data).

Settings fixed before evaluation: 300 trees, min_samples_leaf 5, class_weight 'balanced_subsample', random_state 0.
Evaluation: leave-one-person-out (LOSO), leave-one-dataset-out (LODO), and an external test on a dataset never used
for training. Metrics: macro-F1 and balanced accuracy over the classes present in both training and test data,
per-class precision/recall/F1, row-normalised confusion matrix.
"""
import json
import os
import pickle
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

RF = dict(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", random_state=0, n_jobs=-1)


def usable(df, features):
    return df[df.label.notna() & df[features].notna().all(1)].reset_index(drop=True)


def fit(df, features):
    clf = RandomForestClassifier(**RF).fit(df[features].to_numpy(), df.label.to_numpy())
    return clf


def predict(clf, df, features):
    p = clf.predict_proba(df[features].to_numpy())
    out = df[["dataset", "person", "e_start", "label"]].copy()
    out["pred"] = clf.classes_[p.argmax(1)]; out["conf"] = p.max(1)
    return out


def loso(df, features, group="person"):
    preds = []
    for g in df[group].unique():
        tr, te = df[df[group] != g], df[df[group] == g]
        preds.append(predict(fit(tr, features), te, features))
    return pd.concat(preds, ignore_index=True)


def lodo(dfs: dict, features):
    out = {}
    for held in dfs:
        tr = pd.concat([d for k, d in dfs.items() if k != held], ignore_index=True)
        out[held] = predict(fit(tr, features), dfs[held], features), sorted(tr.label.unique())
    return out


def scores(pred: pd.DataFrame, train_classes=None):
    """Scores over classes present in the test data (and in training, if given)."""
    p = pred if train_classes is None else pred[pred.label.isin(train_classes)]
    labels = sorted(p.label.unique())
    prec, rec, f1, n = precision_recall_fscore_support(p.label, p.pred, labels=labels, zero_division=0)
    cm = confusion_matrix(p.label, p.pred, labels=sorted(set(labels) | set(p.pred)))
    cm_labels = sorted(set(labels) | set(p.pred))
    cmn = pd.DataFrame(cm, index=cm_labels, columns=cm_labels).loc[labels]
    cmn = cmn.div(cmn.sum(1), axis=0).round(3)
    return {"n": int(len(p)), "accuracy": float((p.label == p.pred).mean()),
            "macro_f1": float(f1_score(p.label, p.pred, labels=labels, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(p.label, p.pred)),
            "per_class": pd.DataFrame({"precision": prec, "recall": rec, "f1": f1, "n": n}, index=labels).round(3),
            "confusion": cmn}


def per_person_f1(pred):
    return pred.groupby("person").apply(lambda d: f1_score(d.label, d.pred, average="macro", zero_division=0))


def confidence_effect(pred, threshold):
    conf = pred.conf >= threshold
    return {"threshold": threshold, "share_uncertain": float(1 - conf.mean()),
            "accuracy_confident": float((pred.label == pred.pred)[conf].mean()),
            "accuracy_uncertain": float((pred.label == pred.pred)[~conf].mean()) if (~conf).any() else None}


def save_model(clf, features, trained_on, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model = {"clf": clf, "features": list(features), "feature_set": "v1", "classes": list(clf.classes_),
             "trained_on": trained_on, "date": str(date.today()), "settings": {k: v for k, v in RF.items() if k != "n_jobs"}}
    with open(path, "wb") as f: pickle.dump(model, f)
    with open(path.replace(".pkl", ".json"), "w", encoding="utf8") as f:
        json.dump({k: v for k, v in model.items() if k != "clf"}, f, indent=1)
    return model


def load_model(path):
    """Load a model WE trained (pickle). Never load model files from elsewhere this way."""
    with open(path, "rb") as f: return pickle.load(f)


RULE_GROUP = {"rest": "rest_group", "eating": "rest_group", "walking": "active_group", "stairs": "active_group",
              "running": "active_group", "cycling": "active_group", "other_activity": "active_group"}


def group_scores(pred):
    """Accuracy at the level the quality rules use: rest group (Q3/Q5) vs active group (Q4/Q6)."""
    g_true = pred.label.map(RULE_GROUP); g_pred = pred.pred.map(RULE_GROUP)
    cm = pd.crosstab(g_true, g_pred, normalize="index").round(3)
    return {"group_accuracy": float((g_true == g_pred).mean()),
            "rest_as_active": float(cm.loc["rest_group"].get("active_group", 0.0)) if "rest_group" in cm.index else None,
            "active_as_rest": float(cm.loc["active_group"].get("rest_group", 0.0)) if "active_group" in cm.index else None}
