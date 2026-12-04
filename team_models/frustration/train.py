#!/usr/bin/env python3
"""Package the Team 3 frustration model for CHAP: same model, one sklearn Pipeline, calibration evaluated.

The model itself is unchanged: Extra-Trees (200 trees, max_depth 5, min_samples_leaf 5) on twelve
EDA / skin-temperature window features with rolling-z scaling, each session weighted equally and
classes balanced. It was chosen by nested leave-one-participant-out (LOPO) cross-validation over
logistic regression, random forest, Extra-Trees and XGBoost; that selection report is kept as
selection_report.json (the selection script is in git history at commit 8db3189).

This script adds what the CHAP brief asks for:
  * one joblib file holding column selection + model (a scikit-learn Pipeline);
  * isotonic calibration (CalibratedClassifierCV, folds grouped by participant), evaluated
    against the uncalibrated model under LOPO. Both results go into the model card:
    confusion matrix, per-class precision / recall / F1, Brier score, calibration error and
    the CHAP risk-level table. --calibration chooses which one is saved.

Calibration result on the 15-participant data: isotonic lowers the top-label calibration error
but costs accuracy, High recall and Brier score, because every calibration fold must hold out
whole people whose sessions often carry one label. The deployed default is therefore the
uncalibrated model; rebuild with --calibration isotonic to deploy the calibrated one.

Rolling-z scaling needs the wearer's earlier readings, so it runs before the Pipeline, in
features.SignalTracker (live) and build_windows below (training). Both call the same functions.

    python team_models/frustration/train.py --data /path/to/Frustration
Participant data never goes into the repository (default location: .local/data/Frustration).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chap.evaluation import full_report  # noqa: E402
from team_models.frustration.features import (CLASSES, FEATURES, MIN_WINDOW_SECONDS, WINDOW_SECONDS,  # noqa: E402
                                              signal_scale, window_features)

HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "frustration_model.joblib"
CARD_FILE = HERE / "model_card.json"
VERSION = "frustration-et-2.0"
NORMALIZATION = "rolling-z"
PARAMS = dict(n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=0)
HOP_SECONDS = 30
SESSION_CAP_SECONDS = 600  # two sessions run 30-80 minutes while most last 2-7; cap so no one dominates
CALIBRATION_FOLDS = 5


# ---------------------------------------------------------------- data

def _column(df, kind):
    """Pick the real signal column, skipping exported index/timestamp ramps."""
    candidates = []
    for name in df.columns:
        if kind not in name.lower() or name == "timestamp_local":
            continue
        values = pd.to_numeric(df[name], errors="coerce").to_numpy(float)
        if np.isfinite(values).sum() > 2 and abs(np.corrcoef(np.arange(len(values)), np.nan_to_num(values))[0, 1]) > .9999:
            continue
        candidates.append((name, values))
    named = [c for c in candidates if not c[0].lower().startswith("unnamed: 0")]
    if not (named or candidates):
        raise ValueError(f"no {kind} column")
    return (named or candidates)[-1][1]


def load_sessions(folder):
    """1 Hz session CSVs named like P7_Active_High.csv (participant, condition, label in any order)."""
    sessions = []
    for path in sorted(Path(folder).glob("*.csv")):
        parts = path.stem.lower().split("_")
        participant = next((p.upper() for p in parts if re.fullmatch(r"p\d+", p)), None)
        label = next((p for p in parts if p in CLASSES), None)
        condition = next((p for p in parts if p in ("active", "passive")), None)
        if not (participant and label and condition):
            raise ValueError(f"{path.name}: expected participant, condition and Low/Medium/High in the name")
        df = pd.read_csv(path)
        sessions.append(dict(name=path.stem, participant=participant, label=label, condition=condition,
                             eda=_column(df, "eda"), temp=_column(df, "temp")))
    if not sessions:
        raise ValueError(f"No session CSVs in {folder}")
    return sessions


def build_windows(sessions, window=WINDOW_SECONDS, hop=HOP_SECONDS, cap=SESSION_CAP_SECONDS,
                  normalization=NORMALIZATION):
    """Windows scaled per wearer from data up to the window end, exactly as the live tracker does."""
    rows = []
    for s in sessions:
        n = min(len(s["eda"]), len(s["temp"]), cap)
        for start in range(0, n - window + 1, hop):
            end = start + window
            segment = {}
            for key in ("eda", "temp"):
                values = s[key][start:end]
                if np.isnan(values).mean() > 1 - MIN_WINDOW_SECONDS / window:
                    break
                history = s[key][:end]
                history = history[~np.isnan(history)].tolist()
                filled = np.where(np.isnan(values), np.nanmean(values), values)
                segment[key] = (filled.tolist(), signal_scale(history, history[:window], min(history), max(history),
                                                              normalization, window))
            else:
                features = window_features(segment["eda"][0], segment["temp"][0], segment["eda"][1], segment["temp"][1])
                rows.append(dict(features, label=s["label"], participant=s["participant"],
                                 session=s["name"], condition=s["condition"]))
    return pd.DataFrame(rows)


def sample_weights(frame):
    """Every session counts equally and classes are balanced, whatever the window counts."""
    w = 1.0 / frame.groupby("session")["session"].transform("count").to_numpy(float)
    y = frame["label"].to_numpy()
    for c in np.unique(y):
        w[y == c] /= w[y == c].sum()
    return w * len(w) / w.sum()


# ---------------------------------------------------------------- model

def make_pipeline(calibrate=True, groups=None, X=None, y=None):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    model = ExtraTreesClassifier(**PARAMS, n_jobs=-1)
    if calibrate:
        folds = min(CALIBRATION_FOLDS, len(np.unique(groups)))
        splits = list(GroupKFold(n_splits=folds).split(X, y, groups))
        model = CalibratedClassifierCV(model, method="isotonic", cv=splits)
    select = ColumnTransformer([("features", "passthrough", FEATURES)], verbose_feature_names_out=False)
    return Pipeline([("select", select), ("model", model)])


def fit(frame, calibrate=True):
    X, y = frame[FEATURES], frame["label"].to_numpy()
    pipe = make_pipeline(calibrate, frame["participant"].to_numpy(), X, y)
    pipe.fit(X, y, model__sample_weight=sample_weights(frame))
    return pipe


def proba_in_class_order(pipe, X):
    classes = list(pipe.classes_)
    p = pipe.predict_proba(X)
    return np.column_stack([p[:, classes.index(c)] for c in CLASSES])


def lopo(frame, calibrate):
    """Leave one participant out: every probability comes from a model that never saw that person."""
    proba = np.zeros((len(frame), len(CLASSES)))
    for person in sorted(frame["participant"].unique()):
        test = (frame["participant"] == person).to_numpy()
        pipe = fit(frame[~test], calibrate)
        proba[test] = proba_in_class_order(pipe, frame.loc[test, FEATURES])
    return proba


def feature_stats(frame, pipe):
    """Training means / SDs and Extra-Trees importances, used for the top_features explanation."""
    model = pipe.named_steps["model"]
    if hasattr(model, "calibrated_classifiers_"):
        importances = np.mean([c.estimator.feature_importances_ for c in model.calibrated_classifiers_], axis=0)
    else:
        importances = model.feature_importances_
    return {name: {"mean": float(frame[name].mean()), "std": float(frame[name].std(ddof=0) or 1.0),
                   "importance": round(float(imp), 4)} for name, imp in zip(FEATURES, importances)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / ".local/data/Frustration")
    parser.add_argument("--output", type=Path, default=MODEL_FILE)
    parser.add_argument("--card", type=Path, default=CARD_FILE)
    parser.add_argument("--calibration", choices=("none", "isotonic"), default="none",
                        help="which variant to save (both are evaluated)")
    args = parser.parse_args(argv)

    import joblib
    import sklearn
    frame = build_windows(load_sessions(args.data))
    y = frame["label"].to_numpy()
    print(f"{len(frame)} windows, {frame['session'].nunique()} sessions, {frame['participant'].nunique()} participants")
    uncalibrated = full_report(y, lopo(frame, calibrate=False))
    calibrated = full_report(y, lopo(frame, calibrate=True))
    for name, rep in (("uncalibrated", uncalibrated), ("isotonic", calibrated)):
        print(f"LOPO {name:12s} accuracy {rep['accuracy']:.3f}  macro-F1 {rep['macro_f1']:.3f}  "
              f"Brier {rep['calibration']['brier']:.3f}  ECE {rep['calibration']['ece']:.3f}")

    calibrate = args.calibration == "isotonic"
    pipe = fit(frame, calibrate=calibrate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.output, compress=3)
    selection = json.loads((HERE / "selection_report.json").read_text())
    card = {
        "model": "frustration",
        "version": VERSION,
        "team": "Team 3 (frustration & fatigue)",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifact": args.output.name,
        "artifact_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "libraries": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "estimator": {"family": "extra-trees", **PARAMS, "normalization": NORMALIZATION,
                      "weights": "each session equal, classes balanced"},
        "calibration": {"deployed": args.calibration,
                        "evaluated": {"method": "isotonic", "class": "sklearn.calibration.CalibratedClassifierCV",
                                      "cv": f"GroupKFold({CALIBRATION_FOLDS}) by participant"},
                        "decision": ("isotonic deployed" if calibrate else
                                     "uncalibrated deployed: under LOPO, isotonic lowered accuracy, High recall "
                                     "and Brier score (see evaluation)")},
        "risk_mapping": "chap.risk.decision_score: class sets the level; Critical when P(high) >= 0.5",
        "inputs": {"signals": ["EDA (uS, wrist)", "skin temperature (C, wrist)"], "rate_hz": 1,
                   "window_seconds": WINDOW_SECONDS, "min_seconds": MIN_WINDOW_SECONDS,
                   "features": FEATURES},
        "classes": list(CLASSES),
        "data": {"participants": int(frame["participant"].nunique()), "sessions": int(frame["session"].nunique()),
                 "windows": int(len(frame)), "hop_seconds": HOP_SECONDS,
                 "class_windows": {c: int((y == c).sum()) for c in CLASSES},
                 "labels": "per-session Low/Medium/High from the study protocol (file names)"},
        "evaluation": {"method": "leave-one-participant-out; calibration folds inside each training fold",
                       "deployed": calibrated if calibrate else uncalibrated,
                       "isotonic": calibrated, "uncalibrated": uncalibrated},
        "selection": {"report": "selection_report.json", "nested_lopo_accuracy":
                      selection["nestedLopo"]["extra-trees"]["windowAccuracy"],
                      "fake_label_control": selection["controls"]["fakeLabelRandomSplitAccuracy"],
                      "permutation_p_value": selection["controls"]["permutation"]["pValue"]},
        "feature_stats": feature_stats(frame, pipe),
        "limitations": [
            "15 participants; per-session labels, so every window of a session shares one label.",
            "Some person recognition remains: the same setup scores 59% on fake per-participant labels.",
            "Not validated on construction-site recordings, which have no frustration labels.",
        ],
    }
    args.card.write_text(json.dumps(card, indent=1) + "\n")
    print(f"Saved {args.output} and {args.card}")


if __name__ == "__main__":
    main()
