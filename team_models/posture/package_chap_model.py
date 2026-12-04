#!/usr/bin/env python3
"""Package the posture team's risk forecaster for CHAP as one scikit-learn Pipeline (joblib).

The model is unchanged: train_posture_risk_model.py selected "extended__logreg_c1.0"
(StandardScaler + class-balanced logistic regression on ten 1-second window features) by
leave-one-participant-out (LOPO). The saved original was pickled with scikit-learn 1.9, while
the rest of CHAP pins 1.8.0, so this script refits the same spec on the same data with the
pinned version and checks it reproduces the original exactly (posture_risk_portable.json holds
the original's fitted coefficients).

Like the frustration model, isotonic calibration (CalibratedClassifierCV, folds grouped by
participant) is evaluated against the uncalibrated model under LOPO; --calibration picks the
saved variant and the model card records both.

    python team_models/posture/package_chap_model.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chap.evaluation import full_report  # noqa: E402
from team_models.posture.posture_ml.model_specs import FEATURE_SETS, MODEL_BUILDERS  # noqa: E402
from team_models.posture.posture_ml.windows import RISK_LEVELS, WINDOW_SIZE_READINGS, build_dataset  # noqa: E402

DATA = HERE / "data" / "posture_cleaned.csv"
MODEL_FILE = HERE / "models" / "posture_chap_model.joblib"
CARD_FILE = HERE / "models" / "posture_chap_model_card.json"
ORIGINAL = HERE / "models" / "posture_risk_portable.json"
SELECTED = "logreg_c1.0"
FEATURES = FEATURE_SETS["extended"]
TARGET = "Next_Posture_risk"
VERSION = "posture-logreg-2.0"
CALIBRATION_FOLDS = 5


def make_pipeline(calibrate, groups=None, X=None, y=None):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    model = MODEL_BUILDERS[SELECTED]()
    if calibrate:
        splits = list(GroupKFold(n_splits=min(CALIBRATION_FOLDS, len(np.unique(groups)))).split(X, y, groups))
        model = CalibratedClassifierCV(model, method="isotonic", cv=splits)
    select = ColumnTransformer([("features", "passthrough", FEATURES)], verbose_feature_names_out=False)
    return Pipeline([("select", select), ("model", model)])


def fit(df, calibrate):
    y = df[TARGET].map(lambda code: RISK_LEVELS[int(code)]).to_numpy()
    pipe = make_pipeline(calibrate, df["participant"].to_numpy(), df[FEATURES], y)
    return pipe.fit(df[FEATURES], y)


def proba(pipe, X):
    classes = list(pipe.classes_)
    p = pipe.predict_proba(X)
    return np.column_stack([p[:, classes.index(c)] for c in RISK_LEVELS])


def lopo(df, calibrate):
    out = np.zeros((len(df), len(RISK_LEVELS)))
    for person in sorted(df["participant"].unique()):
        test = (df["participant"] == person).to_numpy()
        out[test] = proba(fit(df[~test], calibrate), df.loc[test, FEATURES])
    return out


def matches_original(pipe, df):
    """Share of windows where the refit uncalibrated model and the original agree on the class."""
    original = json.loads(ORIGINAL.read_text())
    x = df[original["features"]].to_numpy(float)
    scores = ((x - np.asarray(original["mean"])) / np.asarray(original["scale"])) @ np.asarray(original["coef"]).T \
        + np.asarray(original["intercept"])
    theirs = np.asarray(original["classes"])[scores.argmax(axis=1)]
    ours = np.array([RISK_LEVELS.index(c) for c in pipe.predict(df[FEATURES])])
    return float(np.mean(theirs == ours))


def calibration_decision(uncalibrated, isotonic, deployed):
    high = lambda rep: rep["per_class"]["high"]["recall"]
    return (f"{'isotonic' if deployed == 'isotonic' else 'uncalibrated'} deployed: under LOPO, isotonic gave accuracy "
            f"{isotonic['accuracy']:.3f} vs {uncalibrated['accuracy']:.3f}, macro-F1 {isotonic['macro_f1']:.3f} vs "
            f"{uncalibrated['macro_f1']:.3f}, High recall {high(isotonic):.2f} vs {high(uncalibrated):.2f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", choices=("none", "isotonic"), default="none")
    args = parser.parse_args(argv)
    import joblib
    import sklearn

    df = build_dataset(DATA, window_size_readings=WINDOW_SIZE_READINGS)
    y = df[TARGET].map(lambda code: RISK_LEVELS[int(code)]).to_numpy()
    uncalibrated, isotonic = full_report(y, lopo(df, False)), full_report(y, lopo(df, True))
    for name, rep in (("uncalibrated", uncalibrated), ("isotonic", isotonic)):
        print(f"LOPO {name:12s} accuracy {rep['accuracy']:.3f}  macro-F1 {rep['macro_f1']:.3f}  "
              f"Brier {rep['calibration']['brier']:.3f}  ECE {rep['calibration']['ece']:.3f}")
    agreement = matches_original(fit(df, False), df)
    print(f"Refit (uncalibrated) agrees with the original model on {agreement:.1%} of windows")

    calibrate = args.calibration == "isotonic"
    pipe = fit(df, calibrate)
    joblib.dump(pipe, MODEL_FILE, compress=3)
    scaler = MODEL_BUILDERS[SELECTED]().fit(df[FEATURES], y).named_steps["scaler"]
    card = {
        "model": "posture",
        "version": VERSION,
        "team": "Posture team (VIP psychosocial dashboard)",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifact": MODEL_FILE.name,
        "artifact_sha256": hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest(),
        "libraries": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "estimator": {"family": "logistic regression", "spec": f"extended__{SELECTED}",
                      "selected_by": "train_posture_risk_model.py (LOPO over 12 candidates)",
                      "refit_agreement_with_original": round(agreement, 4)},
        "calibration": {"deployed": args.calibration,
                        "evaluated": {"method": "isotonic", "class": "sklearn.calibration.CalibratedClassifierCV",
                                      "cv": f"GroupKFold({CALIBRATION_FOLDS}) by participant"},
                        "decision": calibration_decision(uncalibrated, isotonic, args.calibration)},
        "risk_mapping": "chap.risk.decision_score: class sets the level; Critical when P(high) >= 0.5",
        "inputs": {"signals": ["trunk forward-lean angle (deg, from chest accelerometer)"], "rate_hz": 10,
                   "window_seconds": WINDOW_SIZE_READINGS / 10, "features": FEATURES,
                   "target": "risk level of the NEXT 1-second window (<=20 deg low, 20-45 medium, >45 high)"},
        "classes": list(RISK_LEVELS),
        "data": {"participants": sorted(int(p) for p in df["participant"].unique()), "windows": int(len(df)),
                 "class_windows": {c: int((y == c).sum()) for c in RISK_LEVELS}},
        "evaluation": {"method": "leave-one-participant-out",
                       "deployed": isotonic if calibrate else uncalibrated,
                       "isotonic": isotonic, "uncalibrated": uncalibrated},
        "feature_stats": {f: {"mean": float(m), "std": float(s)} for f, m, s in
                          zip(FEATURES, scaler.mean_, scaler.scale_)},
        "limitations": [
            "6 participants, 15-95 s of recording each; treat results as directional.",
            "Trained on forward-lean angle only; side bending and twisting come from the pitch/roll rules.",
            "condition_with (exoskeleton condition) has no live value and is fixed at 0, the majority condition.",
        ],
    }
    CARD_FILE.write_text(json.dumps(card, indent=1) + "\n")
    print(f"Saved {MODEL_FILE} and {CARD_FILE}")


if __name__ == "__main__":
    main()
