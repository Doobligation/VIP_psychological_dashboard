"""Posture adapter: the posture team's next-second risk forecaster over a CHAP window.

The model scores each 1-second sub-window (its training unit) and the window's probabilities are
the mean over those seconds, so a 30-second window reflects how much of it was spent at risk. The
posture DBR's duration rule is kept: holding still for 5 / 10 minutes raises the level to at least
Moderate / High with cause "static posture" (posture_dbr.escalate_for_static_duration)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from team_models.posture import posture_dbr as dbr

from ..risk import CLASSES, decision_score, level_from_score
from .base import ModelAdapter

MODEL_DIR = Path(__file__).resolve().parents[2] / "team_models" / "posture" / "models"
CAUSE_LABELS = {
    dbr.CAUSE_FORWARD_BENDING: "Forward bending", dbr.CAUSE_TWISTING: "Twisting / rotation",
    dbr.CAUSE_SIDE_BENDING: "Side bending", dbr.CAUSE_OVERHEAD: "Overhead work",
    dbr.CAUSE_ASYMMETRIC: "Asymmetric lifting", dbr.CAUSE_STATIC: "Static posture",
    dbr.CAUSE_EXCESSIVE: "Excessive movement", dbr.CAUSE_UNKNOWN: "Posture deviation",
}


class PostureAdapter(ModelAdapter):
    name = "posture"
    title = "Posture"
    card_file = MODEL_DIR / "posture_chap_model_card.json"

    def __init__(self, model_dir: Path = MODEL_DIR):
        card = json.loads((model_dir / "posture_chap_model_card.json").read_text())
        self.version = card["version"]
        self.features = card["inputs"]["features"]
        self.pipeline = joblib.load(model_dir / card["artifact"])
        inner = self.pipeline.named_steps["model"]
        steps = getattr(inner, "named_steps", {})
        self.scaler, self.linear = steps.get("scaler"), steps.get("model")

    def required_features(self):
        return ["posture.subwindows"]

    def probabilities(self, subwindows):
        X = pd.DataFrame([{k: s[k] for k in self.features} for s in subwindows])
        classes = list(self.pipeline.classes_)
        p = self.pipeline.predict_proba(X)
        return np.column_stack([p[:, classes.index(c)] for c in CLASSES]), X

    def predict(self, features, state, participant_id):
        per_second, X = self.probabilities(features["posture.subwindows"])
        mean = per_second.mean(axis=0)
        probabilities = dict(zip(CLASSES, map(float, mean)))
        label, score = decision_score(probabilities)
        level = level_from_score(score)
        cause = features.get("posture.cause")
        still = features.get("posture.still_seconds") or 0
        severity = {1: dbr.LOW, 2: dbr.MEDIUM}.get(level, dbr.HIGH)
        escalated, static_cause = dbr.escalate_for_static_duration(severity, cause or dbr.CAUSE_NEUTRAL, still)
        if escalated != severity:
            level = {dbr.MEDIUM: 2, dbr.HIGH: 3}[escalated]
            score, cause = max(score, (0.25, 0.5)[level - 2] + 0.01), static_cause
        return self.output(features, participant_id, label=label, score=score, risk_level=level,
                           top_features=self._explain(X, label), cause=cause if level >= 2 else None,
                           cause_label=CAUSE_LABELS.get(cause) if level >= 2 else None,
                           details={"probabilities": {k: round(v, 4) for k, v in probabilities.items()},
                                    "seconds": len(X),
                                    "seconds_forecast_high": int((per_second.argmax(axis=1) == 2).sum()),
                                    "pitch_mean_deg": round(features["posture.pitch_mean"], 1),
                                    "pitch_max_deg": round(features["posture.pitch_max"], 1),
                                    "still_seconds": round(still),
                                    "calibration": features.get("posture.calibration")})

    def _explain(self, X, label):
        """Exact logistic-regression contributions (coefficient x standardized value) toward the
        predicted class, averaged over the window's seconds."""
        if self.scaler is None or self.linear is None:
            return []
        z = (X[self.features].to_numpy(float) - self.scaler.mean_) / self.scaler.scale_
        row = list(self.linear.classes_).index(label)
        contributions = (z * self.linear.coef_[row]).mean(axis=0)
        values = X[self.features].mean(axis=0)
        order = np.argsort(-np.abs(contributions))[:3]
        return [{"feature": self.features[i], "value": round(float(values.iloc[i]), 3),
                 "contribution": round(float(contributions[i]), 3), "toward": label} for i in order]
