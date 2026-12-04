"""Cognitive load (mental demand) adapter for the saved SVC pipeline.

The model was trained on per-file min-max scaled EDA and skin temperature (its scaler's means are
0.30 and 0.65), plus minutes since the session started. Feeding it raw microsiemens and degrees, as
the old runtime did, puts skin temperature about 80 standard deviations off its training range.
The shared features therefore scale both signals by the session's running min/max first.
"""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import joblib
import pandas as pd

from ..risk import CLASSES, decision_score
from .base import ModelAdapter

MODEL_DIR = Path(__file__).resolve().parents[2] / "team_models" / "cognitive_load"


class CognitiveLoadAdapter(ModelAdapter):
    name = "cognitive_load"
    title = "Cognitive load"
    card_file = MODEL_DIR / "model_card.json"

    def __init__(self, model_dir: Path = MODEL_DIR):
        card = json.loads((model_dir / "model_card.json").read_text())
        self.version = card["version"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipeline = joblib.load(model_dir / card["artifact"])
        scaler = self.pipeline.named_steps["scaler"]
        self.stats = {name: {"mean": float(m), "std": float(s)}
                      for name, m, s in zip(card["inputs"]["features"], scaler.mean_, scaler.scale_)}

    def required_features(self):
        return ["eda.minmax", "session.minute_index"]

    def predict(self, features, state, participant_id):
        x = {"eda": features["eda.minmax"]["eda"], "temp": features["eda.minmax"]["temp"],
             "minute_index": features["session.minute_index"]}
        p = self.pipeline.predict_proba(pd.DataFrame([x]))[0]
        classes = list(self.pipeline.classes_)
        probabilities = {c: float(p[classes.index(c)]) for c in CLASSES}
        label, score = decision_score(probabilities)
        top = sorted(({"feature": k, "value": round(v, 4),
                       "z": round((v - self.stats[k]["mean"]) / self.stats[k]["std"], 2)} for k, v in x.items()),
                     key=lambda r: -abs(r["z"]))
        return self.output(features, participant_id, label=label, score=score, top_features=top,
                           details={"probabilities": {k: round(v, 4) for k, v in probabilities.items()}})
