"""Team 3 frustration adapter: the ML model sets the level, the DBR frustration rules name the cause."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from team_models.frustration import causes as rules
from team_models.frustration.features import CLASSES, FEATURES
from team_models.frustration.signals import compute_signals

from ..risk import decision_score
from .base import ModelAdapter, top_deviations

MODEL_DIR = Path(__file__).resolve().parents[2] / "team_models" / "frustration"
CONTEXT_KEYS = ("repeated_failures", "delay_pct", "interruptions", "waiting_min", "clarification_requests")


def closest_cause(values: dict):
    """A cause whose sheet conditions hold for every input that IS available, at the highest level,
    when at least three conditions could be checked. Task observations are usually missing, so the
    strict rule (every condition, context included) rarely names a cause; this names the likely one
    and says so."""
    best = None
    for cause in rules.CAUSE_ORDER:
        for level in (rules.HIGH, rules.MEDIUM, rules.LOW):
            checks = [(k, op, lim) for k, op, lim in rules.CAUSES[cause][level] if values.get(k) is not None]
            if len(checks) >= 3 and all(rules._check(values[k], op, lim) for k, op, lim in checks):
                if best is None or level > best[1]:
                    best = (cause, level)
                break
    return best


class FrustrationAdapter(ModelAdapter):
    name = "frustration"
    title = "Stress / frustration"
    card_file = MODEL_DIR / "model_card.json"

    def __init__(self, model_dir: Path = MODEL_DIR):
        card = json.loads((model_dir / "model_card.json").read_text())
        self.card = card
        self.version = card["version"]
        self.pipeline = joblib.load(model_dir / card["artifact"])
        self.stats = card["feature_stats"]

    def required_features(self):
        return ["eda.window_features"]

    def predict(self, features, state, participant_id):
        x = features["eda.window_features"]
        row = pd.DataFrame([{k: x[k] for k in FEATURES}])
        classes = list(self.pipeline.classes_)
        p = self.pipeline.predict_proba(row)[0]
        probabilities = {c: float(p[classes.index(c)]) for c in CLASSES}
        label, score = decision_score(probabilities)
        cause, cause_label, how = self._cause(features)
        return self.output(features, participant_id, label=label, score=score,
                           top_features=top_deviations({k: x[k] for k in FEATURES}, self.stats),
                           cause=cause, cause_label=cause_label,
                           details={"probabilities": {k: round(v, 4) for k, v in probabilities.items()},
                                    "cause_rule": how})

    def _cause(self, features):
        baseline = features.get("baseline.recent")
        if not baseline:
            return None, None, "Personal baseline still filling (2 minutes)."
        signals = compute_signals(features.get("signals.current"), baseline)
        context = {k: v for k, v in (features.get("context.task") or {}).items() if k in CONTEXT_KEYS}
        result = rules.evaluate(signals, context)
        if result.cause:
            return result.cause, result.cause_label, "All sheet conditions met."
        likely = closest_cause({**signals, **context})
        if likely:
            return likely[0], rules.CAUSE_LABELS[likely[0]] + " (likely)", \
                "Every available condition met; task observations missing."
        return None, None, "No cause pattern matched."
