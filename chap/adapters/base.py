"""The standard model interface every team's adapter implements (brief, Part A step 5)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path

from ..risk import level_from_score
from ..schema import ModelOutput


class ModelAdapter(ABC):
    """Wraps one team's model without changing it.

    required_features() names the shared features (chap.features) the model reads; predict() turns
    them into a ModelOutput in the shared format. run() is what the engine calls: it reports a
    missing sensor or a model error as status "unavailable" instead of failing the window.
    """

    name: str = ""
    title: str = ""
    version: str = ""
    card_file: Path | None = None

    @abstractmethod
    def required_features(self) -> list[str]:
        """Shared feature names this model needs (keys of the dict chap.features.compute returns)."""

    @abstractmethod
    def predict(self, features: dict, state: dict, participant_id: str) -> ModelOutput:
        """One window -> ModelOutput. `state` is this participant's private dict for the model."""

    def output(self, features, participant_id, **kwargs) -> ModelOutput:
        return ModelOutput(participant_id=participant_id, model=self.name, version=self.version,
                           window_start=features["window_start"], window_end=features["window_end"], **kwargs)

    def run(self, features: dict, state: dict, participant_id: str) -> ModelOutput:
        missing = [k for k in self.required_features() if features.get(k) is None]
        warming = features.get("_warming", {})
        if missing and all(k.split(".")[0] in warming for k in missing):
            why = [warming[k.split(".")[0]] for k in missing]
            return self.output(features, participant_id, status="warming_up", reason=" ".join(dict.fromkeys(why)))
        if missing:
            reasons = features.get("_reasons", {})
            why = [reasons[k.split(".")[0]] for k in missing if k.split(".")[0] in reasons]
            return self.output(features, participant_id, status="unavailable",
                               reason=" ".join(dict.fromkeys(why)) or "Missing " + ", ".join(missing))
        try:
            out = self.predict(features, state, participant_id)
        except Exception as exc:  # a broken model must not take the other three down with it
            return self.output(features, participant_id, status="unavailable",
                               reason=f"Model error: {type(exc).__name__}: {exc}")
        if out.ok and out.risk_level is None:
            out.risk_level = level_from_score(out.score)
        return out

    def model_card(self) -> dict:
        card = json.loads(self.card_file.read_text()) if self.card_file and self.card_file.exists() else {}
        return {"model": self.name, "title": self.title, "version": self.version,
                "required_features": self.required_features(), **card}


def top_deviations(values: dict, stats: dict, n=3, weight_key="importance"):
    """Explanation for models without exact attributions: features furthest from the training mean,
    in training standard deviations, weighted by global importance when the card has it."""
    rows = []
    for name, value in values.items():
        s = stats.get(name)
        if not s:
            continue
        z = (value - s["mean"]) / (s["std"] or 1.0)
        rows.append({"feature": name, "value": round(float(value), 4), "z": round(z, 2),
                     "effect": round(abs(z) * s.get(weight_key, 1.0), 4)})
    return sorted(rows, key=lambda r: -r["effect"])[:n]
