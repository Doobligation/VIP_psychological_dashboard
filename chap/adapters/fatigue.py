"""Fatigue adapter: the fatigue team's HRV decision rules, one evaluation per CHAP window."""
from __future__ import annotations

from pathlib import Path

from team_models.fatigue import rules as FR
from team_models.fatigue.model import FatigueState

from ..risk import CRITICAL, band_score
from .base import ModelAdapter

MODEL_DIR = Path(__file__).resolve().parents[2] / "team_models" / "fatigue"
LABELS = {FR.LOW: "low", FR.MEDIUM: "medium", FR.HIGH: "high"}


class FatigueAdapter(ModelAdapter):
    name = "fatigue"
    title = "Fatigue"
    version = "fatigue-dbr-1.1"
    card_file = MODEL_DIR / "model_card.json"

    def required_features(self):
        return ["hrv.hr", "hrv.rmssd", "hrv.sdnn"]

    def predict(self, features, state, participant_id):
        fatigue = state.setdefault("fatigue", FatigueState())
        result = fatigue.update(features["window_end"], features["hrv.hr"], features["hrv.rmssd"],
                                features["hrv.sdnn"], features["session.minutes"], features.get("temp.mean_c"))
        if result is None:
            return self.output(features, participant_id, status="warming_up",
                               reason=f"Measuring the resting baseline ({fatigue.baseline_progress:.0%} of "
                                      f"{FR.BASELINE_S // 60} min).",
                               details={"baseline_progress": round(fatigue.baseline_progress, 3)})
        level = CRITICAL if result["critical"] else result["level"]
        thresholds = FR.LEVEL_THRESHOLDS[FR.HIGH]
        top = [{"feature": "hr_pct", "value": round(result["hr_pct"], 1), "high_above": thresholds[0]},
               {"feature": "rmssd_pct", "value": round(result["rmssd_pct"], 1), "high_below": thresholds[1]},
               {"feature": "sdnn_pct", "value": round(result["sdnn_pct"], 1), "high_below": thresholds[2]}]
        cause = result["cause"]
        return self.output(features, participant_id, label=LABELS[result["level"]],
                           score=band_score(level, result["score"]), risk_level=level, top_features=top,
                           cause=cause, cause_label=FR.CAUSE_LABELS[cause] if result["level"] >= 2 else None,
                           details={"baseline": {k: round(v, 1) for k, v in result["baseline"].items()},
                                    "fatigue_score": round(result["score"], 3)})
