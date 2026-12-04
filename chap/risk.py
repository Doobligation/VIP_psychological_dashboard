"""The common CHAP risk scale shared by every model, the fusion layer and the training scripts.

Risk levels (brief, Part A step 3): 1 Low, 2 Moderate, 3 High, 4 Critical.

ML models output probabilities over their own low / medium / high classes. The predicted class
decides the level and the model's confidence places the score inside that level's band, so a
label and its risk level never disagree:

    predicted low     score = 0.25 * (1 - P(low))      in [0, 0.17]   -> 1 Low
    predicted medium  score = 0.25 + 0.25 * P(medium)  in [0.33, 0.5) -> 2 Moderate
    predicted high    score = 0.50 + 0.50 * P(high)    in [0.67, 1.0] -> 3 High, or
                      4 Critical when P(high) >= 0.5 (score >= 0.75)

Scores therefore compare across models by level, and level_from_score() recovers the level from
the score with the same cut points (0.25 / 0.5 / 0.75) the fusion layer uses for the composite.
Rule-based models (fatigue) map their own levels onto the same bands.
"""
from __future__ import annotations

LOW, MODERATE, HIGH, CRITICAL = 1, 2, 3, 4
RISK_NAMES = {LOW: "Low", MODERATE: "Moderate", HIGH: "High", CRITICAL: "Critical"}
THRESHOLDS = (0.25, 0.50, 0.75)
CLASSES = ("low", "medium", "high")


def decision_score(probabilities: dict) -> tuple[str, float]:
    """{"low": p, "medium": p, "high": p} -> (predicted class, 0..1 score on the CHAP scale)."""
    total = sum(max(0.0, float(probabilities.get(c, 0.0))) for c in CLASSES)
    if total <= 0:
        raise ValueError("probabilities must sum to a positive number")
    p = {c: max(0.0, float(probabilities.get(c, 0.0))) / total for c in CLASSES}
    label = max(CLASSES, key=lambda c: (p[c], CLASSES.index(c)))  # ties go to the more severe class
    if label == "low":
        return label, 0.25 * (1 - p["low"])
    if label == "medium":
        return label, min(0.4999, 0.25 + 0.25 * p["medium"])
    return label, 0.5 + 0.5 * p["high"]


def level_from_score(score: float, thresholds=THRESHOLDS) -> int:
    for level, limit in zip((LOW, MODERATE, HIGH), thresholds):
        if score < limit:
            return level
    return CRITICAL


def band_score(level: int, position: float) -> float:
    """A score inside a level's band, for rule-based models: position 0..1 within the band."""
    lo = (0.0, 0.0, 0.25, 0.5, 0.75)[level]
    hi = (0.0, 0.25, 0.5, 0.75, 1.0)[level]
    return lo + (hi - lo) * max(0.0, min(0.999, position))


def risk_name(level) -> str | None:
    return RISK_NAMES.get(level)
