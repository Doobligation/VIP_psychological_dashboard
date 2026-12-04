"""Fusion layer: the combined CHAP risk from the four model outputs (brief, Part A step 8).

1. Weighted composite: the mean of the available models' scores, weighted by config
   models.<name>.weight (posture 0.3, fatigue 0.3, stress 0.2, cognitive load 0.2). Missing models
   are left out and the weights renormalised; `available` lists who contributed.
2. Floor: the composite level is at least (highest single level - floor_below_max), so one Critical
   model cannot be averaged down below High.
3. Interaction rules (config fusion.rules), e.g. fatigue + poor posture -> escalate one level;
   fatigue in heat (heat index >= 32 C) -> escalate; cognitive load + stress -> at least High and
   suggest a break. Each fired rule is reported and can raise its own alert.
The score is raised to the bottom of the final level's band so the gauge and level agree.
"""
from __future__ import annotations

from .risk import THRESHOLDS, level_from_score, risk_name


def rule_fires(rule: dict, levels: dict, features: dict) -> bool:
    if not all((levels.get(model) or 0) >= level for model, level in rule["when"].items()):
        return False
    if "heat_index_c" in rule:
        heat = features.get("env.heat_index_c")
        return heat is not None and heat >= rule["heat_index_c"]
    return True


def fuse(outputs: dict, features: dict, config: dict) -> dict:
    weights = {name: m["weight"] for name, m in config["models"].items()}
    available = {name: o for name, o in outputs.items() if o.ok}
    if not available:
        return {"status": "unavailable", "score": None, "risk_level": None, "risk_name": None,
                "available": [], "missing": sorted(outputs), "contributions": {}, "rules": [],
                "reason": "No model has data for this window."}
    total = sum(weights[n] for n in available)
    contributions = {n: weights[n] * o.score / total for n, o in available.items()}
    weighted = sum(contributions.values())
    level = level_from_score(weighted)
    levels = {n: o.risk_level for n, o in available.items()}
    top_model = max(levels, key=lambda n: (levels[n], -config["models"][n]["priority"]))
    floor = levels[top_model] - config["fusion"]["floor_below_max"]
    floored_by = top_model if floor > level else None
    level = max(level, floor)
    fired = []
    for rule in config["fusion"]["rules"]:
        if rule_fires(rule, levels, features):
            before = level
            level = min(4, level + 1) if rule["effect"] == "escalate" else max(level, 3)
            fired.append({"id": rule["id"], "title": rule["title"], "effect": rule["effect"],
                          "raised_from": before, "raised_to": level})
    score = weighted
    bottom = (0.0, 0.0) + THRESHOLDS  # lowest score of levels 1..4
    if level_from_score(score) < level:
        score = bottom[level] + 0.001
    return {"status": "ok", "score": round(score, 4), "weighted_score": round(weighted, 4),
            "risk_level": level, "risk_name": risk_name(level),
            "available": sorted(available), "missing": sorted(set(outputs) - set(available)),
            "contributions": {n: round(v, 4) for n, v in contributions.items()},
            "floored_by": floored_by, "rules": fired}
