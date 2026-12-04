"""The shared risk scale and the fusion layer."""
import random

import pytest

from chap.config import load_config
from chap.fusion import fuse
from chap.risk import CRITICAL, HIGH, LOW, MODERATE, THRESHOLDS, decision_score, level_from_score
from chap.schema import ModelOutput

CONFIG = load_config()


def out(model, level, score=None, status="ok"):
    if status != "ok":
        return ModelOutput("W1", model, "v", 0, 30, status=status)
    bottom = (0, 0, 0.25, 0.5, 0.75)[level]
    return ModelOutput("W1", model, "v", 0, 30, label="x", score=score if score is not None else bottom + 0.1,
                       risk_level=level)


def outputs(**levels):
    return {m: out(m, levels[m]) if isinstance(levels.get(m), int) else out(m, 1, status="unavailable")
            for m in ("posture", "fatigue", "frustration", "cognitive_load")}


class TestDecisionScore:
    def test_bands(self):
        assert decision_score({"low": .9, "medium": .05, "high": .05}) == ("low", pytest.approx(0.025))
        label, score = decision_score({"low": .2, "medium": .6, "high": .2})
        assert label == "medium" and level_from_score(score) == MODERATE
        label, score = decision_score({"low": .3, "medium": .3, "high": .4})
        assert label == "high" and level_from_score(score) == HIGH
        label, score = decision_score({"low": .1, "medium": .1, "high": .8})
        assert level_from_score(score) == CRITICAL

    def test_level_always_matches_label(self):
        rng = random.Random(0)
        expected = {"low": {LOW}, "medium": {MODERATE}, "high": {HIGH, CRITICAL}}
        for _ in range(2000):
            p = [rng.random() for _ in range(3)]
            label, score = decision_score(dict(zip(("low", "medium", "high"), p)))
            assert level_from_score(score) in expected[label]
            assert 0 <= score <= 1

    def test_ties_go_to_the_more_severe_class(self):
        assert decision_score({"low": .5, "medium": .5, "high": 0})[0] == "medium"

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            decision_score({"low": 0, "medium": 0, "high": 0})

    def test_thresholds(self):
        assert THRESHOLDS == (0.25, 0.5, 0.75)
        assert [level_from_score(s) for s in (0, .2499, .25, .4999, .5, .7499, .75, 1)] == [1, 1, 2, 2, 3, 3, 4, 4]


class TestFusion:
    def test_weighted_composite_renormalises_missing_models(self):
        f = fuse(outputs(posture=1, fatigue=1), {}, CONFIG)
        assert f["status"] == "ok" and f["risk_level"] == LOW
        assert f["available"] == ["fatigue", "posture"] and f["missing"] == ["cognitive_load", "frustration"]
        assert sum(f["contributions"].values()) == pytest.approx(f["weighted_score"], abs=1e-3)

    def test_floor_keeps_one_critical_model_at_least_high(self):
        f = fuse(outputs(posture=4, fatigue=1, frustration=1, cognitive_load=1), {}, CONFIG)
        assert f["risk_level"] == HIGH and f["floored_by"] == "posture"
        assert level_from_score(f["score"]) == HIGH  # the gauge agrees with the level

    def test_fatigue_and_posture_escalate(self):
        f = fuse(outputs(posture=3, fatigue=3, frustration=1, cognitive_load=1), {}, CONFIG)
        assert [r["id"] for r in f["rules"]] == ["fatigue_posture"]
        assert (f["rules"][0]["raised_from"], f["risk_level"]) == (MODERATE, HIGH)  # one level up
        f = fuse(outputs(posture=3, fatigue=3, frustration=3, cognitive_load=1), {}, CONFIG)
        assert f["risk_level"] == CRITICAL

    def test_heat_rule_needs_the_heat_index(self):
        levels = dict(posture=1, fatigue=2, frustration=1, cognitive_load=1)
        assert not fuse(outputs(**levels), {}, CONFIG)["rules"]
        assert not fuse(outputs(**levels), {"env.heat_index_c": 28.0}, CONFIG)["rules"]
        hot = fuse(outputs(**levels), {"env.heat_index_c": 36.0}, CONFIG)
        assert [r["id"] for r in hot["rules"]] == ["heat_fatigue"]
        assert hot["risk_level"] == fuse(outputs(**levels), {}, CONFIG)["risk_level"] + 1

    def test_load_and_stress_make_it_at_least_high(self):
        f = fuse(outputs(posture=1, fatigue=1, frustration=3, cognitive_load=3), {}, CONFIG)
        assert [r["id"] for r in f["rules"]] == ["load_stress_break"] and f["risk_level"] == HIGH

    def test_nothing_available(self):
        f = fuse(outputs(), {}, CONFIG)
        assert f["status"] == "unavailable" and f["risk_level"] is None and f["reason"]
