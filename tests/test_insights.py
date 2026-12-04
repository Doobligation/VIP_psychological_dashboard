"""Forecast, break recommender, end-of-shift summary, store."""
from chap.config import load_config
from chap.insights import break_recommendation, forecast, holt, shift_summary
from chap.store import Store

CONFIG = load_config()


def timeline(scores, t0=1_764_790_000, step=10, **extra):
    from chap.risk import level_from_score
    return [{"t": t0 + i * step, "score": s, "risk_level": level_from_score(s), "rules": extra.get("rules", []),
             "models": {"fatigue": {"risk_level": extra.get("fatigue", 1), "score": s}}} for i, s in enumerate(scores)]


def test_holt_follows_a_trend():
    level, trend = holt([0.1, 0.2, 0.3, 0.4, 0.5])
    assert trend > 0.05 and level > 0.4


def test_forecast_needs_twelve_minutes_then_projects():
    assert forecast(timeline([0.2] * 60), CONFIG)["status"] == "warming_up"
    rising = forecast(timeline([0.1 + i * 0.0015 for i in range(90)]), CONFIG)
    assert rising["status"] == "ok" and rising["rising"]
    assert rising["horizons"]["15"]["score"] > rising["horizons"]["10"]["score"] > rising["now"]["score"]


def test_break_recommender_reasons():
    calm = timeline([0.1] * 30)
    assert not break_recommendation(calm, [], forecast(calm, CONFIG), CONFIG)["recommended"]
    rule = timeline([0.6] * 30, rules=["load_stress_break"])
    rec = break_recommendation(rule, [], forecast(rule, CONFIG), CONFIG)
    assert rec["recommended"] and rec["minutes"] == 10 and "load and stress" in rec["reasons"][0]
    tired = timeline([0.3] * 30, fatigue=3)
    assert "Fatigue is High." in break_recommendation(tired, [], {}, CONFIG)["reasons"]
    long_day = timeline([0.3] * 300)  # 50 minutes at Moderate
    assert any("since the last break" in r for r in break_recommendation(long_day, [], {}, CONFIG)["reasons"])
    rested = break_recommendation(long_day, [{"t": long_day[-30]["t"]}], {}, CONFIG)
    assert not rested["recommended"] and rested["load_minutes_since_break"] < 10


def test_shift_summary_counts_minutes_alerts_and_the_closed_loop():
    store = Store(":memory:")
    t0 = 1_764_790_000
    fused = {"status": "ok", "score": 0.6, "risk_level": 3, "rules": [], "contributions": {}, "available": []}
    for i in range(60):
        score = 0.6 if i < 30 else 0.1
        out = {"fused": dict(fused, score=score, risk_level=3 if i < 30 else 1)}
        store.add_window("W1", "s", {"window_start": t0 + i * 10 - 30, "window_end": t0 + i * 10},
                         {"timestamp_utc": "x", "timestamp_est": "2025-12-03T14:00:00-05:00", "date": "2025-12-03"},
                         "live", 5.0, {}, out["fused"])
    alert_id = store.create_alert(participant_id="W1", track="fatigue_posture", window_id=1, created_t=t0 + 290, mode="live",
                                  status="open", tier=1, risk_level=3, score_at_alert=0.6, cause=None, cause_label=None,
                                  title="t", message="m", action="a", goal="g")
    store.update_alert(alert_id, acked_wall=store.alert(alert_id)["created_wall"] + 12, response="taking_break")
    s = shift_summary(store, "W1", "2025-12-03")  # a rule alert is measured on the composite score
    assert s["status"] == "ok" and s["monitored_minutes"] == 10.0
    assert s["combined_minutes_by_level"]["High"] == 5.0 and s["combined_minutes_by_level"]["Low"] == 5.0
    assert s["alerts"]["delivered"] == 1 and s["alerts"]["ack_rate"] == 1.0
    assert s["alerts"]["median_ack_seconds"] == 12.0
    assert s["closed_loop"]["alerts_measured"] == 1 and s["closed_loop"]["risk_dropped"] == 1
