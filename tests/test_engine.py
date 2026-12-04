"""The combined pipeline: windowing, shared output, latency, failures, gaps, batch, determinism."""
import math

import pytest

from chap.adapters import FrustrationAdapter, default_adapters
from chap.engine import CHAPEngine, SESSION_GAP_SECONDS
from chap.store import Store

from helpers import T0, acc, all_streams, engine, heart, upright_calibration, wrist

MODELS = {"posture", "fatigue", "frustration", "cognitive_load"}


def started(e, pid="W1", seconds=1):
    e.ingest(pid, acc(T0, seconds), mode="demo")
    upright_calibration(e, pid)


def test_one_window_size_and_step_for_every_model():
    e = engine()
    windows = e.ingest("W1", all_streams(T0, 120), mode="demo")["windows"]
    ends = [w["window_end"] for w in windows]
    assert ends[0] == T0 + 30 and all(b - a == 10 for a, b in zip(ends, ends[1:]))
    assert all(w["window_end"] - w["window_start"] == 30 for w in windows)
    assert all(set(w["models"]) == MODELS for w in windows)


def test_outputs_use_the_shared_format_with_utc_and_eastern_clocks():
    e = engine()
    w = e.ingest("W1", all_streams(T0, 90), mode="demo")["windows"][-1]
    assert w["window_end"] == T0 + 80
    assert w["timestamp_utc"] == "2025-12-03T19:28:00Z" and w["timestamp_est"] == "2025-12-03T14:28:00-05:00"
    assert w["date"] == "2025-12-03"
    for name, o in w["models"].items():
        assert o["participant_id"] == "W1" and o["model"] == name and o["version"]
        assert {"label", "score", "risk_level", "top_features", "timestamp_utc", "timestamp_est", "date"} <= set(o)
    assert w["fused"]["status"] == "ok"


def test_latency_is_far_under_one_step():
    e = engine()
    started(e)
    e.ingest("W1", all_streams(T0 + 1, 600), mode="demo")
    lat = e.health()["latency_ms"]
    assert lat["windows"] >= 55 and lat["within_budget"]
    assert lat["max"] < e.config["window"]["step_seconds"] * 1000 and lat["median"] < 500


def test_a_missing_sensor_makes_only_its_models_unavailable():
    e = engine()
    started(e)
    w = e.ingest("W1", acc(T0 + 1, 90), mode="demo")["windows"][-1]
    assert w["models"]["posture"]["status"] == "ok"
    for name in ("fatigue", "frustration", "cognitive_load"):
        assert w["models"][name]["status"] == "unavailable" and w["models"][name]["reason"]
    assert w["fused"]["status"] == "ok" and set(w["fused"]["missing"]) == {"fatigue", "frustration", "cognitive_load"}
    # the chest strap stops sending accelerometer data but heartbeats continue
    later = e.ingest("W1", heart(T0 + 91, 60), mode="demo")["windows"][-1]
    assert later["models"]["posture"]["status"] == "unavailable"
    assert "No accelerometer data" in later["models"]["posture"]["reason"]


def test_a_failing_model_does_not_take_the_others_down():
    class Broken(FrustrationAdapter):
        def predict(self, features, state, participant_id):
            raise RuntimeError("boom")
    adapters = [a if a.name != "frustration" else Broken() for a in default_adapters()]
    e = CHAPEngine(store=Store(":memory:"), adapters=adapters)
    e.ingest("W1", acc(T0, 1), mode="demo")
    upright_calibration(e, "W1")
    e.config["signal_quality"]["wrist_settle_seconds"] = 0
    w = e.ingest("W1", all_streams(T0 + 1, 120), mode="demo")["windows"][-1]
    assert w["models"]["frustration"]["status"] == "unavailable" and "Model error" in w["models"]["frustration"]["reason"]
    assert w["models"]["posture"]["status"] == "ok" and w["fused"]["status"] == "ok"


def test_wrist_models_wait_while_the_band_settles():
    e = engine()
    w = e.ingest("W1", wrist(T0, 200), mode="demo")["windows"][-1]
    assert w["models"]["frustration"]["status"] == "warming_up"
    assert "settling" in w["models"]["frustration"]["reason"]
    w = e.ingest("W1", wrist(T0 + 200, 200), mode="demo")["windows"][-1]
    assert w["models"]["frustration"]["status"] == "ok" and w["models"]["cognitive_load"]["status"] == "ok"


def test_a_gap_skips_ahead_and_a_long_gap_starts_a_new_session():
    e = engine()
    e.ingest("W1", heart(T0, 120), mode="demo")
    first = e.sessions["W1"].session_id
    windows = e.ingest("W1", heart(T0 + 300, 60), mode="demo")["windows"]
    assert windows[0]["window_end"] > windows[0]["window_start"] >= T0 + 270  # nothing for the silent minutes
    assert windows[0]["window_end"] >= T0 + 300
    assert e.sessions["W1"].session_id == first
    e.ingest("W1", heart(T0 + 360 + SESSION_GAP_SECONDS + 1, 60), mode="demo")
    assert e.sessions["W1"].session_id != first


def test_duplicates_and_out_of_order_samples_are_dropped():
    e = engine()
    samples = acc(T0, 5)
    assert e.ingest("W1", samples, mode="demo")["accepted"] == len(samples)
    assert e.ingest("W1", samples[:10], mode="demo")["accepted"] == 0


def test_bad_samples_are_rejected_with_reasons():
    e = engine()
    r = e.ingest("W1", [{"stream": "acc", "t": T0, "ax": 0, "ay": 0, "az": 1}, {"stream": "nope", "t": T0}], mode="demo")
    assert r["accepted"] == 1 and r["rejected"] == 1 and "unknown stream" in r["errors"][0]
    with pytest.raises(ValueError):
        e.ingest("W1", [{"stream": "eda", "t": T0, "eda": math.nan}], mode="demo")
    with pytest.raises(ValueError):
        e.ingest("not an id!", [], mode="demo")


def test_batch_data_records_alerts_without_delivering_them():
    e = engine()
    e.ingest("W1", acc(T0, 1), mode="batch")
    upright_calibration(e, "W1")
    e.ingest("W1", acc(T0 + 1, 240, angle=60), mode="batch")
    alerts = e.store.alerts("W1")
    assert alerts and all(a["status"] == "not_delivered" for a in alerts)
    assert e.summary("W1")["alerts"]["would_have_alerted"] == len(alerts)


def test_replaying_the_same_data_gives_the_same_predictions():
    data = all_streams(T0 + 1, 300, angle=lambda t: 40 * (math.sin(t / 7) > 0), hr=lambda t: 70 + (t - T0) / 20)
    results = []
    for _ in range(2):
        e = engine()
        started(e)
        windows = e.ingest("W1", data, mode="demo")["windows"]
        results.append([(w["window_end"], w["fused"]["score"], {m: o["score"] for m, o in w["models"].items()})
                        for w in windows])
    assert results[0] == results[1]


def test_participant_detail_has_everything_the_dashboard_shows():
    e = engine()
    started(e)
    for k in range(0, 900, 300):
        e.ingest("W1", all_streams(T0 + 1 + k, 300), mode="demo")
    d = e.participant_detail("W1")
    assert {"latest", "timeline", "forecast", "break", "alerts", "streaks", "calibration", "sensors"} <= set(d)
    assert d["forecast"]["status"] == "ok" and set(d["forecast"]["horizons"]) == {"10", "15"}
    assert d["calibration"]["calibration"] == "two_phase"
    assert e.site()[0]["participant_id"] == "W1"


def test_health_does_not_reveal_server_folders(tmp_path):
    e = CHAPEngine(store=Store(tmp_path / "private" / "chap.sqlite3"))
    assert e.health()["store"]["path"] == "chap.sqlite3"
