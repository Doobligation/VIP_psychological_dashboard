"""Real recorded sessions replayed through CHAP, and the simulated crew's closed loop."""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from chap.adapters import PostureAdapter, default_adapters
from chap.engine import CHAPEngine
from chap.simulate import CrewSimulator, posture_session, replay_posture_csv
from chap.store import Store
from team_models.frustration.features import FEATURES
from team_models.frustration.train import build_windows, load_sessions

from helpers import T0, engine

ROOT = Path(__file__).resolve().parent.parent
FRUSTRATION_DATA = Path(os.environ.get("CHAP_FRUSTRATION_DATA", ROOT / ".local" / "data" / "Frustration"))


@pytest.mark.parametrize("participant,condition", [(7, "without"), (7, "with"), (4, "with")])
def test_recorded_posture_session_through_chap(participant, condition):
    """The posture team's recording (forward-lean angle, ~10 Hz) replayed as accelerometer readings:
    CHAP's per-second angles match the recording, and High-angle stretches reach High risk."""
    seen = []

    class Recording(PostureAdapter):
        def predict(self, features, state, participant_id):
            seen.extend(features["posture.subwindows"])
            return super().predict(features, state, participant_id)

    e = CHAPEngine(store=Store(":memory:"), adapters=[Recording() if a.name == "posture" else a
                                                      for a in default_adapters()])
    samples, result = replay_posture_csv(e, "P1", participant, condition, start_t=T0)
    windows = result["windows"]
    assert windows and seen
    session = posture_session(participant, condition)
    bins = {}  # CHAP averages readings into 100 ms bins (10 Hz) before anything else
    for s, (_, row) in zip(samples, session.iterrows()):
        bins.setdefault(math.floor(s["t"] * 10), []).append(row["Y_Pitch"])
    recorded = {}
    for b in sorted(bins):
        recorded.setdefault(math.floor((b + 0.5) / 10), []).append(float(np.mean(bins[b])))
    for sub in seen:  # every second of every window the model scored
        second = sub["t_end"] - 1
        assert sub["n_readings"] == len(recorded[second])
        assert sub["mean"] == pytest.approx(np.mean(recorded[second]), abs=0.05)
        assert sub["max"] == pytest.approx(max(recorded[second]), abs=0.05)
    peak = max(max(v) for v in recorded.values())
    levels = [w["models"]["posture"]["risk_level"] or 0 for w in windows]
    if peak > 45:
        assert max(levels) >= 3


@pytest.mark.skipif(not FRUSTRATION_DATA.exists(), reason="Team 3 session CSVs are local-only (set CHAP_FRUSTRATION_DATA)")
def test_recorded_frustration_session_through_chap():
    """A real 1 Hz EDA / temperature session: CHAP's live features and predictions equal the training
    pipeline's for the same windows."""
    sessions = load_sessions(FRUSTRATION_DATA)
    s = max(sessions, key=lambda x: len(x["eda"]))
    s = {**s, "eda": s["eda"][:900], "temp": s["temp"][:900]}
    standalone = build_windows([s])
    e = engine(signal_quality={"wrist_settle_seconds": 0, "eda_floor_us": -1})
    samples = []
    for i, (eda, temp) in enumerate(zip(s["eda"], s["temp"])):
        if np.isfinite(eda):
            samples.append({"stream": "eda", "t": T0 + i, "eda": float(eda)})
        if np.isfinite(temp):
            samples.append({"stream": "temp", "t": T0 + i, "temp": float(temp)})
    e.ingest("P1", samples, mode="demo")
    rows = e.store._rows("SELECT t_end, features FROM windows WHERE participant_id='P1'")
    live = {r["t_end"]: json.loads(r["features"]).get("eda.window_features") for r in rows}
    compared = 0
    for k, row in standalone.iterrows():
        end = T0 + 60 + 30 * k
        if live.get(end):
            for f in FEATURES:
                assert live[end][f] == pytest.approx(row[f], rel=1e-6, abs=1e-9)
            compared += 1
    assert compared >= len(standalone) - 2


def test_simulated_crew_closed_loop_break_lowers_fatigue():
    """W03's fatigue builds, an alert fires; the worker taps "Taking a break"; the simulated worker
    rests, fatigue falls and the alert resolves with outcome risk_dropped."""
    e = engine()
    sim = CrewSimulator(e, history_minutes=0, crew={"W03": "fatigue"})
    t = sim.start
    alert = None
    while alert is None and t < sim.start + 25 * 60:
        t += 60
        sim.step(t)
        alerts = [a for a in e.store.alerts("W03") if a["track"] == "fatigue"]
        alert = alerts[0] if alerts else None
    assert alert is not None, "fatigue never alerted"
    e.acknowledge(alert["id"], "taking_break", felt="yes")
    for _ in range(12):
        t += 60
        sim.step(t)
    after = e.store.alert(alert["id"])
    assert after["status"] == "resolved" and after["outcome"] == "risk_dropped"
    summary = e.summary("W03")
    assert summary["breaks"] == 1 and summary["closed_loop"]["alerts_measured"] >= 1


def test_generated_history_shows_people_answering_alerts():
    e = engine()
    CrewSimulator(e, history_minutes=25, crew={"W02": "bending", "W03": "fatigue"}).backfill()
    alerts = e.store.alerts()
    answered = [a for a in alerts if a["response"]]
    assert alerts and answered and all(a["acked_wall"] > a["created_wall"] for a in answered)
    breaks = e.store.breaks("W02", 0) + e.store.breaks("W03", 0)
    assert len(breaks) == sum(a["response"] == "taking_break" for a in answered) > 0
