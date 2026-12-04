"""Each team model behind the standard adapter interface, and integrated vs standalone agreement."""
import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest

from chap.adapters import CognitiveLoadAdapter, FatigueAdapter, FrustrationAdapter, ModelAdapter, PostureAdapter, \
    default_adapters
from chap.engine import CHAPEngine
from chap.features import clean_wrist_beats
from chap.store import Store
from chap.schema import ModelOutput
from team_models.fatigue import hrv
from team_models.fatigue.model import FatigueState
from team_models.frustration.features import FEATURES
from team_models.frustration.train import build_windows
from team_models.posture.posture_ml.portable import PortablePostureModel

from helpers import T0, acc, engine, heart, upright_calibration, wrist

SHARED_FIELDS = {"participant_id", "model", "version", "label", "score", "risk_level", "top_features",
                 "timestamp_utc", "timestamp_est", "date", "status"}


def test_every_adapter_declares_its_interface():
    adapters = default_adapters()
    assert [a.name for a in adapters] == ["posture", "fatigue", "frustration", "cognitive_load"]
    for a in adapters:
        assert isinstance(a, ModelAdapter) and a.version and a.required_features()
        card = a.model_card()
        assert card["version"] == a.version and card["required_features"] == a.required_features()


def test_missing_features_make_the_model_unavailable_not_an_error():
    for a in default_adapters():
        o = a.run({"window_start": T0, "window_end": T0 + 30, "_reasons": {"eda": "No EDA.", "hrv": "No beats."}},
                  {}, "W1")
        assert o.status == "unavailable" and o.reason and o.risk_level is None


def test_a_crashing_model_is_reported_and_contained():
    class Broken(FrustrationAdapter):
        def predict(self, features, state, participant_id):
            raise RuntimeError("corrupt artifact")
    o = Broken().run({"window_start": T0, "window_end": T0 + 30, "eda.window_features": {}}, {}, "W1")
    assert o.status == "unavailable" and "Model error" in o.reason


def test_frustration_adapter_matches_the_saved_pipeline():
    a = FrustrationAdapter()
    x = {f: float(i) / 10 for i, f in enumerate(FEATURES)}
    o = a.run({"window_start": T0, "window_end": T0 + 30, "eda.window_features": x}, {}, "W1")
    p = a.pipeline.predict_proba(pd.DataFrame([x]))[0]
    expected = dict(zip(a.pipeline.classes_, p))
    assert o.ok and o.details["probabilities"] == {k: round(float(expected[k]), 4) for k in ("low", "medium", "high")}
    assert set(o.to_dict()) >= SHARED_FIELDS


def test_frustration_features_in_chap_equal_the_training_windows():
    """Integrated vs standalone: CHAP's live features for a wrist stream are the ones train.py built."""
    n = 400
    eda = [2 + .3 * math.sin(i / 17) + (.4 if i % 53 < 4 else 0) for i in range(n)]
    temp = [33 + .002 * i + .05 * math.sin(i / 40) for i in range(n)]
    e = engine(signal_quality={"wrist_settle_seconds": 0})
    samples = []
    for i in range(n):
        samples += [{"stream": "eda", "t": T0 + i, "eda": eda[i]}, {"stream": "temp", "t": T0 + i, "temp": temp[i]}]
    windows = {w["window_end"]: w for w in e.ingest("W1", samples, mode="demo")["windows"]}
    standalone = build_windows([{"name": "s", "participant": "P1", "label": "low", "condition": "active",
                                 "eda": np.array(eda), "temp": np.array(temp)}])
    rows = e.store._rows("SELECT t_end, features FROM windows WHERE participant_id='W1'")
    live = {r["t_end"]: json.loads(r["features"]).get("eda.window_features") for r in rows}
    compared = 0
    for k, row in standalone.iterrows():
        end = T0 + 60 + 30 * k
        if end in live and live[end]:
            for f in FEATURES:
                assert live[end][f] == pytest.approx(row[f], abs=1e-9), (end, f)
            assert windows[end]["models"]["frustration"]["status"] == "ok"
            compared += 1
    assert compared >= 8


def test_fatigue_metrics_and_levels_equal_the_standalone_rules():
    e = engine()
    beats = heart(T0, 300, hr=lambda t: 70 if t < T0 + 200 else 95, sd=lambda t: 40 if t < T0 + 200 else 12)
    result = e.ingest("W1", beats, mode="demo")["windows"]
    state = FatigueState()
    rows = {r["t_end"]: json.loads(r["features"]) for r in
            e.store._rows("SELECT t_end, features FROM windows WHERE participant_id='W1'")}
    for w in result:
        f = rows[w["window_end"]]
        if "hrv.rmssd" not in f:
            continue  # fewer than 20 clean beats yet
        window_beats = [b["rr_ms"][0] for b in beats if w["window_end"] - 60 < b["t"] <= w["window_end"]]
        clean = hrv.clean_rr(window_beats)
        assert f["hrv.rmssd"] == pytest.approx(hrv.rmssd(clean), rel=1e-6)
        assert f["hrv.sdnn"] == pytest.approx(hrv.sdnn(clean), rel=1e-6)
        alone = state.update(w["window_end"], f["hrv.hr"], f["hrv.rmssd"], f["hrv.sdnn"], f["session.minutes"])
        o = w["models"]["fatigue"]
        if alone is None:
            assert o["status"] == "warming_up"
        else:
            assert o["label"] == {1: "low", 2: "medium", 3: "high"}[alone["level"]]
    assert result[-1]["models"]["fatigue"]["risk_level"] >= 3


def test_wrist_beats_are_cleaned_before_hrv():
    beats = [800.0] * 30 + [400.0] + [800.0] * 30  # one missed/extra beat
    keep = clean_wrist_beats(beats, 0.2, 5)
    assert not keep[30] and sum(keep) == len(beats) - 1


def test_posture_adapter_agrees_with_the_posture_teams_portable_model():
    """Every 1-s sub-window the engine scored, re-scored by the posture team's standalone model."""
    seen = []

    class Recording(PostureAdapter):
        def probabilities(self, subwindows):
            per_second, X = super().probabilities(subwindows)
            seen.append((per_second, X))
            return per_second, X

    adapters = [Recording() if a.name == "posture" else a for a in default_adapters()]
    e = CHAPEngine(store=Store(":memory:"), adapters=adapters)
    e.ingest("W1", acc(T0, 1, 0), mode="demo")
    upright_calibration(e, "W1")
    windows = e.ingest("W1", acc(T0 + 1, 120, angle=lambda t: 50 * (math.sin((t - T0) / 9) > 0)), mode="demo")["windows"]
    assert windows and all(w["models"]["posture"]["status"] == "ok" for w in windows)
    portable = PortablePostureModel("team_models/posture/models/posture_risk_portable.json")
    ours, theirs = [], []
    for per_second, X in seen:
        ours += list(np.array(["low", "medium", "high"])[per_second.argmax(axis=1)])
        theirs += [["low", "medium", "high"][int(c)] for c in portable.predict(X)]
    assert ours == theirs and len(ours) > 100 and len(set(ours)) > 1


def test_cognitive_load_adapter_reads_session_scaled_inputs():
    a = CognitiveLoadAdapter()
    warm = a.run({"window_start": T0, "window_end": T0 + 30, "eda.minmax": {"eda": 0.2, "temp": 1.0},
                  "session.minute_index": 15}, {}, "W1")
    cool = a.run({"window_start": T0, "window_end": T0 + 30, "eda.minmax": {"eda": 0.5, "temp": 0.3},
                  "session.minute_index": 15}, {}, "W1")
    assert warm.risk_level == 1 and cool.risk_level >= 3
    assert {f["feature"] for f in warm.top_features} == {"eda", "temp", "minute_index"}


def test_model_output_carries_both_clocks():
    o = ModelOutput("W1", "posture", "v", T0, T0 + 30, label="low", score=.1, risk_level=1).to_dict()
    assert o["timestamp_utc"].endswith("Z") and o["timestamp_est"].endswith(("-05:00", "-04:00"))
    assert o["date"] == o["timestamp_est"][:10] and o["risk_name"] == "Low"


def test_saved_pipelines_load_with_the_pinned_sklearn():
    import sklearn
    for path in ("team_models/frustration/model_card.json", "team_models/posture/models/posture_chap_model_card.json"):
        card = json.loads(open(path).read())
        assert card["libraries"]["scikit-learn"] == sklearn.__version__
        assert hasattr(joblib.load(f"{path.rsplit('/', 1)[0]}/{card['artifact']}"), "predict_proba")
