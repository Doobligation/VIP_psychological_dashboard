"""The HTTP API: shared format out of /predict, crew views, alerts, check-ins, logins, headers."""
import time

import pytest
from fastapi.testclient import TestClient

from chap.api import create_app
from chap.auth import Auth

from helpers import acc, all_streams, engine, upright_calibration


@pytest.fixture(scope="module")
def setup():
    e = engine()
    now = time.time() - 600
    e.ingest("W1", acc(now, 1), mode="demo")
    upright_calibration(e, "W1")
    e.ingest("W1", all_streams(now + 1, 240, angle=60), mode="demo")
    e.ingest("W2", all_streams(now, 120), mode="demo")
    return e, now


@pytest.fixture
def client(setup):
    return TestClient(create_app(setup[0], Auth(required=False)))


def test_predict_returns_every_model_in_the_shared_format(client, setup):
    _, now = setup
    r = client.post("/predict", json={"participant_id": "W3", "samples": all_streams(now, 90), "mode": "demo"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ok" and body["windows_computed"] >= 5
    assert [p["model"] for p in body["predictions"]] == ["posture", "fatigue", "frustration", "cognitive_load"]
    for p in body["predictions"]:
        assert {"participant_id", "timestamp_utc", "timestamp_est", "date", "model", "version", "label", "score",
                "risk_level", "top_features", "status"} <= set(p)
    assert body["fused"]["status"] == "ok"


def test_predict_before_the_first_window(client):
    body = client.post("/predict", json={"participant_id": "W9", "samples": acc(time.time(), 2)}).json()
    assert body["status"] == "warming_up" and body["windows_computed"] == 0


def test_site_is_sorted_by_risk(client):
    rows = client.get("/api/site").json()["participants"]
    assert rows[0]["participant_id"] == "W1" and rows[0]["risk_level"] >= rows[-1]["risk_level"]


def test_participant_detail_and_alert_acknowledgement(client):
    d = client.get("/api/participants/W1?minutes=30").json()
    assert d["latest"]["models"]["posture"]["risk_level"] >= 3 and d["timeline"]
    alert = d["alerts"][0]
    assert set(alert["text"]) == {"en", "es"} and alert["text"]["es"]["title"] != alert["text"]["en"]["title"]
    r = client.post(f"/api/alerts/{alert['id']}/ack", json={"response": "taking_break", "felt": "yes"}).json()
    assert r["alert"]["response"] == "taking_break" and r["alert"]["acked_by"] == "worker"
    assert [e["kind"] for e in r["alert"]["events"]][-1] == "acknowledged"
    assert client.post(f"/api/alerts/{alert['id']}/ack", json={"response": "bogus"}).status_code == 422
    assert client.get("/api/participants/W1/summary").json()["breaks"] >= 1


def test_checkins_and_agreement_stats(client):
    assert client.post("/api/checkins", json={"participant_id": "W1", "answers": {"posture_discomfort": "yes"}}).status_code == 200
    assert client.post("/api/checkins", json={"participant_id": "W1", "answers": {"mood": "yes"}}).status_code == 422
    stats = client.get("/api/stats/checkins").json()
    assert stats["self_reports"]["posture_discomfort"]["yes"]["high"] >= 1


def test_context_calibration_models_health(client):
    assert client.post("/api/participants/W1/context", json={"env": {"air_temp_c": 35, "humidity_pct": 60}}).json()["env"]
    assert client.post("/api/participants/W1/posture/calibrate", json={"phase": "neutral"}).json()["capturing"] == "neutral"
    assert client.post("/api/participants/W1/posture/calibrate", json={}).status_code == 422
    assert len(client.get("/api/models").json()["models"]) == 4
    health = client.get("/api/health").json()
    assert health["latency_ms"]["within_budget"] and len(health["models"]) == 4


def test_invalid_input_is_a_clean_422(client):
    assert client.post("/api/ingest", json={"participant_id": "bad id!", "samples": acc(time.time(), 1)}).status_code == 422
    assert client.post("/api/ingest", json={"participant_id": "W1", "samples": [{"stream": "x", "t": 1}]}).status_code == 422
    assert client.get("/api/participants/NOBODY").status_code == 404


def test_security_headers_and_pages(client):
    r = client.get("/")
    assert r.status_code == 200 and "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert client.get("/m/").status_code == 200 and client.get("/m/manifest.webmanifest").status_code == 200
    assert client.get("/api/site").headers["cache-control"] == "no-store"


class TestLogins:
    @pytest.fixture
    def secured(self, setup):
        auth = Auth(secret="s" * 32, supervisor_password="correct horse", required=True)
        return TestClient(create_app(setup[0], auth)), auth

    def test_everything_needs_a_login(self, secured):
        c, _ = secured
        assert c.get("/api/site").status_code == 401
        assert c.post("/predict", json={"participant_id": "W1", "samples": []}).status_code == 401
        assert c.get("/api/session").json()["auth_required"] is True

    def test_supervisor_sees_the_crew(self, secured):
        c, _ = secured
        assert c.post("/api/login", json={"role": "supervisor", "password": "wrong"}).status_code == 401
        token = c.post("/api/login", json={"role": "supervisor", "password": "correct horse"}).json()["token"]
        assert c.get("/api/site", headers={"Authorization": f"Bearer {token}"}).status_code == 200

    def test_workers_see_only_their_own_data(self, secured):
        c, auth = secured
        login = {"role": "worker", "participant_id": "W1", "code": auth.worker_code("W1")}
        h = {"Authorization": f"Bearer {c.post('/api/login', json=login).json()['token']}"}
        assert c.get("/api/participants/W1", headers=h).status_code == 200
        assert c.get("/api/participants/W2", headers=h).status_code == 403
        assert c.get("/api/site", headers=h).status_code == 403
        assert all(a["participant_id"] == "W1" for a in c.get("/api/alerts", headers=h).json()["alerts"])
        assert c.post("/api/ingest", json={"participant_id": "W2", "samples": []}, headers=h).status_code == 403
        wrong = {"role": "worker", "participant_id": "W2", "code": auth.worker_code("W1")}
        assert c.post("/api/login", json=wrong).status_code == 401

    def test_tampered_or_expired_tokens_fail(self, secured):
        c, auth = secured
        token = auth.issue("worker", "W1")
        body, sig = token.split(".")
        forged = auth.issue("supervisor").split(".")[0] + "." + sig
        assert c.get("/api/site", headers={"Authorization": f"Bearer {forged}"}).status_code == 401
        auth.ttl = -1
        assert c.get("/api/site", headers={"Authorization": f"Bearer {auth.issue('supervisor')}"}).status_code == 401

    def test_repeated_failures_are_locked_out(self):
        auth = Auth(secret="s" * 32, supervisor_password="pw", required=True)
        for _ in range(10):
            with pytest.raises(PermissionError):
                auth.login("supervisor", "1.2.3.4", password="nope")
        with pytest.raises(PermissionError, match="Too many"):
            auth.login("supervisor", "1.2.3.4", password="pw")

    def test_a_weak_secret_is_refused(self):
        with pytest.raises(RuntimeError):
            Auth(secret="short", supervisor_password="pw", required=True)
