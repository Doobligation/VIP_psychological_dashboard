"""CHAP HTTP API (FastAPI). One API for the dashboard, the mobile app, sensor bridges and scripts.

Data in:   POST /api/ingest     raw samples in the shared format (chap.schema) -> windows computed
           POST /predict        same input; returns the latest combined prediction in the shared format
Crew:      GET  /api/site                              everyone, sorted by risk
           GET  /api/participants/{id}?minutes=60      gauges, timeline, alerts, forecast, break, sensors
           GET  /api/participants/{id}/summary         end-of-shift summary
           POST /api/participants/{id}/context         task observations / site weather
           POST /api/participants/{id}/posture/calibrate
Alerts:    GET  /api/alerts   GET /api/alerts/{id}   POST /api/alerts/{id}/ack
Check-ins: POST /api/checkins (how do you feel?)    GET /api/stats/checkins
System:    GET  /api/models   GET /api/health   GET /api/session   POST /api/login
Pages:     /  (dashboard)     /m/  (mobile app: worker and supervisor views)

Workers may read and act on their own ID only; everything else needs a supervisor. See chap.auth.
"""
from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .alerts import FELT, RESPONSES
from .auth import Auth
from .engine import CHAPEngine
from .messages import LANGS, alert_text
from .risk import RISK_NAMES

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MODEL_ORDER = ("posture", "fatigue", "frustration", "cognitive_load")
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; manifest-src 'self'; worker-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
       "form-action 'self'")


# ---------------------------------------------------------------------- request bodies
class IngestBody(BaseModel):
    participant_id: str
    samples: list[dict[str, Any]] = Field(..., max_length=20000)
    mode: Literal["live", "demo", "batch"] = "live"
    source: str = Field("", max_length=40)


class LoginBody(BaseModel):
    role: Literal["supervisor", "worker"]
    password: str | None = Field(None, max_length=200)
    participant_id: str | None = Field(None, max_length=40)
    code: str | None = Field(None, max_length=20)


class AckBody(BaseModel):
    response: Literal[RESPONSES] = "acknowledged"  # type: ignore[valid-type]
    felt: Literal[FELT] | None = None  # type: ignore[valid-type]
    cause: str | None = Field(None, max_length=60)
    note: str | None = Field(None, max_length=500)
    by: Literal["worker", "supervisor"] = "worker"  # used only when logins are off; else the caller's role


class CheckinBody(BaseModel):
    participant_id: str
    answers: dict[str, Literal["yes", "a_little", "no"]]
    note: str | None = Field(None, max_length=500)


class ContextBody(BaseModel):
    task: dict[str, float] | None = None
    env: dict[str, float] | None = None


class CalibrateBody(BaseModel):
    phase: Literal["neutral", "forward"] | None = None
    neutral: tuple[float, float, float] | None = None
    forward: tuple[float, float, float] | None = None


# ---------------------------------------------------------------------- helpers
def alert_view(row: dict, events: list | None = None) -> dict:
    """An alert row plus its text in every language (the stored text is English)."""
    out = dict(row)
    out["risk_name"] = RISK_NAMES.get(row.get("risk_level"))
    try:
        out["text"] = {lang: alert_text(row["track"], row.get("cause"), row.get("tier") or 1, lang) for lang in LANGS}
    except ValueError:
        out["text"] = {}
    if events is not None:
        out["events"] = events
    return out


def compact_window(w: dict) -> dict:
    return {"window_id": w["window_id"], "window_end": w["window_end"], "timestamp_utc": w["timestamp_utc"],
            "timestamp_est": w["timestamp_est"], "date": w["date"], "latency_ms": w["latency_ms"],
            "fused": {k: w["fused"].get(k) for k in ("status", "score", "risk_level", "risk_name")},
            "rules": [r["id"] for r in w["fused"].get("rules", [])],
            "models": {n: {k: m.get(k) for k in ("status", "label", "risk_level", "score", "cause_label")}
                       for n, m in w["models"].items()},
            "events": w["events"]}


def is_loopback(host: str) -> bool:
    if host in ("localhost", "testclient"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def create_app(engine: CHAPEngine | None = None, auth: Auth | None = None, web_dir: Path = WEB_DIR,
               demo: bool = False) -> FastAPI:
    engine = engine or CHAPEngine()
    auth = auth or Auth()
    app = FastAPI(title="CHAP", version="1.0", description=__doc__)
    app.state.engine, app.state.auth = engine, auth

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = CSP
        response.headers["Permissions-Policy"] = "bluetooth=(self), camera=(), microphone=(), geolocation=()"
        if request.url.path.startswith(("/api/", "/predict")):
            response.headers["Cache-Control"] = "no-store"
        if request.url.scheme == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000"
        return response

    @app.exception_handler(ValueError)
    async def bad_value(request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(KeyError)
    async def not_found(request: Request, exc: KeyError):
        return JSONResponse({"detail": str(exc.args[0]) if exc.args else "not found"}, status_code=404)

    # -------------------------------------------------------------- who is calling
    def principal(request: Request) -> dict:
        if not auth.required:
            return {"role": "supervisor", "participant_id": None, "auth": False}
        header = request.headers.get("authorization", "")
        claims = auth.verify(header[7:] if header.lower().startswith("bearer ") else None)
        if claims is None:
            raise HTTPException(401, "Log in first.", headers={"WWW-Authenticate": "Bearer"})
        return {**claims, "auth": True}

    def supervisor(who: dict = Depends(principal)) -> dict:
        if who["role"] != "supervisor":
            raise HTTPException(403, "Supervisors only.")
        return who

    def allowed(who: dict, pid: str):
        if who["role"] != "supervisor" and who["participant_id"] != pid:
            raise HTTPException(403, "You can only see your own data.")

    def locked(fn, *args, **kwargs):
        with engine.lock:
            return fn(*args, **kwargs)

    # -------------------------------------------------------------- session
    @app.post("/api/login")
    def login(body: LoginBody, request: Request):
        if not auth.required:
            return {"token": None, "role": body.role, "participant_id": body.participant_id, "auth": False}
        client = request.client.host if request.client else "?"
        try:
            return auth.login(body.role, client, body.password, body.participant_id, body.code)
        except PermissionError as exc:
            raise HTTPException(401, str(exc)) from exc

    @app.get("/api/session")
    def session(request: Request):
        who = None
        try:
            who = principal(request)
        except HTTPException:
            pass
        return {"auth_required": auth.required, "demo": demo, "who": who, "risk_names": RISK_NAMES,
                "models": [{"model": a.name, "title": engine.config["models"][a.name]["title"], "version": a.version}
                           for a in engine.adapters],
                "rules": [{"id": r["id"], "title": r["title"]} for r in engine.config["fusion"]["rules"]],
                "window": engine.config["window"]}

    # -------------------------------------------------------------- data in
    @app.post("/api/ingest")
    def ingest(body: IngestBody, who: dict = Depends(principal)):
        allowed(who, body.participant_id)
        result = engine.ingest(body.participant_id, body.samples, mode=body.mode, source=body.source)
        return {**result, "windows": [compact_window(w) for w in result["windows"]]}

    @app.post("/predict")
    def predict(body: IngestBody, who: dict = Depends(principal)):
        """Samples in, the newest combined prediction out: each model in the shared format
        {participant_id, timestamp_utc, timestamp_est, date, model, version, label, score, risk_level,
        top_features, ...} plus the fused CHAP result and any alert events."""
        allowed(who, body.participant_id)
        result = engine.ingest(body.participant_id, body.samples, mode=body.mode, source=body.source)
        latest = result["windows"][-1] if result["windows"] else locked(engine.latest, body.participant_id)
        if latest is None:
            return {"participant_id": body.participant_id, "status": "warming_up", "windows_computed": 0,
                    "accepted": result["accepted"], "rejected": result["rejected"], "errors": result["errors"],
                    "reason": f"A first window closes {engine.config['window']['seconds']} s after the first sample."}
        return {"participant_id": body.participant_id, "status": "ok", "windows_computed": len(result["windows"]),
                "accepted": result["accepted"], "rejected": result["rejected"], "errors": result["errors"],
                "window_end": latest["window_end"], "timestamp_utc": latest["timestamp_utc"],
                "timestamp_est": latest["timestamp_est"], "date": latest["date"],
                "predictions": [latest["models"][m] for m in MODEL_ORDER if m in latest["models"]],
                "fused": latest["fused"], "events": [e for w in result["windows"] for e in w["events"]]}

    # -------------------------------------------------------------- crew
    @app.get("/api/site")
    def site(who: dict = Depends(supervisor)):
        rows = locked(engine.site)
        return {"participants": rows, "counts": {RISK_NAMES[k]: sum(r["risk_level"] == k for r in rows) for k in RISK_NAMES},
                "supervisor_needed": [r["participant_id"] for r in rows if r["supervisor_needed"]]}

    @app.get("/api/participants/{pid}")
    def participant(pid: str, minutes: int = 60, who: dict = Depends(principal)):
        allowed(who, pid)
        detail = locked(engine.participant_detail, pid, max(5, min(minutes, 720)))
        detail["alerts"] = [alert_view(a) for a in detail["alerts"]]
        return detail

    @app.get("/api/participants/{pid}/summary")
    def summary(pid: str, date: str | None = None, who: dict = Depends(principal)):
        allowed(who, pid)
        return locked(engine.summary, pid, date)

    @app.post("/api/participants/{pid}/context")
    def context(pid: str, body: ContextBody, who: dict = Depends(principal)):
        allowed(who, pid)
        return engine.set_context(pid, task=body.task, env=body.env)

    @app.post("/api/participants/{pid}/posture/calibrate")
    def calibrate(pid: str, body: CalibrateBody, who: dict = Depends(principal)):
        allowed(who, pid)
        if body.neutral is None and body.phase is None:
            raise HTTPException(422, "Give phase (neutral / forward) to capture from the stream, or neutral vectors.")
        return engine.calibrate_posture(pid, phase=body.phase, neutral=body.neutral, forward=body.forward)

    # -------------------------------------------------------------- alerts
    @app.get("/api/alerts")
    def alerts(participant_id: str | None = None, status: str | None = None, limit: int = 100,
               who: dict = Depends(principal)):
        if who["role"] != "supervisor":
            participant_id = who["participant_id"]
        statuses = tuple(s for s in (status or "").split(",") if s) or None
        rows = engine.store.alerts(participant_id, statuses, limit=max(1, min(limit, 1000)))
        return {"alerts": [alert_view(a) for a in rows]}

    @app.get("/api/alerts/{alert_id}")
    def alert(alert_id: int, who: dict = Depends(principal)):
        row = engine.store.alert(alert_id)
        if row is None:
            raise HTTPException(404, "No such alert.")
        allowed(who, row["participant_id"])
        return alert_view(row, engine.store.alert_events(alert_id))

    @app.post("/api/alerts/{alert_id}/ack")
    def ack(alert_id: int, body: AckBody, who: dict = Depends(principal)):
        row = engine.store.alert(alert_id)
        if row is None:
            raise HTTPException(404, "No such alert.")
        allowed(who, row["participant_id"])
        by = who["role"] if who["auth"] else body.by
        result = engine.acknowledge(alert_id, body.response, body.felt, body.cause, body.note, by=by)
        return {"alert": alert_view(result["alert"], engine.store.alert_events(alert_id)), "events": result["events"]}

    # -------------------------------------------------------------- check-ins
    @app.post("/api/checkins")
    def checkin(body: CheckinBody, who: dict = Depends(principal)):
        allowed(who, body.participant_id)
        return engine.self_report(body.participant_id, body.answers, body.note)

    @app.get("/api/stats/checkins")
    def checkin_stats(who: dict = Depends(supervisor)):
        """How often workers agreed with the models: self-reports against the prediction at the time,
        and answers to "did you feel this?" after alerts, per track."""
        tracks = {"frustration": "frustration", "fatigue": "fatigue", "cognitive_load": "cognitive_load",
                  "posture_discomfort": "posture"}
        self_reports, after_alerts = {}, {}
        for c in engine.store.checkins(limit=10000):
            answers = c["answers"] or {}
            if c["kind"] == "self_report":
                models = ((c["predictions"] or {}).get("models")) or {}
                for state, answer in answers.items():
                    level = (models.get(tracks.get(state)) or {}).get("risk_level")
                    predicted = "no prediction" if level is None else ("high" if level >= 3 else "not high")
                    cell = self_reports.setdefault(state, {}).setdefault(answer, {})
                    cell[predicted] = cell.get(predicted, 0) + 1
            elif c["kind"] == "alert" and answers.get("felt"):
                cell = after_alerts.setdefault(answers.get("track"), {})
                cell[answers["felt"]] = cell.get(answers["felt"], 0) + 1
        return {"self_reports": self_reports, "after_alerts": after_alerts}

    # -------------------------------------------------------------- system
    @app.get("/api/models")
    def models(who: dict = Depends(principal)):
        return {"models": [a.model_card() for a in engine.adapters], "history": engine.store.models()}

    @app.get("/api/health")
    def health(who: dict = Depends(supervisor)):
        return locked(engine.health)

    # -------------------------------------------------------------- pages
    if web_dir.exists():
        @app.get("/", include_in_schema=False)
        def dashboard():
            return FileResponse(web_dir / "index.html")

        @app.get("/m", include_in_schema=False)
        def mobile_redirect():
            return FileResponse(web_dir / "m" / "index.html")

        app.mount("/m", StaticFiles(directory=web_dir / "m", html=True), name="mobile")
        app.mount("/", StaticFiles(directory=web_dir), name="web")
    return app
