"""The combined CHAP pipeline (brief, Figure 1):

    samples -> ParticipantSignals (time sync) -> shared features, once per window
            -> four adapters -> fusion -> alerts / closed loop -> store

Windows run on sensor time: 30 s windows every 10 s step, computed once the newest sample is
LATENESS_SECONDS past the window end (so a sample still in flight from another stream is not
missed). Replayed and batch data therefore produce the same windows as live data. A silence longer
than window.max_gap_seconds skips ahead and resets alert streaks; one longer than
SESSION_GAP_SECONDS starts a new session (new baselines and calibration).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import statistics
import threading
import time

from .adapters import default_adapters
from .alerts import AlertManager
from .config import load_config
from .features import ParticipantSignals
from .fusion import fuse
from .insights import break_recommendation, forecast, shift_summary
from .schema import MODES, check_participant, clock, parse_sample
from .store import Store

LATENESS_SECONDS = 2.0
SESSION_GAP_SECONDS = 1800
MAX_SAMPLES_PER_REQUEST = 20000
CONTEXT_KEYS = ("repeated_failures", "delay_pct", "interruptions", "waiting_min", "clarification_requests")


@dataclass
class Session:
    session_id: str
    signals: ParticipantSignals
    mode: str
    model_state: dict = field(default_factory=dict)
    next_end: float | None = None
    windows: int = 0
    last_wall: float = 0.0
    last_result: dict | None = None
    after_gap: bool = False


class CHAPEngine:
    def __init__(self, config: dict | None = None, store: Store | None = None, adapters=None):
        self.config = config or load_config()
        self.store = store or Store()
        self.adapters = adapters if adapters is not None else default_adapters()
        self.alerts = AlertManager(self.config, self.store)
        self.sessions: dict[str, Session] = {}
        self.lock = threading.RLock()
        self.latency_ms = deque(maxlen=1000)
        self.rejected = deque(maxlen=50)
        self.started_wall = time.time()
        for adapter in self.adapters:
            self.store.record_model(adapter.name, adapter.version, adapter.model_card())

    # ------------------------------------------------------------------ ingestion
    def ingest(self, participant_id, samples, mode="live", source="", now=None) -> dict:
        pid = check_participant(participant_id)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not isinstance(samples, list) or len(samples) > MAX_SAMPLES_PER_REQUEST:
            raise ValueError(f"samples must be a list of at most {MAX_SAMPLES_PER_REQUEST}")
        parsed, errors = [], []
        for i, raw in enumerate(samples):
            try:
                parsed.append(parse_sample(raw, now))
            except ValueError as exc:
                errors.append(f"sample {i}: {exc}")
        if errors and not parsed:
            raise ValueError("; ".join(errors[:5]))
        if errors:
            self.rejected.append({"participant_id": pid, "wall": time.time(), "errors": errors[:5]})
        parsed.sort(key=lambda s: s[1])
        with self.lock:
            accepted, results = 0, []
            for stream, t, values in parsed:
                session = self._session(pid, t, mode)
                accepted += session.signals.add(stream, t, values, source)
                if stream in ("acc", "eda", "temp", "rr"):
                    results += self._advance(pid, session, latest=t)
            session = self.sessions.get(pid)
            if session is not None:
                session.last_wall = time.time()
                self.store.touch_participant(pid, session.signals.latest_t, mode, session.signals.sources)
        return {"participant_id": pid, "accepted": accepted, "rejected": len(errors), "errors": errors[:5],
                "windows": results}

    def _session(self, pid, t, mode) -> Session:
        session = self.sessions.get(pid)
        latest = session.signals.latest_t if session else None
        if session is None or (latest is not None and t - latest > SESSION_GAP_SECONDS):
            session = Session(session_id=f"{pid}-{int(t)}", signals=ParticipantSignals(self.config, t), mode=mode)
            self.sessions[pid] = session
        session.mode = mode
        return session

    def _advance(self, pid, session, latest):
        step = self.config["window"]["step_seconds"]
        if session.next_end is None:
            first = session.signals.session_start + self.config["window"]["seconds"]
            session.next_end = math.ceil(first / step) * step
        out = []
        while True:
            if latest - session.next_end > self.config["window"]["max_gap_seconds"]:
                # Silence: skip to the first window that holds the new data; streaks restart there.
                session.next_end = math.ceil(latest / step) * step
                session.after_gap = True
            if latest < session.next_end + LATENESS_SECONDS:
                return out
            out.append(self._window(pid, session, session.next_end, session.after_gap))
            session.after_gap = False
            session.next_end += step

    def _window(self, pid, session, end, gap) -> dict:
        started = time.perf_counter()
        features = session.signals.compute(end)
        outputs = {a.name: a.run(features, session.model_state.setdefault(a.name, {}), pid) for a in self.adapters}
        fused = fuse(outputs, features, self.config)
        latency = (time.perf_counter() - started) * 1000
        self.latency_ms.append(latency)
        window_id = self.store.add_window(pid, session.session_id, features, clock(end), session.mode, latency,
                                          outputs, fused)
        events = self.alerts.update(pid, end, outputs, fused, session.mode, gap, window_id)
        session.windows += 1
        result = {"window_id": window_id, "participant_id": pid, **clock(end), "window_start": features["window_start"],
                  "window_end": end, "mode": session.mode, "latency_ms": round(latency, 2),
                  "models": {name: o.to_dict() for name, o in outputs.items()}, "fused": fused, "events": events,
                  "streaks": {track: self.alerts.streak(pid, track) for track in list(outputs) + list(self.alerts.rules)}}
        session.last_result = result
        return result

    # ------------------------------------------------------------------ participant controls
    def calibrate_posture(self, pid, phase=None, neutral=None, forward=None) -> dict:
        with self.lock:
            session = self.sessions.get(check_participant(pid))
            if session is None:
                raise KeyError("no data from this participant yet")
            if neutral is not None:
                session.signals.set_calibration(neutral, forward)
            else:
                session.signals.start_capture(phase)
            return self.calibration_status(pid)

    def calibration_status(self, pid) -> dict:
        session = self.sessions.get(pid)
        if session is None:
            return {"calibration": "none", "capturing": None, "message": None}
        s = session.signals
        return {"calibration": s.calibration, "capturing": s.capture[0] if s.capture else None,
                "message": s.calibration_message}

    def set_context(self, pid, task=None, env=None, t=None) -> dict:
        """Task observations for the frustration cause rules (valid 5 minutes) and site weather."""
        with self.lock:
            session = self.sessions.get(check_participant(pid))
            if session is None:
                raise KeyError("no data from this participant yet")
            t = t if t is not None else (session.signals.latest_t or time.time())
            if task:
                values = {k: float(task[k]) for k in CONTEXT_KEYS if task.get(k) is not None}
                if any(not math.isfinite(v) or v < 0 for v in values.values()):
                    raise ValueError("task values must be finite and nonnegative")
                session.signals.context = (t, values)
            if env:
                parse_sample({"stream": "env", "t": t, **env})
                session.signals.env = (t, {k: float(env[k]) for k in ("air_temp_c", "humidity_pct") if env.get(k) is not None})
            return {"task": session.signals.context[1] if session.signals.context else None,
                    "env": session.signals.env[1] if session.signals.env else None}

    def acknowledge(self, alert_id, response, felt=None, cause=None, note=None, by="worker") -> dict:
        with self.lock:
            row = self.store.alert(alert_id)
            if row is None:
                raise KeyError(f"no alert {alert_id}")
            session = self.sessions.get(row["participant_id"])
            t = session.signals.latest_t if session else None
            result = self.alerts.acknowledge(alert_id, response, felt, by, t)
            if felt or cause or note:
                self.store.add_checkin(row["participant_id"], "alert", {"felt": felt, "track": row["track"],
                                                                         "response": response},
                                       t=t, alert_id=alert_id, window_id=row["window_id"], cause=cause,
                                       note=(note or "")[:500] or None,
                                       predictions=self._snapshot(row["participant_id"]))
            if response == "taking_break":
                self.store.add_break(row["participant_id"], t, "alert")
            return result

    def self_report(self, pid, answers: dict, note=None) -> dict:
        """'How do you feel?' at any time: yes / a_little / no per state."""
        allowed = {"frustration", "fatigue", "cognitive_load", "posture_discomfort"}
        if not answers or not set(answers) <= allowed or not all(v in ("yes", "a_little", "no") for v in answers.values()):
            raise ValueError(f"answers must map {sorted(allowed)} to yes / a_little / no")
        with self.lock:
            session = self.sessions.get(check_participant(pid))
            t = session.signals.latest_t if session else None
            latest = self.store.latest_window(pid)
            cid = self.store.add_checkin(pid, "self_report", answers, t=t,
                                         window_id=latest["id"] if latest else None,
                                         note=(note or "")[:500] or None, predictions=self._snapshot(pid))
        return {"id": cid, "answers": answers}

    def _snapshot(self, pid):
        session = self.sessions.get(pid)
        if not session or not session.last_result:
            return None
        r = session.last_result
        return {"window_id": r["window_id"], "fused": r["fused"].get("risk_level"),
                "models": {n: {"label": m["label"], "risk_level": m["risk_level"], "status": m["status"]}
                           for n, m in r["models"].items()}}

    # ------------------------------------------------------------------ reads
    def latest(self, pid) -> dict | None:
        session = self.sessions.get(pid)
        if session and session.last_result:
            return session.last_result
        window = self.store.latest_window(pid)
        if window is None:
            return None
        return {"window_id": window["id"], "participant_id": pid, **clock(window["t_end"]),
                "window_end": window["t_end"], "mode": window["mode"],
                "models": {r["model"]: r for r in self.store.window_outputs(window["id"])},
                "fused": self.store.fused_for(window["id"]), "events": []}

    def participant_detail(self, pid, minutes=60) -> dict:
        latest = self.latest(pid)
        if latest is None:
            raise KeyError(f"no data for {pid}")
        timeline = self.store.timeline(pid, latest["window_end"] - minutes * 60)
        fc = forecast(timeline, self.config)
        session = self.sessions.get(pid)
        return {"participant_id": pid, "latest": latest, "timeline": timeline, "forecast": fc,
                "break": break_recommendation(timeline, self.store.breaks(pid), fc, self.config),
                "alerts": self.store.alerts(pid, limit=50),
                "streaks": {t: {"count": self.alerts.streak(pid, t), "needed": self.alerts.consecutive_needed(pid, t)}
                            for t in [a.name for a in self.adapters] + list(self.alerts.rules)},
                "calibration": self.calibration_status(pid),
                "sensors": self.sensor_status(pid),
                "context": {"task": session.signals.context[1] if session and session.signals.context else None,
                            "env": session.signals.env[1] if session and session.signals.env else None}}

    def summary(self, pid, date=None) -> dict:
        return shift_summary(self.store, pid, date)

    def site(self) -> list[dict]:
        rows = []
        for p in self.store.participants():
            latest = self.latest(p["id"])
            if latest is None:
                continue
            fused = latest.get("fused") or {}
            rows.append({"participant_id": p["id"], "mode": p["mode"], **clock(latest["window_end"]),
                         "risk_level": fused.get("risk_level"), "score": fused.get("score"),
                         "rules": [r["id"] if isinstance(r, dict) else r for r in fused.get("rules") or []],
                         "models": {n: {"risk_level": m.get("risk_level"), "status": m.get("status"),
                                        "cause_label": m.get("cause_label")} for n, m in latest["models"].items()},
                         "open_alerts": len(self.store.alerts(p["id"], ("open", "acknowledged", "escalated"))),
                         "supervisor_needed": any(a["tier"] >= 3 for a in self.store.alerts(p["id"], ("escalated",))),
                         "sensors": self.sensor_status(p["id"])})
        return sorted(rows, key=lambda r: (-(r["risk_level"] or 0), -(r["score"] or 0), r["participant_id"]))

    def sensor_status(self, pid) -> dict:
        session = self.sessions.get(pid)
        if session is None:
            return {}
        stale = self.config["signal_quality"]["stale_after_seconds"]
        latest = session.signals.latest_t or 0
        live = session.mode == "live"
        out = {}
        for stream, t in session.signals.last_t.items():
            behind = latest - t
            wall_age = time.time() - session.last_wall
            out[stream] = {"last": clock(t)["timestamp_utc"], "seconds_behind_newest": round(behind, 1),
                           "source": session.signals.sources.get(stream),
                           "state": "not updating" if (behind > stale or (live and wall_age > stale)) else "ok"}
        return out

    def health(self) -> dict:
        lat = list(self.latency_ms)
        step_ms = self.config["window"]["step_seconds"] * 1000
        return {
            "status": "ok", "uptime_s": round(time.time() - self.started_wall),
            "models": [{"model": a.name, "version": a.version} for a in self.adapters],
            "latency_ms": {"windows": len(lat), "median": round(statistics.median(lat), 2) if lat else None,
                           "p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2) if lat else None,
                           "max": round(max(lat), 2) if lat else None, "budget_ms": step_ms,
                           "within_budget": (max(lat) < step_ms) if lat else None},
            "participants": {pid: {"mode": s.mode, "windows": s.windows, "sensors": self.sensor_status(pid),
                                   "last_seen_s": round(time.time() - s.last_wall, 1)} for pid, s in self.sessions.items()},
            # the file name only: the full path would show the server's folders (and user name) to clients
            "store": {"path": Path(self.store.path).name, **self.store.counts()},
            "recent_rejections": list(self.rejected)[-5:],
        }
