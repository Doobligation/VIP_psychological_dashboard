"""SQLite store (brief, Part A step 11): windows, model outputs, combined risk, alerts and their
full lifecycle, check-ins, personal alert settings and model versions. One file, WAL mode.

Times: `t` columns are sensor (event) time in Unix seconds; `wall` columns are server clock time.
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS participants (
  id TEXT PRIMARY KEY, created_wall REAL, last_wall REAL, last_t REAL, mode TEXT, sources TEXT);
CREATE TABLE IF NOT EXISTS windows (
  id INTEGER PRIMARY KEY, participant_id TEXT NOT NULL, session_id TEXT, t_start REAL, t_end REAL NOT NULL,
  timestamp_utc TEXT, timestamp_est TEXT, date TEXT, mode TEXT, latency_ms REAL, features TEXT);
CREATE INDEX IF NOT EXISTS windows_participant_time ON windows(participant_id, t_end);
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY, window_id INTEGER NOT NULL REFERENCES windows(id), participant_id TEXT NOT NULL,
  t_end REAL NOT NULL, model TEXT NOT NULL, version TEXT, status TEXT, label TEXT, score REAL,
  risk_level INTEGER, cause TEXT, cause_label TEXT, reason TEXT, top_features TEXT, details TEXT);
CREATE INDEX IF NOT EXISTS predictions_participant_model_time ON predictions(participant_id, model, t_end);
CREATE TABLE IF NOT EXISTS fused (
  window_id INTEGER PRIMARY KEY REFERENCES windows(id), participant_id TEXT NOT NULL, t_end REAL NOT NULL,
  score REAL, risk_level INTEGER, rules TEXT, contributions TEXT, available TEXT);
CREATE INDEX IF NOT EXISTS fused_participant_time ON fused(participant_id, t_end);
CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY, participant_id TEXT NOT NULL, track TEXT NOT NULL, window_id INTEGER,
  created_t REAL, created_wall REAL, mode TEXT, status TEXT, tier INTEGER, risk_level INTEGER,
  score_at_alert REAL, cause TEXT, cause_label TEXT, title TEXT, message TEXT, action TEXT, goal TEXT,
  acked_wall REAL, acked_t REAL, response TEXT, acked_by TEXT, resolved_t REAL, outcome TEXT);
CREATE INDEX IF NOT EXISTS alerts_participant_status ON alerts(participant_id, status);
CREATE TABLE IF NOT EXISTS alert_events (
  id INTEGER PRIMARY KEY, alert_id INTEGER NOT NULL REFERENCES alerts(id), t REAL, wall REAL, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS checkins (
  id INTEGER PRIMARY KEY, participant_id TEXT NOT NULL, wall REAL, t REAL, kind TEXT, alert_id INTEGER,
  window_id INTEGER, answers TEXT, cause TEXT, note TEXT, predictions TEXT);
CREATE TABLE IF NOT EXISTS personal_settings (
  participant_id TEXT, track TEXT, consecutive_needed INTEGER, updated_wall REAL,
  PRIMARY KEY (participant_id, track));
CREATE TABLE IF NOT EXISTS adaptations (
  id INTEGER PRIMARY KEY, participant_id TEXT, track TEXT, wall REAL, old INTEGER, new INTEGER, reason TEXT);
CREATE TABLE IF NOT EXISTS breaks (id INTEGER PRIMARY KEY, participant_id TEXT, t REAL, wall REAL, source TEXT);
CREATE TABLE IF NOT EXISTS model_versions (
  model TEXT, version TEXT, first_loaded_wall REAL, card TEXT, PRIMARY KEY (model, version));
"""
OPEN_STATUSES = ("open", "acknowledged", "escalated")


def _json(value):
    return None if value is None else json.dumps(value, separators=(",", ":"), default=float)


def _load(value):
    return None if value is None else json.loads(value)


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            if self.path != ":memory:":
                self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript(SCHEMA)

    def _exec(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args)

    def _rows(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    # ------------------------------------------------------------------ writes
    def touch_participant(self, pid, t, mode, sources):
        now = time.time()
        self._exec("""INSERT INTO participants (id, created_wall, last_wall, last_t, mode, sources) VALUES (?,?,?,?,?,?)
                      ON CONFLICT(id) DO UPDATE SET last_wall=excluded.last_wall, last_t=excluded.last_t,
                      mode=excluded.mode, sources=excluded.sources""", (pid, now, now, t, mode, _json(sources)))

    def add_window(self, pid, session_id, features, clock, mode, latency_ms, outputs, fused) -> int:
        compact = {k: v for k, v in features.items() if k not in ("posture.subwindows",) and not k.startswith("_")}
        with self.lock:
            self.db.execute("BEGIN")
            try:
                cur = self.db.execute(
                    """INSERT INTO windows (participant_id, session_id, t_start, t_end, timestamp_utc, timestamp_est,
                       date, mode, latency_ms, features) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (pid, session_id, features["window_start"], features["window_end"], clock["timestamp_utc"],
                     clock["timestamp_est"], clock["date"], mode, latency_ms, _json(compact)))
                wid = cur.lastrowid
                self.db.executemany(
                    """INSERT INTO predictions (window_id, participant_id, t_end, model, version, status, label, score,
                       risk_level, cause, cause_label, reason, top_features, details) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [(wid, pid, o.window_end, o.model, o.version, o.status, o.label, o.score, o.risk_level, o.cause,
                      o.cause_label, o.reason, _json(o.top_features), _json(o.details)) for o in outputs.values()])
                self.db.execute(
                    """INSERT INTO fused (window_id, participant_id, t_end, score, risk_level, rules, contributions,
                       available) VALUES (?,?,?,?,?,?,?,?)""",
                    (wid, pid, features["window_end"], fused.get("score"), fused.get("risk_level"),
                     _json(fused.get("rules")), _json(fused.get("contributions")), _json(fused.get("available"))))
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise
        return wid

    def create_alert(self, **fields) -> int:
        fields.setdefault("created_wall", time.time())
        cols = ", ".join(fields)
        cur = self._exec(f"INSERT INTO alerts ({cols}) VALUES ({', '.join('?' * len(fields))})", tuple(fields.values()))
        return cur.lastrowid

    def update_alert(self, alert_id, **fields):
        sets = ", ".join(f"{k}=?" for k in fields)
        self._exec(f"UPDATE alerts SET {sets} WHERE id=?", (*fields.values(), alert_id))

    def add_alert_event(self, alert_id, kind, t=None, detail=None):
        self._exec("INSERT INTO alert_events (alert_id, t, wall, kind, detail) VALUES (?,?,?,?,?)",
                   (alert_id, t, time.time(), kind, _json(detail)))

    def add_checkin(self, pid, kind, answers, t=None, alert_id=None, window_id=None, cause=None, note=None,
                    predictions=None) -> int:
        cur = self._exec("""INSERT INTO checkins (participant_id, wall, t, kind, alert_id, window_id, answers, cause,
                            note, predictions) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                         (pid, time.time(), t, kind, alert_id, window_id, _json(answers), cause, note, _json(predictions)))
        return cur.lastrowid

    def set_consecutive(self, pid, track, value, old, reason):
        self._exec("""INSERT INTO personal_settings VALUES (?,?,?,?) ON CONFLICT(participant_id, track)
                      DO UPDATE SET consecutive_needed=excluded.consecutive_needed, updated_wall=excluded.updated_wall""",
                   (pid, track, value, time.time()))
        self._exec("INSERT INTO adaptations (participant_id, track, wall, old, new, reason) VALUES (?,?,?,?,?,?)",
                   (pid, track, time.time(), old, value, reason))

    def add_break(self, pid, t, source):
        self._exec("INSERT INTO breaks (participant_id, t, wall, source) VALUES (?,?,?,?)", (pid, t, time.time(), source))

    def record_model(self, model, version, card):
        self._exec("INSERT OR IGNORE INTO model_versions VALUES (?,?,?,?)", (model, version, time.time(), _json(card)))

    # ------------------------------------------------------------------ reads
    def participants(self):
        return self._rows("SELECT * FROM participants ORDER BY id")

    def personal_settings(self, pid):
        return {r["track"]: r["consecutive_needed"] for r in
                self._rows("SELECT track, consecutive_needed FROM personal_settings WHERE participant_id=?", (pid,))}

    def alert(self, alert_id):
        rows = self._rows("SELECT * FROM alerts WHERE id=?", (alert_id,))
        return rows[0] if rows else None

    def alerts(self, pid=None, statuses=None, since_t=None, limit=200):
        sql, args = "SELECT * FROM alerts WHERE 1=1", []
        if pid:
            sql += " AND participant_id=?"
            args.append(pid)
        if statuses:
            sql += f" AND status IN ({','.join('?' * len(statuses))})"
            args += list(statuses)
        if since_t is not None:
            sql += " AND created_t>=?"
            args.append(since_t)
        return self._rows(sql + " ORDER BY created_t DESC, id DESC LIMIT ?", (*args, limit))

    def alert_events(self, alert_id):
        rows = self._rows("SELECT * FROM alert_events WHERE alert_id=? ORDER BY id", (alert_id,))
        for r in rows:
            r["detail"] = _load(r["detail"])
        return rows

    def latest_window(self, pid):
        rows = self._rows("SELECT * FROM windows WHERE participant_id=? ORDER BY t_end DESC LIMIT 1", (pid,))
        return rows[0] if rows else None

    def window_outputs(self, window_id):
        rows = self._rows("SELECT * FROM predictions WHERE window_id=?", (window_id,))
        for r in rows:
            r["top_features"], r["details"] = _load(r["top_features"]), _load(r["details"])
        return rows

    def fused_for(self, window_id):
        rows = self._rows("SELECT * FROM fused WHERE window_id=?", (window_id,))
        if not rows:
            return None
        r = rows[0]
        for k in ("rules", "contributions", "available"):
            r[k] = _load(r[k])
        return r

    def timeline(self, pid, since_t=None, until_t=None):
        """One row per window: composite plus each model's score / level / status."""
        args = [pid, since_t if since_t is not None else -1e18, until_t if until_t is not None else 1e18]
        fused = self._rows("""SELECT w.id, w.t_end, w.mode, f.score, f.risk_level, f.rules FROM windows w
                              LEFT JOIN fused f ON f.window_id = w.id
                              WHERE w.participant_id=? AND w.t_end>=? AND w.t_end<=? ORDER BY w.t_end""", args)
        preds = self._rows("""SELECT window_id, model, status, score, risk_level, cause FROM predictions
                              WHERE participant_id=? AND t_end>=? AND t_end<=?""", args)
        by_window = {}
        for p in preds:
            by_window.setdefault(p["window_id"], {})[p["model"]] = {
                "status": p["status"], "score": p["score"], "risk_level": p["risk_level"], "cause": p["cause"]}
        return [{"window_id": r["id"], "t": r["t_end"], "mode": r["mode"], "score": r["score"],
                 "risk_level": r["risk_level"], "rules": [x["id"] for x in (_load(r["rules"]) or [])],
                 "models": by_window.get(r["id"], {})} for r in fused]

    def checkins(self, pid=None, limit=500):
        sql, args = "SELECT * FROM checkins", []
        if pid:
            sql, args = sql + " WHERE participant_id=?", [pid]
        rows = self._rows(sql + " ORDER BY wall DESC LIMIT ?", (*args, limit))
        for r in rows:
            r["answers"], r["predictions"] = _load(r["answers"]), _load(r["predictions"])
        return rows

    def breaks(self, pid, since_t=None):
        return self._rows("SELECT * FROM breaks WHERE participant_id=? AND t>=? ORDER BY t",
                          (pid, since_t if since_t is not None else -1e18))

    def adaptations(self, pid=None):
        if pid:
            return self._rows("SELECT * FROM adaptations WHERE participant_id=? ORDER BY wall", (pid,))
        return self._rows("SELECT * FROM adaptations ORDER BY wall")

    def models(self):
        return self._rows("SELECT model, version, first_loaded_wall FROM model_versions ORDER BY model, first_loaded_wall")

    def counts(self):
        return {t: self._rows(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"]
                for t in ("windows", "predictions", "alerts", "checkins")}
