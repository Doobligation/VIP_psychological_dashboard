"""Unified alerts and the closed loop (brief, Part A steps 9-10).

Tracks: the four models plus each fusion interaction rule. For each participant and track:

  * Alert only after N consecutive High-or-worse windows (N = alerts.consecutive_windows, 3 by
    default, personalised below). Low/Moderate resets the count; an unavailable window neither
    counts nor resets; a data gap resets everything.
  * One new alert per window per worker, by priority: posture, fatigue, the combined rules
    (fatigue + posture first), stress, cognitive load. The others keep their count and follow later.
  * Cooldowns: no new alert on a track for cooldown_seconds; an identical message is not repeated
    within repeat_identical_after_seconds; at least min_gap_between_alerts_seconds between alerts.
  * Batch data (late uploads) records the alert as "not_delivered": it would have fired.

Closed loop: every delivered alert stays open and is followed window by window.
  * Still High after escalate_after_seconds -> tier 2 (stronger message), then tier 3 (supervisor
    notified). "I need help" goes straight to tier 3. A supervisor's acknowledgement ("I'm on my
    way") clears the supervisor notice and stops further escalation; the alert is still followed.
  * Below High for resolve_after_windows windows -> resolved, outcome "risk_dropped", with the
    minutes it took. Acknowledgements and check-in answers are stored with the alert.
  * Personal timing: a "No, I wasn't" answer or "Not helpful" adds one window to that worker's N
    for that track; a "Yes" removes one, within adaptive_min/max_consecutive. Every change is logged.
"""
from __future__ import annotations

import time

from .messages import alert_text, supervisor_text

RESPONSES = ("acknowledged", "taking_break", "need_help", "not_helpful", "dismissed")
FELT = ("yes", "a_little", "no")


class AlertManager:
    def __init__(self, config: dict, store):
        self.cfg = config["alerts"]
        self.store = store
        self.priority = {name: m["priority"] for name, m in config["models"].items()}
        self.rules = {r["id"]: r for r in config["fusion"]["rules"]}
        for rule in self.rules.values():
            self.priority[rule["id"]] = rule.get("priority", 3)
        self.streaks: dict[tuple, int] = {}
        self.last_alert: dict[tuple, float] = {}
        self.last_text: dict[tuple, float] = {}
        self.last_any: dict[str, float] = {}
        self.needed: dict[tuple, int] = {}
        self.open: dict[int, dict] = {}
        for row in store.alerts(statuses=("open", "acknowledged", "escalated"), limit=10000):
            self.open[row["id"]] = {"pid": row["participant_id"], "track": row["track"], "created_t": row["created_t"],
                                    "tier": row["tier"], "tier_t": row["created_t"], "low_windows": 0,
                                    "cause": row["cause"], "title": row["title"],
                                    "supervisor_ack": row["acked_by"] == "supervisor"}

    # ------------------------------------------------------------------ settings
    def consecutive_needed(self, pid, track):
        key = (pid, track)
        if key not in self.needed:
            self.needed[key] = self.store.personal_settings(pid).get(track, self.cfg["consecutive_windows"])
        return self.needed[key]

    def streak(self, pid, track):
        return self.streaks.get((pid, track), 0)

    def open_for(self, pid):
        return {aid: a for aid, a in self.open.items() if a["pid"] == pid}

    # ------------------------------------------------------------------ per window
    def update(self, pid, t, outputs, fused, mode, gap=False, window_id=None, lang="en") -> list[dict]:
        if gap:
            for key in [k for k in self.streaks if k[0] == pid]:
                self.streaks[key] = 0
        levels = {name: (o.risk_level if o.ok else None) for name, o in outputs.items()}
        fired = {r["id"] for r in (fused or {}).get("rules", [])}
        tracks = dict(levels)
        for rule_id in self.rules:
            tracks[rule_id] = 3 if rule_id in fired else (1 if fused and fused.get("status") == "ok" else None)
        for track, level in tracks.items():
            if level is not None:
                key = (pid, track)
                self.streaks[key] = self.streaks.get(key, 0) + 1 if level >= 3 else 0

        events = self._follow_open(pid, t, tracks, mode)
        open_tracks = {a["track"] for a in self.open_for(pid).values()}
        ready = [track for track in tracks
                 if self.streak(pid, track) >= self.consecutive_needed(pid, track)
                 and track not in open_tracks
                 and t - self.last_alert.get((pid, track), -1e18) >= self.cfg["cooldown_seconds"]]
        if ready and t - self.last_any.get(pid, -1e18) >= self.cfg["min_gap_between_alerts_seconds"]:
            track = min(ready, key=lambda k: (self.priority[k], k))
            event = self._raise(pid, t, track, outputs, fused, mode, window_id, lang)
            if event:
                events.append(event)
        return events

    def _raise(self, pid, t, track, outputs, fused, mode, window_id, lang):
        output = outputs.get(track)
        cause = output.cause if output is not None else None
        text = alert_text(track, cause, 1, lang)
        self.streaks[(pid, track)] = 0
        if t - self.last_text.get((pid, text["message"]), -1e18) < self.cfg["repeat_identical_after_seconds"]:
            return None
        level = output.risk_level if output is not None else fused.get("risk_level")
        score = output.score if output is not None else fused.get("score")
        status = "not_delivered" if mode == "batch" else "open"
        alert_id = self.store.create_alert(
            participant_id=pid, track=track, window_id=window_id, created_t=t, mode=mode, status=status, tier=1,
            risk_level=level, score_at_alert=score, cause=cause,
            cause_label=output.cause_label if output is not None else None, **text)
        self.store.add_alert_event(alert_id, "raised" if status == "open" else "would_have_alerted", t,
                                   {"streak": self.consecutive_needed(pid, track), "risk_level": level})
        self.last_alert[(pid, track)] = self.last_any[pid] = t
        self.last_text[(pid, text["message"])] = t
        if status == "open":
            self.open[alert_id] = {"pid": pid, "track": track, "created_t": t, "tier": 1, "tier_t": t,
                                   "low_windows": 0, "cause": cause, "title": text["title"]}
        return {"kind": "alert", "alert_id": alert_id, "status": status, "track": track, "tier": 1,
                "risk_level": level, **text}

    def _follow_open(self, pid, t, tracks, mode):
        events = []
        for alert_id, a in list(self.open_for(pid).items()):
            level = tracks.get(a["track"])
            if level is None:
                continue
            if level >= 3:
                a["low_windows"] = 0
                if a["tier"] < 3 and not a.get("supervisor_ack") and t - a["tier_t"] >= self.cfg["escalate_after_seconds"]:
                    events.append(self._escalate(alert_id, a, t, "Risk stayed high after the alert."))
            else:
                a["low_windows"] += 1
                if a["low_windows"] >= self.cfg["resolve_after_windows"]:
                    minutes = (t - a["created_t"]) / 60
                    self.store.update_alert(alert_id, status="resolved", resolved_t=t, outcome="risk_dropped")
                    self.store.add_alert_event(alert_id, "resolved", t, {"minutes_to_drop": round(minutes, 2)})
                    del self.open[alert_id]
                    events.append({"kind": "resolved", "alert_id": alert_id, "track": a["track"],
                                   "minutes_to_drop": round(minutes, 2)})
        return events

    def _escalate(self, alert_id, a, t, reason):
        a["tier"], a["tier_t"] = min(3, a["tier"] + 1), t
        text = alert_text(a["track"], a["cause"], a["tier"])
        self.store.update_alert(alert_id, status="escalated", tier=a["tier"], message=text["message"])
        detail = {"tier": a["tier"], "reason": reason, "message": text["message"]}
        if a["tier"] == 3:
            detail["supervisor"] = supervisor_text(a["pid"], a["title"], (t - a["created_t"]) / 60, reason)
        self.store.add_alert_event(alert_id, "supervisor_notified" if a["tier"] == 3 else "escalated", t, detail)
        return {"kind": "escalated", "alert_id": alert_id, "track": a["track"], **detail}

    # ------------------------------------------------------------------ worker / supervisor actions
    def acknowledge(self, alert_id, response, felt=None, by="worker", t=None):
        row = self.store.alert(alert_id)
        if row is None:
            raise KeyError(f"no alert {alert_id}")
        if response not in RESPONSES:
            raise ValueError(f"response must be one of {RESPONSES}")
        if felt is not None and felt not in FELT:
            raise ValueError(f"felt must be one of {FELT}")
        if by not in ("worker", "supervisor"):
            raise ValueError("by must be worker or supervisor")
        fields = {"response": response, "acked_by": by, "acked_wall": time.time(), "acked_t": t}
        a = self.open.get(alert_id)
        # A worker's answer leaves a supervisor notice standing; the supervisor's own answer clears it.
        if row["status"] == "open" or (by == "supervisor" and row["status"] == "escalated"):
            fields["status"] = "acknowledged"
        if by == "supervisor" and a is not None:
            a["supervisor_ack"] = True
        self.store.update_alert(alert_id, **fields)
        self.store.add_alert_event(alert_id, "acknowledged", t, {"response": response, "felt": felt, "by": by})
        events = []
        if response == "need_help" and a is not None and a["tier"] < 3:
            a["tier"] = 2
            events.append(self._escalate(alert_id, a, t if t is not None else a["tier_t"], "The worker asked for help."))
        if by == "worker":
            self._adapt(row["participant_id"], row["track"], response, felt)
        return {"alert": self.store.alert(alert_id), "events": events}

    def _adapt(self, pid, track, response, felt):
        if track not in self.cfg["adaptive_tracks"]:
            return
        old = self.consecutive_needed(pid, track)
        if felt == "no" or response == "not_helpful":
            new, reason = min(self.cfg["adaptive_max_consecutive"], old + 1), f"worker answered {felt or response}"
        elif felt == "yes":
            new, reason = max(self.cfg["adaptive_min_consecutive"], old - 1), "worker confirmed the alert"
        else:
            return
        if new != old:
            self.needed[(pid, track)] = new
            self.store.set_consecutive(pid, track, new, old, reason)
