"""CHAP's added features on top of the four models (brief, section 5).

* Risk forecast, 10 and 15 minutes ahead: Holt's linear trend smoothing on the composite score's
  per-minute means over the last 15 minutes. Needs 12 minutes with data.
* Break recommender: recommends a break (and how long) when the stress + cognitive-load rule
  fired in the last 5 minutes, fatigue is High now, the forecast reaches High within 10 minutes,
  or the worker has spent more than the load budget (45 min) at Moderate or above since their last
  break. "Taking a break" on an alert records a break and restarts the budget.
* End-of-shift summary: time at each risk level per model and combined, alerts by track and
  outcome, acknowledgement rate and response time, and the closed-loop result -- whether the
  alerted track's score fell in the 5 minutes after each alert compared with the 5 minutes before.
(Personal baselines and adaptive alert timing live in chap.features and chap.alerts.)
"""
from __future__ import annotations

from statistics import median

from .risk import RISK_NAMES, level_from_score
from .schema import EASTERN, clock

MODELS = ("posture", "fatigue", "frustration", "cognitive_load")


def minute_means(points):
    buckets = {}
    for t, score in points:
        if score is not None:
            buckets.setdefault(int(t // 60), []).append(score)
    return [(m * 60, sum(v) / len(v)) for m, v in sorted(buckets.items())]


def holt(series, alpha=0.5, beta=0.3):
    level, trend = series[0], series[1] - series[0]
    for value in series[1:]:
        previous = level
        level = alpha * value + (1 - alpha) * (level + trend)
        trend = beta * (level - previous) + (1 - beta) * trend
    return level, trend


def forecast(timeline, config) -> dict:
    cfg = config["forecast"]
    if not timeline:
        return {"status": "unavailable", "reason": "No windows yet."}
    end = timeline[-1]["t"]
    series = minute_means([(r["t"], r["score"]) for r in timeline if r["t"] >= end - cfg["history_minutes"] * 60])
    if len(series) < cfg["min_points"]:
        return {"status": "warming_up", "reason": f"Needs {cfg['min_points']} minutes of combined risk "
                                                  f"(has {len(series)})."}
    level, trend = holt([s for _, s in series])
    now_level = level_from_score(series[-1][1])
    out = {"status": "ok", "method": "Holt linear trend on per-minute composite risk",
           "trend_per_minute": round(trend, 4), "now": {"score": round(series[-1][1], 4), "risk_level": now_level},
           "horizons": {}}
    for minutes in cfg["horizons_minutes"]:
        score = min(1.0, max(0.0, level + trend * minutes))
        out["horizons"][str(minutes)] = {"score": round(score, 4), "risk_level": level_from_score(score),
                                         "risk_name": RISK_NAMES[level_from_score(score)]}
    out["rising"] = any(h["risk_level"] > now_level for h in out["horizons"].values())
    return out


def break_recommendation(timeline, breaks, fc, config) -> dict:
    cfg = config["breaks"]
    if not timeline:
        return {"recommended": False, "reason": "No data yet."}
    end = timeline[-1]["t"]
    last_break = max((b["t"] for b in breaks if b["t"] is not None and b["t"] <= end), default=None)
    since = [r for r in timeline if last_break is None or r["t"] > last_break]
    step = (timeline[-1]["t"] - timeline[-2]["t"]) if len(timeline) > 1 else 10
    load_minutes = sum(step for r in since if (r["risk_level"] or 0) >= cfg["load_level"]) / 60
    current = timeline[-1]
    reasons = []
    if any("load_stress_break" in r["rules"] for r in timeline if r["t"] >= end - 300):
        reasons.append("High cognitive load and stress together in the last 5 minutes.")
    if (current["models"].get("fatigue", {}).get("risk_level") or 0) >= 3:
        reasons.append("Fatigue is High.")
    if fc.get("status") == "ok" and fc["horizons"].get("10", {}).get("risk_level", 0) >= 3 and \
            (current["risk_level"] or 0) < 3:
        reasons.append("Combined risk is forecast to reach High within 10 minutes.")
    if load_minutes >= cfg["load_budget_minutes"]:
        reasons.append(f"{load_minutes:.0f} minutes at Moderate or above since the last break.")
    level = max(2, current["risk_level"] or 2)
    return {"recommended": bool(reasons), "reasons": reasons,
            "minutes": cfg["rest_minutes_by_level"][str(min(4, level))] if reasons else 0,
            "load_minutes_since_break": round(load_minutes, 1),
            "load_budget_minutes": cfg["load_budget_minutes"],
            "last_break": clock(last_break) if last_break else None}


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def closed_loop(alert, timeline) -> dict | None:
    """Score of the alerted track in the 5 minutes before vs. after the alert."""
    t0, track = alert["created_t"], alert["track"]
    def score(row):
        return row["models"].get(track, {}).get("score") if track in MODELS else row["score"]
    before = _mean(score(r) for r in timeline if t0 - 300 <= r["t"] <= t0)
    after = _mean(score(r) for r in timeline if t0 < r["t"] <= t0 + 300)
    if before is None or after is None:
        return None
    return {"before": round(before, 4), "after": round(after, 4), "change": round(after - before, 4),
            "dropped": after < before - 0.05}


def shift_summary(store, pid, date=None) -> dict:
    """Everything for one worker on one Eastern-time date (default: the latest date with data)."""
    from datetime import datetime, time as dtime, timedelta
    latest = store.latest_window(pid)
    if latest is None:
        return {"participant_id": pid, "status": "no data"}
    date = date or latest["date"]
    day = datetime.combine(datetime.fromisoformat(date).date(), dtime(0), EASTERN)
    start, end = day.timestamp(), (day + timedelta(days=1)).timestamp()
    timeline = store.timeline(pid, start, end)
    if not timeline:
        return {"participant_id": pid, "date": date, "status": "no data"}
    step = min((b["t"] - a["t"] for a, b in zip(timeline, timeline[1:]) if b["t"] > a["t"]), default=10)
    def minutes_by_level(levels):
        out = {name: 0.0 for name in RISK_NAMES.values()}
        for level in levels:
            if level:
                out[RISK_NAMES[level]] += step / 60
        return {k: round(v, 1) for k, v in out.items()}
    alerts = [a for a in store.alerts(pid, since_t=start, limit=5000) if a["created_t"] < end]
    delivered = [a for a in alerts if a["status"] != "not_delivered"]
    acked = [a for a in delivered if a["acked_wall"]]
    loop = [c for c in (closed_loop(a, timeline) for a in delivered) if c]
    peak = max(timeline, key=lambda r: r["score"] or 0)
    return {
        "participant_id": pid, "date": date, "status": "ok",
        "first": clock(timeline[0]["t"]), "last": clock(timeline[-1]["t"]),
        "monitored_minutes": round(len(timeline) * step / 60, 1),
        "combined_minutes_by_level": minutes_by_level(r["risk_level"] for r in timeline),
        "model_minutes_by_level": {m: minutes_by_level(r["models"].get(m, {}).get("risk_level") for r in timeline)
                                   for m in MODELS},
        "peak": {"score": peak["score"], "risk_level": peak["risk_level"], **clock(peak["t"])},
        "alerts": {"total": len(alerts), "delivered": len(delivered),
                   "would_have_alerted": len(alerts) - len(delivered),
                   "by_track": {k: sum(a["track"] == k for a in alerts) for k in sorted({a["track"] for a in alerts})},
                   "escalated_to_supervisor": sum(a["tier"] >= 3 for a in delivered),
                   "acknowledged": len(acked),
                   "ack_rate": round(len(acked) / len(delivered), 3) if delivered else None,
                   "median_ack_seconds": round(median(a["acked_wall"] - a["created_wall"] for a in acked), 1)
                   if acked else None,
                   "responses": {r: sum(a["response"] == r for a in acked) for r in sorted({a["response"] for a in acked})}},
        "closed_loop": {"alerts_measured": len(loop), "risk_dropped": sum(c["dropped"] for c in loop),
                        "mean_change": round(sum(c["change"] for c in loop) / len(loop), 4) if loop else None},
        "breaks": len(store.breaks(pid, start)),
        "checkins": sum(start <= (c["t"] or c["wall"]) < end for c in store.checkins(pid)),
    }
