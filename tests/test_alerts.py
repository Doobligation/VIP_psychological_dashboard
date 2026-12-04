"""Unified alerts and the closed loop: streaks, priority, cooldowns, escalation, adaptation."""
from chap.alerts import AlertManager
from chap.config import load_config
from chap.schema import ModelOutput
from chap.store import Store

CONFIG = load_config()
STEP = 10


def outs(**levels):
    o = {}
    for m in ("posture", "fatigue", "frustration", "cognitive_load"):
        level = levels.get(m)
        if level is None:
            o[m] = ModelOutput("W1", m, "v", 0, 0, status="unavailable")
        else:
            o[m] = ModelOutput("W1", m, "v", 0, 0, label="x", score=(0.1, 0.3, 0.6, 0.8)[level - 1], risk_level=level,
                               cause="forward_bending" if m == "posture" else None)
    return o


class Run:
    def __init__(self, config=CONFIG, store=None):
        self.store = store or Store(":memory:")
        self.m = AlertManager(config, self.store)
        self.t = 1_000_000.0

    def step(self, mode="live", rules=(), **levels):
        self.t += STEP
        fused = {"status": "ok", "risk_level": max([v for v in levels.values() if v] or [1]),
                 "rules": [{"id": r} for r in rules]}
        return self.m.update("W1", self.t, outs(**levels), fused, mode)


def kinds(events):
    return [(e["kind"], e["track"]) for e in events]


def test_alert_after_three_consecutive_high_windows():
    r = Run()
    assert r.step(posture=3) == [] and r.step(posture=3) == []
    assert kinds(r.step(posture=3)) == [("alert", "posture")]


def test_moderate_resets_the_count_and_unavailable_does_not():
    r = Run()
    r.step(posture=3), r.step(posture=3), r.step(posture=2)
    assert r.step(posture=3) == [] and r.step(posture=3) == []
    r.step(posture=None)  # sensor dropped for a window: neither counts nor resets
    assert kinds(r.step(posture=3)) == [("alert", "posture")]


def test_posture_and_fatigue_come_before_stress():
    r = Run()
    r.step(frustration=3, posture=3)
    r.step(frustration=3, posture=3)
    assert kinds(r.step(frustration=3, posture=3)) == [("alert", "posture")]
    r.step(frustration=3, posture=3)  # min gap between alerts: 30 s
    r.step(frustration=3, posture=3)
    assert ("alert", "frustration") in kinds(r.step(frustration=3, posture=3))


def test_escalation_to_a_stronger_alert_then_the_supervisor():
    r = Run()
    for _ in range(3):
        events = r.step(fatigue=3)
    alert_id = events[0]["alert_id"]
    tiers = []
    for _ in range(30):
        tiers += [e["tier"] for e in r.step(fatigue=3) if e["kind"] == "escalated"]
    assert tiers == [2, 3]
    kinds_logged = [e["kind"] for e in r.store.alert_events(alert_id)]
    assert kinds_logged == ["raised", "escalated", "supervisor_notified"]
    assert "W1" in r.store.alert_events(alert_id)[-1]["detail"]["supervisor"]


def test_need_help_goes_straight_to_the_supervisor():
    r = Run()
    for _ in range(3):
        events = r.step(frustration=3)
    result = r.m.acknowledge(events[0]["alert_id"], "need_help", by="worker", t=r.t)
    assert result["events"][0]["tier"] == 3 and result["alert"]["tier"] == 3
    assert result["alert"]["status"] == "escalated"


def test_the_supervisors_answer_clears_the_notice_but_the_alert_is_still_followed():
    r = Run()
    for _ in range(3):
        events = r.step(frustration=3)
    alert_id = events[0]["alert_id"]
    r.m.acknowledge(alert_id, "need_help", by="worker", t=r.t)
    after = r.m.acknowledge(alert_id, "acknowledged", by="supervisor", t=r.t)["alert"]
    assert after["status"] == "acknowledged" and after["acked_by"] == "supervisor"
    assert r.store.alerts("W1", ("escalated",)) == []
    r.step(frustration=1), r.step(frustration=1)
    assert kinds(r.step(frustration=1)) == [("resolved", "frustration")]


def test_no_supervisor_escalation_once_a_supervisor_has_answered():
    r = Run()
    for _ in range(3):
        events = r.step(posture=3)
    alert_id = events[0]["alert_id"]
    r.m.acknowledge(alert_id, "acknowledged", by="supervisor", t=r.t)
    for _ in range(40):  # far past both escalation steps
        assert all(e["kind"] != "escalated" for e in r.step(posture=3))
    assert r.store.alert(alert_id)["tier"] == 1 and r.store.alert(alert_id)["status"] == "acknowledged"


def test_resolved_when_risk_drops_and_cooldown_blocks_a_quick_repeat():
    r = Run()
    for _ in range(3):
        events = r.step(posture=3)
    alert_id = events[0]["alert_id"]
    r.step(posture=1), r.step(posture=1)
    assert kinds(r.step(posture=1)) == [("resolved", "posture")]
    assert r.store.alert(alert_id)["outcome"] == "risk_dropped"
    for _ in range(5):
        assert all(e["kind"] != "alert" for e in r.step(posture=3))  # within the 300 s cooldown


def test_personal_thresholds_adapt_to_answers_and_stay_in_bounds():
    r = Run()
    for _ in range(3):
        events = r.step(frustration=3)
    r.m.acknowledge(events[0]["alert_id"], "acknowledged", felt="no", by="worker", t=r.t)
    assert r.m.consecutive_needed("W1", "frustration") == 4
    assert r.store.personal_settings("W1")["frustration"] == 4
    for _ in range(6):
        r.m._adapt("W1", "frustration", "acknowledged", "no")
    assert r.m.consecutive_needed("W1", "frustration") == CONFIG["alerts"]["adaptive_max_consecutive"]
    for _ in range(9):
        r.m._adapt("W1", "frustration", "acknowledged", "yes")
    assert r.m.consecutive_needed("W1", "frustration") == CONFIG["alerts"]["adaptive_min_consecutive"]
    r.m._adapt("W1", "posture", "acknowledged", "no")  # posture timing is safety-critical: never adapted
    assert r.m.consecutive_needed("W1", "posture") == CONFIG["alerts"]["consecutive_windows"]
    assert len(r.store.adaptations("W1")) >= 2


def test_supervisor_answers_do_not_change_the_workers_timing():
    r = Run()
    for _ in range(3):
        events = r.step(frustration=3)
    r.m.acknowledge(events[0]["alert_id"], "acknowledged", felt="no", by="supervisor", t=r.t)
    assert r.m.consecutive_needed("W1", "frustration") == 3


def test_combined_rules_raise_their_own_alerts():
    r = Run()
    for _ in range(2):
        r.step(fatigue=3, posture=3, rules=["fatigue_posture"])
    events = r.step(fatigue=3, posture=3, rules=["fatigue_posture"])
    assert kinds(events) == [("alert", "fatigue_posture")]  # priority 0: before posture itself


def test_batch_alerts_are_recorded_not_delivered_or_followed():
    r = Run()
    for _ in range(3):
        events = r.step(mode="batch", posture=3)
    assert events[0]["status"] == "not_delivered" and not r.m.open


def test_open_alerts_survive_a_restart():
    store = Store(":memory:")
    r = Run(store=store)
    for _ in range(3):
        r.step(posture=3)
    again = AlertManager(CONFIG, store)
    assert [a["track"] for a in again.open.values()] == ["posture"]
