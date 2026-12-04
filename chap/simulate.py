"""Demo data: a simulated crew, plus replay of the real recorded posture sessions.

SIMULATED (labelled "demo" everywhere it appears): five anonymised workers whose raw signals --
chest accelerometer, heartbeats, wrist EDA and skin temperature -- are generated from a scenario
and sent through the real CHAP engine. Nothing downstream knows they are simulated, so every
model, fusion rule, alert and escalation in the demo is the real code path. The scenarios are
written to exercise those paths; they are not physiological ground truth.

    W01 steady        light work, occasional short reaches
    W02 bending       repeated long forward bends (posture alerts)
    W03 fatigue       heart rate climbs and HRV falls after the baseline (fatigue alerts)
    W04 stress        bursts of skin-conductance responses and faster heart (stress, load, break rule)
    W05 hot + tired   fatigue and bending on a hot site (combined fatigue + posture and heat rules)

REPLAY: replay_posture_csv() feeds a real recorded session from the posture team's dataset
(forward-lean angle at ~10 Hz) through the engine as accelerometer readings.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import threading
import time

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
POSTURE_CSV = ROOT / "team_models" / "posture" / "data" / "posture_cleaned.csv"
FORWARD_REF_DEG = 30
REST_MINUTES = 5


def _ramp(m, start, end):
    return 0.0 if m <= start else 1.0 if m >= end else (m - start) / (end - start)


def _bending(r, start, on_s, off_s, angle, rest_angle):
    """Bent `on_s` seconds out of every `on_s + off_s` from minute `start`."""
    return angle if r >= start and ((r - start) * 60) % (on_s + off_s) < on_s else rest_angle


def _episode(r, start, end, period):
    """0 -> 1 -> 0 envelope, repeating every `period` minutes."""
    x = r % period
    return _ramp(x, start, start + 1.5) * (1 - _ramp(x, end, end + 1))


def _skin(m, base=32.9, rise=0.6):
    """Skin temperature settles under a newly worn band over the first few minutes."""
    return base + rise * (1 - math.exp(-m))


# Each scenario maps (m, r) -> signal targets: m = minutes since the band went on, r = minutes since
# the worker's last break ended (a break restarts the strain). Keys: angle (deg forward lean), hr (bpm),
# sd (beat-to-beat SD, ms), scr (skin-conductance responses / min), amp (SCR size, uS), tonic (uS),
# temp (deg C).
def steady(m, r):
    return dict(angle=14 if (m * 60) % 90 < 8 else 6, hr=72, sd=38, scr=1.0, amp=0.1,
                tonic=2.0 + 0.05 * math.sin(m / 5), temp=_skin(m))


def bending(m, r):
    return dict(angle=_bending(r, 2, 75, 35, 56, 7), hr=78, sd=34, scr=1.0, amp=0.1,
                tonic=2.4 + 0.05 * math.sin(m / 4), temp=_skin(m, 32.7))


def fatigue(m, r):
    f = _ramp(r, 6, 11)
    return dict(angle=9, hr=74 + 26 * f, sd=40 - 30 * f, scr=1.0, amp=0.1,
                tonic=1.8 + 0.05 * math.sin(m / 6), temp=_skin(m, 33.0))


def stress(m, r):
    # Stress bursts on a demanding task: frequent skin-conductance responses and a small rise in skin
    # temperature against the recent past (what the Team 3 model learned high frustration looks like),
    # after the hand cools on a slower indoor task (what the cognitive-load model reads as load).
    e = _episode(r, 10, 17, 20)
    cool = _ramp(m, 6, 9)
    return dict(angle=10, hr=74 + 8 * e, sd=36 - 8 * e, scr=1.0 + 4 * e, amp=0.1 * (1 + 0.5 * e),
                tonic=2.2 + 0.05 * math.sin(m / 5), temp=_skin(m) - 0.45 * cool + 0.3 * e)


def hot_tired(m, r):
    f = _ramp(r, 5, 10)
    return dict(angle=_bending(r, 7, 80, 30, 52, 8), hr=76 + 24 * f, sd=38 - 26 * f, scr=1.2, amp=0.1,
                        tonic=2.6 + 0.05 * math.sin(m / 4.5), temp=_skin(m, 33.8, 0.8))


def resting(m, r):
    return dict(angle=4, hr=68, sd=42, scr=0.8, amp=0.08, tonic=2.0, temp=None)


SCENARIOS = {"steady": steady, "bending": bending, "fatigue": fatigue, "stress": stress, "hot_tired": hot_tired}
CREW = {"W01": "steady", "W02": "bending", "W03": "fatigue", "W04": "stress", "W05": "hot_tired"}
HOT_SITE = {"W05": {"air_temp_c": 34.0, "humidity_pct": 55.0}}


class WorkerSim:
    def __init__(self, pid, scenario, start_t, seed=0):
        self.pid, self.profile, self.start_t = pid, SCENARIOS[scenario], start_t
        self.rng = random.Random(seed)
        self.next_beat = start_t + 0.5
        self.scr_onsets = []
        self.t = start_t
        self.rest = None          # (start, end) of the current or last break
        self.strain_from = start_t

    def take_break(self, t, minutes=REST_MINUTES):
        if self.rest is None or t >= self.rest[1]:
            self.rest = (t, t + minutes * 60)
            self.strain_from = self.rest[1]

    def targets(self, t):
        m, r = (t - self.start_t) / 60, max(0.0, (t - self.strain_from) / 60)
        p = self.profile(m, r)
        if self.rest and self.rest[0] <= t < self.rest[1]:
            p = {**p, **{k: v for k, v in resting(m, r).items() if v is not None}}
        return p

    def _eda(self, t, p):
        if self.rng.random() < p["scr"] / 60 * 0.25:
            self.scr_onsets.append((t, p.get("amp", 0.3) * self.rng.uniform(0.3, 1.0)))
        self.scr_onsets = [(o, a) for o, a in self.scr_onsets if t - o < 30]
        phasic = sum(a * (1 - math.exp(-(t - o) / 0.75)) * math.exp(-(t - o) / 4) for o, a in self.scr_onsets)
        return max(0.06, p["tonic"] + phasic + self.rng.gauss(0, 0.005))

    def samples(self, until):
        """Raw samples from self.t to `until` in the shared format."""
        out, rng = [], self.rng
        t = self.t
        while t < until:
            p = self.targets(t)
            for k in range(20):  # accelerometer, 20 Hz
                tk = t + k / 20
                a = math.radians(p["angle"] + 1.5 * math.sin(tk * 1.3) + rng.gauss(0, 1.0))
                out.append({"stream": "acc", "t": round(tk, 3), "ax": math.sin(a) + rng.gauss(0, 0.05),
                            "ay": rng.gauss(0, 0.008), "az": math.cos(a) + rng.gauss(0, 0.008)})
            for k in range(4):  # EDA, 4 Hz
                out.append({"stream": "eda", "t": round(t + k / 4, 3), "eda": round(self._eda(t + k / 4, p), 4)})
            out.append({"stream": "temp", "t": t, "temp": round(p["temp"] + rng.gauss(0, 0.004), 3)})
            while self.next_beat < t + 1:
                rr = max(320.0, 60000 / p["hr"] + rng.gauss(0, p["sd"]))
                self.next_beat += rr / 1000
                out.append({"stream": "rr", "t": round(self.next_beat, 3), "rr_ms": [round(rr, 1)],
                            "hr": round(60000 / rr, 1)})
            t += 1
        self.t = t
        return out


def _calibrate(engine, pid):
    a = math.radians(FORWARD_REF_DEG)
    engine.calibrate_posture(pid, neutral=(0.0, 0.0, 1.0), forward=(math.sin(a), 0.0, math.cos(a)))


# How the simulated workers answer alerts in the generated history: (response, felt, probability).
# The rest go unanswered and escalate; the simulated supervisor answers most of those.
HISTORY_ANSWERS = (("taking_break", "yes", 0.55), ("acknowledged", "a_little", 0.25), ("not_helpful", "no", 0.10))
SUPERVISOR_ANSWERS = 0.8


class CrewSimulator:
    """Feeds the simulated crew into the engine. speed = sensor seconds per real second.
    history_minutes of data are generated at once first, so the dashboard opens with a timeline.
    In that history the simulated people answer alerts too, so it shows a working closed loop;
    alerts raised after it are left for the people using the demo."""

    def __init__(self, engine, speed=1.0, history_minutes=0.0, crew=None, seed=7):
        self.engine, self.speed = engine, speed
        crew = crew or CREW
        now = time.time()
        self.start = now - history_minutes * 60
        self.workers = [WorkerSim(pid, scenario, self.start, seed + i) for i, (pid, scenario) in enumerate(crew.items())]
        self.stop_event = threading.Event()
        self.thread = None
        self.sim_now = self.start
        self.rng = random.Random(seed + 100)
        self.answered: set[tuple] = set()

    def step(self, until):
        for w in self.workers:
            for b in self.engine.store.breaks(w.pid, since_t=w.t - 120):
                w.take_break(b["t"])  # closed loop: a worker who takes a break recovers
            samples = w.samples(until)
            if not samples:
                continue
            if w.pid not in self.engine.sessions:  # open the session, then calibrate like a real start-up
                self.engine.ingest(w.pid, samples[:1], mode="demo", source="simulator")
                _calibrate(self.engine, w.pid)
                samples = samples[1:]
            self.engine.ingest(w.pid, samples, mode="demo", source="simulator")
            if w.pid in HOT_SITE:
                self.engine.set_context(w.pid, env=HOT_SITE[w.pid], t=until)
        self.sim_now = until

    def backfill(self):
        until = time.time()
        t = self.start
        while t < until:
            t = min(until, t + 60)
            self.step(t)
            self.answer_history_alerts()

    def answer_history_alerts(self):
        store = self.engine.store
        for w in self.workers:
            for a in store.alerts(w.pid, ("open", "acknowledged", "escalated")):
                if a["tier"] >= 3 and a["acked_by"] != "supervisor" and (a["id"], "supervisor") not in self.answered:
                    self.answered.add((a["id"], "supervisor"))
                    if self.rng.random() < SUPERVISOR_ANSWERS:
                        self.engine.acknowledge(a["id"], "acknowledged", by="supervisor")
                if (a["id"], "worker") in self.answered:
                    continue
                self.answered.add((a["id"], "worker"))
                roll, total = self.rng.random(), 0.0
                for response, felt, p in HISTORY_ANSWERS:
                    total += p
                    if roll < total:
                        self.engine.acknowledge(a["id"], response, felt=felt)
                        # answered 15-90 s after the alert, not at the instant the history was generated
                        store.update_alert(a["id"], acked_wall=a["created_wall"] + self.rng.uniform(15, 90))
                        break

    def run(self):
        self.backfill()
        wall0, sim0 = time.monotonic(), self.sim_now
        while not self.stop_event.is_set():
            target = sim0 + (time.monotonic() - wall0) * self.speed
            if target - self.sim_now >= 1:
                self.step(math.floor(target))
            self.stop_event.wait(0.25)

    def start_thread(self):
        self.thread = threading.Thread(target=self.run, name="crew-simulator", daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()


def posture_session(participant, condition="without", segment=None, csv=POSTURE_CSV):
    df = pd.read_csv(csv)
    df = df[(df["Participant"] == participant) & (df["Condition"] == condition)]
    if segment is not None:
        df = df[df["Segment"] == segment]
    return df.sort_values(["Segment", "Timestamp"]).reset_index(drop=True)


def replay_posture_csv(engine, pid, participant, condition="without", start_t=None, segment=None):
    """Feed a real recorded posture session through the engine. The angle (Y_Pitch, degrees forward
    lean) becomes a gravity vector in a known frame, so pitch from the calibrated neutral pose equals
    the recorded angle. Heart and wrist streams are absent, so only posture is predicted."""
    session = posture_session(participant, condition, segment)
    if session.empty:
        raise ValueError(f"no recording for participant {participant} ({condition})")
    start_t = start_t if start_t is not None else time.time() - 3600
    t0 = session["Timestamp"].iloc[0]
    offset = 0.0
    samples, last = [], None
    for _, row in session.iterrows():
        ts = row["Timestamp"] - t0 + offset
        if last is not None and ts <= last:
            offset += last - ts + 0.1
            ts = last + 0.1
        last = ts
        a = math.radians(row["Y_Pitch"])
        samples.append({"stream": "acc", "t": start_t + ts, "ax": math.sin(a), "ay": 0.0, "az": math.cos(a)})
    engine.ingest(pid, samples[:1], mode="demo", source="posture-replay")
    _calibrate(engine, pid)
    result = engine.ingest(pid, samples[1:], mode="demo", source="posture-replay")
    return samples, result
