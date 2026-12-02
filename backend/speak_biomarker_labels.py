"""
speak_biomarker_labels.py

Polls the live biomarker endpoint served by `avro_stream_poller_with_ml.py`
(from the VIP_psychological_dashboard project) and reads new Frustration /
Mental Demand label updates aloud using offline text-to-speech (pyttsx3).

NOTE: Frustration comes from the rules in frustration_rules.py, computed on the Empatica
wristband feed only (percent change from a personal baseline). Those predictions have no
confidence (None, which the coach accepts) and carry a "cause" that selects the wording.

WHY pyttsx3:
- Runs fully offline, no API key or network call needed per utterance
- Works on Windows (SAPI5), macOS (NSSpeechSynthesizer), and Linux (espeak)
- Well suited to a continuously-running local monitoring loop like this one,
  where you don't want cloud latency, cost, or a dependency on internet
  access just to announce a label change

SETUP
-----
1. Make sure the live poller from the project is already running in another
   terminal, as described in the project's README:

       python avro_stream_poller_with_ml.py

   This exposes live predictions at http://127.0.0.1:7000/latest

2. Install dependencies for this script:

       pip install pyttsx3 requests

   On Linux, pyttsx3 also needs espeak installed at the OS level, e.g.:

       sudo apt-get install espeak

3. Run this script in a separate terminal:

       python speak_biomarker_labels.py

USAGE NOTES
-----------
- This script only SPEAKS. It does not modify the dashboard or the poller.
- The /latest JSON structure is confirmed from the actual project source
  (avro_stream_poller_with_ml.py + biomarker_runtime.py) -- see
  extract_labels() below for the exact fields used.
- The script only announces a label out loud when it CHANGES (or the first
  time it's seen), so it doesn't repeat "Frustration: High" every 5 seconds
  if nothing has changed.
- Frustration needs 2 minute-level samples and Mental Demand needs 1 before
  either model is "ready". Until then this script announces "Pending" once,
  then announces the real label once it resolves.

VOICE COACH MODE (frustration + fatigue assignment, Team 3)
-----------------------------------------------------------
Everything above still works exactly as before. Adding --coach switches from
announcing labels to giving the worker short spoken FRUSTRATION feedback:

    Frustration Low / Medium      -> never spoken (Medium shows on the dashboard)
    3 High predictions in a row   -> "You seem frustrated. Pause for a moment..."
    still High, 3 more in a row   -> short break after N minutes
    still High, 3 more in a row   -> required break (and every 3 Highs after that)
    any Low or Medium prediction  -> resets the High count to zero
    Heat strain            -> warm skin + fast pulse: shade and water
    Racing heart           -> pulse above limit for 2 min: slow down, watch footing
    Focus-heavy work       -> 3 High mental-demand predictions in a row, frustration Low
    Recovery               -> 5 Low-frustration minutes after feedback: positive feedback
    Hydration              -> every 60 min on shift

One prediction = one new minute-level sample from the poller. Stress is not
predicted here (excluded from the assignment).

Design rules: one message at a time (highest priority wins), per-alert
cooldowns, low-confidence predictions ignored (frustration macro-F1 ~0.61,
mental demand ~0.52), calm voice for check-ins and firm voice for safety
alerts (macOS `say`, else the pyttsx3 engine above), English or Spanish.
Every coach alert is logged to voice_alert_log.csv next to this file.

       python speak_biomarker_labels.py --coach                          # live data
       python speak_biomarker_labels.py --simulate                       # 40-min shift demo, no wristband
       python speak_biomarker_labels.py --simulate --worker-name Carlos
       python speak_biomarker_labels.py --simulate --lang es
       python speak_biomarker_labels.py --simulate --dry-run             # print only, no audio

Messages live in COACH_MESSAGES and thresholds in COACH_CONFIG.

SECURITY NOTE
-------------
avro_stream_poller_with_ml.py (as provided) contains hardcoded AWS
credentials. Those should be rotated immediately and moved to environment
variables -- they should never live in source code, especially in a public
repo. This script does not need or use any AWS credentials; it only talks
to your local http://127.0.0.1:7000/latest endpoint.
"""

import argparse
import sys
import time
from typing import Optional

# Added for voice coach mode
import asyncio
import csv
import os
import platform
import random
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import requests

from notify_policy import ConsecutiveHighRule
from speech_lock import speaking

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None  # optional; browser feedback does not require a local TTS engine

DEFAULT_ENDPOINT = "http://127.0.0.1:7000/latest"
POLL_INTERVAL_SECONDS = 5  # matches the dashboard's own auto-refresh cadence


def build_tts_engine(rate: int = 175, volume: float = 1.0) -> "pyttsx3.Engine":
    """Create and configure a pyttsx3 TTS engine instance."""
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.setProperty("volume", volume)
    return engine


def speak(engine: "pyttsx3.Engine", text: str) -> None:
    """Speak text aloud and wait until finished before returning."""
    coach_speak(text, "calm", "en", False, {})  # same voice as the coaches


def fetch_latest(endpoint: str) -> Optional[dict]:
    """Fetch the latest JSON payload from the live poller endpoint."""
    try:
        resp = requests.get(endpoint, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        print(f"[warning] could not reach {endpoint}: {exc}", file=sys.stderr)
        return None
    except ValueError:
        print("[warning] response was not valid JSON", file=sys.stderr)
        return None


def extract_labels(payload: dict) -> dict:
    """
    Pull out frustration / mental demand label + confidence from the raw
    /latest JSON payload produced by avro_stream_poller_with_ml.py.

    Confirmed exact shape (from biomarker_runtime.py's
    LiveBiomarkerPredictor.update()):

        payload["predictions"] = {
            "session_minute_index": int,
            "history_size": int,
            "model_notes": [...],
            "frustration": {
                "label": str or None,
                "confidence": float or None,
                "ready": bool,
                "reason": str or None,
            },
            "mental_demand": {
                "label": str or None,
                "confidence": float or None,
                "ready": bool,
                "reason": str or None,
            },
        }

    "ready" is False when there isn't yet enough history for that model
    (frustration needs 2 minute-level samples, mental_demand needs 1). When
    not ready, we surface the label as "Pending" (matching the dashboard's
    own terminology from the README) along with the reason.
    """
    predictions = payload.get("predictions")
    if not isinstance(predictions, dict):
        # e.g. still "waiting for first sample" / "waiting for biomarker files"
        return {
            "frustration_label": None,
            "frustration_confidence": None,
            "mental_demand_label": None,
            "mental_demand_confidence": None,
        }

    def _read(block_name):
        block = predictions.get(block_name) or {}
        if block.get("ready"):
            return block.get("label"), block.get("confidence")
        # Not ready yet -- surface as "Pending" so the change gets announced,
        # then a later real label will differ from "Pending" and get spoken.
        return "Pending", None

    frustration_label, frustration_conf = _read("frustration")
    mental_demand_label, mental_demand_conf = _read("mental_demand")

    return {
        "frustration_label": frustration_label,
        "frustration_confidence": frustration_conf,
        "mental_demand_label": mental_demand_label,
        "mental_demand_confidence": mental_demand_conf,
    }


def format_utterance(kind: str, label, confidence) -> str:
    if label is None:
        return ""
    if confidence is not None:
        try:
            pct = round(float(confidence) * 100)
            return f"{kind} is now {label}, {pct} percent confidence."
        except (TypeError, ValueError):
            pass
    return f"{kind} is now {label}."


def run_loop(endpoint: str, interval: int, debug: bool) -> None:
    engine = build_tts_engine()
    last_frustration = None
    last_mental_demand = None

    print(f"Polling {endpoint} every {interval}s. Press Ctrl+C to stop.")

    while True:
        payload = fetch_latest(endpoint)
        if payload is not None:
            if debug:
                print(f"[debug] raw payload: {payload}")

            labels = extract_labels(payload)

            f_label = labels["frustration_label"]
            f_conf = labels["frustration_confidence"]
            m_label = labels["mental_demand_label"]
            m_conf = labels["mental_demand_confidence"]

            if f_label is not None and f_label != last_frustration:
                utterance = format_utterance("Frustration", f_label, f_conf)
                if utterance:
                    speak(engine, utterance)
                last_frustration = f_label

            if m_label is not None and m_label != last_mental_demand:
                utterance = format_utterance("Mental demand", m_label, m_conf)
                if utterance:
                    speak(engine, utterance)
                last_mental_demand = m_label

            if (
                f_label is None
                and m_label is None
                and payload.get("note")
                not in (
                    "waiting for first sample",
                    "waiting for biomarker files",
                )
            ):
                print(
                    f"[info] no predictions yet -- poller note: {payload.get('note')!r}",
                    file=sys.stderr,
                )

        time.sleep(interval)


# ==========================================================================
# VOICE COACH MODE (added)
# Everything below this line until main() is new. The functions above are
# the instructor's original code and are reused as-is (fetch_latest,
# build_tts_engine, speak).
# ==========================================================================

LEVEL = {"low": 0, "medium": 1, "high": 2}

COACH_CONFIG = {
    "min_confidence": 0.55,  # ignore model labels below this confidence
    "recovery_calm_minutes": 5,  # Low-frustration minutes needed for "nice work" feedback
    "heat_skin_temp_c": 35.0,  # wrist skin temp (not core temp). Heuristic, tune per site
    "heat_pulse_bpm": 110,
    "high_pulse_bpm": 120,
    "high_pulse_minutes": 2,
    "hydration_every_min": 60,
    "cooldown_min": {  # minimum minutes between repeats of the same alert
        "heat": 15,
        "heart": 10,
        "focus": 20,
        "checkin": 30,
        "hydration": 60,
    },
}

# The FIRST phrasing in each list is the default (the assignment's exact
# wording where one was given). --vary picks randomly from the list.
# {name} becomes ", Carlos" (or nothing); {minutes} becomes the duration.
COACH_MESSAGES = {
    "en": {
        # Frustration High feedback: 1st time after 3 High predictions in a row ("checkin"),
        # 2nd time if High continues ("microbreak"), 3rd+ time ("required_break").
        "checkin": [
            "You seem frustrated{name}. Pause for a moment, take three slow breaths, and grab some water.",
            "Quick check-in{name}. Frustration is running high. Step back for a moment and reset.",
            "Hey{name}, this seems to be getting to you. Take a breath before the next step.",
        ],
        "microbreak": [
            "Frustration has stayed high for {minutes} minutes{name}. Finish your current step safely, then step back for two minutes.",
            "Still frustrated after {minutes} minutes{name}. When it's safe, set your tools down and take a short breather.",
        ],
        "required_break": [
            "Frustration has been high for {minutes} minutes{name}. Stop at a safe point and take a ten minute break.",
            "{minutes} minutes of high frustration{name}. Please secure your work, let your lead know, and take a real break now.",
        ],
        "heat": [
            "Heat alert{name}. Your skin temperature and heart rate are both up. Move to shade and drink water.",
            "Signs of heat strain{name}. Get out of the sun, loosen your gear, and hydrate before you continue.",
        ],
        "heart": [
            "Your heart rate is high{name}. Slow down, check your footing, and stay clear of moving equipment.",
            "Heart rate is elevated{name}. Ease off for a minute and keep three points of contact if you're on a ladder.",
        ],
        "focus": [
            "This task is demanding{name}. Double-check your harness, tie-off, and signals before the next critical step.",
            "High focus work detected{name}. Slow is smooth. Confirm with your spotter before the next lift.",
        ],
        "recovery": [
            "Nice work{name}. Your readings are back to normal. Keep pacing yourself.",
            "You're back in the green{name}. Good job taking that break.",
        ],
        "hydration": [
            "Hourly reminder{name}. Drink a cup of water, even if you're not thirsty.",
        ],
    },
    "es": {
        "checkin": [
            "Pareces frustrado{name}. Haz una pausa, respira hondo tres veces y toma agua.",
        ],
        "microbreak": [
            "La frustración sigue alta desde hace {minutes} minutos{name}. Termina este paso con cuidado y descansa dos minutos.",
        ],
        "required_break": [
            "Llevas {minutes} minutos con frustración alta{name}. Detente en un punto seguro y descansa diez minutos.",
        ],
        "heat": [
            "Alerta de calor{name}. Tu temperatura y tu ritmo cardíaco están altos. Ve a la sombra y toma agua.",
        ],
        "heart": [
            "Tu ritmo cardíaco está alto{name}. Baja el ritmo, cuida tu paso y aléjate de la maquinaria.",
        ],
        "focus": [
            "Esta tarea exige mucha concentración{name}. Revisa tu arnés y tus señales antes del siguiente paso.",
        ],
        "recovery": [
            "Buen trabajo{name}. Tus lecturas volvieron a la normalidad.",
        ],
        "hydration": [
            "Recordatorio{name}. Toma un vaso de agua, aunque no tengas sed.",
        ],
    },
}

# Frustration High-risk feedback (spoken only after 3 consecutive High predictions).
FRUSTRATION_ALERTS = {"checkin", "microbreak", "required_break"}
FRUSTRATION_TIERS = {1: "checkin", 2: "microbreak"}  # 3rd+ time in one High run -> required_break

# Cause-specific wording for frustration feedback. The cause comes from
# backend/frustration_rules.py (rules on the Empatica feed). When the cause is missing or
# has no entry here, the generic COACH_MESSAGES wording is used. {name} and {minutes}
# are filled in the same way as in COACH_MESSAGES.
# TEAM-DECISION: Spanish cause messages are not written yet; "es" falls back to generic.
CAUSE_MESSAGES = {
    "en": {
        "rework": {
            "checkin": ["Redoing work is frustrating{name}. How are you doing? Take a breath before the next attempt."],
            "microbreak": ["{minutes} minutes of repeated rework{name}. Take a two minute break, then look at the task with fresh eyes."],
            "required_break": ["{minutes} minutes of rework and rising frustration{name}. Please take a required break and ask your supervisor to review the task."],
        },
        "schedule_pressure": {
            "checkin": ["The schedule is tight today{name}. How are you holding up? Stay steady, one task at a time."],
            "microbreak": ["{minutes} minutes under schedule pressure{name}. Take a short break; a clear head is faster."],
            "required_break": ["{minutes} minutes of schedule pressure{name}. Please take a required break and let your supervisor know about the delay."],
        },
        "equipment": {
            "checkin": ["Equipment trouble can be frustrating{name}. How are you doing? Check whether it can be swapped or fixed."],
            "microbreak": ["{minutes} minutes fighting with the equipment{name}. Take a short break and ask for a replacement tool."],
            "required_break": ["{minutes} minutes of equipment problems{name}. Please take a required break and report the faulty tool."],
        },
        "material_shortage": {
            "checkin": ["Waiting on materials is frustrating{name}. How are you doing? Let your supervisor know what you need."],
            "microbreak": ["{minutes} minutes waiting on materials{name}. Use the time for a short break and ask for an update."],
            "required_break": ["{minutes} minutes of waiting and frustration{name}. Please take a required break and escalate the material shortage."],
        },
        "poor_communication": {
            "checkin": ["Unclear instructions are frustrating{name}. How are you doing? Ask for clarification before continuing."],
            "microbreak": ["{minutes} minutes of confusion{name}. Take a short break, then ask your supervisor to confirm the instructions."],
            "required_break": ["{minutes} minutes of unclear communication{name}. Please take a required break and get the instructions clarified."],
        },
    },
    "es": {},
}

# Priority (higher wins) and voice tone for each alert.
COACH_ALERTS = {
    "required_break": (100, "firm"),
    "heat": (90, "firm"),
    "heart": (80, "firm"),
    "microbreak": (60, "calm"),
    "checkin": (50, "calm"),
    "focus": (40, "calm"),
    "recovery": (30, "calm"),
    "hydration": (10, "calm"),
}

# Microsoft Edge neural voices (natural sounding, need internet). Voice choice from
# Dean's dean_tts work. List all voices: python -m edge_tts --list-voices
# Set COACH_VOICE=system to always use the offline voices below instead.
EDGE_VOICES = {
    "en": {"calm": "en-US-AvaNeural", "firm": "en-US-AndrewNeural"},
    "es": {"calm": "es-MX-DaliaNeural", "firm": "es-MX-JorgeNeural"},
}

# Offline fallback: macOS voices (run `say -v '?'` to see what's installed).
COACH_VOICES = {
    "en": {"calm": "Samantha", "firm": "Daniel"},
    "es": {"calm": "Paulina", "firm": "Jorge"},
}


@dataclass
class CoachState:
    shift_start: datetime = None
    high_run_minutes: int = 0  # consecutive High frustration predictions (for the message)
    alerted: bool = False  # a frustration feedback was given and recovery not yet confirmed
    calm_streak: int = 0  # consecutive Low frustration predictions
    high_pulse_streak: int = 0
    last_fired: dict = field(default_factory=dict)
    # Assignment rule (notify_policy.py): feedback only after 3 consecutive High
    # predictions; a Low or Medium prediction resets the count. Medium is never spoken.
    frustration_rule: ConsecutiveHighRule = field(default_factory=ConsecutiveHighRule)
    focus_rule: ConsecutiveHighRule = field(default_factory=ConsecutiveHighRule)


def coach_label(pred, min_conf):
    """Return 'low'/'medium'/'high', or None if not ready or low confidence."""
    if not pred or not pred.get("ready") or pred.get("label") is None:
        return None
    conf = pred.get("confidence")
    if conf is not None and conf < min_conf:
        return None
    return str(pred["label"]).lower()


def is_high(label):
    """True for High, False for Low/Medium, None for no usable prediction."""
    return None if label is None else label == "high"


class VoiceCoach:
    """Turns a stream of minute-level samples into at most one alert per sample."""

    def __init__(self, config=COACH_CONFIG):
        self.cfg = config
        self.s = CoachState()

    def _cooled_down(self, key, now):
        last = self.s.last_fired.get(key)
        mins = self.cfg["cooldown_min"].get(key, 0)
        return last is None or (now - last) >= timedelta(minutes=mins)

    def evaluate(self, sample, now):
        """Call once per NEW minute-level sample (= one prediction).
        Return (alert_key, context) for the most important alert, or (None, context)."""
        cfg, s = self.cfg, self.s
        preds = sample.get("predictions") or {}
        fr_pred = preds.get("frustration")
        fr = coach_label(fr_pred, cfg["min_confidence"])  # rules: confidence None passes
        cause = (fr_pred or {}).get("cause")
        md = coach_label(preds.get("mental_demand"), cfg["min_confidence"])
        level = LEVEL.get(fr)
        pulse = sample.get("pulse_rate")
        temp = sample.get("temp")

        if s.shift_start is None:
            s.shift_start = now
        candidates = []
        note = None

        # --- Frustration: Low / Medium / High; feedback only after 3 High in a row ---
        before = s.frustration_rule.occurrence
        fired = s.frustration_rule.update(is_high(fr))
        if fr == "high":
            s.high_run_minutes += 1
            s.calm_streak = 0
            if fired:
                tier = s.frustration_rule.times_fired
                candidates.append((FRUSTRATION_TIERS.get(tier, "required_break"),
                                   {"minutes": s.high_run_minutes}))
                note = f"frustration High {s.frustration_rule.needed}/{s.frustration_rule.needed} in a row: feedback"
            else:
                note = (f"frustration High {s.frustration_rule.occurrence}/"
                        f"{s.frustration_rule.needed} in a row: tracked, not spoken")
        elif fr in ("low", "medium"):
            if before or s.high_run_minutes:
                note = f"frustration {fr.capitalize()}: count reset, not spoken"
            s.high_run_minutes = 0
            s.calm_streak = s.calm_streak + 1 if fr == "low" else 0
            # After feedback, a few Low minutes in a row confirm recovery (positive feedback).
            if s.alerted and s.calm_streak >= cfg["recovery_calm_minutes"]:
                candidates.append(("recovery", {}))
                s.alerted = False

        # --- Physiological safety rules (independent of the ML models) ---
        if pulse is not None and pulse >= cfg["high_pulse_bpm"]:
            s.high_pulse_streak += 1
        else:
            s.high_pulse_streak = 0

        if (
            temp is not None
            and pulse is not None
            and temp >= cfg["heat_skin_temp_c"]
            and pulse >= cfg["heat_pulse_bpm"]
            and self._cooled_down("heat", now)
        ):
            candidates.append(("heat", {}))
        if s.high_pulse_streak >= cfg["high_pulse_minutes"] and self._cooled_down(
            "heart", now
        ):
            candidates.append(("heart", {}))

        # --- High mental demand while frustration is fine (same 3-in-a-row rule) ---
        if (
            s.focus_rule.update(is_high(md))
            and fr in (None, "low")
            and self._cooled_down("focus", now)
        ):
            candidates.append(("focus", {}))

        # --- Hydration reminder ---
        on_shift = (now - s.shift_start).total_seconds() / 60
        last_h = s.last_fired.get("hydration")
        if on_shift >= cfg["hydration_every_min"] and (
            last_h is None
            or now - last_h >= timedelta(minutes=cfg["hydration_every_min"])
        ):
            candidates.append(("hydration", {}))

        ctx_base = {"fr": fr, "md": md, "level": level, "note": note, "cause": cause}
        if not candidates:
            return None, ctx_base

        # One message per minute. Triggered frustration feedback goes first (it only comes
        # once per 3 High predictions); a safety alert that lost is offered again next minute.
        key, ctx = max(candidates, key=lambda c: (c[0] in FRUSTRATION_ALERTS,
                                                  COACH_ALERTS[c[0]][0]))
        s.last_fired[key] = now
        if key in FRUSTRATION_ALERTS:
            s.alerted = True
        ctx.update(ctx_base)
        return key, ctx


_edge_ok = os.environ.get("COACH_VOICE", "edge").lower() != "system"


def _play_mp3(path: str) -> None:
    """Play an mp3 and wait until it finishes (macOS afplay, Windows MCI, Linux ffplay/mpg123)."""
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["afplay", path], check=True)
    elif system == "Windows":
        import ctypes
        mci = ctypes.windll.winmm.mciSendStringW
        mci(f'open "{path}" type mpegvideo alias coachaudio', None, 0, None)
        mci("play coachaudio wait", None, 0, None)
        mci("close coachaudio", None, 0, None)
    elif shutil.which("ffplay"):
        subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path], check=True)
    elif shutil.which("mpg123"):
        subprocess.run(["mpg123", "-q", path], check=True)
    else:
        raise RuntimeError("no mp3 player found (install ffmpeg or mpg123)")


def speak_edge(text: str, lang: str, tone: str, rate: int = 175) -> None:
    """Speak with a Microsoft neural voice. Raises if edge-tts is missing or offline."""
    import edge_tts

    voice = EDGE_VOICES.get(lang, EDGE_VOICES["en"])[tone]
    pct = round((rate - 175) / 175 * 100)  # pyttsx3-style words/min -> edge-tts percent
    fd, path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        communicate = edge_tts.Communicate(text, voice, rate=f"{pct:+d}%", connect_timeout=5)
        asyncio.run(asyncio.wait_for(communicate.save(path), timeout=15))
        _play_mp3(path)
    finally:
        os.remove(path)


def speak_isolated(text: str, rate: int = 175) -> None:
    """Speak via a throwaway process so pyttsx3 can't get stuck after the first utterance."""
    print(f"[speaking] {text}", flush=True)
    code = (
        "import sys, pyttsx3\n"
        "e = pyttsx3.init()\n"
        "e.setProperty('rate', int(sys.argv[2]))\n"
        "e.say(sys.argv[1])\n"
        "e.runAndWait()\n"
    )
    subprocess.run([sys.executable, "-c", code, text, str(rate)])


def coach_speak(text, tone, lang, dry_run, engine_holder, rate=175):
    """Speak with a Microsoft neural voice; offline, fall back to macOS `say`, else pyttsx3."""
    global _edge_ok
    if dry_run:
        print(f"[speaking:{tone}] {text}", flush=True)
        return
    if _edge_ok:
        try:
            print(f"[speaking:{tone}] {text}", flush=True)
            speak_edge(text, lang, tone, rate)
            return
        except Exception as exc:  # no internet, edge-tts not installed, no player...
            _edge_ok = False  # don't wait on the network again this session
            print(f"(neural voice unavailable: {type(exc).__name__}: {exc} -- using offline voice)",
                  file=sys.stderr, flush=True)
    if platform.system() == "Darwin" and shutil.which("say"):
        print(f"[speaking:{tone}] {text}", flush=True)
        voice = COACH_VOICES.get(lang, COACH_VOICES["en"]).get(tone)
        cmd = ["say", "-r", str(rate)]
        if voice:
            cmd += ["-v", voice]
        if subprocess.run(cmd + [text], capture_output=True).returncode != 0:
            subprocess.run(["say", "-r", str(rate), text])  # voice not installed
        return
    speak_isolated(text, rate)


COACH_LOG_PATH = Path(__file__).resolve().parent.parent / "voice_alert_log.csv"


def log_alert(sample, key, ctx, text):
    new = not COACH_LOG_PATH.exists()
    with COACH_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(
                [
                    "logged_at",
                    "participant_id",
                    "alert",
                    "frustration",
                    "mental_demand",
                    "pulse_rate",
                    "skin_temp",
                    "message",
                    "cause",
                ]
            )
        w.writerow(
            [
                datetime.now().isoformat(timespec="seconds"),
                sample.get("participant_id"),
                key,
                ctx.get("fr"),
                ctx.get("md"),
                sample.get("pulse_rate"),
                sample.get("temp"),
                text,
                ctx.get("cause"),
            ]
        )


def sample_time(sample):
    for k in ("eda_time", "temp_time", "pulse_time", "updated_at"):
        v = sample.get(k)
        if v:
            try:
                return datetime.fromisoformat(str(v).replace("Z", "+00:00")).replace(
                    tzinfo=None
                )
            except ValueError:
                continue
    return datetime.now()


def live_samples(endpoint, interval, debug):
    """Yield each new minute-level sample from the poller (uses the original fetch_latest)."""
    last_sig = None
    print(f"Coach listening to {endpoint} every {interval}s. Press Ctrl+C to stop.")
    while True:
        data = fetch_latest(endpoint)
        if data:
            if debug:
                print(f"[debug] raw payload: {data}")
            sig = (data.get("participant_id"), data.get("updated_at"))
            if data.get("predictions") and sig != last_sig:
                last_sig = sig
                yield data, sample_time(data)
        time.sleep(interval)


def simulated_samples(seconds_per_minute):
    """A 40-minute shift showing the 3-consecutive-High rule for frustration:
    Medium (never spoken), High x2 then Medium (reset), High x2 then Low (reset),
    High x9 in a row (feedback at the 3rd, 6th and 9th), heat spike, then recovery."""

    def pred(label, conf=0.8, cause=None):
        out = {"label": label, "confidence": conf, "ready": True}
        if cause:
            out["cause"] = cause
        return out

    start = datetime.now()
    print(
        f"Simulating a 40-minute shift ({seconds_per_minute}s per minute). Ctrl+C to stop."
    )
    for m in range(41):
        pulse, temp, md = 88, 33.0, "low"
        cause = None
        if m < 5:
            fr, pulse = "low", 82
        elif m < 9:
            fr, cause = "medium", "poor_communication"  # Medium: shown, never spoken
        elif m < 11:
            fr, cause = "high", "equipment"      # High 1/3, 2/3: tracked
        elif m < 13:
            fr, cause = "medium", "equipment"    # reset by Medium
        elif m < 15:
            fr, cause = "high", "rework"         # High 1/3, 2/3: tracked
        elif m < 18:
            fr = "low"                       # reset by Low
        elif m < 27:
            # High x9: feedback at 3rd, 6th, 9th (rework, then material shortage)
            fr, pulse = "high", 104
            cause = "rework" if m < 24 else "material_shortage"
            if 22 <= m <= 23:
                pulse, temp = 118, 35.6      # hot afternoon, heat strain
        elif m < 32:
            fr, md = "low", "high"           # focus-heavy task (MD High x5 -> focus alert)
        else:
            fr = "low"                       # recovery
        yield (
            {
                "participant_id": "SIM-WORKER",
                "pulse_rate": pulse,
                "temp": temp,
                "predictions": {
                    "frustration": pred(fr, None, cause),  # rules: no confidence
                    "mental_demand": pred(md, 0.7),
                },
            },
            start + timedelta(minutes=m),
        )
        time.sleep(seconds_per_minute)


def run_coach(args) -> None:
    """Voice coach: speak escalating safety messages based on patterns over time."""
    coach = VoiceCoach()
    engine_holder = {}
    name = f", {args.worker_name}" if args.worker_name else ""
    source = (
        simulated_samples(args.speed)
        if args.simulate
        else live_samples(args.endpoint, args.interval, args.debug)
    )

    for sample, now in source:
        key, ctx = coach.evaluate(sample, now)
        minute = int((now - coach.s.shift_start).total_seconds() // 60)
        note = f"  ({ctx['note']})" if ctx.get("note") else ""
        if key is None:
            print(
                f"  min {minute:>3}  fr={ctx['fr']} md={ctx['md']} "
                f"pulse={sample.get('pulse_rate')} temp={sample.get('temp')}  (quiet){note}"
            )
            continue
        options = (
            CAUSE_MESSAGES.get(args.lang, {}).get(ctx.get("cause"), {}).get(key)
            or COACH_MESSAGES[args.lang][key]
        )
        template = random.choice(options) if args.vary else options[0]
        text = template.format(name=name, **ctx)
        print(f"  min {minute:>3}  -> {key.upper()}{note}")
        with speaking():  # never talk over the Polar coach (backend/speech_lock.py)
            coach_speak(text, COACH_ALERTS[key][1], args.lang, args.dry_run, engine_holder)
        log_alert(sample, key, ctx, text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Poll the live biomarker endpoint and speak Frustration / "
            "Mental Demand label updates aloud."
        )
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"URL of the live poller's /latest endpoint (default: {DEFAULT_ENDPOINT})",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=POLL_INTERVAL_SECONDS,
        help=f"Seconds between polls (default: {POLL_INTERVAL_SECONDS})",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print the raw JSON payload on every poll for troubleshooting",
    )
    # --- Added for voice coach mode ---
    parser.add_argument(
        "--coach",
        action="store_true",
        help="Voice coach mode: escalating stress/safety messages instead of label announcements",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Coach demo with a scripted 40-minute shift, no wristband needed (implies --coach)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.5,
        help="Seconds per simulated minute (default: 1.5)",
    )
    parser.add_argument(
        "--lang",
        choices=["en", "es"],
        default="en",
        help="Coach message language (default: en)",
    )
    parser.add_argument(
        "--worker-name",
        default="",
        help="Personalize coach messages, e.g. --worker-name Carlos",
    )
    parser.add_argument(
        "--vary",
        action="store_true",
        help="Rotate through alternative phrasings instead of the assignment's exact wording",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Coach mode: print messages without audio",
    )
    args = parser.parse_args()

    try:
        if args.coach or args.simulate:
            run_coach(args)
        else:
            run_loop(args.endpoint, args.interval, args.debug)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
