"""Live posture risk inference from a real Polar H10 accelerometer stream.

This is the live-hardware counterpart to posture_live_replay.py: readings
arrive from a browser's real Web Bluetooth connection to a Polar H10 (raw
Ax/Ay/Az in g), POSTed one at a time to this process.

Two live classification modes, chosen by POSTURE_LIVE_MODE env var:

  "dbr" -- posture_dbr.py's calibrated decision-based rule. Each
      session starts with a two-phase calibration: the wearer holds a
      neutral pose (~1s), then a slight forward lean (~1s), giving the two
      reference vectors posture_dbr.calibrate_axes() needs to decompose
      Pitch (forward/back tilt -- the PRIMARY severity signal per the
      instructor's feedback) from Roll (side-to-side tilt -- secondary,
      cause-only) -- see posture_dbr.py's module docstring and
      PITCH_ROLL_FIX_PLAN.md for why a single-axis formula or a single
      omnidirectional tilt angle can't make that distinction. This mode
      also attributes *why* a reading is High (forward bending, twisting,
      overhead work, ...) so feedback can name a cause, which the trained
      ML model's binary/3-class label alone can't do.

  "ml" (default) -- the original trained-model path (models/posture_risk_forecast_
      model.joblib), fed the exact same chest-strap-orientation Y_Pitch
      formula the model was trained on (computed here from the raw axes,
      since the client no longer pre-computes a single pitch value). Kept
      side by side with "dbr" so the two can be compared. Risk level still
      comes from the model, while cause is attributed from the supplied
      pitch/roll thresholds. Yaw and upper-body elevation are not available
      from the current accelerometer-only stream, so those causes remain
      unavailable in this mode.

Either way, everything downstream of "I have a classified reading" is
shared: same WINDOW_SIZE_READINGS window cut, same posture_feedback.py
streak-trigger state machine, same TTS call site -- a live prediction is
held to one pipeline, not two parallel re-implementations of it.

condition_with is fixed at 0 ("without") for "ml" mode: that feature encoded
an experimental condition from the recorded dataset that has no live
equivalent, so there's no principled live value for it -- 0 was the
majority condition in training.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

# This module lives in dashboard/ (serve_dashboard.py imports and calls it
# in-process -- readings arrive as HTTP POSTs from the browser's own Web
# Bluetooth connection, there's no separate poller process to put it next
# to), but posture_feedback.py / posture_ml/ / the trained posture models
# live in ../posture/, which is otherwise a self-contained pathway folder.
# This is the one deliberate exception to that separation -- see the repo
# README for why.
ROOT = Path(__file__).resolve().parent
POSTURE_DIR = ROOT.parent / "posture"
if str(POSTURE_DIR) not in sys.path:
    sys.path.insert(0, str(POSTURE_DIR))

from posture_dbr import (
    AxisFrame,
    GravitySample,
    HIGH,
    build_feedback_message,
    build_voice_message,
    calibrate_axes,
    classify_cause,
    classify_tilt_severity,
    compute_window_stats,
    escalate_for_static_duration,
    tilt_angle_deg,
)
from posture_feedback import INITIAL_STATE as FEEDBACK_INITIAL_STATE
from posture_feedback import advance_posture_feedback
from posture_ml.windows import READING_BAD_THRESHOLD_DEG, RISK_LEVELS, WINDOW_SIZE_READINGS
from posture_ml.windows import _featurize_window  # reused on purpose, "ml" mode only

MODEL_PATH = POSTURE_DIR / "models" / "posture_risk_forecast_model.joblib"
METADATA_PATH = POSTURE_DIR / "models" / "posture_risk_forecast_model_metadata.json"

PARTICIPANT_ID = os.environ.get("POSTURE_DEMO_PARTICIPANT_ID", "LIVE-POLAR-01")
SPEAK_FEEDBACK = os.environ.get("POSTURE_SPEAK_FEEDBACK", "0").lower() not in ("0", "false")
LIVE_MODE = os.environ.get("POSTURE_LIVE_MODE", "ml").lower()
# One window's worth of readings (~1s), held still, is enough to average out
# sensor noise for a neutral baseline without making the wearer wait long.
CALIBRATION_READINGS = int(os.environ.get("POSTURE_CALIBRATION_READINGS", str(WINDOW_SIZE_READINGS)))

HIGH_RISK_MESSAGE = (  # "ml" mode fallback only; "dbr" mode builds a cause-specific message instead
    "Posture alert. You've been in a high risk position for three seconds. "
    "Please sit up and adjust your posture."
)
RESOLVED_MESSAGE = "Posture back to a safe range. Nice recovery."


def _load_model_and_features():
    with open(METADATA_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    from posture_ml.portable import PortablePostureModel
    model = PortablePostureModel(POSTURE_DIR / "models" / "posture_risk_portable.json")
    return model, meta["selected_model"]["features"]


def _average_sample(samples: list[GravitySample]) -> GravitySample:
    n = len(samples)
    return GravitySample(
        sum(s.ax for s in samples) / n,
        sum(s.ay for s in samples) / n,
        sum(s.az for s in samples) / n,
    )


def _legacy_chest_pitch_deg(sample: GravitySample) -> float:
    """Same atan2(ax, sqrt(ay^2+az^2)) formula the training CSV's Y_Pitch
    used. Kept only for LIVE_MODE=ml so switching modes doesn't change what
    the trained model sees -- the default "dbr" mode uses tilt_angle_deg
    instead (see posture_dbr.py for why a fixed-axis formula breaks on a
    lower-back mount).
    """
    return math.degrees(math.atan2(sample.ax, math.sqrt(sample.ay ** 2 + sample.az ** 2)))


def _legacy_chest_roll_deg(sample: GravitySample) -> float:
    """Roll from the supplied Polar H10 formula, in degrees."""
    return math.degrees(math.atan2(sample.ay, math.sqrt(sample.ax ** 2 + sample.az ** 2)))


def _legacy_forward_bend_deg(sample: GravitySample) -> float:
    """Convert the raw pitch convention to a user-facing bend angle.

    With this Polar mount, upright is approximately 90 degrees in the raw
    formula and a forward bend moves toward 0 degrees.  The UI and cause
    rules use the more intuitive inverse convention: upright = 0 degrees,
    forward bend = 90 degrees.  The trained model continues to receive the
    original raw Y_Pitch values for compatibility with its training data.
    """
    raw_pitch = _legacy_chest_pitch_deg(sample)
    return max(0.0, min(90.0, 90.0 - abs(raw_pitch)))


def _classify_ml_cause(samples: list[GravitySample]) -> tuple[str, float, float]:
    """Attribute a cause from the supplied Ax/Ay/Az movement patterns.

    This is an interpretable companion to the trained risk model.  It uses
    per-axis variation and sign changes to distinguish twisting, overhead,
    asymmetric, repetitive, and excessive movement.  Forward bending remains
    the fallback for a sustained angle shift.  Yaw and upper-body elevation
    are not directly observable from accelerometer data, so their labels are
    best-effort proxies rather than direct measurements.
    """
    pitches = [_legacy_forward_bend_deg(sample) for sample in samples]
    rolls = [_legacy_chest_roll_deg(sample) for sample in samples]
    max_pitch = max(abs(value) for value in pitches)
    max_roll = max(abs(value) for value in rolls)

    axes = (
        [sample.ax for sample in samples],
        [sample.ay for sample in samples],
        [sample.az for sample in samples],
    )
    means = [sum(values) / len(values) for values in axes]
    stds = [math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
            for values, mean in zip(axes, means)]
    sign_changes = [
        sum((a != 0 and b != 0 and (a > 0) != (b > 0)) for a, b in zip(values, values[1:]))
        for values in axes
    ]
    total_variation = sum(stds)
    active_axes = sum(value > 0.03 for value in stds)
    oscillating_axes = sum(value >= 2 for value in sign_changes)

    # Minimal variation means neutral/still; the bridge promotes this to
    # static_posture only after the duration gate has been met.
    if total_variation <= 0.03:
        return "neutral", max_pitch, max_roll
    if oscillating_axes >= 2:
        return "twisting", max_pitch, max_roll
    if active_axes == 3 and total_variation >= 0.45:
        return "excessive_activity", max_pitch, max_roll
    if stds[1] >= max(stds) and stds[1] >= 0.15:
        return "overhead_work", max_pitch, max_roll
    if active_axes == 3 and max(stds) - min(stds) <= 0.02:
        return "asymmetric_lifting", max_pitch, max_roll
    if active_axes == 3 and all(value >= 3 for value in sign_changes):
        return "repetitive_motion", max_pitch, max_roll
    if active_axes >= 2 and max(sign_changes) >= 3:
        return "repetitive_motion", max_pitch, max_roll
    if max_pitch > 20.0 and max_pitch >= max_roll:
        return "forward_bending", max_pitch, max_roll
    if max_roll > 10.0:
        # The requested cause vocabulary does not include side bending;
        # classify an otherwise-unexplained lateral/uneven pattern under the
        # closest available load-distribution cause.
        return "asymmetric_lifting", max_pitch, max_roll
    return "neutral", max_pitch, max_roll


class PostureLiveBridge:
    """Buffers (timestamp, Ax/Ay/Az) readings from a real Polar H10 into
    calibrated, windowed posture classifications and the shared feedback
    state machine used everywhere else in this project.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._model, self._feature_columns = (None, None)
        if LIVE_MODE == "ml":
            self._model, self._feature_columns = _load_model_and_features()
        self._engine = None
        self._buffer: list[tuple[float, GravitySample]] = []
        self._calibration_buffer: list[GravitySample] = []
        self._neutral: Optional[GravitySample] = None
        self._forward_ref: Optional[GravitySample] = None
        self._frame: Optional[AxisFrame] = None
        self._feedback_state = FEEDBACK_INITIAL_STATE
        self._last_wall = None
        self._last_reading_t = None
        self._session_active = False
        self._static_cause: Optional[str] = None
        self._static_since_t: Optional[float] = None
        self._ml_static_since_t: Optional[float] = None
        self.latest = {
            "participant_id": PARTICIPANT_ID,
            # disconnected -> idle -> calibrating -> calibrating_forward -> running
            "status": "disconnected",
            "polar_connected": False,
            "mode": LIVE_MODE,
            "updated_at": None,
            "source": (
                "posture_live_bridge.py -- LIVE readings from a real Polar H10 "
                "accelerometer stream (raw Ax/Ay/Az), classified by a "
                + ("calibrated decision-based rule (Pitch-primary/Roll-secondary "
                   "tilt decomposition + axis-pattern cause attribution)" if LIVE_MODE != "ml" else
                   "trained ML model")
                + ". Not replayed or scripted."
            ),
            "replay_segment": None,
            "angle_deg": None,
            "tilt_deg": None,
            "pitch_deg": None,
            "roll_deg": None,
            "cause": None,
            "window_features": None,
            "risk": None,
            "consecutive_high": 0,
            "feedback_active": False,
            "feedback_event": None,
            "feedback_text": None,
            "system_message": None,
        }

    def _speak(self, text: str) -> None:
        from feedback_bus import bus
        bus.publish("posture", text)
        if not SPEAK_FEEDBACK:
            return
        if self._engine is None:
            from tts_utils import init_engine
            self._engine = init_engine()
        from tts_utils import speak
        speak(self._engine, text)

    def set_connected(self, connected: bool) -> None:
        with self._lock:
            self.latest["polar_connected"] = connected
            if not connected:
                self._reset_session_state()
                self.latest.update({
                    "status": "disconnected",
                    "replay_segment": None,
                    "angle_deg": None,
                    "tilt_deg": None,
                    "pitch_deg": None,
                    "roll_deg": None,
                    "cause": None,
                    "window_features": None,
                    "risk": None,
                    "consecutive_high": 0,
                    "feedback_active": False,
                    "feedback_event": None,
                    "feedback_text": None,
                    "system_message": None,
                })
            elif self.latest["status"] == "disconnected":
                self.latest["status"] = "idle"

    def _reset_session_state(self) -> None:
        self._last_wall = None
        self._last_reading_t = None
        self._session_active = False
        self._buffer.clear()
        self._calibration_buffer.clear()
        self._neutral = None
        self._forward_ref = None
        self._frame = None
        self._feedback_state = FEEDBACK_INITIAL_STATE
        self._static_cause = None
        self._static_since_t = None
        self._ml_static_since_t = None

    def start_session(self) -> None:
        """Also doubles as "Recalibrate": the dashboard's Restart button
        calls this same endpoint, so re-zeroing mid-session (if the strap
        shifted, or the wearer just wants a fresh baseline) never requires a
        full Bluetooth reconnect.
        """
        with self._lock:
            if not self.latest["polar_connected"]:
                return
            self._reset_session_state()
            self._session_active = True
            self.latest.update({
                "status": "calibrating",
                "consecutive_high": 0,
                "feedback_active": False,
                "feedback_event": None,
                "feedback_text": None,
                "system_message": None,
            })

    def add_reading(self, t: float, ax: float, ay: float, az: float) -> None:
        with self._lock:
            if not self._session_active:
                return
            if not all(math.isfinite(v) for v in (t, ax, ay, az)):
                raise ValueError("readings must be finite")
            if self._last_reading_t is not None and t <= self._last_reading_t:
                return
            if self._last_reading_t is not None and t - self._last_reading_t > 2:
                self._buffer.clear()
                self._feedback_state = FEEDBACK_INITIAL_STATE
            self._last_wall = time.time()
            self._last_reading_t = t
            sample = GravitySample(ax, ay, az)

            if self._neutral is None:
                # Phase 1: hold neutral.
                self._calibration_buffer.append(sample)
                self.latest["updated_at"] = datetime.now().isoformat(timespec="seconds")
                if len(self._calibration_buffer) < CALIBRATION_READINGS:
                    return
                self._neutral = _average_sample(self._calibration_buffer)
                self._calibration_buffer.clear()
                # "ml" mode has no phase 2 -- it's untouched, still on the
                # legacy fixed-axis formula (see module docstring).
                self.latest["status"] = "running" if LIVE_MODE == "ml" else "calibrating_forward"
                return

            if LIVE_MODE != "ml" and self._frame is None:
                # Phase 2 ("dbr" mode only): hold a slight forward lean, so
                # calibrate_axes() can isolate Pitch (primary severity
                # signal) from Roll (secondary, cause-only) -- see
                # posture_dbr.py's module docstring / PITCH_ROLL_FIX_PLAN.md.
                self._calibration_buffer.append(sample)
                self.latest["updated_at"] = datetime.now().isoformat(timespec="seconds")
                if len(self._calibration_buffer) < CALIBRATION_READINGS:
                    return
                self._forward_ref = _average_sample(self._calibration_buffer)
                self._calibration_buffer.clear()
                self._frame = calibrate_axes(self._neutral, self._forward_ref)
                self.latest["status"] = "running"
                return

            self._buffer.append((t, sample))
            if len(self._buffer) < WINDOW_SIZE_READINGS:
                return
            window_rows, self._buffer = self._buffer[:WINDOW_SIZE_READINGS], self._buffer[WINDOW_SIZE_READINGS:]
            self._process_window(window_rows)

    def _process_window(self, window_rows: list[tuple[float, GravitySample]]) -> None:
        timestamps = [t for t, _ in window_rows]
        samples = [s for _, s in window_rows]
        tilt_deg = tilt_angle_deg(samples[-1], self._neutral)
        pitch_deg_val = None
        roll_deg_val = None

        if LIVE_MODE == "ml":
            pred_label, window_features = self._predict_with_model(timestamps, samples)
            cause, pitch_deg_val, roll_deg_val = _classify_ml_cause(samples)
            if cause == "neutral":
                self._ml_static_since_t = self._ml_static_since_t or timestamps[0]
                if timestamps[-1] - self._ml_static_since_t >= 5 * 60:
                    cause = "static_posture"
            else:
                self._ml_static_since_t = None
            feedback_text = None
        else:
            stats = compute_window_stats(samples, self._neutral, self._frame)
            # Severity is now Pitch-only (primary signal, per instructor
            # feedback) -- abs() because classify_tilt_severity expects an
            # unsigned magnitude, same as the omnidirectional tilt it used
            # to take; a large lean-BACK should be just as severe as a
            # lean-forward of the same size. Roll never drives severity,
            # only classify_cause()'s side_bending attribution below.
            pred_label = classify_tilt_severity(abs(stats.max_pitch_deg))
            cause = classify_cause(stats)
            pred_label, cause = self._apply_static_escalation(timestamps[-1], pred_label, cause)
            feedback_text = build_feedback_message(pred_label, cause)
            pitch_deg_val = round(stats.max_pitch_deg, 1)
            roll_deg_val = round(stats.max_roll_deg, 1)
            window_features = {
                "mean_tilt_deg": round(stats.mean_tilt_deg, 2),
                "max_tilt_deg": round(stats.max_tilt_deg, 2),
                "mean_pitch_deg": round(stats.mean_pitch_deg, 2),
                "max_pitch_deg": round(stats.max_pitch_deg, 2),
                "mean_roll_deg": round(stats.mean_roll_deg, 2),
                "max_roll_deg": round(stats.max_roll_deg, 2),
                "std_ax": round(stats.std_dax, 4),
                "std_ay": round(stats.std_day, 4),
                "std_az": round(stats.std_daz, 4),
            }

        self._feedback_state, events = advance_posture_feedback(self._feedback_state, PARTICIPANT_ID, pred_label)
        system_message = self._handle_events(events, cause)

        self.latest.update({
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "replay_segment": "live",
            "angle_deg": round(tilt_deg, 1),
            "tilt_deg": round(tilt_deg, 1),
            "pitch_deg": pitch_deg_val,
            "roll_deg": roll_deg_val,
            "cause": cause,
            "window_features": window_features,
            "risk": {"label": pred_label, "code": RISK_LEVELS.index(pred_label)},
            "consecutive_high": self._feedback_state.consecutive_high,
            "feedback_active": self._feedback_state.feedback_active,
            "feedback_event": events[0].kind if events else None,
            "feedback_text": feedback_text,
        })
        if system_message is not None:
            self.latest["system_message"] = system_message

    def _apply_static_escalation(self, t: float, severity: str, cause: str) -> tuple[str, str]:
        if cause != self._static_cause:
            self._static_cause = cause
            self._static_since_t = t
        unchanged_seconds = t - self._static_since_t
        return escalate_for_static_duration(severity, cause, unchanged_seconds)

    def _handle_events(self, events, cause: Optional[str]) -> Optional[dict]:
        system_message = None
        for event in events:
            if event.kind == "high_risk_feedback":
                text = build_voice_message(HIGH, cause) if LIVE_MODE != "ml" else HIGH_RISK_MESSAGE
                text = text or HIGH_RISK_MESSAGE
                system_message = {
                    "text": text, "kind": "high_risk_feedback",
                    "said_at": datetime.now().isoformat(timespec="seconds"),
                }
                self._speak(text)
            elif event.kind == "resolved":
                system_message = {
                    "text": RESOLVED_MESSAGE, "kind": "resolved",
                    "said_at": datetime.now().isoformat(timespec="seconds"),
                }
                self._speak(RESOLVED_MESSAGE)
        return system_message

    def _predict_with_model(self, timestamps: list[float], samples: list[GravitySample]) -> tuple[str, dict]:
        pitches = [_legacy_chest_pitch_deg(s) for s in samples]
        chunk = pd.DataFrame({"Timestamp": timestamps, "Y_Pitch": pitches})
        chunk["reading_bad"] = (chunk["Y_Pitch"] > READING_BAD_THRESHOLD_DEG).astype(int)
        features = _featurize_window(chunk)
        features["condition_with"] = 0
        row = pd.DataFrame([{c: features[c] for c in self._feature_columns}], columns=self._feature_columns)
        pred_code = int(self._model.predict(row)[0])
        window_features = {c: round(float(features[c]), 3) for c in self._feature_columns}
        return RISK_LEVELS[pred_code], window_features

    def get_latest(self) -> dict:
        with self._lock:
            result = dict(self.latest)
            if self._last_wall is not None and self._session_active and time.time()-self._last_wall > 3:
                result.update(status="not updating", risk=None, consecutive_high=0, feedback_active=False)
            return result


bridge = PostureLiveBridge()
