"""Fatigue model: Polar H10 HRV against a personal resting baseline -> Low / Medium / High (+ cause).

Decision-based rules from the fatigue team's framework sheet (see rules.py). No trained ML
model exists for fatigue: there are no labelled worker sessions yet, so the rules are the
model. This module keeps the original logic (moved here from the old feedback_engine.py):

    HRV window (hr, rmssd, sdnn) -> % change from the first BASELINE_S of the session
    -> exponential smoothing over SMOOTHING_S -> level (2 of 3 thresholds) -> cause pattern

What changed for CHAP: the model is evaluated once per CHAP window instead of on its own
clock, and the three-consecutive-High feedback rule lives in the shared alert manager.
"""
from __future__ import annotations

from . import rules as FR
from .hrv import pct_change


def _band(value, bands, higher):
    for name, limit in bands:
        if (value > limit) if higher else (value < limit):
            return name
    return None


def fatigue_level(hr_pct, rmssd_pct, sdnn_pct):
    """Low (1), Medium (2) or High (3): highest level where at least CONDITIONS_NEEDED
    of the 3 thresholds are met; below Medium is Low."""
    for level in (FR.HIGH, FR.MEDIUM):
        hr_t, rmssd_t, sdnn_t = FR.LEVEL_THRESHOLDS[level]
        met = int(hr_pct > hr_t) + int(rmssd_pct < rmssd_t) + int(sdnn_pct < sdnn_t)  # int(): numpy bools add as OR
        if met >= FR.CONDITIONS_NEEDED:
            return level
    return FR.LOW


def very_high(hr_pct, rmssd_pct, sdnn_pct):
    """The sheet's old "Very High" band (folded into High for the 3-level rule). CHAP's
    4-level scale restores it as Critical: at least 2 of HR > +25 %, RMSSD < -40 %, SDNN < -35 %."""
    hr_t, rmssd_t, sdnn_t = FR.SCORE_SCALE
    return int(hr_pct > hr_t) + int(rmssd_pct < rmssd_t) + int(sdnn_pct < sdnn_t) >= FR.CONDITIONS_NEEDED


def fatigue_cause(hr_pct, rmssd_pct, sdnn_pct, minutes_on_shift=0.0, skin_temp=None):
    """Match the arrows of each cause pattern; return the best cause or None."""
    if skin_temp is not None and skin_temp >= FR.HEAT_SKIN_TEMP_C and hr_pct > 10:
        return "heat"
    observed = (
        _band(hr_pct, FR.HR_BANDS, higher=True),
        _band(rmssd_pct, FR.HRV_BANDS, higher=False),
        _band(sdnn_pct, FR.HRV_BANDS, higher=False),
    )
    best, best_matches = None, 0
    for cause, pattern in FR.CAUSE_PATTERNS.items():
        matches = sum(int(o == p) for o, p in zip(observed, pattern))
        if matches > best_matches:  # strict ">" keeps the earlier cause on ties
            best, best_matches = cause, matches
    if best_matches < FR.MIN_MATCHES:
        return None
    if best == "cardiovascular" and minutes_on_shift >= FR.LONG_WORK_AFTER_MIN:
        return "long_work"  # identical arrows -> time on shift decides
    return best


def fatigue_score(hr_pct, rmssd_pct, sdnn_pct):
    """0..1, each part scaled against the sheet's Very High band (the framework's optional score)."""
    parts = [max(0.0, min(1.0, v / s)) for v, s in zip((hr_pct, rmssd_pct, sdnn_pct), FR.SCORE_SCALE)]
    return sum(w * p for w, p in zip(FR.SCORE_WEIGHTS, parts))


class FatigueState:
    """Per-session baseline and smoothing. Call update() once per window with fresh HRV metrics."""

    def __init__(self, baseline_s=FR.BASELINE_S, smoothing_s=FR.SMOOTHING_S):
        self.baseline_s, self.smoothing_s = baseline_s, smoothing_s
        self.reset()

    def reset(self):
        self.samples = []
        self.first_t = None
        self.baseline = None   # (hr, rmssd, sdnn)
        self.smooth = None
        self.last_t = None

    @property
    def baseline_progress(self):
        if self.baseline is not None:
            return 1.0
        if self.first_t is None or self.last_t is None:
            return 0.0
        return min(1.0, (self.last_t - self.first_t) / self.baseline_s)

    def update(self, t, hr, rmssd, sdnn, minutes_on_shift=0.0, skin_temp=None):
        """Returns None while the baseline is measured, else a dict with level, cause, score, % changes."""
        if self.baseline is None:
            if self.first_t is None:
                self.first_t = t
            self.last_t = t
            self.samples.append((hr, rmssd, sdnn))
            if t - self.first_t >= self.baseline_s:
                n = len(self.samples)
                self.baseline = tuple(sum(s[i] for s in self.samples) / n for i in range(3))
            return None
        raw = (pct_change(hr, self.baseline[0]), pct_change(rmssd, self.baseline[1]),
               pct_change(sdnn, self.baseline[2]))
        if self.smooth is None:
            self.smooth = raw
        else:
            dt = max(t - self.last_t, 1e-3)
            a = dt / (self.smoothing_s + dt)
            self.smooth = tuple(a * r + (1 - a) * s for r, s in zip(raw, self.smooth))
        self.last_t = t
        hr_p, rmssd_p, sdnn_p = self.smooth
        level = fatigue_level(hr_p, rmssd_p, sdnn_p)
        return {
            "level": level,
            "critical": level == FR.HIGH and very_high(hr_p, rmssd_p, sdnn_p),
            "cause": fatigue_cause(hr_p, rmssd_p, sdnn_p, minutes_on_shift, skin_temp) if level >= 2 else None,
            "score": fatigue_score(hr_p, rmssd_p, sdnn_p),
            "hr_pct": hr_p, "rmssd_pct": rmssd_p, "sdnn_pct": sdnn_p,
            "baseline": dict(zip(("hr", "rmssd", "sdnn"), self.baseline)),
        }
