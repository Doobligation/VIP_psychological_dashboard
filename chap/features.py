"""Shared ingestion and feature extraction: synced buffers per participant, features computed once.

Every stream lands in one ParticipantSignals object on one clock (Unix seconds, UTC). At each
window end the features all four models need are computed once (`compute`) and handed to every
adapter, so HRV feeds both fatigue and the frustration cause rules, and EDA / skin temperature
feed both frustration and cognitive load.

Signal quality (from Team 3's Empatica work and the fatigue team's HRV code):
  * accelerometer readings are averaged into 100 ms bins, so posture features see 10 Hz whatever
    rate the strap streams at (the posture model was trained at ~10 Hz);
  * chest-strap beats are cleaned with the fatigue team's rule (300-2000 ms, <20 % jump from the
    last good beat); wrist PPG beats with Team 3's local-median filter, and HRV is withheld when
    under 60 % of a window's wrist beats are clean;
  * EDA and temperature are ignored while the device reports it is not worn; EDA averaging under
    0.05 uS is "not measured";
  * posture angles are measured from the wearer's own calibrated neutral pose (posture_dbr), so
    the result does not depend on how the strap is mounted.
"""
from __future__ import annotations

from collections import deque
import math
from statistics import median

import pandas as pd

from team_models.fatigue.hrv import clean_rr, rmssd as hrv_rmssd, sdnn as hrv_sdnn
from team_models.frustration.features import SignalTracker
from team_models.posture import posture_dbr as dbr
from team_models.posture.posture_ml.windows import READING_BAD_THRESHOLD_DEG, _featurize_window

WRIST_SOURCES = ("empatica", "empatica-avro", "wrist")
CALIBRATION_READINGS = 10       # one second at 10 Hz
MIN_FORWARD_LEAN_DEG = 15.0     # a forward-calibration pose closer to neutral than this is rejected


def clean_wrist_beats(intervals, tolerance=.2, neighbours=5):
    """Team 3: keep a beat interval only within `tolerance` of the median of its neighbours. Wrist PPG
    misses beats (one interval reads about double) and picks up noise peaks; both pass a range check."""
    keep = []
    for i, value in enumerate(intervals):
        around = intervals[max(0, i - neighbours):i] + intervals[i + 1:i + 1 + neighbours]
        keep.append(len(around) >= 3 and abs(value - median(around)) <= tolerance * median(around))
    return keep


def scr_per_minute(points, min_amplitude_us=0.01):
    """Team 3: skin conductance responses per minute from (t, eda_us) points."""
    if len(points) < 2 or points[-1][0] <= points[0][0]:
        return None
    count, trough, peak = 0, points[0][1], None
    for _, value in points[1:]:
        if peak is not None and value < peak:
            count, trough, peak = count + 1, value, None
        elif peak is not None:
            peak = value
        elif value < trough:
            trough = value
        elif value - trough >= min_amplitude_us:
            peak = value
    return count * 60 / (points[-1][0] - points[0][0])


def heat_index_c(air_c, humidity_pct):
    """US National Weather Service heat index (Rothfusz regression with its low-heat formula)."""
    f = air_c * 9 / 5 + 32
    rh = humidity_pct
    hi = 0.5 * (f + 61.0 + (f - 68.0) * 1.2 + rh * 0.094)
    if (hi + f) / 2 >= 80:
        hi = (-42.379 + 2.04901523 * f + 10.14333127 * rh - .22475541 * f * rh - .00683783 * f * f
              - .05481717 * rh * rh + .00122874 * f * f * rh + .00085282 * f * rh * rh - .00000199 * f * f * rh * rh)
        if rh < 13 and 80 <= f <= 112:
            hi -= (13 - rh) / 4 * math.sqrt((17 - abs(f - 95)) / 17)
        elif rh > 85 and 80 <= f <= 87:
            hi += (rh - 85) / 10 * (87 - f) / 5
    return (hi - 32) * 5 / 9


class ParticipantSignals:
    """One participant session: synced stream buffers, posture calibration and baselines."""

    def __init__(self, config: dict, start_t: float):
        self.config = config
        q = config["signal_quality"]
        self.q = q
        self.window_s = config["window"]["seconds"]
        self.session_start = start_t
        self.last_t: dict[str, float] = {}
        self.sources: dict[str, str] = {}
        # posture
        self._acc_bin, self._acc_sum = None, None
        self.acc = deque()                  # (t, GravitySample) at 10 Hz
        self.neutral = None
        self.frame = None
        self.calibration = "none"           # none | auto | neutral | two_phase
        self.capture = None                 # (phase, [GravitySample]) while calibrating from the stream
        self.calibration_message = None
        self.still_since = None
        # heart
        self.beats = deque()                # (t, rr_ms, wrist?)
        # wrist EDA / temperature (Team 3's tracker keeps the rolling-z history)
        self.signals = SignalTracker(min_eda=q["eda_floor_us"])
        self.eda_points = deque()           # (t, eda_us) for SCR
        self.temp_points = deque()
        self.wrist_on = None                # when the wrist band started sending (again), for the settling time
        self.wrist_range = {"eda": [math.inf, -math.inf], "temp": [math.inf, -math.inf]}  # whole session
        self.wear = deque()                 # (t, worn)
        self.env = None                     # (t, {air_temp_c, humidity_pct})
        self.context = None                 # (t, task observations) for the frustration cause rules
        self.recent = deque()               # (t, {eda, scr, hr, rmssd, sdnn}) for rolling baselines

    # ------------------------------------------------------------------ ingest
    @property
    def latest_t(self):
        times = [v for k, v in self.last_t.items() if k not in ("env", "wear")]
        return max(times) if times else None

    def _worn(self, t):
        for wt, worn in reversed(self.wear):
            if wt <= t:
                return worn if t - wt <= 60 else True
        return True

    def add(self, stream: str, t: float, values: dict, source: str = "") -> bool:
        if stream != "rr" and t <= self.last_t.get(stream, -math.inf):
            return False  # duplicate or out of order
        if stream == "acc":
            self._add_acc(t, values)
        elif stream == "rr":
            if not self._add_rr(t, values, source):
                return False
        elif stream in ("eda", "temp"):
            if not self._worn(t):
                return False
            self._add_wrist(stream, t, values[stream])
        elif stream == "wear":
            self.wear.append((t, values["worn"]))
            while self.wear and self.wear[0][0] < t - 600:
                self.wear.popleft()
        elif stream == "env":
            self.env = (t, dict(values))
        self.last_t[stream] = max(t, self.last_t.get(stream, t))
        if source:
            self.sources[stream] = source
        return True

    def _add_wrist(self, stream, t, value):
        last = max(self.last_t.get("eda", -math.inf), self.last_t.get("temp", -math.inf))
        if self.wrist_on is None or t - last > 120:
            self.wrist_on = t  # band put on, or back on after a break
        low, high = self.wrist_range[stream]
        self.wrist_range[stream] = [min(low, value), max(high, value)]
        points = self.eda_points if stream == "eda" else self.temp_points
        points.append((t, value))
        while points and points[0][0] < t - 120:
            points.popleft()
        # The frustration model's rolling history starts once the band has settled, so the warm-up
        # climb in skin temperature is not mistaken for a rise against the recent past.
        if t - self.wrist_on >= self.q.get("wrist_settle_seconds", 0):
            self.signals.add(t * 1000, **{stream: value})

    def _add_acc(self, t, v):
        bin_ = math.floor(t * self.q["acc_resample_hz"])
        if self._acc_bin is not None and bin_ != self._acc_bin:
            n = self._acc_sum[3]
            sample = dbr.GravitySample(self._acc_sum[0] / n, self._acc_sum[1] / n, self._acc_sum[2] / n)
            self._on_reading((self._acc_bin + 0.5) / self.q["acc_resample_hz"], sample)
            self._acc_sum = None
        if self._acc_sum is None:
            self._acc_bin, self._acc_sum = bin_, [0.0, 0.0, 0.0, 0]
        self._acc_sum[0] += v["ax"]
        self._acc_sum[1] += v["ay"]
        self._acc_sum[2] += v["az"]
        self._acc_sum[3] += 1

    def _on_reading(self, t, sample):
        self.acc.append((t, sample))
        while self.acc and self.acc[0][0] < t - self.window_s - 5:
            self.acc.popleft()
        if self.capture is not None:
            phase, readings = self.capture
            readings.append(sample)
            if len(readings) >= CALIBRATION_READINGS:
                self._finish_capture(phase, readings)
        elif self.neutral is None and len(self.acc) >= CALIBRATION_READINGS:
            self.neutral = _mean_sample([s for _, s in list(self.acc)[:CALIBRATION_READINGS]])
            self.calibration = "auto"
            self.calibration_message = "Assumed the wearer stood upright for the first second. Calibrate to be sure."

    def _add_rr(self, t, values, source):
        rr = values.get("rr_ms") or []
        if not rr or not self._worn(t):
            return False
        wrist = any(source.startswith(w) for w in WRIST_SOURCES)
        # A notification can carry several beats: the last one ends at t.
        beat_t = t - sum(rr[1:]) / 1000
        last = self.beats[-1][0] if self.beats else -math.inf
        added = False
        for i, interval in enumerate(rr):
            if i:
                beat_t += interval / 1000
            if beat_t > last:
                self.beats.append((beat_t, interval, wrist))
                last, added = beat_t, True
        while self.beats and self.beats[0][0] < t - self.q["hrv_window_seconds"] - 30:
            self.beats.popleft()
        return added

    # ------------------------------------------------------------------ calibration
    def start_capture(self, phase: str):
        if phase not in ("neutral", "forward"):
            raise ValueError("phase must be neutral or forward")
        if phase == "forward" and self.neutral is None:
            raise ValueError("capture the neutral pose first")
        self.capture = (phase, [])
        self.calibration_message = ("Stand upright and still" if phase == "neutral"
                                    else "Lean forward slightly and hold")

    def set_calibration(self, neutral, forward=None):
        n = dbr.GravitySample(*neutral)
        if forward is not None:
            f = dbr.GravitySample(*forward)
            if dbr.tilt_angle_deg(f, n) < MIN_FORWARD_LEAN_DEG:
                raise ValueError(f"forward pose must lean at least {MIN_FORWARD_LEAN_DEG:g} degrees from neutral")
            self.frame = dbr.calibrate_axes(n, f)
        else:
            self.frame = None
        self.neutral, self.capture = n, None
        self.calibration = "two_phase" if forward is not None else "neutral"
        self.calibration_message = None
        self.still_since = None

    def _finish_capture(self, phase, readings):
        mean = _mean_sample(readings)
        self.capture = None
        if phase == "neutral":
            self.neutral, self.frame, self.calibration = mean, None, "neutral"
            self.calibration_message = "Neutral pose saved. Now lean forward slightly to finish."
            return
        if dbr.tilt_angle_deg(mean, self.neutral) < MIN_FORWARD_LEAN_DEG:
            self.calibration_message = (f"Forward lean was under {MIN_FORWARD_LEAN_DEG:g} degrees; "
                                        "lean a little further and try again.")
            return
        self.frame, self.calibration = dbr.calibrate_axes(self.neutral, mean), "two_phase"
        self.calibration_message = "Posture calibrated."

    def pitch(self, sample):
        """Forward-lean angle in degrees from the calibrated neutral pose (signed when two-phase)."""
        if self.frame is not None:
            return dbr.pitch_deg(sample, self.frame)
        return dbr.tilt_angle_deg(sample, self.neutral)

    # ------------------------------------------------------------------ features
    def compute(self, end: float) -> dict:
        start = end - self.window_s
        f = {"window_start": start, "window_end": end, "_reasons": {}, "_warming": {},
             "session.minutes": (end - self.session_start) / 60,
             "session.minute_index": int((end - self.session_start) // 60)}
        self._posture(f, start, end)
        self._hrv(f, end)
        self._wrist(f, end)
        self._baseline(f, end)
        self._environment(f, end)
        return f

    def _posture(self, f, start, end):
        readings = [(t, s) for t, s in self.acc if start < t <= end]
        if not readings:
            f["_reasons"]["posture"] = "No accelerometer data in this window."
            return
        if self.neutral is None:
            f["_reasons"]["posture"] = "Posture not calibrated yet."
            return
        per_second = {}
        for t, s in readings:
            per_second.setdefault(math.floor(t), []).append((t, s))
        subwindows, causes, still = [], [], self.still_since
        for second in sorted(per_second):
            rows = per_second[second]
            if len(rows) < self.q["posture_min_readings_per_second"]:
                continue
            pitches = [self.pitch(s) for _, s in rows]
            chunk = pd.DataFrame({"Timestamp": [t for t, _ in rows], "Y_Pitch": pitches})
            chunk["reading_bad"] = (chunk["Y_Pitch"] > READING_BAD_THRESHOLD_DEG).astype(int)
            features = _featurize_window(chunk)
            features["condition_with"] = 0  # the exoskeleton condition has no live value; 0 was the majority
            features["t_end"] = second + 1
            subwindows.append(features)
            if self.frame is not None:
                stats = dbr.compute_window_stats([s for _, s in rows], self.neutral, self.frame)
                causes.append(dbr.classify_cause(stats))
                moving = stats.std_dax + stats.std_day + stats.std_daz > dbr.STATIC_STD_G
            else:
                moving = max(pitches) - min(pitches) > 2.0
                if max(pitches) > READING_BAD_THRESHOLD_DEG:
                    causes.append(dbr.CAUSE_FORWARD_BENDING)
            still = None if moving else (still if still is not None else second)
        self.still_since = still
        if len(subwindows) < self.q["posture_min_seconds"]:
            f["_reasons"]["posture"] = (f"Only {len(subwindows)} s of usable accelerometer data "
                                        f"(needs {self.q['posture_min_seconds']}).")
            return
        active = [c for c in causes if c != dbr.CAUSE_NEUTRAL]
        pitches = [s["mean"] for s in subwindows]
        f.update({"posture.subwindows": subwindows,
                  "posture.pitch_mean": sum(pitches) / len(pitches),
                  "posture.pitch_max": max(s["max"] for s in subwindows),
                  "posture.seconds_over_20": sum(s["max"] > 20 for s in subwindows),
                  "posture.seconds_over_45": sum(s["max"] > 45 for s in subwindows),
                  "posture.cause": max(set(active), key=active.count) if active else None,
                  "posture.still_seconds": end - still if still is not None else 0.0,
                  "posture.calibration": self.calibration})

    def _hrv(self, f, end):
        window = [(t, rr, wrist) for t, rr, wrist in self.beats if end - self.q["hrv_window_seconds"] < t <= end]
        if not window:
            f["_reasons"]["hrv"] = "No heartbeats in the last minute."
            return
        wrist = any(w for _, _, w in window)
        intervals = [rr for _, rr, _ in window]
        if wrist:
            keep = clean_wrist_beats(intervals, self.q["wrist_beat_tolerance"], self.q["wrist_beat_neighbours"])
            clean = [v for v, k in zip(intervals, keep) if k]
            fraction = len(clean) / len(intervals)
            if fraction < self.q["wrist_min_clean_fraction"]:
                f["_reasons"]["hrv"] = f"Only {fraction:.0%} of wrist beats were clean (needs 60%)."
                return
        else:
            clean = [float(v) for v in clean_rr(intervals)]
        if len(clean) < self.q["hrv_min_beats"]:
            f["_reasons"]["hrv"] = f"{len(clean)} clean beats in the last minute (needs {self.q['hrv_min_beats']})."
            return
        f.update({"hrv.hr": float(60000 / (sum(clean) / len(clean))), "hrv.rmssd": float(hrv_rmssd(clean)),
                  "hrv.sdnn": float(hrv_sdnn(clean)), "hrv.beats": len(clean),
                  "hrv.clean_fraction": len(clean) / len(intervals),
                  "hrv.source": "wrist" if wrist else "chest"})

    def _wrist(self, f, end):
        eda = [v for t, v in self.eda_points if end - 60 < t <= end]
        temp = [v for t, v in self.temp_points if end - 60 < t <= end]
        if eda and sum(eda) / len(eda) >= self.q["eda_floor_us"]:
            f["eda.mean_us"] = sum(eda) / len(eda)
            f["eda.scr_per_min"] = scr_per_minute([(t, v) for t, v in self.eda_points if end - 60 < t <= end],
                                                  self.q["scr_min_amplitude_us"])
        if temp:
            f["temp.mean_c"] = sum(temp) / len(temp)
        wear = [w for t, w in self.wear if end - self.window_s < t <= end]
        f["wear.fraction"] = sum(wear) / len(wear) if wear else None

        settle = self.q.get("wrist_settle_seconds", 0)
        if self.wrist_on is not None and end - self.wrist_on < settle:
            # Skin temperature climbs for several minutes after the band goes on and EDA needs skin
            # contact to stabilise; both wrist models read these against the wearer's own past, so they wait.
            f["_warming"]["eda"] = (f"Skin temperature is settling after the wrist band went on "
                                    f"({(end - self.wrist_on) / 60:.1f} of {settle / 60:.0f} min).")
            return
        features, reason = self.signals.features(end * 1000, "rolling-z")
        if features is None:
            f["_reasons"]["eda"] = reason
        else:
            f["eda.window_features"] = features
        # Cognitive load was trained on EDA and temperature min-max scaled over each whole recording.
        lo_e, hi_e = self.wrist_range["eda"]
        lo_t, hi_t = self.wrist_range["temp"]
        if eda and temp and hi_e > lo_e and hi_t > lo_t and "eda.mean_us" in f:
            f["eda.minmax"] = {"eda": (sum(eda) / len(eda) - lo_e) / (hi_e - lo_e),
                               "temp": (sum(temp) / len(temp) - lo_t) / (hi_t - lo_t)}
        elif eda and temp:
            f["_reasons"].setdefault("eda", "Waiting for the EDA / temperature range to open up.")

    def _baseline(self, f, end):
        """Personal rolling baseline: the wearer's median over the last 20 minutes, the current minute
        excluded (Team 3). Used by the frustration cause rules' % changes."""
        cfg = self.config["baselines"]
        current = {"eda": f.get("eda.mean_us"), "scr": f.get("eda.scr_per_min"), "hr": f.get("hrv.hr"),
                   "rmssd": f.get("hrv.rmssd"), "sdnn": f.get("hrv.sdnn")}
        history = [(t, m) for t, m in self.recent if end - cfg["recent_history_seconds"] <= t <= end - 60]
        baseline = {}
        if history and end - history[0][0] >= cfg["recent_min_seconds"]:
            for key in current:
                seen = [m[key] for _, m in history if m.get(key) is not None]
                if seen:
                    baseline[key] = median(seen)
        f["baseline.recent"] = baseline or None
        f["signals.current"] = current
        self.recent.append((end, current))
        while self.recent and self.recent[0][0] < end - cfg["recent_history_seconds"]:
            self.recent.popleft()

    def _environment(self, f, end):
        if self.env and end - self.env[0] <= 1800:
            air, rh = self.env[1].get("air_temp_c"), self.env[1].get("humidity_pct")
            f["env.air_temp_c"], f["env.humidity_pct"] = air, rh
            if air is not None and rh is not None:
                f["env.heat_index_c"] = heat_index_c(air, rh)
        if self.context and end - self.context[0] <= 300:
            f["context.task"] = self.context[1]


def _mean_sample(samples):
    n = len(samples)
    return dbr.GravitySample(sum(s.ax for s in samples) / n, sum(s.ay for s in samples) / n,
                             sum(s.az for s in samples) / n)
