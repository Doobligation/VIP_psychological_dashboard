"""Synthetic raw samples in CHAP's shared input format, for tests."""
from __future__ import annotations

import math
import random

from chap.config import load_config
from chap.engine import CHAPEngine
from chap.store import Store

T0 = 1_764_790_000.0  # 2025-12-03 19:26:40 UTC, a multiple of 10 s


def engine(**overrides) -> CHAPEngine:
    return CHAPEngine(load_config(overrides=overrides) if overrides else None, Store(":memory:"))


def acc(t0, seconds, angle=0.0, hz=20, seed=0, sway=1.0):
    """Chest accelerometer leaning `angle` degrees forward (a function of t or a number)."""
    rng = random.Random(seed)
    out = []
    for i in range(int(seconds * hz)):
        t = t0 + i / hz
        a = math.radians((angle(t) if callable(angle) else angle) + rng.gauss(0, sway))
        out.append({"stream": "acc", "t": round(t, 3), "ax": math.sin(a) + rng.gauss(0, 0.05),
                    "ay": rng.gauss(0, 0.006), "az": math.cos(a)})
    return out


def heart(t0, seconds, hr=72.0, sd=35.0, seed=1):
    """One rr sample per beat; hr and sd may be functions of t."""
    rng = random.Random(seed)
    out, t = [], t0
    while t < t0 + seconds:
        h = hr(t) if callable(hr) else hr
        s = sd(t) if callable(sd) else sd
        rr = max(330.0, 60000 / h + rng.gauss(0, s))
        t += rr / 1000
        out.append({"stream": "rr", "t": round(t, 3), "rr_ms": [round(rr, 1)], "hr": round(60000 / rr, 1)})
    return out


def wrist(t0, seconds, eda=2.0, temp=33.5, seed=2):
    """EDA and skin temperature at 1 Hz; eda / temp may be functions of t."""
    rng = random.Random(seed)
    out = []
    for i in range(int(seconds)):
        t = t0 + i
        out.append({"stream": "eda", "t": t, "eda": round((eda(t) if callable(eda) else eda) + rng.gauss(0, 0.01), 4)})
        out.append({"stream": "temp", "t": t, "temp": round((temp(t) if callable(temp) else temp) + rng.gauss(0, 0.005), 4)})
    return out


def upright_calibration(e, pid):
    e.calibrate_posture(pid, neutral=(0.0, 0.0, 1.0), forward=(math.sin(math.radians(30)), 0.0, math.cos(math.radians(30))))


def all_streams(t0, seconds, angle=0.0, hr=72.0, sd=35.0, eda=2.0, temp=33.5):
    return sorted(acc(t0, seconds, angle) + heart(t0, seconds, hr, sd) + wrist(t0, seconds, eda, temp),
                  key=lambda s: s["t"])
