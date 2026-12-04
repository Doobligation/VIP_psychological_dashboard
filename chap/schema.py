"""The shared CHAP data format: sensor samples in, model outputs out.

INPUT (POST /api/ingest and /predict) -- one object per participant:

    {"participant_id": "W01", "mode": "live", "source": "polar-h10",
     "samples": [{"stream": "acc",  "t": 1764790000.10, "ax": 0.02, "ay": -0.01, "az": 0.99},
                 {"stream": "rr",   "t": 1764790000.95, "rr_ms": [812, 790], "hr": 74},
                 {"stream": "eda",  "t": 1764790001.00, "eda": 1.23},
                 {"stream": "temp", "t": 1764790001.00, "temp": 33.1},
                 {"stream": "wear", "t": 1764790001.00, "worn": true},
                 {"stream": "env",  "t": 1764790001.00, "air_temp_c": 31.0, "humidity_pct": 60}]}

    t is Unix time in seconds (UTC). STREAMS below lists units, expected rates and valid ranges.
    mode: live (real sensors, alerts delivered), demo (simulated or replayed, alerts delivered and
    labelled as demo), batch (real data arriving late, e.g. Empatica 30-minute uploads: alerts are
    recorded as "would have alerted" and never delivered).

OUTPUT -- one record per model per window, the format every team's adapter returns:

    {participant_id, timestamp_utc, timestamp_est, date, model, version, label, score, risk_level,
     risk_name, top_features, status, reason, cause, cause_label, window_start, window_end, details}

    timestamp_est is US Eastern time (EST, or EDT in summer); date is the Eastern calendar date.
    status: ok | warming_up (baseline or history still filling) | unavailable (sensor or model
    missing; reason says which). label, score and risk_level are null unless status is ok.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
import re
from zoneinfo import ZoneInfo

from .risk import risk_name

EASTERN = ZoneInfo("America/New_York")
MODES = ("live", "demo", "batch")
PARTICIPANT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")
EARLIEST_T = 946684800  # 2000-01-01

# stream -> {field: (unit, low, high)}; rate is what the features expect (resampled if faster).
STREAMS = {
    "acc": {"rate": "10 Hz after 100 ms averaging (Polar H10 streams 100 Hz)", "source": "chest accelerometer",
            "fields": {"ax": ("g", -16, 16), "ay": ("g", -16, 16), "az": ("g", -16, 16)}},
    "rr": {"rate": "each heartbeat notification, about 1 Hz", "source": "Polar H10 RR or wrist systolic peaks",
           "fields": {"hr": ("bpm", 20, 240)}, "list": {"rr_ms": ("ms", 250, 2500, 64)}},
    "eda": {"rate": "1-4 Hz", "source": "wrist electrodermal activity (Empatica EmbracePlus)",
            "fields": {"eda": ("uS", -1, 100)}},
    "temp": {"rate": "1 Hz", "source": "wrist skin temperature", "fields": {"temp": ("C", 0, 45)}},
    "wear": {"rate": "1 Hz or per minute", "source": "device wear detection", "fields": {}, "flags": ("worn",)},
    "env": {"rate": "any; optional", "source": "site weather station or manual entry",
            "fields": {"air_temp_c": ("C", -40, 60), "humidity_pct": ("%", 0, 100)}},
}


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_participant(pid) -> str:
    if not isinstance(pid, str) or not PARTICIPANT_ID.match(pid):
        raise ValueError("participant_id must be 1-40 letters, digits, '.', '_' or '-' (use an anonymised ID)")
    return pid


def parse_sample(raw: dict, now: float | None = None) -> tuple[str, float, dict]:
    """Validate one sample -> (stream, t, values). Raises ValueError with a readable message."""
    if not isinstance(raw, dict):
        raise ValueError("each sample must be an object")
    stream = raw.get("stream")
    spec = STREAMS.get(stream)
    if spec is None:
        raise ValueError(f"unknown stream {stream!r}; expected one of {sorted(STREAMS)}")
    t = raw.get("t")
    latest = (now if now is not None else datetime.now(timezone.utc).timestamp()) + 86400
    if not _finite(t) or not EARLIEST_T <= t <= latest:
        raise ValueError(f"{stream}: t must be Unix seconds (UTC) between 2000 and tomorrow")
    values = {}
    for name, (unit, low, high) in spec["fields"].items():
        value = raw.get(name)
        if value is None and stream in ("env", "rr"):
            continue
        if not _finite(value) or not low <= value <= high:
            raise ValueError(f"{stream}.{name} must be a number in {low}..{high} {unit}")
        values[name] = float(value)
    for name, (unit, low, high, most) in spec.get("list", {}).items():
        items = raw.get(name)
        if not isinstance(items, list) or len(items) > most or not all(_finite(v) and low <= v <= high for v in items):
            raise ValueError(f"{stream}.{name} must be a list of at most {most} numbers in {low}..{high} {unit}")
        values[name] = [float(v) for v in items]
    for name in spec.get("flags", ()):
        if not isinstance(raw.get(name), bool):
            raise ValueError(f"{stream}.{name} must be true or false")
        values[name] = raw[name]
    if stream == "env" and not values:
        raise ValueError("env needs air_temp_c and/or humidity_pct")
    return stream, float(t), values


def clock(t: float) -> dict:
    """The two clocks every output carries, plus the Eastern calendar date."""
    utc = datetime.fromtimestamp(t, timezone.utc)
    eastern = utc.astimezone(EASTERN)
    return {"timestamp_utc": utc.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "timestamp_est": eastern.isoformat(timespec="seconds"),
            "date": eastern.date().isoformat()}


@dataclass
class ModelOutput:
    participant_id: str
    model: str
    version: str
    window_start: float
    window_end: float
    status: str = "ok"                    # ok | warming_up | unavailable
    label: str | None = None              # the model's own class: low / medium / high
    score: float | None = None            # 0..1 on the CHAP scale (chap.risk)
    risk_level: int | None = None         # 1 Low, 2 Moderate, 3 High, 4 Critical
    top_features: list = field(default_factory=list)
    reason: str | None = None
    cause: str | None = None
    cause_label: str | None = None
    details: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict:
        out = asdict(self)
        out.update(clock(self.window_end), risk_name=risk_name(self.risk_level))
        if self.score is not None:
            out["score"] = round(self.score, 4)
        return out
