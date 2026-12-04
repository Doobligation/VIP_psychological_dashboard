"""Load and check config/chap.json, the one place CHAP's settings live."""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = ROOT / "config" / "chap.json"
MODEL_NAMES = ("posture", "fatigue", "frustration", "cognitive_load")


def load_config(path: Path | str | None = None, overrides: dict | None = None) -> dict:
    config = json.loads(Path(path or CONFIG_FILE).read_text(encoding="utf-8"))
    if overrides:
        _merge(config, overrides)
    validate(config)
    return config


def _merge(base: dict, extra: dict) -> None:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def validate(config: dict) -> None:
    if config.get("schemaVersion") != 1:
        raise ValueError("config/chap.json: unsupported schemaVersion")
    window = config["window"]
    if not 0 < window["step_seconds"] <= window["seconds"]:
        raise ValueError("window.step_seconds must be positive and no longer than window.seconds")
    if window["max_gap_seconds"] < window["step_seconds"]:
        raise ValueError("window.max_gap_seconds must be at least one step")
    models = config["models"]
    if set(models) != set(MODEL_NAMES):
        raise ValueError(f"models must be exactly {MODEL_NAMES}")
    if any(m["weight"] <= 0 for m in models.values()):
        raise ValueError("model weights must be positive")
    for rule in config["fusion"]["rules"]:
        if rule["effect"] not in ("escalate", "at_least_high"):
            raise ValueError(f"fusion rule {rule['id']}: unknown effect")
        if not set(rule["when"]) <= set(MODEL_NAMES) or not all(1 <= v <= 4 for v in rule["when"].values()):
            raise ValueError(f"fusion rule {rule['id']}: 'when' needs model names and levels 1-4")
    alerts = config["alerts"]
    if not alerts["adaptive_min_consecutive"] <= alerts["consecutive_windows"] <= alerts["adaptive_max_consecutive"]:
        raise ValueError("alerts.consecutive_windows must lie inside the adaptive range")
