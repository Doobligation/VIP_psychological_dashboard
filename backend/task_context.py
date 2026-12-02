"""Short-lived, participant-specific task observations shared with the S3 poller."""
import json
import math
import os
import time
from pathlib import Path
from threading import Lock
PATH = Path(__file__).resolve().parent.parent / 'task_context.json'
KEYS = ('repeated_failures', 'delay_pct', 'interruptions', 'waiting_min', 'clarification_requests')
_lock = Lock()

def save(body):
    pid = body.get('participant_id')
    if not isinstance(pid, str) or not pid.strip():
        raise ValueError('participant_id is required')
    values = {k: float(body[k]) for k in KEYS}
    if not all(math.isfinite(v) and v >= 0 for v in values.values()):
        raise ValueError('task values must be finite and nonnegative')
    record = {'participant_id': pid, 'values': values, 'updated_at': time.time()}
    with _lock:
        tmp = PATH.with_suffix('.tmp')
        tmp.write_text(json.dumps(record))
        os.replace(tmp, PATH)
    return record

def current(pid):
    try:
        record = json.loads(PATH.read_text())
        if record['participant_id'] == pid and 0 <= time.time()-record['updated_at'] <= 300:
            return record['values']
    except (OSError, ValueError, KeyError):
        pass
    return {}
