"""Synthetic inputs through the real merged engines (60 sensor seconds/second)."""
import math
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from biomarker_runtime import LiveBiomarkerPredictor
from polar_simulator import simulated_events


def start_demo(dashboard, posture, fatigue):
    def run():
        while True:
            predictor = LiveBiomarkerPredictor(Path(__file__).resolve().parent.parent/'models')
            posture.set_connected(False)
            posture.set_connected(True)
            posture.start_session()
            fatigue.set_connected(False)
            fatigue.set_connected(True)
            fatigue.source = 'simulation'
            start = time.monotonic()
            epoch = datetime.now()
            minute = bucket = -1
            for ev in simulated_events():
                t = ev[1]
                if ev[0] == 'beat':
                    fatigue.add_packet({'t': t, 'hr': ev[2], 'rr_ms': [ev[3]]})
                elif int(t*10) != bucket:
                    bucket = int(t*10)
                    # Explicit chest-axis synthetic posture, matching the ML pitch formula.
                    angle = 0 if t < 1 else 20 if t < 2 else 60 if 5 <= t/60 < 10 else 0
                    a = math.radians(angle)
                    posture.add_reading(t, math.sin(a), 0, math.cos(a))
                m = int(t/60)
                if m != minute:
                    minute = m
                    high = 7 <= m < 20 or 30 <= m < 40
                    sample = dict(participant_id='DEMO-P01', eda=1.5 if high else 1.0,
                                  temp=32.0, pulse_rate=95 if high else 75,
                                  hr=95 if high else 75, scr=15 if high else 10,
                                  rmssd=28 if high else 45, sdnn=30 if high else 55,
                                  repeated_failures=6 if high else 0, delay_pct=0,
                                  interruptions=0, waiting_min=0, clarification_requests=0,
                                  eda_time=(epoch+timedelta(minutes=m)).isoformat(),
                                  updated_at=(epoch+timedelta(minutes=m)).isoformat(),
                                  note='SIMULATION — synthetic inputs through the actual prediction engines')
                    sample['predictions'] = predictor.update(sample)
                    dashboard._fetch_latest = lambda sample=sample: sample
                    dashboard.poll_once()
                    wait = start+t/60-time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
    threading.Thread(target=run, daemon=True, name='integrated-demo').start()
