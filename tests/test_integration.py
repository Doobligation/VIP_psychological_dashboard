import math
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
import pytest
from fatigue_bridge import FatigueBridge
from feedback_bus import FeedbackBus
from frustration_bridge import FrustrationBridge
from biomarker_runtime import LiveBiomarkerPredictor
from posture_live_bridge import PostureLiveBridge

ROOT = Path(__file__).resolve().parent.parent

def test_real_posture_model_predicts_from_accelerometer():
    bridge = PostureLiveBridge()
    bridge.set_connected(True)
    bridge.start_session()
    for i in range(50):
        bridge.add_reading(i/10, 0, 0, 1)
    state = bridge.get_latest()
    assert state['status'] == 'running'
    assert state['mode'] == 'ml'
    assert state['risk']['label'] in ('low','medium','high')

def test_fatigue_disconnect_and_stale_reset():
    bridge = FatigueBridge()
    bridge.set_connected(True)
    for i in range(100):
        bridge.add_packet({'t':i, 'hr':75, 'rr_ms':[800 + (i%2)*30]})
    assert bridge.last_t == 99
    bridge.add_packet({'t':99, 'hr':75, 'rr_ms':[800]})
    assert bridge.last_t == 99
    bridge.add_packet({'t':120, 'hr':75, 'rr_ms':[800]})
    assert bridge.engine.first_t == 120
    bridge.last_wall = time.time()-20
    assert bridge.get_latest()['fatigue']['status'] == 'not updating'
    bridge.set_connected(False)
    assert bridge.engine.baseline is None
    assert bridge.get_latest()['fatigue']['status'] == 'disconnected'

def test_invalid_beats_do_not_mutate_state():
    bridge = FatigueBridge()
    bridge.set_connected(True)
    with pytest.raises(ValueError):
        bridge.add_packet({'t':float('nan'), 'hr':75, 'rr_ms':[800]})
    assert bridge.last_t is None

def test_frustration_real_rules_missing_inputs_and_high():
    predictor = LiveBiomarkerPredictor(ROOT/'models')
    now = datetime.now()
    base = dict(participant_id='TEST', eda=1, scr=10, hr=75, pulse_rate=75, rmssd=45, sdnn=55,
                temp=32, repeated_failures=0, delay_pct=0, interruptions=0, waiting_min=0, clarification_requests=0)
    for i in range(3):
        sample = dict(base, eda_time=(now+timedelta(minutes=i)).isoformat())
        assert not predictor.update(sample)['frustration']['ready']
    high = dict(base, eda=1.5, scr=15, hr=95, rmssd=28, sdnn=30, repeated_failures=6,
                eda_time=(now+timedelta(minutes=3)).isoformat())
    prediction = predictor.update(high)['frustration']
    assert prediction['label'].lower() == 'high'
    high['rmssd'] = None
    high['eda_time'] = (now+timedelta(minutes=4)).isoformat()
    assert predictor.update(high)['frustration']['label'] is None

def test_frustration_bridge_deduplicates_and_resets():
    b = FrustrationBridge()
    events = FeedbackBus()
    now = datetime.now()
    def sample(i, label, pid='ONE'):
        return dict(participant_id=pid, eda_time=(now+timedelta(minutes=i)).isoformat(),
                    predictions={'frustration':{'label':label,'ready':True,'confidence':None}})
    with patch('frustration_bridge.bus',events):
        b.update(sample(0,'high')); b.update(sample(0,'high'))
        b.update(sample(1,'high'))
        assert not events.snapshot()['events']
        b.update(sample(2,'medium')); b.update(sample(3,'high')); b.update(sample(4,'high'))
        assert not events.snapshot()['events']
        b.update(sample(5,'high'))
        assert len(events.snapshot()['events']) == 1
        b.update(sample(6,'high','TWO'))
        assert b.coach.s.frustration_rule.occurrence == 1
