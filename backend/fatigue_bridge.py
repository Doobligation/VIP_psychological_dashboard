"""One browser Polar connection supplies HR/RR to the AutoRobotics fatigue engine."""
import copy
import math
import threading
import time
from collections import deque
from feedback_engine import FatigueEngine
from feedback_bus import bus

class FatigueBridge:
    def __init__(self):
        self.lock = threading.Lock()
        self.connected = False
        self._reset()

    def _reset(self):
        self.engine = FatigueEngine()
        self.last_t = self.last_packet_t = self.last_wall = self.next_eval = None
        self.history = deque(maxlen=120)
        self.source = 'live'

    def set_connected(self, connected):
        with self.lock:
            if connected != self.connected:
                self._reset()
            self.connected = connected

    def add_packet(self, packet):
        t, hr = float(packet['t']), float(packet['hr'])
        rr = packet['rr_ms']
        if not isinstance(rr, list) or len(rr) > 64 or not all(math.isfinite(float(x)) and 250 <= float(x) <= 2500 for x in rr):
            raise ValueError('rr_ms must be an array of RR intervals in milliseconds (250–2500)')
        if not math.isfinite(t) or not math.isfinite(hr) or not 20 <= hr <= 240:
            raise ValueError('invalid heartbeat timestamp or heart rate')
        with self.lock:
            if not self.connected or not rr:
                return
            if self.last_packet_t is not None and t <= self.last_packet_t:
                return
            if self.last_packet_t is not None and t - self.last_packet_t > 15:
                self._reset()  # do not join a High streak across a missing-data interval
            self.last_packet_t = t
            self.last_wall = time.time()
            # RR notifications can contain several beats: timestamp each separately.
            beat_t = t - sum(float(x) for x in rr[1:]) / 1000
            for i, interval in enumerate(rr):
                if i:
                    beat_t += float(interval) / 1000
                if self.last_t is not None and beat_t <= self.last_t:
                    continue
                self.engine.add_beat(beat_t, hr, float(interval))
                self.last_t = beat_t
            if self.next_eval is None or t >= self.next_eval:
                self.next_eval = t + 5
                decision = self.engine.evaluate(t)
                self.history.append({'t': t, **copy.deepcopy(self.engine.state)})
                if decision:
                    bus.publish('fatigue', decision.message)
                    self.engine.mark_spoken(decision)

    def get_latest(self):
        with self.lock:
            age = time.time() - self.last_wall if self.last_wall else None
            stale = age is not None and age > 15
            state = copy.deepcopy(self.engine.state)
            if not self.connected:
                state = {'status': 'disconnected'}
            elif stale:
                state = {'status': 'not updating'}
            return {'connected': self.connected, 'source': self.source, 'stale': stale,
                    'age_s': age, 'fatigue': state, 'history': list(self.history)}

bridge = FatigueBridge()
