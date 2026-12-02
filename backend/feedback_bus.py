"""Shared bounded event feed for all three pathways; speech runs in the browser."""
from collections import deque
from threading import Lock
import time

class FeedbackBus:
    def __init__(self):
        self.lock = Lock()
        self.events = deque(maxlen=100)
        self.sequence = 0

    def publish(self, track, text, kind='feedback'):
        with self.lock:
            self.sequence += 1
            event = dict(id=self.sequence, track=track, text=text, kind=kind, created_at=time.time())
            self.events.append(event)
            return event

    def snapshot(self):
        with self.lock:
            return {'events': list(self.events), 'last_id': self.sequence}

bus = FeedbackBus()
