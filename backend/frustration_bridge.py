"""AutoRobotics coach adapted to the dashboard's minute-level feed."""
from speak_biomarker_labels import VoiceCoach, CAUSE_MESSAGES, COACH_MESSAGES, sample_time
from feedback_bus import bus

class FrustrationBridge:
    def __init__(self):
        self.coach = VoiceCoach()
        self.participant = self.timestamp = None

    def update(self, sample):
        now = sample_time(sample)
        pid = sample.get('participant_id')
        if pid != self.participant or (self.timestamp and (now-self.timestamp).total_seconds() > 90):
            self.coach = VoiceCoach()
            self.timestamp = None
        if self.timestamp and now <= self.timestamp:
            return
        self.participant, self.timestamp = pid, now
        key, ctx = self.coach.evaluate(sample, now)
        if key:
            templates = CAUSE_MESSAGES.get('en', {}).get(ctx.get('cause'), {}).get(key) or COACH_MESSAGES['en'][key]
            bus.publish('frustration', templates[0].format(name='', **ctx), key)
