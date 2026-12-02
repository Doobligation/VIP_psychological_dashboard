const root = document.getElementById('integrated-monitor');
root.innerHTML = `
  <h2>Live fatigue &amp; feedback</h2>
  <p>Connect the Polar H10 in the Posture tab to monitor posture and fatigue together. Fatigue needs approximately four minutes of heartbeats to establish your baseline.</p>
  <div class="pill-row"><span class="pill" id="fatigue-source">Waiting for sensor</span><span class="pill" id="fatigue-risk">Fatigue: pending</span></div>
  <p id="fatigue-metrics">Heart rate — · RMSSD — · SDNN —</p>
  <p id="fatigue-cause"></p>
  <p id="frustration-input-status"></p>
  <button type="button" id="enable-feedback">Enable spoken feedback</button>
  <div id="combined-feedback" aria-live="polite">No feedback yet.</div>
  <details><summary>Task context for frustration rules</summary>
    <p>Enter observations for the live Empatica participant. These apply to new samples for five minutes; renew them when needed. Zero means observed none.</p>
    <form id="context-form" class="controls">
      <label>Participant ID<input name="participant_id" required placeholder="Match live participant ID"></label>
      <label>Repeated failures<input name="repeated_failures" type="number" min="0" value="0" required></label>
      <label>Schedule delay (%)<input name="delay_pct" type="number" min="0" value="0" required></label>
      <label>Interruptions<input name="interruptions" type="number" min="0" value="0" required></label>
      <label>Waiting (minutes)<input name="waiting_min" type="number" min="0" value="0" required></label>
      <label>Clarification requests<input name="clarification_requests" type="number" min="0" value="0" required></label>
      <button type="submit">Apply task context</button>
    </form><p id="context-result" role="status"></p>
  </details>`;
let speaking = false, lastId = null;
const fmt = (x, suffix='') => Number.isFinite(x) ? `${x.toFixed(1)}${suffix}` : '—';
document.getElementById('enable-feedback').onclick = () => {
  if (!('speechSynthesis' in window)) {
    document.getElementById('enable-feedback').textContent = 'Speech unavailable in this browser';
    return;
  }
  speaking = !speaking;
  if (!speaking) speechSynthesis.cancel();
  document.getElementById('enable-feedback').textContent = speaking ? 'Mute spoken feedback' : 'Enable spoken feedback';
};
document.getElementById('context-form').onsubmit = async event => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(event.target));
  try {
    const response = await fetch('/api/task-context', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
    const body = await response.json();
    document.getElementById('context-result').textContent = response.ok ? 'Saved for the next new wearable sample. Valid for five minutes.' : body.error;
  } catch { document.getElementById('context-result').textContent = 'Could not save. Check the server connection.'; }
};
async function refresh() {
  try {
    const [fatigue, feedback, live] = await Promise.all(['/api/fatigue/latest','/api/feedback','/api/live-status'].map(async url => {
      const response = await fetch(url, {cache:'no-store'});
      if (!response.ok) throw new Error('HTTP error');
      return response.json();
    }));
    const f = fatigue.fatigue;
    document.getElementById('fatigue-source').textContent = `${fatigue.source === 'simulation' ? 'SIMULATION' : 'Polar H10'} · ${f.status}`;
    document.getElementById('fatigue-risk').textContent = `Fatigue: ${f.status === 'ok' ? f.label : 'pending'}`;
    document.getElementById('fatigue-metrics').textContent = `Heart rate ${fmt(f.hr,' bpm')} · RMSSD ${fmt(f.rmssd,' ms')} · SDNN ${fmt(f.sdnn,' ms')}`;
    document.getElementById('fatigue-cause').textContent = f.status === 'ok' ? `Consecutive High: ${f.occurrence || 0}/3 · ${f.cause || 'No cause matched'}` : '';
    const sample = live.liveLatestSample;
    const fr = sample?.predictions?.frustration;
    document.getElementById('frustration-input-status').textContent = sample ? `Frustration (${sample.participant_id}): ${fr?.ready ? fr.label : fr?.reason || 'pending'} · ${sample.note || ''}` : 'Empatica: waiting for a live stream.';
    if (lastId !== null) {
      for (const event of feedback.events.filter(e => e.id > lastId)) {
        document.getElementById('combined-feedback').textContent = `${event.track}: ${event.text}`;
        if (speaking && Date.now()/1000-event.created_at < 15) speechSynthesis.speak(new SpeechSynthesisUtterance(event.text));
      }
    } else if (feedback.events.length) {
      const event = feedback.events.at(-1);
      document.getElementById('combined-feedback').textContent = `${event.track}: ${event.text}`;
    }
    lastId = feedback.last_id;
  } catch {
    document.getElementById('fatigue-source').textContent = 'Server unavailable';
    document.getElementById('fatigue-risk').textContent = 'Fatigue: unavailable';
  }
  setTimeout(refresh, 1000);
}
refresh();
