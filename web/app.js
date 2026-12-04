// CHAP site dashboard: crew overview by risk, one worker in detail, alerts, check-ins, models, health.
import {
  MODELS, MODEL_TITLES, RISK, RULE_TITLES, TRACK_TITLES, esc, fmtNum, fmtPct, fmtShort, fmtTime, gauge, get, pill,
  post, session, speak, statusText,
} from './common.js';
import { PolarStream, bluetoothAvailable } from './polar.js';

const $ = (sel) => document.querySelector(sel);
const state = {
  info: null, tab: 'crew', selected: null, site: null, detail: null, lang: 'en', speak: false,
  seenAlerts: null, polar: null, timers: [], expanded: new Set(),
};

const FEATURE_NAMES = {
  // posture (angles in degrees from the calibrated neutral pose, over 1-s sub-windows)
  mean: 'mean lean °', min: 'lowest lean °', max: 'highest lean °', spread: 'lean range °', slope: 'lean change °/s',
  movement_speed: 'movement speed', std: 'lean SD °', median: 'median lean °', bad_fraction_now: 'share of time bent',
  condition_with: 'support device',
  // fatigue
  hr_pct: 'heart rate vs baseline %', rmssd_pct: 'RMSSD vs baseline %', sdnn_pct: 'SDNN vs baseline %',
  // frustration (EDA / skin temperature against the wearer's recent past)
  eda_mean: 'EDA level', eda_std: 'EDA variability', eda_slope: 'EDA trend', eda_range: 'EDA range', eda_peaks: 'skin responses /min',
  eda_peaks_small: 'small skin responses /min', eda_absdiff: 'EDA jitter', eda_last: 'EDA last 10 s', eda_skew: 'EDA skew',
  temp_mean: 'skin temp vs recent', temp_slope: 'skin temp trend', temp_std: 'skin temp variability',
  // cognitive load (session-scaled)
  eda: 'EDA (session-scaled)', temp: 'skin temp (session-scaled)', minute_index: 'minutes into session',
};

// ------------------------------------------------------------------ start
async function init() {
  state.lang = localStorage.getItem('chap.lang') || 'en';
  state.speak = localStorage.getItem('chap.speak') === '1';
  $('#lang').value = state.lang;
  $('#speak-toggle').checked = state.speak;
  $('#lang').addEventListener('change', (e) => { state.lang = e.target.value; localStorage.setItem('chap.lang', state.lang); refreshDetail(); });
  $('#speak-toggle').addEventListener('change', (e) => { state.speak = e.target.checked; localStorage.setItem('chap.speak', state.speak ? '1' : '0'); });
  document.querySelectorAll('nav.tabs button').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));
  $('#dialog-close').addEventListener('click', () => $('#dialog').close());
  $('#dialog-print').addEventListener('click', () => window.print());
  $('#logout').addEventListener('click', () => { session.clear(); location.reload(); });
  $('#login-form').addEventListener('submit', login);
  window.addEventListener('chap:login-needed', showLogin);

  state.info = await get('/api/session');
  $('#demo-badge').classList.toggle('hidden', !state.info.demo);
  if (state.info.auth_required) {
    $('#logout').classList.remove('hidden');
    if (state.info.who?.role !== 'supervisor') return showLogin();
  }
  start();
}

function start() {
  $('#login').classList.add('hidden');
  $('#tab-crew').classList.remove('hidden');
  state.timers.forEach(clearInterval);
  refreshSite();
  refreshHealth();
  state.timers = [setInterval(refreshSite, 3000), setInterval(refreshDetail, 3000), setInterval(refreshHealth, 5000)];
}

function showLogin() {
  state.timers.forEach(clearInterval);
  document.querySelectorAll('main > section').forEach((s) => s.classList.add('hidden'));
  $('#login').classList.remove('hidden');
}

async function login(e) {
  e.preventDefault();
  try {
    const result = await post('/api/login', { role: 'supervisor', password: $('#password').value });
    session.set(result);
    $('#password').value = '';
    start();
  } catch (error) {
    $('#login-error').textContent = error.message;
  }
}

function showTab(tab) {
  state.tab = tab;
  document.querySelectorAll('nav.tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === tab));
  ['crew', 'checkins', 'models', 'system'].forEach((t) => $(`#tab-${t}`).classList.toggle('hidden', t !== tab));
  if (tab === 'checkins') renderCheckins();
  if (tab === 'models') renderModels();
  if (tab === 'system') renderSystem();
}

function toast(message) {
  const t = document.createElement('div');
  t.className = 'toast';
  t.textContent = message;
  document.body.append(t);
  setTimeout(() => t.remove(), 4000);
}

// ------------------------------------------------------------------ site overview
async function refreshSite() {
  try {
    state.site = await get('/api/site');
  } catch (error) {
    return;
  }
  renderCrew();
  announceAlerts();
  if (!state.selected && state.site.participants.length) select(state.site.participants[0].participant_id);
}

function renderCrew() {
  const { participants, counts, supervisor_needed: needed } = state.site;
  $('#site-time').textContent = participants.length ? `as of ${fmtTime(Date.now() / 1000)} ET` : '';
  $('#counts').innerHTML = [4, 3, 2, 1].map((l) => pill(l, { small: true, label: `${counts[RISK[l].name]} ${RISK[l].name}` })).join('');
  $('#needs-supervisor').innerHTML = needed.length
    ? `<p class="small"><span class="chip warn">Supervisor needed</span> ${needed.map(esc).join(', ')}</p>` : '';
  if (!participants.length) {
    $('#crew').innerHTML = '<div class="empty">No workers yet. Start a sensor, the Empatica bridge, or <code>python run.py --demo</code>.</div>';
    return;
  }
  $('#crew').innerHTML = participants.map((p) => {
    const r = RISK[p.risk_level];
    const sensorsBad = Object.values(p.sensors || {}).some((s) => s.state !== 'ok');
    const models = MODELS.map((m) => {
      const o = p.models[m] || {};
      const lr = RISK[o.risk_level];
      const text = o.status === 'ok' ? lr?.name : o.status === 'warming_up' ? 'warming up' : 'no data';
      return `<span class="mchip" title="${esc(MODEL_TITLES[m])}: ${esc(text)}${o.cause_label ? ` (${esc(o.cause_label)})` : ''}"><i class="${lr && o.status === 'ok' ? lr.cls : ''}"></i>${esc(MODEL_TITLES[m].split(' ')[0])} ${o.status === 'ok' && lr ? lr.icon : '·'}</span>`;
    }).join('');
    const rules = (p.rules || []).map((id) => `<span class="chip rule">${esc(RULE_TITLES[id] || id)}</span>`).join('');
    return `<button class="worker ${r?.cls || ''}${p.participant_id === state.selected ? ' sel' : ''}" data-pid="${esc(p.participant_id)}">
      <span><span class="id">${esc(p.participant_id)}</span> <span class="small muted">${esc(p.mode)} · ${esc(fmtShort(Date.parse(p.timestamp_utc) / 1000))}</span></span>
      <span>${pill(p.risk_level)}</span>
      <span class="models">${models}</span>
      ${rules || p.open_alerts || p.supervisor_needed || sensorsBad ? `<span class="small" style="grid-column:1/-1">${rules}
        ${p.open_alerts ? `<span class="chip">${p.open_alerts} open alert${p.open_alerts > 1 ? 's' : ''}</span>` : ''}
        ${p.supervisor_needed ? '<span class="chip warn">Supervisor</span>' : ''}
        ${sensorsBad ? '<span class="chip">sensor not updating</span>' : ''}</span>` : ''}
    </button>`;
  }).join('');
  $('#crew').querySelectorAll('.worker').forEach((b) => b.addEventListener('click', () => select(b.dataset.pid)));
}

async function announceAlerts() {
  let alerts;
  try { alerts = (await get('/api/alerts?status=open,escalated&limit=50')).alerts; } catch { return; }
  const key = (a) => `${a.id}:${a.tier}`;
  if (state.seenAlerts === null) { state.seenAlerts = new Set(alerts.map(key)); return; }
  for (const a of alerts) {
    if (state.seenAlerts.has(key(a))) continue;
    state.seenAlerts.add(key(a));
    const text = a.text[state.lang] || a.text.en;
    toast(`${a.participant_id} · ${text.title}${a.tier >= 3 ? ' · supervisor needed' : ''}`);
    if (state.speak) speak(`${a.participant_id}. ${text.title}. ${text.message}`, state.lang);
  }
}

// ------------------------------------------------------------------ worker detail
function select(pid) {
  state.selected = pid;
  document.querySelectorAll('.worker').forEach((b) => b.classList.toggle('sel', b.dataset.pid === pid));
  refreshDetail();
}

async function refreshDetail() {
  if (!state.selected || state.tab !== 'crew') return;
  try {
    state.detail = await get(`/api/participants/${encodeURIComponent(state.selected)}?minutes=60`);
  } catch (error) {
    $('#detail').innerHTML = `<div class="card empty">${esc(error.message)}</div>`;
    return;
  }
  renderDetail();
}

function featureRows(top) {
  return (top || []).slice(0, 3).map((f) => {
    let note = '';
    if (f.z != null) note = `${f.z > 0 ? '+' : ''}${fmtNum(f.z, 1)} SD`;
    else if (f.contribution != null) note = `${f.contribution > 0 ? '↑' : '↓'} ${fmtNum(Math.abs(f.contribution), 2)}`;
    else if (f.high_above != null) note = `High > ${f.high_above}`;
    else if (f.high_below != null) note = `High < ${f.high_below}`;
    return `<li><b>${esc(FEATURE_NAMES[f.feature] || f.feature)}</b><span class="mono">${esc(fmtNum(f.value, Math.abs(f.value) >= 10 ? 1 : 2))} <span class="muted">${esc(note)}</span></span></li>`;
  }).join('');
}

function modelCard(name, o, streak) {
  const ok = o && o.status === 'ok';
  const reason = o && !ok ? `<div class="greason">${esc(o.reason || '')}</div>` : '';
  const cause = ok && o.cause_label ? `<div class="gcause">Cause: <b>${esc(o.cause_label)}</b></div>` : '<div class="gcause"></div>';
  const why = ok ? `<ul class="why" title="What drove this window">${featureRows(o.top_features)}</ul>` : '';
  const st = streak ? `<div class="streak">High windows in a row: ${streak.count} / ${streak.needed} to alert</div>` : '';
  return `<div class="gcard">
    <div class="gtitle">${esc(MODEL_TITLES[name])}</div><div class="gver">${esc(o?.version || '')}</div>
    ${gauge(ok ? o.score : null, ok ? o.risk_level : null, { title: MODEL_TITLES[name], sub: statusText(o), muted: !ok })}
    <div class="glevel">${ok ? pill(o.risk_level, { lang: state.lang }) : `<span class="pill none">${esc(statusText(o))}</span>`}</div>
    ${cause}${reason}${why}${st}</div>`;
}

function renderDetail() {
  const d = state.detail;
  const L = d.latest;
  const f = L.fused || {};
  const rules = (f.rules || []).map((r) => `<span class="chip rule" title="${esc(r.effect)}">${esc(r.title || RULE_TITLES[r.id] || r.id)}</span>`).join('');
  const supervisorOpen = d.alerts.some((a) => a.tier >= 3 && ['open', 'escalated', 'acknowledged'].includes(a.status));
  const contributions = f.contributions ? Object.entries(f.contributions).map(([m, v]) => `${MODEL_TITLES[m].split(' ')[0]} ${fmtNum(v, 2)}`).join(' · ') : '';
  const floored = f.floored_by ? `<div class="greason">Raised to at least ${esc(RISK[f.risk_level]?.name)} by ${esc(MODEL_TITLES[f.floored_by] || f.floored_by)}</div>` : '';
  const missing = f.missing?.length ? `<div class="greason">Without: ${f.missing.map((m) => esc(MODEL_TITLES[m])).join(', ')}</div>` : '';
  $('#detail').innerHTML = `
    <div class="card">
      <div class="detail-head">
        <h2>${esc(d.participant_id)}</h2>
        ${pill(f.risk_level, { lang: state.lang })}
        <span class="chip">${esc(L.mode)}</span>
        <span class="small muted">window ending ${esc(fmtTime(L.window_end))} ET · ${esc(L.date)}</span>
        ${supervisorOpen ? '<span class="chip warn">Supervisor notified</span>' : ''}
        <div class="actions">
          <button id="btn-summary">End-of-shift summary</button>
          <button id="btn-calibrate">Posture calibration</button>
          <button id="btn-context">Task &amp; site</button>
        </div>
      </div>
      ${rules ? `<div style="margin-top:8px">Interaction rules: ${rules}</div>` : ''}
      <div class="gauges">
        <div class="gcard combined">
          <div class="gtitle">Combined CHAP risk</div><div class="gver">weighted, with interaction rules</div>
          ${gauge(f.score, f.risk_level, { title: 'Combined', sub: RISK[f.risk_level]?.name, muted: f.status !== 'ok' })}
          <div class="glevel">${pill(f.risk_level, { lang: state.lang })}</div>
          <div class="gcause mono">score ${fmtNum(f.score, 2)}</div>
          ${floored}${missing}
          <div class="greason">${esc(contributions)}</div>
        </div>
        ${MODELS.map((m) => modelCard(m, L.models[m], d.streaks[m])).join('')}
      </div>
    </div>
    <div class="card">
      <div class="card-head"><h2>Last 60 minutes</h2><span class="small muted">composite score with 10–15 min forecast; model levels per 10-s step</span></div>
      <div class="timeline-wrap" id="timeline"></div>
    </div>
    <div class="grid2">
      ${forecastCard(d.forecast)}
      ${breakCard(d.break)}
      ${sensorsCard(d)}
    </div>
    <div class="card"><div class="card-head"><h2>Alerts</h2><span class="small muted">priority: posture, fatigue, combined rules, stress, load · alert after ${d.streaks.posture?.needed ?? 3} High windows</span></div>
      <div class="alerts">${d.alerts.length ? d.alerts.map(alertRow).join('') : '<div class="empty">No alerts.</div>'}</div>
    </div>`;
  renderTimeline($('#timeline'), d.timeline, d.forecast, d.alerts);
  $('#btn-summary').addEventListener('click', () => openSummary(d.participant_id));
  $('#btn-calibrate').addEventListener('click', () => openCalibration(d));
  $('#btn-context').addEventListener('click', () => openContext(d));
  $('#detail').querySelectorAll('[data-ack]').forEach((b) => b.addEventListener('click', () => ack(b.dataset.ack, b.dataset.response)));
  $('#detail').querySelectorAll('[data-events]').forEach((b) => {
    b.addEventListener('click', () => { state.expanded.add(b.dataset.events); showEvents(b.dataset.events, b); });
    if (state.expanded.has(b.dataset.events)) showEvents(b.dataset.events, b);
  });
}

function forecastCard(fc) {
  let body;
  if (fc.status !== 'ok') body = `<p class="muted">${esc(fc.reason)}</p>`;
  else {
    body = `<dl class="kv">
      <dt>Now</dt><dd>${pill(fc.now.risk_level, { small: true })} <span class="mono">${fmtNum(fc.now.score)}</span></dd>
      ${Object.entries(fc.horizons).map(([m, h]) => `<dt>In ${m} min</dt><dd>${pill(h.risk_level, { small: true })} <span class="mono">${fmtNum(h.score)}</span></dd>`).join('')}
      <dt>Trend</dt><dd class="mono">${fc.trend_per_minute >= 0 ? '+' : ''}${fmtNum(fc.trend_per_minute, 3)} / min</dd></dl>
      <p class="small muted">${esc(fc.method)}.${fc.rising ? ' <b>Risk is rising.</b>' : ''}</p>`;
  }
  return `<div class="card"><div class="card-head"><h2>Forecast</h2></div>${body}</div>`;
}

function breakCard(b) {
  const head = b.recommended ? `<p><b>Break recommended: ${b.minutes} min</b></p><ul>${b.reasons.map((r) => `<li>${esc(r)}</li>`).join('')}</ul>`
    : '<p class="muted">No break needed now.</p>';
  return `<div class="card"><div class="card-head"><h2>Break recommender</h2></div>${head}
    <p class="small muted">${fmtNum(b.load_minutes_since_break, 0)} of ${b.load_budget_minutes} min at Moderate+ since ${b.last_break ? `the last break (${esc(b.last_break.timestamp_est.slice(11, 16))})` : 'the start'}.</p></div>`;
}

function sensorsCard(d) {
  const rows = Object.entries(d.sensors || {}).map(([s, v]) => `<tr><td>${esc(s)}</td><td>${esc(v.source || '')}</td>
    <td><span class="dot ${v.state === 'ok' ? 'ok' : 'warn'}"></span> ${esc(v.state)}</td><td class="num">${fmtNum(v.seconds_behind_newest, 0)} s</td></tr>`).join('');
  const cal = d.calibration;
  const env = d.context?.env;
  return `<div class="card"><div class="card-head"><h2>Sensors</h2></div>
    <table><tr><th>stream</th><th>source</th><th>state</th><th class="num">behind</th></tr>${rows || '<tr><td colspan="4" class="muted">none</td></tr>'}</table>
    <p class="small">Posture calibration: <b>${esc(cal.calibration)}</b>${cal.capturing ? ` (capturing ${esc(cal.capturing)}…)` : ''} ${cal.message ? `<span class="muted">${esc(cal.message)}</span>` : ''}</p>
    ${env ? `<p class="small">Site: ${fmtNum(env.air_temp_c, 0)} °C, ${fmtNum(env.humidity_pct, 0)} % humidity</p>` : ''}</div>`;
}

function alertRow(a) {
  const text = a.text[state.lang] || a.text.en || a;
  const closed = ['resolved', 'not_delivered'].includes(a.status);
  const tierText = { 1: 'Tier 1', 2: 'Tier 2 · stronger', 3: 'Tier 3 · supervisor' }[a.tier] || '';
  const actions = !closed && a.status !== 'acknowledged' ? `<button data-ack="${a.id}" data-response="acknowledged" class="small">Acknowledge</button>`
    : '';
  return `<div class="alert tier${a.tier}${closed ? ' closed' : ''}">
    <div class="row1"><span class="title">${esc(text.title)}</span>${pill(a.risk_level, { small: true })}
      <span class="status ${esc(a.status)}">${esc(a.status.replace('_', ' '))}</span><span class="small muted">${esc(tierText)}</span>
      <span class="small muted" style="margin-left:auto">${esc(fmtTime(a.created_t))} ET</span></div>
    <div class="msg">${esc(text.message)}</div>
    <div class="meta">${a.cause_label ? `Cause: ${esc(a.cause_label)} · ` : ''}Action: ${esc(a.action)} · Goal: ${esc(a.goal)}
      ${a.response ? ` · ${esc(a.acked_by)} answered <b>${esc(a.response.replace('_', ' '))}</b>` : ''}
      ${a.outcome ? ` · outcome: <b>${esc(a.outcome.replace('_', ' '))}</b>${a.resolved_t ? ` after ${fmtNum((a.resolved_t - a.created_t) / 60, 1)} min` : ''}` : ''}</div>
    <div class="row1" style="margin-top:4px">${actions}<button class="small" data-events="${a.id}">History</button></div>
  </div>`;
}

async function ack(id, response) {
  await post(`/api/alerts/${id}/ack`, { response, by: 'supervisor' });
  toast('Acknowledged.');
  refreshDetail();
}

async function showEvents(id, button) {
  const a = await get(`/api/alerts/${id}`);
  const list = document.createElement('ol');
  list.className = 'events';
  list.innerHTML = a.events.map((e) => `<li>${esc(fmtTime(e.t || e.wall))} · <b>${esc(e.kind.replaceAll('_', ' '))}</b>
    ${e.detail?.supervisor ? ` · ${esc(e.detail.supervisor)}` : ''}${e.detail?.response ? ` · ${esc(e.detail.response)} (${esc(e.detail.by)}${e.detail.felt ? `, felt: ${esc(e.detail.felt)}` : ''})` : ''}
    ${e.detail?.minutes_to_drop != null ? ` · after ${e.detail.minutes_to_drop} min` : ''}</li>`).join('');
  button.replaceWith(list);
}

// ------------------------------------------------------------------ timeline chart
function renderTimeline(root, timeline, fc, alerts) {
  const width = Math.max(480, root.clientWidth || 800);
  const left = 112, right = 70, top = 10, plotH = 120, laneH = 14, laneGap = 4;
  const lanesTop = top + plotH + 26;
  const height = lanesTop + MODELS.length * (laneH + laneGap) + 18;
  if (!timeline.length) { root.innerHTML = '<div class="empty">No windows yet.</div>'; return; }
  const t1 = timeline[timeline.length - 1].t;
  const t0 = Math.max(t1 - 3600, timeline[0].t - 120);
  const tEnd = t1 + 15 * 60;
  const x = (t) => left + ((t - t0) / (tEnd - t0)) * (width - left - right);
  const y = (s) => top + (1 - s) * plotH;
  const parts = [];
  // thresholds and labels
  [[0, ''], [0.25, 'Moderate'], [0.5, 'High'], [0.75, 'Critical'], [1, '']].forEach(([s, label]) => {
    parts.push(`<line class="${s === 0 || s === 1 ? 'grid' : 'threshold'}" x1="${left}" x2="${width - right}" y1="${y(s)}" y2="${y(s)}"/>`);
    if (label) parts.push(`<text x="${width - right + 4}" y="${y(s) + 4}">${label}</text>`);
  });
  parts.push(`<text x="${left - 8}" y="${y(0.5) + 4}" text-anchor="end">Combined</text>`);
  // time ticks every 10 minutes
  for (let t = Math.ceil(t0 / 600) * 600; t <= tEnd; t += 600) {
    parts.push(`<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${height - 16}"/><text x="${x(t)}" y="${height - 2}" text-anchor="middle">${fmtShort(t)}</text>`);
  }
  parts.push(`<line class="now" x1="${x(t1)}" x2="${x(t1)}" y1="${top}" y2="${height - 16}"/>`);
  // composite line, broken at gaps
  let path = '';
  let prev = null;
  for (const r of timeline) {
    if (r.t < t0 || r.score == null) { prev = null; continue; }
    path += `${prev === null || r.t - prev > 60 ? 'M' : 'L'}${x(r.t).toFixed(1)},${y(r.score).toFixed(1)}`;
    prev = r.t;
  }
  parts.push(`<path class="line" d="${path}"/>`);
  // forecast
  const last = timeline[timeline.length - 1];
  if (fc.status === 'ok' && last.score != null) {
    const pts = [[t1, fc.now.score], ...Object.entries(fc.horizons).map(([m, h]) => [t1 + Number(m) * 60, h.score])];
    parts.push(`<path class="fc" d="${pts.map(([t, s], i) => `${i ? 'L' : 'M'}${x(t).toFixed(1)},${y(s).toFixed(1)}`).join('')}"/>`);
    pts.slice(1).forEach(([t, s]) => parts.push(`<circle class="fcdot" cx="${x(t)}" cy="${y(s)}" r="4"/>`));
  }
  // alert markers
  for (const a of alerts) {
    if (a.created_t < t0) continue;
    const ax = x(a.created_t);
    parts.push(`<path class="alertmark" d="M${ax - 5},${top + plotH + 8} L${ax + 5},${top + plotH + 8} L${ax},${top + plotH + 1} Z"><title>${esc(TRACK_TITLES[a.track] || a.track)} alert, ${fmtTime(a.created_t)}</title></path>`);
  }
  parts.push(`<text x="${left - 8}" y="${top + plotH + 9}" text-anchor="end">Alerts</text>`);
  // model lanes
  const step = timeline.length > 1 ? Math.min(...timeline.slice(-5).map((r, i, arr) => (i ? r.t - arr[i - 1].t : 10)).slice(1), 10) : 10;
  const cw = Math.max(1, x(step) - x(0) - 0.5);
  MODELS.forEach((m, i) => {
    const ly = lanesTop + i * (laneH + laneGap);
    parts.push(`<text x="${left - 8}" y="${ly + laneH - 3}" text-anchor="end">${MODEL_TITLES[m]}</text>`);
    parts.push(`<rect class="cell none" x="${left}" y="${ly}" width="${x(t1) - left}" height="${laneH}"/>`);
    for (const r of timeline) {
      const o = r.models[m];
      if (r.t < t0 || !o || o.status !== 'ok' || !RISK[o.risk_level]) continue;
      parts.push(`<rect class="cell ${RISK[o.risk_level].cls}" x="${(x(r.t) - cw).toFixed(1)}" y="${ly}" width="${cw.toFixed(1)}" height="${laneH}"/>`);
    }
  });
  parts.push(`<line class="cross hidden" id="cross" x1="0" x2="0" y1="${top}" y2="${height - 16}"/>`);
  parts.push(`<rect id="hover" x="${left}" y="${top}" width="${width - left - right}" height="${height - top - 16}" fill="transparent"/>`);
  root.innerHTML = `<svg class="timeline" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="Combined risk and model levels, last 60 minutes">${parts.join('')}</svg>
    <div class="tip hidden" id="tip"></div>
    <div class="legend"><span><i class="line"></i>Combined score</span><span><i class="fc"></i>Forecast (10, 15 min)</span>
      ${[1, 2, 3, 4].map((l) => `<span>${pill(l, { small: true })}</span>`).join('')}<span><i style="background:var(--surface-2)"></i>No prediction</span><span>▲ alert raised</span></div>`;
  const svg = root.querySelector('svg');
  const tip = root.querySelector('#tip');
  const cross = root.querySelector('#cross');
  root.querySelector('#hover').addEventListener('mousemove', (e) => {
    const box = svg.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * width;
    const t = t0 + ((px - left) / (width - left - right)) * (tEnd - t0);
    let best = null;
    for (const r of timeline) if (!best || Math.abs(r.t - t) < Math.abs(best.t - t)) best = r;
    if (!best || Math.abs(best.t - t) > 60) { tip.classList.add('hidden'); cross.classList.add('hidden'); return; }
    cross.setAttribute('x1', x(best.t)); cross.setAttribute('x2', x(best.t)); cross.classList.remove('hidden');
    tip.innerHTML = `<div><b>${fmtTime(best.t)} ET</b></div>
      <div class="row"><span>Combined</span><span>${pill(best.risk_level, { small: true })} <span class="mono">${fmtNum(best.score)}</span></span></div>
      ${MODELS.map((m) => { const o = best.models[m]; return `<div class="row"><span>${MODEL_TITLES[m]}</span><span>${o?.status === 'ok' ? pill(o.risk_level, { small: true }) : `<span class="muted">${esc(o?.status?.replace('_', ' ') || '—')}</span>`}</span></div>`; }).join('')}
      ${best.rules.length ? `<div class="small">Rules: ${best.rules.map((r) => esc(RULE_TITLES[r] || r)).join(', ')}</div>` : ''}`;
    tip.classList.remove('hidden');
    const tx = (x(best.t) / width) * box.width;
    tip.style.left = `${Math.min(tx + 14, box.width - 200)}px`;
    tip.style.top = '8px';
  });
  root.querySelector('#hover').addEventListener('mouseleave', () => { tip.classList.add('hidden'); cross.classList.add('hidden'); });
}

// ------------------------------------------------------------------ dialogs
function openDialog(title, html) {
  $('#dialog-title').textContent = title;
  $('#dialog-body').innerHTML = html;
  if (!$('#dialog').open) $('#dialog').showModal();
  return $('#dialog-body');
}

function levelBar(byLevel) {
  const total = Object.values(byLevel).reduce((a, b) => a + b, 0) || 1;
  return `<div class="stack" role="img" aria-label="${Object.entries(byLevel).map(([k, v]) => `${k} ${v} min`).join(', ')}">
    ${[1, 2, 3, 4].map((l) => { const v = byLevel[RISK[l].name] || 0; return v ? `<div class="${RISK[l].cls}" style="flex:${v / total}" title="${RISK[l].name}: ${v} min"></div>` : ''; }).join('')}</div>`;
}

async function openSummary(pid) {
  const s = await get(`/api/participants/${encodeURIComponent(pid)}/summary`);
  if (s.status !== 'ok') return openDialog(`End-of-shift summary · ${pid}`, '<p class="muted">No data for this date.</p>');
  const minutesTable = `<table><tr><th>Model</th>${[1, 2, 3, 4].map((l) => `<th class="num">${RISK[l].icon} ${RISK[l].name}</th>`).join('')}<th style="width:35%">time at each level</th></tr>
    <tr><td><b>Combined</b></td>${[1, 2, 3, 4].map((l) => `<td class="num">${s.combined_minutes_by_level[RISK[l].name]}</td>`).join('')}<td>${levelBar(s.combined_minutes_by_level)}</td></tr>
    ${MODELS.map((m) => `<tr><td>${MODEL_TITLES[m]}</td>${[1, 2, 3, 4].map((l) => `<td class="num">${s.model_minutes_by_level[m][RISK[l].name]}</td>`).join('')}<td>${levelBar(s.model_minutes_by_level[m])}</td></tr>`).join('')}</table>`;
  const al = s.alerts;
  openDialog(`End-of-shift summary · ${pid} · ${s.date}`, `
    <p>${esc(s.first.timestamp_est.slice(11, 16))}–${esc(s.last.timestamp_est.slice(11, 16))} ET · ${s.monitored_minutes} minutes monitored ·
      peak ${pill(s.peak.risk_level, { small: true })} at ${esc(s.peak.timestamp_est.slice(11, 16))}</p>
    <h3>Minutes at each risk level</h3>${minutesTable}
    <div class="grid2" style="margin-top:14px">
      <div><h3>Alerts</h3><dl class="kv">
        <dt>Delivered</dt><dd>${al.delivered}${al.would_have_alerted ? ` (+${al.would_have_alerted} from late uploads)` : ''}</dd>
        <dt>By track</dt><dd>${Object.entries(al.by_track).map(([k, v]) => `${esc(TRACK_TITLES[k] || k)} ${v}`).join(', ') || '—'}</dd>
        <dt>Escalated to supervisor</dt><dd>${al.escalated_to_supervisor}</dd>
        <dt>Acknowledged</dt><dd>${al.acknowledged} (${fmtPct(al.ack_rate)})${al.median_ack_seconds != null ? `, median ${fmtNum(al.median_ack_seconds, 0)} s` : ''}</dd>
        <dt>Responses</dt><dd>${Object.entries(al.responses).map(([k, v]) => `${esc(k.replace('_', ' '))} ${v}`).join(', ') || '—'}</dd></dl></div>
      <div><h3>Did alerts help? (closed loop)</h3><dl class="kv">
        <dt>Alerts measured</dt><dd>${s.closed_loop.alerts_measured}</dd>
        <dt>Risk dropped after</dt><dd>${s.closed_loop.risk_dropped}</dd>
        <dt>Mean score change</dt><dd class="mono">${s.closed_loop.mean_change == null ? '—' : fmtNum(s.closed_loop.mean_change, 3)}</dd>
        <dt>Breaks taken</dt><dd>${s.breaks}</dd><dt>Check-ins</dt><dd>${s.checkins}</dd></dl>
        <p class="small muted">Score of the alerted track in the 5 minutes after each alert vs the 5 minutes before.</p></div>
    </div>`);
}

function openCalibration(d) {
  const body = openDialog(`Posture calibration · ${d.participant_id}`, `
    <p>Angles are measured from the worker's own upright pose. Ask the worker to stand upright and still, then press
    <b>Capture upright</b>. For signed forward/back angles, then ask them to lean forward about 30° and press <b>Capture forward lean</b>.</p>
    <p>Current: <b>${esc(d.calibration.calibration)}</b> ${esc(d.calibration.message || '')}</p>
    <p><button class="primary" id="cap-neutral">Capture upright</button> <button id="cap-forward">Capture forward lean</button></p>
    <p id="cal-result" class="small"></p>`);
  const run = async (phase) => {
    try {
      const r = await post(`/api/participants/${encodeURIComponent(d.participant_id)}/posture/calibrate`, { phase });
      body.querySelector('#cal-result').textContent = `Capturing ${phase}… hold still for a few seconds. ${r.message || ''}`;
      setTimeout(async () => {
        const s = (await get(`/api/participants/${encodeURIComponent(d.participant_id)}`)).calibration;
        body.querySelector('#cal-result').textContent = `Calibration: ${s.calibration}. ${s.message || ''}`;
      }, 4000);
    } catch (error) { body.querySelector('#cal-result').textContent = error.message; }
  };
  body.querySelector('#cap-neutral').addEventListener('click', () => run('neutral'));
  body.querySelector('#cap-forward').addEventListener('click', () => run('forward'));
}

function openContext(d) {
  const task = d.context?.task || {};
  const env = d.context?.env || {};
  const fields = [['repeated_failures', 'Repeated failures on the current step'], ['delay_pct', 'Behind schedule (%)'],
    ['interruptions', 'Interruptions in the last 10 min'], ['waiting_min', 'Waiting for material / equipment (min)'],
    ['clarification_requests', 'Asked for clarification']];
  const body = openDialog(`Task & site · ${d.participant_id}`, `
    <p class="small muted">Task observations let the stress model name a likely cause (valid 5 minutes). Weather feeds the heat rule.</p>
    <form class="inline" id="ctx-form">
      ${fields.map(([k, label]) => `<label for="ctx-${k}">${label}</label><input id="ctx-${k}" name="${k}" type="number" min="0" step="any" value="${esc(task[k] ?? '')}">`).join('')}
      <label for="ctx-air">Air temperature (°C)</label><input id="ctx-air" name="air_temp_c" type="number" step="any" value="${esc(env.air_temp_c ?? '')}">
      <label for="ctx-hum">Humidity (%)</label><input id="ctx-hum" name="humidity_pct" type="number" min="0" max="100" step="any" value="${esc(env.humidity_pct ?? '')}">
      <div class="full"><button class="primary" type="submit">Save</button><span id="ctx-result" class="small"></span></div>
    </form>`);
  body.querySelector('#ctx-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const form = new FormData(e.target);
    const num = (k) => (form.get(k) === '' ? undefined : Number(form.get(k)));
    const t = Object.fromEntries(fields.map(([k]) => [k, num(k)]).filter(([, v]) => v !== undefined));
    const en = Object.fromEntries([['air_temp_c', num('air_temp_c')], ['humidity_pct', num('humidity_pct')]].filter(([, v]) => v !== undefined));
    try {
      await post(`/api/participants/${encodeURIComponent(d.participant_id)}/context`, { task: Object.keys(t).length ? t : null, env: Object.keys(en).length ? en : null });
      body.querySelector('#ctx-result').textContent = 'Saved.';
    } catch (error) { body.querySelector('#ctx-result').textContent = error.message; }
  });
}

// ------------------------------------------------------------------ other tabs
async function renderCheckins() {
  const s = await get('/api/stats/checkins');
  const states = { frustration: 'Stress / frustration', fatigue: 'Fatigue', cognitive_load: 'Cognitive load', posture_discomfort: 'Posture discomfort' };
  const self = Object.entries(s.self_reports).map(([st, answers]) => Object.entries(answers).map(([ans, cells]) =>
    `<tr><td>${esc(states[st] || st)}</td><td>${esc(ans.replace('_', ' '))}</td><td class="num">${cells.high || 0}</td><td class="num">${cells['not high'] || 0}</td><td class="num">${cells['no prediction'] || 0}</td></tr>`).join('')).join('');
  const after = Object.entries(s.after_alerts).map(([track, c]) => `<tr><td>${esc(TRACK_TITLES[track] || track)}</td><td class="num">${c.yes || 0}</td><td class="num">${c.a_little || 0}</td><td class="num">${c.no || 0}</td></tr>`).join('');
  $('#tab-checkins').innerHTML = `<div class="grid2">
    <div class="card"><div class="card-head"><h2>"How do you feel?" vs the model at that moment</h2></div>
      <table><tr><th>State</th><th>Worker said</th><th class="num">Model High+</th><th class="num">Model below High</th><th class="num">No prediction</th></tr>${self || '<tr><td colspan="5" class="muted">No self-reports yet.</td></tr>'}</table>
      <p class="small muted">Workers report on the mobile app. These answers are the ground truth the models never had: use them to re-check thresholds and retrain.</p></div>
    <div class="card"><div class="card-head"><h2>"Did you feel this?" after alerts</h2></div>
      <table><tr><th>Alert</th><th class="num">Yes</th><th class="num">A little</th><th class="num">No</th></tr>${after || '<tr><td colspan="4" class="muted">No answers yet.</td></tr>'}</table>
      <p class="small muted">A "No" adds one window to that worker's alert threshold for the track (personal timing); a "Yes" removes one.</p></div></div>`;
}

async function renderModels() {
  const { models } = await get('/api/models');
  $('#tab-models').innerHTML = `<div class="grid2">${models.map((m) => {
    const ev = m.evaluation?.deployed || m.evaluation || {};
    const metrics = ['accuracy', 'macro_f1', 'agreement_with_portable_model', 'lopo_accuracy'].filter((k) => typeof ev[k] === 'number')
      .map((k) => `<dt>${esc(k.replaceAll('_', ' '))}</dt><dd class="mono">${fmtNum(ev[k], 3)}</dd>`).join('');
    return `<div class="card"><div class="card-head"><h2>${esc(m.title || m.model)}</h2><span class="chip">${esc(m.version)}</span></div>
      <dl class="kv">
        <dt>Team</dt><dd>${esc(m.team || '—')}</dd>
        <dt>Model</dt><dd>${esc(m.estimator?.family || '—')}</dd>
        <dt>Inputs</dt><dd>${esc((m.inputs?.signals || []).join(', ') || (m.required_features || []).join(', '))}</dd>
        <dt>Calibration</dt><dd>${esc(m.calibration?.decision || m.calibration?.deployed || '—')}</dd>
        <dt>Risk levels</dt><dd>${esc(m.risk_mapping || '—')}</dd>
        ${metrics}
        ${m.evaluation?.method ? `<dt>Evaluated by</dt><dd>${esc(m.evaluation.method)}</dd>` : ''}
      </dl>
      ${m.limitations?.length ? `<h3 style="margin-top:10px">Limitations</h3><ul class="small">${m.limitations.map((l) => `<li>${esc(l)}</li>`).join('')}</ul>` : ''}
      <details><summary class="small">Full model card</summary><pre class="small" style="white-space:pre-wrap;max-height:300px;overflow:auto">${esc(JSON.stringify(m, null, 2))}</pre></details>
    </div>`;
  }).join('')}</div>`;
}

async function renderSystem() {
  const h = await get('/api/health');
  const lat = h.latency_ms;
  const participants = Object.entries(h.participants).map(([pid, p]) => `<tr><td>${esc(pid)}</td><td>${esc(p.mode)}</td><td class="num">${p.windows}</td>
    <td>${Object.entries(p.sensors).map(([s, v]) => `<span class="dot ${v.state === 'ok' ? 'ok' : 'warn'}"></span> ${esc(s)}`).join(' ')}</td><td class="num">${fmtNum(p.last_seen_s, 0)} s</td></tr>`).join('');
  $('#tab-system').innerHTML = `<div class="grid2">
    <div class="card"><div class="card-head"><h2>Pipeline latency</h2></div><dl class="kv">
      <dt>Windows processed</dt><dd>${lat.windows}</dd><dt>Median</dt><dd class="mono">${fmtNum(lat.median, 1)} ms</dd>
      <dt>95th percentile</dt><dd class="mono">${fmtNum(lat.p95, 1)} ms</dd><dt>Max</dt><dd class="mono">${fmtNum(lat.max, 1)} ms</dd>
      <dt>Budget (one step)</dt><dd class="mono">${lat.budget_ms} ms ${lat.within_budget ? '<span class="pill low sm">● within</span>' : lat.within_budget === false ? '<span class="pill crit sm">■ over</span>' : ''}</dd>
      <dt>Uptime</dt><dd>${fmtNum(h.uptime_s / 60, 0)} min</dd></dl></div>
    <div class="card"><div class="card-head"><h2>Models loaded</h2></div><table>${h.models.map((m) => `<tr><td>${esc(MODEL_TITLES[m.model])}</td><td>${esc(m.version)}</td></tr>`).join('')}</table>
      <p class="small muted">Store: ${esc(h.store.path)} · ${Object.entries(h.store).filter(([k]) => k !== 'path').map(([k, v]) => `${esc(k)} ${v}`).join(' · ')}</p></div>
    <div class="card"><div class="card-head"><h2>Connect a Polar H10</h2></div>
      <p class="small muted">Streams heartbeats and the chest accelerometer from this computer to CHAP. Chrome or Edge, on localhost or HTTPS.</p>
      <form class="inline" id="polar-form"><label for="polar-id">Anonymised worker ID</label><input id="polar-id" required pattern="[A-Za-z0-9][A-Za-z0-9_.\\-]{0,39}" value="${esc(state.polar?.pid || '')}">
        <div class="full"><button class="primary" type="submit" ${bluetoothAvailable() ? '' : 'disabled'}>Connect</button><button type="button" id="polar-stop">Disconnect</button></div></form>
      <p class="small" id="polar-status">${bluetoothAvailable() ? '' : 'Web Bluetooth is not available in this browser.'}</p></div>
  </div>
  <div class="card"><div class="card-head"><h2>Participants</h2></div><table><tr><th>ID</th><th>mode</th><th class="num">windows</th><th>sensors</th><th class="num">last upload</th></tr>${participants}</table>
    ${h.recent_rejections.length ? `<h3 style="margin-top:10px">Rejected samples</h3><pre class="small">${esc(JSON.stringify(h.recent_rejections, null, 1))}</pre>` : ''}</div>`;
  $('#polar-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    state.polar?.disconnect();
    state.polar = new PolarStream({ participantId: $('#polar-id').value, onStatus: (s) => { const p = $('#polar-status'); if (p) p.textContent = s.message; } });
    try { await state.polar.connect(); } catch (error) { $('#polar-status').textContent = error.message; }
  });
  $('#polar-stop').addEventListener('click', () => state.polar?.disconnect());
}

async function refreshHealth() {
  try {
    const h = await get('/api/health');
    const ok = h.latency_ms.within_budget !== false;
    $('#health').innerHTML = `<span class="dot ${ok ? 'ok' : 'bad'}"></span><span>${h.models.length} models · ${h.latency_ms.median == null ? '—' : `${fmtNum(h.latency_ms.median, 0)} ms/window`}</span>`;
  } catch {
    $('#health').innerHTML = '<span class="dot bad"></span><span>offline</span>';
  }
}

window.addEventListener('resize', () => { if (state.detail && state.tab === 'crew') renderTimeline($('#timeline'), state.detail.timeline, state.detail.forecast, state.detail.alerts); });
init();
