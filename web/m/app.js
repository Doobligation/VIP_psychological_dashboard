// CHAP mobile app. Worker view: my status, the current alert with one-tap answers, "how do you
// feel?", break timer. Supervisor view: crew by risk, escalations first. Same API as the dashboard;
// answers given offline wait in a queue and are sent when the phone is back online.
import { MODELS, MODEL_TITLES, MODEL_TITLES_ES, RISK, esc, fmtTime, get, post, session, speak } from '/common.js';
import { PolarStream, bluetoothAvailable } from '/polar.js';

const $ = (s) => document.querySelector(s);
const app = $('#app');

const T = {
  en: {
    levels: { 1: 'All good', 2: 'Take care', 3: 'Act now', 4: 'Stop now' }, waiting: 'Waiting for your sensors…',
    ok: 'OK, doing it', brk: 'Taking a break', help: 'I need help', nothelp: 'Not helpful',
    felt: 'Did you feel this?', yes: 'Yes', little: 'A little', no: 'No', skip: 'Skip',
    sent: 'Sent. Thank you.', queued: 'Saved. It will send when you are back online.', helpSent: 'Your supervisor has been notified.',
    feel: 'How do you feel?', feelSend: 'Send', back: 'Back', onBreak: 'Break', breakDone: 'Break finished',
    states: { frustration: 'Stressed or frustrated?', fatigue: 'Tired?', cognitive_load: 'Mentally overloaded?', posture_discomfort: 'Back or posture discomfort?' },
    worker: 'Worker', supervisor: 'Supervisor', id: 'Your worker ID', code: 'Your login code', password: 'Supervisor password', login: 'Log in',
    voiceOn: 'Voice: on', voiceOff: 'Voice: off', notify: 'Allow alert notifications', notifyOn: 'Notifications on',
    crew: 'Crew', needs: 'Needs you now', onMyWay: "I'm on my way", recent: 'Recent alerts', none: 'No alerts.',
    breakRec: 'Break recommended', forecast: 'In 15 min', open: 'Open alerts', dashboard: 'Full dashboard',
    warming: 'warming up', nodata: 'no data', cause: 'Cause', coming: 'Your supervisor is on the way.',
  },
  es: {
    levels: { 1: 'Todo bien', 2: 'Ten cuidado', 3: 'Actúa ahora', 4: 'Detente ahora' }, waiting: 'Esperando tus sensores…',
    ok: 'OK, lo hago', brk: 'Tomo un descanso', help: 'Necesito ayuda', nothelp: 'No me ayuda',
    felt: '¿Lo sentiste?', yes: 'Sí', little: 'Un poco', no: 'No', skip: 'Omitir',
    sent: 'Enviado. Gracias.', queued: 'Guardado. Se enviará cuando vuelvas a tener conexión.', helpSent: 'Se ha avisado a tu supervisor.',
    feel: '¿Cómo te sientes?', feelSend: 'Enviar', back: 'Volver', onBreak: 'Descanso', breakDone: 'Descanso terminado',
    states: { frustration: '¿Estresado o frustrado?', fatigue: '¿Cansado?', cognitive_load: '¿Sobrecarga mental?', posture_discomfort: '¿Molestia de espalda o postura?' },
    worker: 'Trabajador', supervisor: 'Supervisor', id: 'Tu ID de trabajador', code: 'Tu código', password: 'Contraseña de supervisor', login: 'Entrar',
    voiceOn: 'Voz: sí', voiceOff: 'Voz: no', notify: 'Permitir notificaciones', notifyOn: 'Notificaciones activas',
    crew: 'Equipo', needs: 'Te necesitan ahora', onMyWay: 'Voy en camino', recent: 'Alertas recientes', none: 'Sin alertas.',
    breakRec: 'Descanso recomendado', forecast: 'En 15 min', open: 'Alertas abiertas', dashboard: 'Panel completo',
    warming: 'calibrando', nodata: 'sin datos', cause: 'Causa', coming: 'Tu supervisor va en camino.',
  },
};

const s = {
  info: null, lang: localStorage.getItem('chap.lang') || 'en', voice: localStorage.getItem('chap.voice') !== '0',
  view: 'home', member: null, data: null, site: null, pending: null, breakUntil: Number(localStorage.getItem('chap.breakUntil') || 0),
  seen: null, timer: null, polar: null, loginRole: 'worker',
};
const t = () => T[s.lang];
const titles = () => (s.lang === 'es' ? MODEL_TITLES_ES : MODEL_TITLES);
const riskWord = (l) => (RISK[l] ? (s.lang === 'es' ? RISK[l].es : RISK[l].name) : '—');
const pill = (l) => (RISK[l] ? `<span class="pill ${RISK[l].cls}"><span aria-hidden="true">${RISK[l].icon}</span> ${esc(riskWord(l))}</span>` : '<span class="pill none">—</span>');

// ------------------------------------------------------------------ offline queue
const QKEY = 'chap.queue';
const queue = () => JSON.parse(localStorage.getItem(QKEY) || '[]');
function setQueue(q) {
  localStorage.setItem(QKEY, JSON.stringify(q));
  $('#queued').textContent = q.length;
  $('#net').classList.toggle('hidden', navigator.onLine && !q.length);
}
async function send(path, body) {
  try {
    const result = await post(path, body);
    return { ok: true, result };
  } catch (error) {
    if (error.status) throw error;           // the server answered: a real error
    setQueue([...queue(), { path, body, at: Date.now() }]);
    return { ok: false, queued: true };
  }
}
async function flush() {
  let q = queue();
  while (q.length) {
    try { await post(q[0].path, q[0].body); } catch (error) { if (!error.status) break; }
    q = q.slice(1);
    setQueue(q);
  }
}
window.addEventListener('online', () => { setQueue(queue()); flush(); });
window.addEventListener('offline', () => setQueue(queue()));

function toast(text) {
  const el = document.createElement('div');
  el.className = 'toast';
  el.textContent = text;
  document.body.append(el);
  setTimeout(() => el.remove(), 3500);
}

// ------------------------------------------------------------------ start / login
async function init() {
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('/m/sw.js', { scope: '/m/' }).catch(() => {});
  setQueue(queue());
  $('#lang').addEventListener('click', () => { s.lang = s.lang === 'en' ? 'es' : 'en'; localStorage.setItem('chap.lang', s.lang); menuLabels(); render(); });
  $('#menu').addEventListener('click', () => $('#menu-panel').classList.toggle('hidden'));
  $('#m-voice').addEventListener('click', () => { s.voice = !s.voice; localStorage.setItem('chap.voice', s.voice ? '1' : '0'); menuLabels(); });
  $('#m-notify').addEventListener('click', async () => { if ('Notification' in window) await Notification.requestPermission(); menuLabels(); });
  $('#m-logout').addEventListener('click', () => { session.clear(); location.reload(); });
  $('#m-polar').addEventListener('click', connectPolar);
  window.addEventListener('chap:login-needed', () => { clearInterval(s.timer); renderLogin(); });
  menuLabels();
  try { s.info = await get('/api/session'); } catch { app.innerHTML = `<p class="center">${esc(t().queued)}</p>`; return; }
  const who = s.info.who;
  if (s.info.auth_required ? !who : !session.role) return renderLogin();
  if (!s.info.auth_required && session.role === 'worker' && !session.pid) return renderLogin();
  begin();
}

function menuLabels() {
  $('#lang').textContent = s.lang === 'en' ? 'ES' : 'EN';
  $('#m-voice').textContent = s.voice ? t().voiceOn : t().voiceOff;
  $('#m-notify').textContent = 'Notification' in window && Notification.permission === 'granted' ? t().notifyOn : t().notify;
  $('#m-polar').classList.toggle('hidden', !bluetoothAvailable() || role() !== 'worker');
}

const role = () => (s.info?.auth_required ? s.info.who?.role : session.role);
const myId = () => (s.info?.auth_required ? s.info.who?.participant_id : session.pid);

function renderLogin() {
  const r = s.loginRole;
  const open = s.info && !s.info.auth_required;
  app.innerHTML = `<div class="panel login"><h2>CHAP</h2>
    <div class="seg"><button data-role="worker" class="${r === 'worker' ? 'sel' : ''}">${t().worker}</button><button data-role="supervisor" class="${r === 'supervisor' ? 'sel' : ''}">${t().supervisor}</button></div>
    <form id="login-form">
      ${r === 'worker' ? `<input id="pid" placeholder="${t().id}" autocapitalize="characters" required pattern="[A-Za-z0-9][A-Za-z0-9_.\\-]{0,39}" value="${esc(session.pid)}">
        ${open ? '' : `<input id="code" placeholder="${t().code}" autocapitalize="characters" required>`}`
    : open ? '' : `<input id="password" type="password" placeholder="${t().password}" required>`}
      <button class="primary" type="submit">${t().login}</button><div class="error" id="err"></div></form></div>`;
  app.querySelectorAll('[data-role]').forEach((b) => b.addEventListener('click', () => { s.loginRole = b.dataset.role; renderLogin(); }));
  $('#login-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const body = { role: r };
    if (r === 'worker') { body.participant_id = $('#pid').value.trim(); body.code = $('#code')?.value; } else body.password = $('#password')?.value;
    try {
      session.set(await post('/api/login', body));
      if (open) session.set({ role: r, participant_id: body.participant_id });
      s.info = await get('/api/session');
      menuLabels();
      begin();
    } catch (error) { $('#err').textContent = error.message; }
  });
}

function begin() {
  $('#who').textContent = role() === 'worker' ? myId() : t().supervisor;
  clearInterval(s.timer);
  poll();
  s.timer = setInterval(poll, 3000);
}

// ------------------------------------------------------------------ data
async function poll() {
  flush();
  try {
    if (role() === 'worker') {
      s.data = await get(`/api/participants/${encodeURIComponent(myId())}?minutes=20`);
      notifyNew(s.data.alerts);
    } else {
      s.site = await get('/api/site');
      const open = (await get('/api/alerts?status=open,escalated,acknowledged&limit=100')).alerts;
      s.site.alerts = open;
      notifyNew(open.filter((a) => a.tier >= 3));
      if (s.member) s.data = await get(`/api/participants/${encodeURIComponent(s.member)}?minutes=20`);
    }
  } catch (error) {
    if (error.status === 404 && role() === 'worker') { s.data = null; app.innerHTML = `<div class="status none"><div class="lvl">${esc(t().waiting)}</div></div>`; return; }
    if (!error.status) setQueue(queue());
    return;
  }
  render();
}

function notifyNew(alerts) {
  const key = (a) => `${a.id}:${a.tier}`;
  const live = alerts.filter((a) => ['open', 'escalated'].includes(a.status));
  if (s.seen === null) { s.seen = new Set(live.map(key)); return; }
  for (const a of live) {
    if (s.seen.has(key(a))) continue;
    s.seen.add(key(a));
    const text = a.text[s.lang] || a.text.en;
    const who = role() === 'supervisor' ? `${a.participant_id}: ` : '';
    if (navigator.vibrate) navigator.vibrate(a.tier >= 2 ? [400, 150, 400, 150, 400] : [300, 120, 300]);
    if (s.voice) speak(`${who}${text.title}. ${text.message}`, s.lang);
    if ('Notification' in window && Notification.permission === 'granted' && document.hidden) {
      navigator.serviceWorker?.ready.then((reg) => reg.showNotification(`${who}${text.title}`, { body: text.message, tag: `chap-${a.id}`, renotify: true }));
    }
  }
}

// ------------------------------------------------------------------ views
function render() {
  if (role() === 'worker') return s.view === 'feel' ? renderFeel() : renderWorker();
  return s.member ? renderMember() : renderCrew();
}

function currentAlert(alerts) {
  return alerts.find((a) => a.status === 'open' || a.status === 'escalated');
}

function renderWorker() {
  const d = s.data;
  if (!d) return;
  const L = d.latest;
  const f = L.fused || {};
  const level = f.risk_level;
  const highCauses = MODELS.map((m) => L.models[m]).filter((o) => o?.status === 'ok' && o.risk_level >= 3)
    .map((o) => `${titles()[o.model]}${o.cause_label ? ` (${o.cause_label})` : ''}`);
  const a = currentAlert(d.alerts);
  // A supervisor answered "I'm on my way" to one of this worker's alerts in the last 15 minutes (sensor time).
  const coming = d.alerts.find((x) => x.acked_by === 'supervisor' && x.status === 'acknowledged'
    && x.acked_t != null && L.window_end - x.acked_t < 900);
  const breakLeft = Math.max(0, s.breakUntil - Date.now());
  let alertHtml = '';
  if (s.pending) {
    alertHtml = `<div class="alertbox"><div class="title">${esc(t().felt)}</div><div class="btns" style="margin-top:12px">
      <button data-felt="yes" class="ok">${t().yes}</button><button data-felt="a_little">${t().little}</button>
      <button data-felt="no">${t().no}</button><button data-felt="">${t().skip}</button></div></div>`;
  } else if (a) {
    const text = a.text[s.lang] || a.text.en;
    alertHtml = `<div class="alertbox ${a.tier === 1 ? 't1' : ''}" role="alert">
      <div class="title">${a.tier >= 2 ? '‼ ' : '! '}${esc(text.title)}</div><div class="msg">${esc(text.message)}</div>
      <div class="btns"><button data-r="acknowledged" class="ok">${t().ok}</button><button data-r="taking_break" class="break">${t().brk}</button>
      <button data-r="need_help" class="help wide">${t().help}</button><button data-r="not_helpful" class="wide">${t().nothelp}</button></div></div>`;
  }
  const tiles = MODELS.map((m) => {
    const o = L.models[m];
    const ok = o?.status === 'ok';
    return `<div class="tile ${ok ? RISK[o.risk_level]?.cls : ''}"><div class="name">${esc(titles()[m])}</div>
      <div class="val">${ok ? `${RISK[o.risk_level]?.icon} ${esc(riskWord(o.risk_level))}` : esc(o?.status === 'warming_up' ? t().warming : t().nodata)}</div></div>`;
  }).join('');
  const recent = d.alerts.slice(0, 3).map((x) => `<div class="row small"><span>${esc((x.text[s.lang] || x.text.en).title)}</span><span class="muted">${esc(fmtTime(x.created_t).slice(0, 5))} · ${esc(x.status)}</span></div>`).join('');
  app.innerHTML = `
    <div class="status ${RISK[level]?.cls || 'none'}" aria-live="polite">
      <div class="lvl"><span aria-hidden="true">${RISK[level]?.icon || '…'}</span> ${esc(RISK[level] ? t().levels[level] : t().waiting)}</div>
      <div class="sub">${esc(highCauses.join(' · ') || riskWord(level))}</div></div>
    ${coming ? `<div class="alertbox coming" role="status"><div class="title">✓ ${esc(t().coming)}</div></div>` : ''}
    ${breakLeft > 0 ? `<div class="panel"><h2>${t().onBreak}</h2><div class="timer" id="timer"></div></div>` : ''}
    ${alertHtml}
    <div class="tiles">${tiles}</div>
    <div style="margin:12px 0"><button class="primary" style="width:100%" id="feel">${t().feel}</button></div>
    ${d.break?.recommended && !a ? `<div class="panel"><b>${t().breakRec}: ${d.break.minutes} min</b><div class="small muted">${esc(d.break.reasons.join(' '))}</div></div>` : ''}
    <div class="panel"><h2>${t().recent}</h2>${recent || `<p class="muted">${t().none}</p>`}</div>`;
  app.querySelectorAll('[data-r]').forEach((b) => b.addEventListener('click', () => respond(a, b.dataset.r)));
  app.querySelectorAll('[data-felt]').forEach((b) => b.addEventListener('click', () => finish(b.dataset.felt || null)));
  $('#feel').addEventListener('click', () => { s.view = 'feel'; render(); });
  if (breakLeft > 0) tick();
}

function tick() {
  const el = $('#timer');
  if (!el) return;
  const left = Math.max(0, s.breakUntil - Date.now());
  el.textContent = left ? `${Math.floor(left / 60000)}:${String(Math.floor((left % 60000) / 1000)).padStart(2, '0')}` : t().breakDone;
  if (left) setTimeout(tick, 1000);
}

async function respond(alert, response) {
  if (response === 'need_help') {
    const r = await send(`/api/alerts/${alert.id}/ack`, { response, by: 'worker' });
    toast(r.queued ? t().queued : t().helpSent);
    return poll();
  }
  s.pending = { alert, response };
  if (response === 'taking_break') {
    const minutes = s.data?.break?.minutes || 5;
    s.breakUntil = Date.now() + minutes * 60000;
    localStorage.setItem('chap.breakUntil', String(s.breakUntil));
  }
  render();
}

async function finish(felt) {
  const { alert, response } = s.pending;
  s.pending = null;
  const r = await send(`/api/alerts/${alert.id}/ack`, { response, felt, by: 'worker' });
  toast(r.queued ? t().queued : t().sent);
  poll();
}

function renderFeel() {
  const states = Object.entries(t().states);
  app.innerHTML = `<div class="panel"><h2>${t().feel}</h2><form id="feel-form">
    ${states.map(([k, q]) => `<div class="q"><div>${esc(q)}</div><div class="opts">
      ${[['no', t().no], ['a_little', t().little], ['yes', t().yes]].map(([v, label]) => `<button type="button" data-k="${k}" data-v="${v}">${label}</button>`).join('')}</div></div>`).join('')}
    <div class="btns"><button type="button" id="feel-back">${t().back}</button><button class="primary" type="submit">${t().feelSend}</button></div></form></div>`;
  const answers = {};
  app.querySelectorAll('[data-k]').forEach((b) => b.addEventListener('click', () => {
    answers[b.dataset.k] = b.dataset.v;
    app.querySelectorAll(`[data-k="${b.dataset.k}"]`).forEach((x) => x.classList.toggle('sel', x === b));
  }));
  $('#feel-back').addEventListener('click', () => { s.view = 'home'; render(); });
  $('#feel-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!Object.keys(answers).length) return;
    const r = await send('/api/checkins', { participant_id: myId(), answers });
    toast(r.queued ? t().queued : t().sent);
    s.view = 'home';
    render();
  });
}

function renderCrew() {
  const site = s.site;
  if (!site) return;
  const urgent = (site.alerts || []).filter((a) => a.tier >= 3 && a.status !== 'acknowledged');
  app.innerHTML = `
    ${urgent.length ? `<div class="urgent"><h2>${t().needs}</h2>${urgent.map((a) => {
      const text = a.text[s.lang] || a.text.en;
      return `<div style="margin-bottom:12px"><div><b style="font-size:24px">${esc(a.participant_id)}</b> · ${esc(text.title)}</div>
        <div class="small">${esc(a.action)} · ${esc(fmtTime(a.created_t).slice(0, 5))}</div>
        <button class="help" style="width:100%;margin-top:8px" data-ack="${a.id}">${t().onMyWay}</button></div>`;
    }).join('')}</div>` : ''}
    <div class="panel"><h2>${t().crew}</h2>
      <div class="small" style="margin-bottom:10px">${[4, 3, 2, 1].map((l) => `${pill(l)} ${site.counts[RISK[l].name]}`).join(' ')}</div>
      <div class="crew">${site.participants.map((p) => {
        const highs = MODELS.filter((m) => p.models[m]?.status === 'ok' && p.models[m].risk_level >= 3).map((m) => titles()[m]);
        return `<button class="member ${RISK[p.risk_level]?.cls || ''}" data-pid="${esc(p.participant_id)}">
          <span class="id">${esc(p.participant_id)}</span>${pill(p.risk_level)}
          <span class="info">${esc(highs.join(' · ') || '—')}${p.open_alerts ? ` · ${p.open_alerts} ${t().open.toLowerCase()}` : ''}</span></button>`;
      }).join('')}</div></div>
    <p class="center"><a href="/" style="color:var(--accent)">${t().dashboard}</a></p>`;
  app.querySelectorAll('[data-ack]').forEach((b) => b.addEventListener('click', async () => {
    const r = await send(`/api/alerts/${b.dataset.ack}/ack`, { response: 'acknowledged', by: 'supervisor' });
    toast(r.queued ? t().queued : t().sent);
    poll();
  }));
  app.querySelectorAll('[data-pid]').forEach((b) => b.addEventListener('click', async () => {
    s.member = b.dataset.pid;
    s.data = await get(`/api/participants/${encodeURIComponent(s.member)}?minutes=20`);
    render();
  }));
}

function renderMember() {
  const d = s.data;
  if (!d || d.participant_id !== s.member) return;
  const L = d.latest;
  const f = L.fused || {};
  const open = d.alerts.filter((a) => ['open', 'escalated', 'acknowledged'].includes(a.status));
  const fc = d.forecast?.status === 'ok' ? d.forecast.horizons['15'] : null;
  app.innerHTML = `
    <button id="back" style="margin-bottom:10px">← ${t().back}</button>
    <div class="status ${RISK[f.risk_level]?.cls || 'none'}"><div class="lvl">${esc(d.participant_id)} · ${esc(riskWord(f.risk_level))}</div>
      <div class="sub">${(f.rules || []).map((r) => esc(r.title)).join(' · ')}</div></div>
    <div class="panel">${MODELS.map((m) => {
      const o = L.models[m];
      const ok = o?.status === 'ok';
      return `<div class="row"><span>${esc(titles()[m])}${ok && o.cause_label ? `<div class="small muted">${t().cause}: ${esc(o.cause_label)}</div>` : ''}</span>
        <span>${ok ? pill(o.risk_level) : `<span class="muted small">${esc(o?.status === 'warming_up' ? t().warming : t().nodata)}</span>`}</span></div>`;
    }).join('')}
      ${fc ? `<div class="row"><span>${t().forecast}</span><span>${pill(fc.risk_level)}</span></div>` : ''}
      ${d.break?.recommended ? `<div class="row"><span>${t().breakRec}</span><b>${d.break.minutes} min</b></div>` : ''}</div>
    <div class="panel"><h2>${t().open}</h2>${open.map((a) => {
      const text = a.text[s.lang] || a.text.en;
      return `<div style="margin-bottom:12px"><b>${esc(text.title)}</b> <span class="small muted">tier ${a.tier} · ${esc(a.status)}</span>
        <div class="small">${esc(text.message)}</div>
        ${a.status !== 'acknowledged' ? `<button class="primary" style="width:100%;margin-top:6px" data-ack="${a.id}">${t().onMyWay}</button>` : `<div class="small muted">${esc(a.acked_by || '')}: ${esc(a.response || '')}</div>`}</div>`;
    }).join('') || `<p class="muted">${t().none}</p>`}</div>`;
  $('#back').addEventListener('click', () => { s.member = null; s.data = null; render(); });
  app.querySelectorAll('[data-ack]').forEach((b) => b.addEventListener('click', async () => {
    const r = await send(`/api/alerts/${b.dataset.ack}/ack`, { response: 'acknowledged', by: 'supervisor' });
    toast(r.queued ? t().queued : t().sent);
    poll();
  }));
}

async function connectPolar() {
  s.polar?.disconnect();
  s.polar = new PolarStream({ participantId: myId(), onStatus: (st) => { $('#m-polar-status').textContent = st.message; } });
  try { await s.polar.connect(); } catch (error) { $('#m-polar-status').textContent = error.message; }
}

init();
