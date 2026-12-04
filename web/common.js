// Shared by the dashboard (/) and the mobile app (/m/): API calls, risk styling, text, speech.

export const MODELS = ['posture', 'fatigue', 'frustration', 'cognitive_load'];
export const MODEL_TITLES = {
  posture: 'Posture', fatigue: 'Fatigue', frustration: 'Stress / frustration', cognitive_load: 'Cognitive load',
};
export const MODEL_TITLES_ES = {
  posture: 'Postura', fatigue: 'Fatiga', frustration: 'Estrés', cognitive_load: 'Carga mental',
};
// Status colours carry risk; every use also prints the level name and a shape, never colour alone.
export const RISK = {
  1: { name: 'Low', es: 'Bajo', cls: 'low', icon: '●' },
  2: { name: 'Moderate', es: 'Moderado', cls: 'mod', icon: '▲' },
  3: { name: 'High', es: 'Alto', cls: 'high', icon: '◆' },
  4: { name: 'Critical', es: 'Crítico', cls: 'crit', icon: '■' },
};
export const RULE_TITLES = {
  fatigue_posture: 'Fatigue + poor posture', heat_fatigue: 'Fatigue in heat', load_stress_break: 'Load + stress: break',
};
export const TRACK_TITLES = { ...MODEL_TITLES, ...RULE_TITLES };
export const TZ = 'America/New_York';

const TOKEN_KEY = 'chap.token';
export const session = {
  get token() { return localStorage.getItem(TOKEN_KEY); },
  set(login) {
    if (login.token) localStorage.setItem(TOKEN_KEY, login.token); else localStorage.removeItem(TOKEN_KEY);
    localStorage.setItem('chap.role', login.role || '');
    localStorage.setItem('chap.pid', login.participant_id || '');
  },
  clear() { ['chap.role', 'chap.pid', TOKEN_KEY].forEach((k) => localStorage.removeItem(k)); },
  get role() { return localStorage.getItem('chap.role') || ''; },
  get pid() { return localStorage.getItem('chap.pid') || ''; },
};

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

export async function api(method, path, body) {
  const headers = { Accept: 'application/json' };
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (session.token) headers.Authorization = `Bearer ${session.token}`;
  const res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (res.status === 401) window.dispatchEvent(new CustomEvent('chap:login-needed'));
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join('; ') : data.detail;
    throw new ApiError(res.status, detail || res.statusText);
  }
  return data;
}
export const get = (path) => api('GET', path);
export const post = (path, body) => api('POST', path, body ?? {});

export function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

const timeFmt = new Intl.DateTimeFormat('en-US', { timeZone: TZ, hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
const shortFmt = new Intl.DateTimeFormat('en-US', { timeZone: TZ, hour: '2-digit', minute: '2-digit', hour12: false });
export const fmtTime = (t) => (t ? timeFmt.format(new Date(t * 1000)) : '—');
export const fmtShort = (t) => (t ? shortFmt.format(new Date(t * 1000)) : '—');
export const fmtPct = (x) => (x == null ? '—' : `${Math.round(x * 100)}%`);
export const fmtNum = (x, d = 2) => (x == null || Number.isNaN(x) ? '—' : Number(x).toFixed(d));

export function riskInfo(level) { return RISK[level] || null; }

export function pill(level, { lang = 'en', small = false, label } = {}) {
  const r = RISK[level];
  if (!r) return `<span class="pill none${small ? ' sm' : ''}">${esc(label || '—')}</span>`;
  return `<span class="pill ${r.cls}${small ? ' sm' : ''}"><span aria-hidden="true">${r.icon}</span> ${esc(label || (lang === 'es' ? r.es : r.name))}</span>`;
}

export function statusText(output) {
  if (!output) return 'No data';
  if (output.status === 'warming_up') return 'Warming up';
  if (output.status === 'unavailable') return 'Unavailable';
  return RISK[output.risk_level]?.name || output.label || '—';
}

// A semicircle gauge: four bands (Low → Critical) and a needle at the 0..1 score.
export function gauge(score, level, { size = 132, title = '', sub = '', muted = false } = {}) {
  const w = size, h = size * 0.62, cx = w / 2, cy = h - 6, r = size * 0.42, sw = size * 0.1;
  const pt = (f, rad = r) => {
    const a = Math.PI * (1 - f);
    return [cx + rad * Math.cos(a), cy - rad * Math.sin(a)];
  };
  const arc = (f0, f1) => {
    const [x0, y0] = pt(f0), [x1, y1] = pt(f1);
    return `M${x0.toFixed(1)},${y0.toFixed(1)} A${r},${r} 0 0 1 ${x1.toFixed(1)},${y1.toFixed(1)}`;
  };
  const bands = [[0, 0.25, 'low'], [0.25, 0.5, 'mod'], [0.5, 0.75, 'high'], [0.75, 1, 'crit']];
  const gap = 0.008;
  const active = RISK[level]?.cls;
  let paths = bands.map(([a, b, cls]) => `<path d="${arc(a + gap, b - gap)}" class="band ${cls}${muted ? ' muted' : ''}${!muted && cls === active ? ' on' : ''}" stroke-width="${sw}" fill="none"/>`).join('');
  if (!muted && score != null) {
    const [nx, ny] = pt(Math.max(0, Math.min(1, score)), r - sw * 0.9);
    paths += `<line x1="${cx}" y1="${cy}" x2="${nx.toFixed(1)}" y2="${ny.toFixed(1)}" class="needle"/><circle cx="${cx}" cy="${cy}" r="${size * 0.035}" class="hub"/>`;
  }
  return `<svg class="gauge" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="${esc(title)} ${esc(sub)}">${paths}</svg>`;
}

// ------------------------------------------------------------------ speech
export function speak(text, lang = 'en') {
  if (!('speechSynthesis' in window) || !text) return;
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang === 'es' ? 'es-US' : 'en-US';
  const voice = speechSynthesis.getVoices().find((v) => v.lang.startsWith(lang === 'es' ? 'es' : 'en'));
  if (voice) u.voice = voice;
  speechSynthesis.cancel();
  speechSynthesis.speak(u);
}

// ------------------------------------------------------------------ misc
export function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

export function el(html) {
  const t = document.createElement('template');
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}
