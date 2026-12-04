// Polar H10 over Web Bluetooth, no dependencies: heartbeats (standard Heart Rate service, RR
// intervals) and the chest accelerometer (Polar Measurement Data service). Samples go to
// /api/ingest in CHAP's shared format once a second, so the phone or laptop is only a relay.
// Needs Chrome / Edge on desktop or Android, over HTTPS or localhost. iOS browsers lack Web Bluetooth.

import { post } from './common.js';

const HR_SERVICE = 'heart_rate';
const HR_MEASUREMENT = 'heart_rate_measurement';
const PMD_SERVICE = 'fb005c80-02e7-f387-1cad-8acd2d8df0c8';
const PMD_CONTROL = 'fb005c81-02e7-f387-1cad-8acd2d8df0c8';
const PMD_DATA = 'fb005c82-02e7-f387-1cad-8acd2d8df0c8';
const ACC_RATE_HZ = 50;
// Start ACC: op 0x02, type 0x02 (ACC); sample rate 50 Hz; resolution 16 bit; range 4 G.
const START_ACC = new Uint8Array([0x02, 0x02, 0x00, 0x01, ACC_RATE_HZ, 0x00, 0x01, 0x01, 0x10, 0x00, 0x02, 0x01, 0x04, 0x00]);

export const bluetoothAvailable = () => typeof navigator !== 'undefined' && !!navigator.bluetooth;

// Heart Rate Measurement (Bluetooth SIG 0x2A37): flags, HR (8/16 bit), [energy], RR in 1/1024 s.
export function parseHeartRate(view) {
  const flags = view.getUint8(0);
  let i = 1;
  const hr = flags & 0x01 ? view.getUint16(i, true) : view.getUint8(i);
  i += flags & 0x01 ? 2 : 1;
  if (flags & 0x08) i += 2;
  const rr = [];
  if (flags & 0x10) for (; i + 1 < view.byteLength; i += 2) rr.push((view.getUint16(i, true) / 1024) * 1000);
  return { hr, rr };
}

// PMD ACC frame: [0] type 0x02, [1..8] timestamp, [9] frame type (0 = 8-bit, 1 = 16-bit, 2 = 24-bit),
// then x,y,z per sample in milli-g, little endian. Returns g.
export function parseAcc(view) {
  if (view.getUint8(0) !== 0x02) return [];
  const frameType = view.getUint8(9);
  const bytes = [1, 2, 3][frameType];
  if (!bytes) throw new Error(`Unsupported ACC frame type ${frameType}`);
  const read = (o) => {
    if (bytes === 1) return view.getInt8(o);
    if (bytes === 2) return view.getInt16(o, true);
    const v = view.getUint8(o) | (view.getUint8(o + 1) << 8) | (view.getUint8(o + 2) << 16);
    return v & 0x800000 ? v - 0x1000000 : v;
  };
  const out = [];
  for (let o = 10; o + 3 * bytes <= view.byteLength; o += 3 * bytes) {
    out.push([read(o) / 1000, read(o + bytes) / 1000, read(o + 2 * bytes) / 1000]);
  }
  return out;
}

export class PolarStream {
  constructor({ participantId, onStatus = () => {}, mode = 'live' }) {
    this.pid = participantId;
    this.onStatus = onStatus;
    this.mode = mode;
    this.buffer = [];
    this.device = null;
    this.timer = null;
    this.lastAccT = 0;
    this.counts = { acc: 0, rr: 0, sent: 0, failed: 0 };
  }

  status(state, message) { this.onStatus({ state, message, counts: { ...this.counts } }); }

  async connect() {
    if (!bluetoothAvailable()) throw new Error('Web Bluetooth needs Chrome or Edge over HTTPS or localhost.');
    this.device = await navigator.bluetooth.requestDevice({
      filters: [{ namePrefix: 'Polar H10' }], optionalServices: [HR_SERVICE, PMD_SERVICE],
    });
    this.device.addEventListener('gattserverdisconnected', () => this.status('disconnected', 'Strap disconnected.'));
    this.status('connecting', `Connecting to ${this.device.name}…`);
    const server = await this.device.gatt.connect();

    const hr = await (await server.getPrimaryService(HR_SERVICE)).getCharacteristic(HR_MEASUREMENT);
    hr.addEventListener('characteristicvaluechanged', (e) => this.onHeart(e.target.value));
    await hr.startNotifications();

    try {
      const pmd = await server.getPrimaryService(PMD_SERVICE);
      const control = await pmd.getCharacteristic(PMD_CONTROL);
      const data = await pmd.getCharacteristic(PMD_DATA);
      await control.startNotifications();
      data.addEventListener('characteristicvaluechanged', (e) => this.onAcc(e.target.value));
      await data.startNotifications();
      await control.writeValueWithResponse(START_ACC);
    } catch (error) {
      this.status('partial', `Heart rate only: accelerometer not started (${error.message}).`);
    }
    this.timer = setInterval(() => this.flush(), 1000);
    this.status('connected', `Streaming from ${this.device.name} as ${this.pid}.`);
  }

  onHeart(view) {
    const { hr, rr } = parseHeartRate(view);
    if (!rr.length) return;
    this.counts.rr += rr.length;
    this.buffer.push({ stream: 'rr', t: Date.now() / 1000, rr_ms: rr.map((v) => Math.round(v * 10) / 10), hr });
  }

  onAcc(view) {
    const samples = parseAcc(view);
    if (!samples.length) return;
    // The last sample arrived now; spread the rest back at the sample rate (monotonic per stream).
    const now = Date.now() / 1000;
    let t = Math.max(now - (samples.length - 1) / ACC_RATE_HZ, this.lastAccT + 1 / ACC_RATE_HZ / 2);
    for (const [ax, ay, az] of samples) {
      this.buffer.push({ stream: 'acc', t: Math.round(t * 1000) / 1000, ax, ay, az });
      this.lastAccT = t;
      t += 1 / ACC_RATE_HZ;
    }
    this.counts.acc += samples.length;
  }

  async flush() {
    if (!this.buffer.length) return;
    const samples = this.buffer.splice(0, this.buffer.length);
    try {
      await post('/api/ingest', { participant_id: this.pid, samples, mode: this.mode, source: 'polar_h10' });
      this.counts.sent += samples.length;
    } catch (error) {
      this.counts.failed += samples.length;
      if (samples.length < 5000) this.buffer.unshift(...samples);  // retry next second
      this.status('error', `Upload failed: ${error.message}`);
      return;
    }
    this.status('connected', `Streaming as ${this.pid}: ${this.counts.acc} accelerometer readings, ${this.counts.rr} heartbeats sent.`);
  }

  disconnect() {
    clearInterval(this.timer);
    this.flush();
    if (this.device?.gatt?.connected) this.device.gatt.disconnect();
    this.status('disconnected', 'Disconnected.');
  }
}
