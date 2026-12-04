// Polar H10 frame parsing in the browser client. Run: node --test tests/js/polar.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { parseAcc, parseHeartRate } from '../../web/polar.js';

const view = (bytes) => new DataView(new Uint8Array(bytes).buffer);

test('heart rate with RR intervals in 1/1024 s', () => {
  // flags 0x10 (RR present, 8-bit HR), HR 72, RR 819 and 1024 (little endian)
  const { hr, rr } = parseHeartRate(view([0x10, 72, 0x33, 0x03, 0x00, 0x04]));
  assert.equal(hr, 72);
  assert.deepEqual(rr.map((v) => Math.round(v)), [800, 1000]);
});

test('16-bit heart rate and energy field are skipped correctly', () => {
  const { hr, rr } = parseHeartRate(view([0x19, 0x2c, 0x01, 0xff, 0xff, 0x00, 0x04]));
  assert.equal(hr, 300);
  assert.deepEqual(rr, [1000]);
});

test('ACC frame type 1 (16-bit milli-g) becomes g', () => {
  const header = [0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0x01];
  const sample = (x, y, z) => [x, y, z].flatMap((v) => [v & 0xff, (v >> 8) & 0xff]);
  const out = parseAcc(view([...header, ...sample(-20, 5, 998), ...sample(500, 0, 866)]));
  assert.deepEqual(out, [[-0.02, 0.005, 0.998], [0.5, 0, 0.866]]);
});

test('ACC frame type 2 (24-bit) keeps the sign', () => {
  const header = [0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0x02];
  const s24 = (v) => [v & 0xff, (v >> 8) & 0xff, (v >> 16) & 0xff];
  assert.deepEqual(parseAcc(view([...header, ...s24(-1000), ...s24(0), ...s24(1000)])), [[-1, 0, 1]]);
});

test('non-ACC PMD frames are ignored', () => {
  assert.deepEqual(parseAcc(view([0x00, 1, 2, 3])), []);
});
