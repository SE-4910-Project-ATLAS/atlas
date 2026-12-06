// Unit tests of the camera state (S4PT-66), run with `npm test` (Node's built-in test runner).
// Tests: FR-35 rev 1
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { applyCameraStatus, countByStatus, mergeCameras, parseTs } from './cameras.js';

const goztepe = {
  id: 'izum-001',
  name: 'Göztepe',
  lat: 38.399,
  lon: 27.095,
  view_bearing: 90,
  status: null,
  status_ts: null,
};
const mithatpasa = {
  ...goztepe,
  id: 'izum-002',
  name: 'Mithatpaşa',
  status: 'online',
  status_ts: '2026-12-06T10:00:00.000Z',
};

function status(cameraId, value, ts) {
  return { schema_version: 1, msg: 'camera_status', camera_id: cameraId, status: value, ts };
}

test('timestamps with 0 to 6 fractional digits are read to the millisecond', () => {
  const expected = Date.UTC(2026, 11, 6, 10, 0, 5, 120);
  assert.equal(parseTs('2026-12-06T10:00:05.12Z'), expected);
  assert.equal(parseTs('2026-12-06T10:00:05.120Z'), expected);
  assert.equal(parseTs('2026-12-06T10:00:05.120999Z'), expected);
  assert.equal(parseTs('2026-12-06T10:00:05Z'), Date.UTC(2026, 11, 6, 10, 0, 5));
});

test('cameras are counted by status', () => {
  const cameras = mergeCameras(new Map(), [goztepe, mithatpasa]);
  assert.deepEqual(countByStatus(cameras), { online: 1, offline: 0, unknown: 1 });
});

test('a newer status from the WebSocket replaces the status', () => {
  const cameras = mergeCameras(new Map(), [goztepe, mithatpasa]);
  const next = applyCameraStatus(cameras, status('izum-002', 'offline', '2026-12-06T10:00:05Z'));
  assert.equal(next.get('izum-002').status, 'offline');
  assert.equal(next.get('izum-002').status_ts, '2026-12-06T10:00:05Z');
});

test('an older status, or one for a camera that is not on the map, changes nothing', () => {
  const cameras = mergeCameras(new Map(), [goztepe, mithatpasa]);
  const older = status('izum-002', 'offline', '2026-12-06T09:59:59.999999Z');
  assert.equal(applyCameraStatus(cameras, older), cameras);
  assert.equal(applyCameraStatus(cameras, status('izum-099', 'online', '2026-12-06T11:00:00Z')), cameras);
});

test('the first status of a camera without one is taken', () => {
  const cameras = mergeCameras(new Map(), [goztepe]);
  const next = applyCameraStatus(cameras, status('izum-001', 'online', '2026-12-06T08:00:00.000Z'));
  assert.equal(next.get('izum-001').status, 'online');
});

test('a REST answer keeps a newer status that came over the WebSocket first', () => {
  const live = applyCameraStatus(
    mergeCameras(new Map(), [goztepe, mithatpasa]),
    status('izum-002', 'offline', '2026-12-06T10:00:05.000123Z'),
  );
  // The REST answer was read before that change, so it still says online at 10:00:00.
  const merged = mergeCameras(live, [goztepe, mithatpasa]);
  assert.equal(merged.get('izum-002').status, 'offline');
});

test('a newer REST answer wins, and cameras missing from it are removed', () => {
  const cameras = mergeCameras(new Map(), [goztepe, mithatpasa]);
  const newer = { ...mithatpasa, status: 'offline', status_ts: '2026-12-06T10:01:00.000Z' };
  const merged = mergeCameras(cameras, [newer]);
  assert.equal(merged.size, 1);
  assert.equal(merged.get('izum-002').status, 'offline');
});
