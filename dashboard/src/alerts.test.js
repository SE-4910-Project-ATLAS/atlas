// Unit tests of the alert cards (S4PT-77), run with `npm test` (Node's built-in test runner).
// Tests: FR-36 rev 1
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  MARK_MS,
  MAX_CARDS,
  SOUND_MAX_AGE_MS,
  alertedCameraIds,
  applyAlertCard,
  applySnapshotReady,
  cardTitle,
  shouldPlaySound,
  sortedCards,
} from './alerts.js';

const NOW = Date.UTC(2026, 11, 18, 10, 0, 0);

function iso(ms) {
  return new Date(ms).toISOString();
}

// An I9 alert_card like contracts/examples/i9-dashboard-messages.alert_card.json.
function card(changes = {}) {
  return {
    schema_version: 1,
    msg: 'alert_card',
    event_id: '3f2b8c1e-6a4d-4f0e-9b7a-1c2d3e4f5a6b',
    type: 'emergency_vehicle',
    vehicle_type: 'ambulance',
    camera_id: 'izum-k54',
    ts: iso(NOW - 2000),
    late: false,
    lanes: [],
    snapshot_id: null,
    ...changes,
  };
}

function snapshotReady(eventId, snapshotId) {
  return {
    schema_version: 1,
    msg: 'snapshot_ready',
    event_id: eventId,
    snapshot_id: snapshotId,
    ts: iso(NOW),
  };
}

test('a new, recent emergency-vehicle card plays the sound', () => {
  assert.equal(shouldPlaySound(new Map(), card(), NOW), true);
});

test('a card we already show does not play the sound again', () => {
  const cards = applyAlertCard(new Map(), card());
  assert.equal(shouldPlaySound(cards, card(), NOW), false);
});

test('late, old and non-emergency cards are shown without the sound', () => {
  const empty = new Map();
  assert.equal(shouldPlaySound(empty, card({ late: true }), NOW), false);
  const old = card({ ts: iso(NOW - SOUND_MAX_AGE_MS - 1) });
  assert.equal(shouldPlaySound(empty, old, NOW), false);
  const stalled = card({ type: 'stalled_vehicle', vehicle_type: null });
  assert.equal(shouldPlaySound(empty, stalled, NOW), false);
});

test('the same card twice (live and after auth) is kept once', () => {
  const once = applyAlertCard(new Map(), card());
  const twice = applyAlertCard(once, card());
  assert.equal(twice, once);
  assert.equal(twice.size, 1);
});

test('a repeated card only adds a snapshot the first one did not have', () => {
  const cards = applyAlertCard(new Map(), card());
  const withSnapshot = applyAlertCard(cards, card({ snapshot_id: 'snap-1' }));
  assert.equal(withSnapshot.get(card().event_id).snapshot_id, 'snap-1');
  assert.equal(applyAlertCard(withSnapshot, card()), withSnapshot);
});

test('snapshot_ready marks the snapshot of its card; unknown events are ignored', () => {
  const cards = applyAlertCard(new Map(), card());
  const ready = applySnapshotReady(cards, snapshotReady(card().event_id, 'snap-1'));
  assert.equal(ready.get(card().event_id).snapshot_id, 'snap-1');
  assert.equal(applySnapshotReady(ready, snapshotReady('other', 'snap-2')), ready);
});

test('cards are sorted newest first and at most MAX_CARDS are kept', () => {
  let cards = new Map();
  for (let i = 0; i < MAX_CARDS + 5; i += 1) {
    cards = applyAlertCard(cards, card({ event_id: `e${i}`, ts: iso(NOW - (100 - i) * 1000) }));
  }
  const sorted = sortedCards(cards);
  assert.equal(sorted.length, MAX_CARDS);
  assert.equal(sorted[0].event_id, `e${MAX_CARDS + 4}`);
  assert.equal(cards.has('e0'), false); // the oldest were dropped
});

test('only cameras with a recent emergency-vehicle card are marked on the map', () => {
  let cards = applyAlertCard(new Map(), card({ event_id: 'a', camera_id: 'izum-k54' }));
  cards = applyAlertCard(
    cards,
    card({ event_id: 'b', camera_id: 'izum-k52', ts: iso(NOW - MARK_MS - 1000) }),
  );
  cards = applyAlertCard(
    cards,
    card({ event_id: 'c', camera_id: 'izum-k68', type: 'accident', vehicle_type: null }),
  );
  assert.deepEqual([...alertedCameraIds(cards, NOW)], ['izum-k54']);
});

test('the card title names the vehicle, or the type when there is none', () => {
  assert.equal(cardTitle(card()), 'Ambulance');
  assert.equal(cardTitle(card({ type: 'accident', vehicle_type: null })), 'Accident');
});
