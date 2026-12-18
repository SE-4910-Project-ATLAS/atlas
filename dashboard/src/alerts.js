// Alert cards of the dashboard (S4PT-77; I9 `alert_card` and `snapshot_ready`). The backend
// sends a card for each new incident, and after `auth` the cards of the incidents of the
// last 24 hours again, so the same card can arrive twice: the cards are kept by event_id.
import { parseTs } from './cameras.js';

export const MAX_CARDS = 50; // as many as the backend sends after `auth`

// A card that arrives at most this long after its event was confirmed plays the alert
// sound; older cards (after a page load or a reconnect) are shown without it.
export const SOUND_MAX_AGE_MS = 30_000;

// How long the camera of an emergency-vehicle card stays marked on the map. The incident
// lifecycle (FR-39) will replace this with the real end of the incident.
export const MARK_MS = 10 * 60_000;

export const TYPE_LABELS = {
  emergency_vehicle: 'Emergency vehicle',
  stalled_vehicle: 'Stalled vehicle',
  accident: 'Accident',
};

export const VEHICLE_LABELS = {
  ambulance: 'Ambulance',
  police_car: 'Police car',
  fire_truck: 'Fire truck',
};

export function cardTitle(card) {
  return VEHICLE_LABELS[card.vehicle_type] ?? TYPE_LABELS[card.type] ?? card.type;
}

// Implements: FR-36 rev 1
// Whether an incoming alert_card should play the alert sound: a new emergency-vehicle
// card (not one we already show), not late (D1), and confirmed recently.
export function shouldPlaySound(cards, message, nowMs) {
  return (
    message.type === 'emergency_vehicle' &&
    !message.late &&
    !cards.has(message.event_id) &&
    nowMs - parseTs(message.ts) <= SOUND_MAX_AGE_MS
  );
}

// Implements: FR-36 rev 1
// An I9 alert_card added to the cards (a Map of event_id -> card). A card we already have
// keeps its place; only a snapshot_id it did not have yet is taken over. Beyond MAX_CARDS
// the oldest cards are dropped.
export function applyAlertCard(cards, message) {
  const known = cards.get(message.event_id);
  if (known) {
    if (known.snapshot_id || !message.snapshot_id) {
      return cards;
    }
    const next = new Map(cards);
    next.set(known.event_id, { ...known, snapshot_id: message.snapshot_id });
    return next;
  }
  const next = new Map(cards);
  next.set(message.event_id, message);
  if (next.size > MAX_CARDS) {
    const keep = sortedCards(next).slice(0, MAX_CARDS);
    return new Map(keep.map((card) => [card.event_id, card]));
  }
  return next;
}

// An I9 snapshot_ready applied to its card; unchanged for an unknown event_id.
export function applySnapshotReady(cards, message) {
  const known = cards.get(message.event_id);
  if (!known || known.snapshot_id === message.snapshot_id) {
    return cards;
  }
  const next = new Map(cards);
  next.set(known.event_id, { ...known, snapshot_id: message.snapshot_id });
  return next;
}

// The cards, newest event first.
export function sortedCards(cards) {
  return [...cards.values()].sort((a, b) => parseTs(b.ts) - parseTs(a.ts));
}

// Implements: FR-36 rev 1
// The cameras to mark on the map: those with an emergency-vehicle card from the last
// MARK_MS.
export function alertedCameraIds(cards, nowMs) {
  const ids = new Set();
  for (const card of cards.values()) {
    if (card.type === 'emergency_vehicle' && nowMs - parseTs(card.ts) <= MARK_MS) {
      ids.add(card.camera_id);
    }
  }
  return ids;
}
