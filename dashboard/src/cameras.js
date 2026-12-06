// Camera state of the dashboard (S4PT-66). The cameras come over REST and the status
// changes over the WebSocket; both can arrive in any order, so a status is only replaced
// by one with a newer `ts` (the same rule the backend uses for camera_status).

export const STATUS_LABELS = {
  online: 'Online',
  offline: 'Offline',
  unknown: 'No status yet',
};

export function statusOf(camera) {
  return camera.status ?? 'unknown';
}

// A contract timestamp (UTC, 'Z', 0-6 fractional digits) in milliseconds since 1970.
// Date.parse is only guaranteed for exactly three fractional digits, and the vision
// service may send up to six, so the fraction is cut or padded to milliseconds first.
export function parseTs(ts) {
  const normalized = ts.replace(/(?:\.(\d+))?Z$/, (_, fraction = '') =>
    `.${fraction.padEnd(3, '0').slice(0, 3)}Z`,
  );
  return Date.parse(normalized);
}

function isNewer(ts, than) {
  if (!ts) return false;
  if (!than) return true;
  return parseTs(ts) > parseTs(than);
}

// The cameras from GET /api/cameras, keeping a status received over the WebSocket that is
// newer than the one in the REST answer. Returns a Map of id -> camera.
export function mergeCameras(previous, list) {
  const next = new Map();
  for (const camera of list) {
    const known = previous.get(camera.id);
    if (known && isNewer(known.status_ts, camera.status_ts)) {
      next.set(camera.id, { ...camera, status: known.status, status_ts: known.status_ts });
    } else {
      next.set(camera.id, camera);
    }
  }
  return next;
}

// Implements: FR-35 rev 1
// An I9 camera_status message applied to the cameras; unchanged if it is older than the
// status we have, or for a camera that is not on the map.
export function applyCameraStatus(cameras, message) {
  const camera = cameras.get(message.camera_id);
  if (!camera || !isNewer(message.ts, camera.status_ts)) {
    return cameras;
  }
  const next = new Map(cameras);
  next.set(camera.id, { ...camera, status: message.status, status_ts: message.ts });
  return next;
}

export function countByStatus(cameras) {
  const counts = { online: 0, offline: 0, unknown: 0 };
  for (const camera of cameras.values()) {
    counts[statusOf(camera)] += 1;
  }
  return counts;
}
