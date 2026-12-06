// Backend API of the dashboard (S4PT-66; I9 and D4 on the System Architecture page).
// REST goes to /api (Caddy forwards it to the backend without the prefix) and the live
// messages come over the WebSocket /ws/operator. The token stays in memory: it is sent in
// the Authorization header and as the first WebSocket message, never in a URL.

export class Unauthorized extends Error {}

const RECONNECT_MIN_MS = 1000;
const RECONNECT_MAX_MS = 15000;
const STABLE_CONNECTION_MS = 10000; // a connection this old resets the reconnect delay
const UNAUTHORIZED = 4001; // close code for a missing, invalid or expired token

// Implements: FR-34 rev 1
export async function login(username, password) {
  const response = await fetch('/api/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  });
  if (response.status === 401 || response.status === 422) {
    throw new Error('Invalid username or password.');
  }
  if (!response.ok) {
    throw new Error(`Login failed (HTTP ${response.status}). Please try again.`);
  }
  const body = await response.json();
  return { token: body.token, expiresAt: Date.parse(body.expires_at) };
}

// Implements: FR-35 rev 1
export async function fetchCameras(token) {
  const response = await fetch('/api/cameras', {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (response.status === 401) {
    throw new Unauthorized('Session ended');
  }
  if (!response.ok) {
    throw new Error(`Cameras could not be loaded (HTTP ${response.status}).`);
  }
  return response.json();
}

// Opens /ws/operator, sends the token as the first message and reconnects with a growing
// delay when the connection drops. Handlers:
//   onMessage(message)        every I9 message from the backend
//   onConnectionChange(state) 'live' or 'reconnecting'
//   onReconnect()             after a reconnect, to load the current state again (D4)
//   onUnauthorized()          the backend closed the socket with 4001 (token expired)
// Returns { close() }.
export function connectOperatorSocket(token, handlers) {
  const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${scheme}//${window.location.host}/ws/operator`;
  let socket = null;
  let stopped = false;
  let timer = null;
  let delayMs = RECONNECT_MIN_MS;
  let openedAt = 0;
  let opens = 0;

  function open() {
    socket = new WebSocket(url);
    socket.onopen = () => {
      socket.send(JSON.stringify({ schema_version: 1, msg: 'auth', token }));
      openedAt = Date.now();
      opens += 1;
      handlers.onConnectionChange?.('live');
      if (opens > 1) {
        handlers.onReconnect?.();
      }
    };
    socket.onmessage = (event) => {
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      handlers.onMessage?.(message);
    };
    socket.onclose = (event) => {
      if (stopped) {
        return;
      }
      if (event.code === UNAUTHORIZED) {
        stopped = true;
        handlers.onUnauthorized?.();
        return;
      }
      if (openedAt && Date.now() - openedAt >= STABLE_CONNECTION_MS) {
        delayMs = RECONNECT_MIN_MS;
      }
      openedAt = 0;
      handlers.onConnectionChange?.('reconnecting');
      timer = setTimeout(open, delayMs);
      delayMs = Math.min(delayMs * 2, RECONNECT_MAX_MS);
    };
  }

  open();
  return {
    close() {
      stopped = true;
      clearTimeout(timer);
      socket?.close(1000);
    },
  };
}
