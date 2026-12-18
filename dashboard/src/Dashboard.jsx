import { useEffect, useRef, useState } from 'react';
import AlertList from './AlertList.jsx';
import {
  alertedCameraIds,
  applyAlertCard,
  applySnapshotReady,
  shouldPlaySound,
  sortedCards,
} from './alerts.js';
import { Unauthorized, connectOperatorSocket, fetchCameras } from './api.js';
import CameraMap from './CameraMap.jsx';
import {
  STATUS_LABELS,
  applyCameraStatus,
  countByStatus,
  mergeCameras,
  statusOf,
} from './cameras.js';
import { playAlertSound } from './sound.js';

const MAX_TIMEOUT_MS = 2 ** 31 - 1; // setTimeout fires at once for longer delays
const CLOCK_MS = 30_000; // how often the map marks of old alert cards are checked

const CONNECTION_LABELS = {
  connecting: 'Connecting…',
  live: 'Live',
  reconnecting: 'Reconnecting…',
};

// Implements: FR-35 rev 1, FR-36 rev 1
// The page after login: summary tiles, the live camera map, the alert cards and the camera
// list. D4: the cameras are loaded over REST when the page opens and after every reconnect;
// the status changes and the alert cards arrive over the WebSocket without reloading.
export default function Dashboard({ session, onLogout }) {
  const [cameras, setCameras] = useState(() => new Map());
  const [loadError, setLoadError] = useState('');
  const [connection, setConnection] = useState('connecting');
  // The cards are also kept in a ref, so that two messages in a row see each other's
  // change before React renders (the sound must be played once per card).
  const cardsRef = useRef(new Map());
  const [cards, setCards] = useState(() => new Map());
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    const clock = setInterval(() => setNow(Date.now()), CLOCK_MS);
    return () => clearInterval(clock);
  }, []);

  useEffect(() => {
    let active = true;

    function reload() {
      fetchCameras(session.token)
        .then((list) => {
          if (!active) return;
          setCameras((previous) => mergeCameras(previous, list));
          setLoadError('');
        })
        .catch((err) => {
          if (!active) return;
          if (err instanceof Unauthorized) {
            onLogout(true);
          } else {
            setLoadError(
              err instanceof TypeError ? 'The server cannot be reached.' : err.message,
            );
          }
        });
    }

    reload();
    const socket = connectOperatorSocket(session.token, {
      onMessage: (message) => {
        if (message.msg === 'camera_status') {
          setCameras((previous) => applyCameraStatus(previous, message));
        } else if (message.msg === 'alert_card' || message.msg === 'snapshot_ready') {
          const previous = cardsRef.current;
          let next;
          if (message.msg === 'alert_card') {
            if (shouldPlaySound(previous, message, Date.now())) {
              playAlertSound();
            }
            next = applyAlertCard(previous, message);
          } else {
            next = applySnapshotReady(previous, message);
          }
          if (next !== previous) {
            cardsRef.current = next;
            setCards(next);
            setNow(Date.now());
          }
        }
      },
      onConnectionChange: setConnection,
      onReconnect: reload,
      onUnauthorized: () => onLogout(true),
    });
    // The token expires even when the socket is not connected at that moment.
    const untilExpiry = Math.min(Math.max(0, session.expiresAt - Date.now()), MAX_TIMEOUT_MS);
    const expiry = setTimeout(() => onLogout(true), untilExpiry);

    return () => {
      active = false;
      socket.close();
      clearTimeout(expiry);
    };
  }, [session, onLogout]);

  const counts = countByStatus(cameras);
  const list = [...cameras.values()];
  const alerted = alertedCameraIds(cards, now);

  return (
    <div className="dashboard">
      <header className="topbar">
        <h1>ATLAS Operator Dashboard</h1>
        <span className={`connection connection-${connection}`} role="status">
          {CONNECTION_LABELS[connection]}
        </span>
        <span className="operator">{session.username}</span>
        <button type="button" onClick={() => onLogout(false)}>
          Log out
        </button>
      </header>

      <section className="tiles" aria-label="Camera summary">
        <div className="tile">
          <span className="tile-value">{counts.online}</span>
          <span className="tile-label">Cameras online</span>
        </div>
        <div className="tile">
          <span className="tile-value">{counts.offline}</span>
          <span className="tile-label">Cameras offline</span>
        </div>
        <div className="tile">
          <span className="tile-value">{counts.unknown}</span>
          <span className="tile-label">No status yet</span>
        </div>
      </section>

      {loadError && (
        <p className="error" role="alert">
          {loadError}
        </p>
      )}

      <div className="content">
        <CameraMap cameras={cameras} alerted={alerted} />
        <aside className="side" aria-label="Alerts and cameras">
          <AlertList cards={sortedCards(cards)} cameras={cameras} />
          <section className="camera-list" aria-label="Cameras">
            <h2>Cameras</h2>
            {list.length === 0 ? (
              <p>No cameras are configured yet.</p>
            ) : (
              <ul>
                {list.map((camera) => (
                  <li key={camera.id}>
                    <span className={`dot dot-${statusOf(camera)}`} aria-hidden="true" />
                    <span className="camera-name">{camera.name}</span>
                    <span className="camera-status">{STATUS_LABELS[statusOf(camera)]}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </aside>
      </div>
    </div>
  );
}
