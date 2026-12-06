import { useEffect, useState } from 'react';
import { Unauthorized, connectOperatorSocket, fetchCameras } from './api.js';
import CameraMap from './CameraMap.jsx';
import {
  STATUS_LABELS,
  applyCameraStatus,
  countByStatus,
  mergeCameras,
  statusOf,
} from './cameras.js';

const MAX_TIMEOUT_MS = 2 ** 31 - 1; // setTimeout fires at once for longer delays

const CONNECTION_LABELS = {
  connecting: 'Connecting…',
  live: 'Live',
  reconnecting: 'Reconnecting…',
};

// Implements: FR-35 rev 1
// The page after login: summary tiles, the live camera map and the camera list.
// D4: the cameras are loaded over REST when the page opens and after every reconnect; the
// status changes arrive over the WebSocket without reloading the page.
export default function Dashboard({ session, onLogout }) {
  const [cameras, setCameras] = useState(() => new Map());
  const [loadError, setLoadError] = useState('');
  const [connection, setConnection] = useState('connecting');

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
        <CameraMap cameras={cameras} />
        <aside className="camera-list" aria-label="Cameras">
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
        </aside>
      </div>
    </div>
  );
}
