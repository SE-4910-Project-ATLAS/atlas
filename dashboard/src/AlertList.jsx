import { cardTitle } from './alerts.js';
import { parseTs } from './cameras.js';

// Implements: FR-36 rev 1
// The alert cards, newest first. A card shows what was seen, at which camera and when. A
// late card (older than 10 s when the backend received it) sent no driver alert (D1). The
// snapshot itself is shown in the incident details later (FR-37); the card only says
// whether it is stored.
export default function AlertList({ cards, cameras }) {
  return (
    <section className="alerts" aria-label="Alerts">
      <h2>Alerts</h2>
      {cards.length === 0 ? (
        <p>No alerts in the last 24 hours.</p>
      ) : (
        <ul>
          {cards.map((card) => (
            <li
              key={card.event_id}
              className={`alert-card alert-${card.type}${card.late ? ' alert-late' : ''}`}
            >
              <div className="alert-title">
                <strong>{cardTitle(card)}</strong>
                <time dateTime={card.ts}>{new Date(parseTs(card.ts)).toLocaleTimeString()}</time>
              </div>
              <div className="alert-camera">
                {cameras.get(card.camera_id)?.name ?? card.camera_id}
              </div>
              <div className="alert-details">
                {card.lanes.length > 0 && <span>Lanes {card.lanes.join(', ')} · </span>}
                <span>{card.snapshot_id ? 'Snapshot stored' : 'No snapshot yet'}</span>
              </div>
              {card.late && <div className="alert-note">Late: no driver alert was sent</div>}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
