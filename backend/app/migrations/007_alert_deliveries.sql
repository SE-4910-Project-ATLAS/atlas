-- S4PT-75: one row per incident and alerted driver (FR-17, FR-18, FR-19; D3).
-- The primary key keeps a driver from being alerted twice for the same incident.
-- driver_id is the pseudonymous id of driver_positions; no position is stored (NFR-21).

CREATE TABLE alert_deliveries (
    event_id   uuid NOT NULL REFERENCES incidents (event_id) ON DELETE CASCADE,
    driver_id  text NOT NULL,
    sent_at    timestamptz NOT NULL,
    delivered  boolean NOT NULL,  -- the driver had an open /ws/driver socket
    acked_at   timestamptz,       -- first ack of the app (D3)
    cleared_at timestamptz,       -- all_clear sent (FR-19)
    PRIMARY KEY (event_id, driver_id)
);

-- clear_ended() looks for the alerts that have no all_clear yet.
CREATE INDEX alert_deliveries_not_cleared ON alert_deliveries (event_id) WHERE cleared_at IS NULL;
