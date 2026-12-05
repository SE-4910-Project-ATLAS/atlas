-- Incidents and camera status from the vision service (S4PT-62; I2, I3, I4 and D1 of the
-- System Architecture page).

-- One row per event_id: the vision service sends the same event_id while the vehicle stays
-- in view, and a repeated message updates the row instead of creating a new incident (D3).
CREATE TABLE incidents (
    event_id          uuid PRIMARY KEY,
    track_id          text NOT NULL,
    type              text NOT NULL
                      CHECK (type IN ('emergency_vehicle', 'stalled_vehicle', 'accident')),
    vehicle_type      text CHECK (vehicle_type IN ('ambulance', 'police_car', 'fire_truck')),
    camera_id         text NOT NULL,
    ts                timestamptz NOT NULL,  -- frame that confirmed the event (first message)
    speed_kmh         double precision,
    direction         double precision,
    confidence        double precision,
    beacon_confidence double precision,
    lanes             integer[] NOT NULL DEFAULT '{}',
    snapshot_id       uuid,
    -- Older than 10 s when first received: stored, shown as late, no driver alerts (D1).
    late              boolean NOT NULL,
    first_received_at timestamptz NOT NULL,
    last_received_at  timestamptz NOT NULL,
    message           jsonb NOT NULL  -- the last I2 message of the event, as received
);
CREATE INDEX incidents_ts_idx ON incidents (ts);
CREATE INDEX incidents_camera_ts_idx ON incidents (camera_id, ts);

-- Latest status of each camera (FR-02, NFR-03). Only a message with a newer ts changes it,
-- so a delayed older message cannot bring back an old status.
CREATE TABLE camera_status (
    camera_id   text PRIMARY KEY,
    status      text NOT NULL CHECK (status IN ('online', 'offline')),
    ts          timestamptz NOT NULL,  -- time the status changed, from the vision service
    received_at timestamptz NOT NULL
);
