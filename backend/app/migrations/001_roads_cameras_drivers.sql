-- Road network, cameras and latest driver positions (S4PT-63; FR-14, FR-15, FR-16).

CREATE EXTENSION IF NOT EXISTS postgis;

-- Directed road edges from OpenStreetMap: a two-way street is stored as two edges, one per
-- direction, with the geometry drawn from `source` to `target`. A one-way street has one.
CREATE TABLE road_edges (
    id         bigserial PRIMARY KEY,
    osm_way_id bigint NOT NULL,
    source     bigint NOT NULL,  -- OSM node id where the edge starts
    target     bigint NOT NULL,  -- OSM node id where the edge ends
    length_m   double precision NOT NULL CHECK (length_m > 0),
    geom       geometry(LineString, 4326) NOT NULL
);
CREATE INDEX road_edges_geom_idx ON road_edges USING gist (geom);

CREATE TABLE cameras (
    id           text PRIMARY KEY,  -- the camera id of the vision service camera list
    name         text NOT NULL,
    geom         geometry(Point, 4326) NOT NULL,
    view_bearing double precision NOT NULL CHECK (view_bearing >= 0 AND view_bearing < 360)
);

-- Only the latest position of each driver; an update overwrites it (FR-14, no history).
CREATE TABLE driver_positions (
    driver_id  text PRIMARY KEY,
    geom       geometry(Point, 4326) NOT NULL,
    heading    double precision NOT NULL CHECK (heading >= 0 AND heading < 360),
    speed_kmh  double precision,
    updated_at timestamptz NOT NULL
);
CREATE INDEX driver_positions_geom_idx ON driver_positions USING gist (geom);
