-- OpenStreetMap road class of every road edge, for warning zone option B+ (S4PT-87, FR-15).
-- Edges imported before this migration have '' and count as side roads: import them again.
-- IF NOT EXISTS: databases that ran this file as 005_road_class.sql already have the column.
ALTER TABLE road_edges ADD COLUMN IF NOT EXISTS highway text NOT NULL DEFAULT '';
