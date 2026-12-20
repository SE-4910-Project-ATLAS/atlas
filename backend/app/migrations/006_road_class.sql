-- OpenStreetMap road class of every road edge, for warning zone option B+ (S4PT-87, FR-15).
-- Edges imported before this migration have '' and count as side roads: import them again.
ALTER TABLE road_edges ADD COLUMN highway text NOT NULL DEFAULT '';
