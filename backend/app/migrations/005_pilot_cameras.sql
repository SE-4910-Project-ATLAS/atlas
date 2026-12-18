-- Cameras of the pilot corridors I1 + I5 and I8 (S4PT-79).

-- The viewing direction of a camera that never delivered a picture could not be read in
-- S4PT-73, so it is not known (NULL), not a guess.
ALTER TABLE cameras ALTER COLUMN view_bearing DROP NOT NULL;

-- Did the camera deliver frames in the stream measurements of S4PT-73? A camera that did not
-- stays in the table, marked false, so the map and the pilot list stay complete. NULL: not
-- measured (for example the test cameras of S4PT-63).
ALTER TABLE cameras ADD COLUMN delivers_frames boolean;
