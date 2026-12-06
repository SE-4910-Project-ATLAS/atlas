-- Installations of the driver app (S4PT-65; I6, NFR-21).

-- The app registers itself once with POST /drivers and gets a random driver_id and a
-- signed driver token (app/auth.py). No name, phone number or e-mail is stored. Deleting a
-- row makes the token of that installation invalid.
CREATE TABLE drivers (
    driver_id  uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now()
);
