-- Operator accounts for the dashboard login (S4PT-66; FR-34, NFR-22, D4).

-- Accounts are created with `python -m app.operators add <username>`; there is no sign-up
-- page. Only a salted scrypt hash of the password is stored (app/auth.py).
CREATE TABLE operators (
    username      text PRIMARY KEY CHECK (username ~ '^[a-z0-9._-]{3,64}$'),
    password_hash text NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now()
);
