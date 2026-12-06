"""API of the driver app (S4PT-65; I6, FR-14, FR-29, NFR-21).

    POST /drivers        registers an installation of the app -> driver_id and driver token
                         (Caddy serves it as /api/drivers)

There is no driver account: the app registers itself once and keeps the token on the
phone. No name, phone number or e-mail is stored (NFR-21).
"""

import logging
import uuid
from datetime import datetime

from fastapi import APIRouter, status
from pydantic import BaseModel

from app import auth, live
from app.db import connect

log = logging.getLogger("atlas.driver")

router = APIRouter()


class RegistrationResponse(BaseModel):
    driver_id: str
    token: str
    expires_at: str


# Implements: NFR-21 rev 1
@router.post("/drivers", status_code=status.HTTP_201_CREATED)
def register_driver() -> RegistrationResponse:
    driver_id = str(uuid.uuid4())
    with connect() as conn:
        conn.execute("INSERT INTO drivers (driver_id) VALUES (%s)", (driver_id,))
    token, expires = auth.issue_driver_token(driver_id)
    log.info("driver %s registered", driver_id)
    return RegistrationResponse(driver_id=driver_id, token=token, expires_at=live.utc_iso(expires))


def known_driver(token: str) -> tuple[str, datetime] | None:
    """The driver_id and token expiry of a valid driver token whose installation is still
    registered, else None."""
    try:
        driver_id, expires = auth.verify_driver_token(token)
    except auth.InvalidToken:
        return None
    with connect() as conn:
        row = conn.execute("SELECT 1 FROM drivers WHERE driver_id = %s", (driver_id,)).fetchone()
    return (driver_id, expires) if row else None
