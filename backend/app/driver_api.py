"""API of the driver app (S4PT-65; I6, FR-14, FR-29, NFR-21).

    POST /drivers        registers an installation of the app -> driver_id and driver token
                         (Caddy serves it as /api/drivers)
    WS   /ws/driver      I6 messages in Driving Mode; the first message must be `auth`
    POST /location       one I6 `position` when the socket is down (Bearer driver token)

There is no driver account: the app registers itself once and keeps the token on the
phone. No name, phone number or e-mail is stored (NFR-21).

Only the latest position of each driver is stored (FR-14), with the receive time of the
server, because the phone's clock may be off and the age rule of zone.select_drivers uses
the server's clock. A position whose `ts` is more than 60 s old is ignored. `driving_mode_off`
deletes the stored position and the backend closes the socket with 1000.

Coordinates are personal data (NFR-21): they arrive only in message bodies, never in a URL,
and no log line and no error answer contains a message. Invalid messages on the socket are
ignored and counted; after MAX_INVALID_MESSAGES the socket is closed with 1008.
"""

import contextlib
import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated

import anyio
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app import auth, events, live, zone
from app.db import connect

log = logging.getLogger("atlas.driver")

router = APIRouter()

AUTH_TIMEOUT_S = 5.0  # I6 `auth`, as on /ws/operator
UNAUTHORIZED = 4001  # WebSocket close code for a missing, invalid or expired token
POLICY_VIOLATION = 1008  # too many invalid messages
INTERNAL_ERROR = 1011  # a position could not be stored (database down); the app reconnects
MAX_INVALID_MESSAGES = 20
MAX_MESSAGE_LENGTH = 8192  # an I6 message is a few hundred bytes
MAX_POSITION_AGE = timedelta(seconds=60)

I6_SCHEMA = "i6-driver-location"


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


def parse(text: str | bytes | None) -> dict | None:
    """A valid I6 message, else None. NaN and Infinity are refused (JSON has neither, and a
    schema range check does not catch NaN)."""
    if not text or len(text) > MAX_MESSAGE_LENGTH:
        return None
    try:
        data = json.loads(text, parse_constant=_refuse_constant)
    except ValueError, RecursionError:  # also bad UTF-8; RecursionError: deep nesting
        return None
    if not events.validators()[I6_SCHEMA].is_valid(data):
        return None
    if "ts" in data:
        try:  # the schema pattern also lets through dates like 2026-02-30
            datetime.fromisoformat(data["ts"])
        except ValueError:
            return None
    return data


def _refuse_constant(name: str) -> None:
    raise ValueError(name)


def is_current(message: dict, now: datetime) -> bool:
    """Whether a position is new enough to be stored (`ts` at most 60 s old)."""
    ts = datetime.fromisoformat(message["ts"])
    return now - ts <= MAX_POSITION_AGE


# Implements: FR-14 rev 1
def store_position(driver_id: str, message: dict) -> bool:
    """Store a current position with the server's time; False if it was too old."""
    now = datetime.now(UTC)
    if not is_current(message, now):
        return False
    with connect() as conn:
        zone.save_position(
            conn,
            driver_id,
            lon=message["lon"],
            lat=message["lat"],
            heading=message["heading"],
            speed_kmh=message["speed_kmh"],
            at=now,
        )
    return True


def forget_position(driver_id: str) -> None:
    with connect() as conn:
        zone.delete_position(conn, driver_id)


# REST

_bearer = HTTPBearer(auto_error=False)


def current_driver(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    """The driver of a valid Bearer driver token; 401 otherwise."""
    driver = known_driver(credentials.credentials) if credentials else None
    if driver is None:
        raise _unauthorized()
    return driver[0]


def _unauthorized() -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired driver token",
        headers={"WWW-Authenticate": "Bearer"},
    )


# Implements: FR-14 rev 1, NFR-21 rev 1
@router.post("/location", status_code=status.HTTP_204_NO_CONTENT)
async def post_location(
    request: Request, driver_id: Annotated[str, Depends(current_driver)]
) -> Response:
    """One `position` while the socket is down. The body is read here and not by FastAPI,
    because FastAPI's 422 answer would echo the coordinates."""
    message = parse(await request.body())
    if message is None or message["msg"] != "position":
        return JSONResponse({"detail": "invalid position"}, status.HTTP_422_UNPROCESSABLE_CONTENT)
    await anyio.to_thread.run_sync(store_position, driver_id, message)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# WebSocket


# Implements: FR-14 rev 1, NFR-21 rev 1
@router.websocket("/ws/driver")
async def driver_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        driver = await _authenticate(websocket)
    except WebSocketDisconnect:
        return
    if driver is None:
        await _close(websocket, UNAUTHORIZED, "Unauthorized")
        return
    driver_id, expires = driver
    log.info("driver %s connected to /ws/driver", driver_id)
    try:
        await _serve(websocket, driver_id, expires)
    except WebSocketDisconnect:
        pass
    finally:
        log.info("driver %s disconnected from /ws/driver", driver_id)


async def _authenticate(websocket: WebSocket) -> tuple[str, datetime] | None:
    """The driver and token expiry from a valid first `auth` message, else None."""
    message = None
    with anyio.move_on_after(AUTH_TIMEOUT_S):
        message = await websocket.receive()
    if message is None:  # nothing within the time limit
        return None
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    data = parse(message.get("text"))
    if data is None or data["msg"] != "auth":
        return None
    return await anyio.to_thread.run_sync(known_driver, data["token"])


async def _serve(websocket: WebSocket, driver_id: str, expires: datetime) -> None:
    """Store positions until the driver leaves, ends Driving Mode or the token expires."""
    remaining_s = max(0.0, (expires - datetime.now(UTC)).total_seconds())

    async with anyio.create_task_group() as group:

        async def receive() -> None:
            invalid = 0
            with contextlib.suppress(RuntimeError, WebSocketDisconnect):  # the client left
                while True:
                    frame = await websocket.receive()
                    if frame["type"] == "websocket.disconnect":
                        break
                    message = parse(frame.get("text"))
                    if message is None or message["msg"] == "auth":
                        invalid += 1
                        if invalid >= MAX_INVALID_MESSAGES:
                            log.info("driver %s sent too many invalid messages", driver_id)
                            await _close(websocket, POLICY_VIOLATION, "Too many invalid messages")
                            break
                    elif not await _handle(websocket, driver_id, message):
                        break
            group.cancel_scope.cancel()

        async def expire() -> None:
            await anyio.sleep(remaining_s)
            await _close(websocket, UNAUTHORIZED, "Token expired")
            group.cancel_scope.cancel()

        group.start_soon(receive)
        group.start_soon(expire)


async def _handle(websocket: WebSocket, driver_id: str, message: dict) -> bool:
    """Store or forget the position; False when the socket was closed."""
    try:
        if message["msg"] == "position":
            await anyio.to_thread.run_sync(store_position, driver_id, message)
            return True
        await anyio.to_thread.run_sync(forget_position, driver_id)  # driving_mode_off
    except Exception as error:  # noqa: BLE001 - only the type is logged, never the message
        log.error("driver %s: database error %s", driver_id, type(error).__name__)
        await _close(websocket, INTERNAL_ERROR, "Try again later")
        return False
    await _close(websocket, 1000, "Driving Mode ended")
    return False


async def _close(websocket: WebSocket, code: int, reason: str) -> None:
    # The client may already be gone.
    with contextlib.suppress(RuntimeError, WebSocketDisconnect):
        await websocket.close(code=code, reason=reason)
