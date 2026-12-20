"""REST and WebSocket API of the operator dashboard (S4PT-66; I9, D4, FR-34, FR-35).

    POST /login          username and password -> JWT (Caddy serves it as /api/login)
    GET  /cameras        cameras with position and latest status (Bearer token)
    WS   /ws/operator    live messages; the first message must be `auth` with the token

D4: the current state is loaded over REST when the page loads and after a reconnect; the
live changes come over the WebSocket. The token is never put in a URL, because URLs end up
in logs: REST requests send it in the Authorization header, the WebSocket in its first
message. Without a valid `auth` message within 5 s the backend closes the socket with code
4001. Right after `auth` the backend sends the current status of every camera, so a change
between the REST request and the WebSocket is not missed; the dashboard keeps the status
with the newest `ts`. Then it sends the `alert_card` of the incidents of the last 24 hours
(at most 50, oldest first), so the cards are there after a page load or a reconnect too
(S4PT-77); the dashboard keeps one card per `event_id`. When the token expires the socket
is closed with 4001 as well, and the dashboard asks the operator to log in again.
"""

import contextlib
import json
import logging
from datetime import UTC, datetime
from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app import auth, events, live, operators
from app.db import connect

log = logging.getLogger("atlas.dashboard")

router = APIRouter()

AUTH_TIMEOUT_S = 5.0  # D4, I9 `auth`
UNAUTHORIZED = 4001  # WebSocket close code for a missing, invalid or expired token
TRY_AGAIN_LATER = 1013  # the dashboard could not keep up; it reconnects

I9_SCHEMA = "i9-dashboard-messages"
RECENT_CARDS_HOURS = 24  # alert cards sent after `auth` (S4PT-77)
RECENT_CARDS_LIMIT = 50


# REST


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=auth.MAX_PASSWORD_LENGTH)


class LoginResponse(BaseModel):
    token: str
    expires_at: str


class CameraOut(BaseModel):
    id: str
    name: str
    lat: float
    lon: float
    view_bearing: float | None  # null when the viewing direction is not known
    status: str | None  # online / offline; null until the vision service reported it
    status_ts: str | None


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"}
    )


# Implements: FR-34 rev 1
@router.post("/login")
def login(body: LoginRequest) -> LoginResponse:
    with connect() as conn:
        username = operators.authenticate(conn, body.username, body.password)
    if username is None:
        log.info("failed login")  # neither the username nor the password is logged
        raise _unauthorized("Invalid username or password")
    token, expires = auth.issue_token(username)
    log.info("operator %s logged in", username)
    return LoginResponse(token=token, expires_at=live.utc_iso(expires))


_bearer = HTTPBearer(auto_error=False)


# Implements: FR-34 rev 1, NFR-22 rev 1
def current_operator(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    """The operator of a valid Bearer token whose account still exists; 401 otherwise."""
    if credentials is None:
        raise _unauthorized("Not logged in")
    try:
        username, _ = auth.verify_token(credentials.credentials)
    except auth.InvalidToken:
        raise _unauthorized("Invalid or expired token") from None
    with connect() as conn:
        if not operators.exists(conn, username):
            raise _unauthorized("Invalid or expired token")
    return username


# Implements: FR-35 rev 1
@router.get("/cameras")
def cameras(_: Annotated[str, Depends(current_operator)]) -> list[CameraOut]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.name, ST_Y(c.geom), ST_X(c.geom), c.view_bearing, s.status, s.ts
            FROM cameras c
            LEFT JOIN camera_status s ON s.camera_id = c.id
            ORDER BY c.id
            """
        ).fetchall()
    return [
        CameraOut(
            id=row[0],
            name=row[1],
            lat=row[2],
            lon=row[3],
            view_bearing=row[4],
            status=row[5],
            status_ts=live.utc_iso(row[6]) if row[6] else None,
        )
        for row in rows
    ]


# WebSocket


# Implements: FR-34 rev 1, NFR-22 rev 1
@router.websocket("/ws/operator")
async def operator_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        operator = await _authenticate(websocket)
    except WebSocketDisconnect:
        return
    if operator is None:
        await _close(websocket, UNAUTHORIZED, "Unauthorized")
        return
    username, expires = operator
    # Subscribe before reading the current state, so no change falls in between.
    subscription = live.hub.subscribe()
    log.info("operator %s connected to /ws/operator", username)
    try:
        for message in await anyio.to_thread.run_sync(_current_state):
            await websocket.send_json(message)
        await _serve(websocket, subscription, expires)
    except WebSocketDisconnect:
        pass
    finally:
        live.hub.unsubscribe(subscription)
        log.info("operator %s disconnected from /ws/operator", username)


async def _authenticate(websocket: WebSocket) -> tuple[str, datetime] | None:
    """The operator and token expiry from a valid first `auth` message, else None."""
    message = None
    with anyio.move_on_after(AUTH_TIMEOUT_S):
        message = await websocket.receive()
    if message is None:  # nothing within the time limit
        return None
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    try:
        data = json.loads(message.get("text") or "")
    except json.JSONDecodeError:
        return None
    if not events.validators()[I9_SCHEMA].is_valid(data) or data.get("msg") != "auth":
        return None
    try:
        username, expires = auth.verify_token(data["token"])
    except auth.InvalidToken:
        return None

    def account_exists() -> bool:
        with connect() as conn:
            return operators.exists(conn, username)

    if not await anyio.to_thread.run_sync(account_exists):
        return None
    return username, expires


# Implements: FR-35 rev 1, FR-36 rev 1
def _current_state() -> list[dict]:
    """The status of every camera, then the alert cards of the recent incidents."""
    with connect() as conn:
        rows = conn.execute("SELECT camera_id, status, ts FROM camera_status ORDER BY camera_id")
        messages = [
            live.camera_status_message(camera_id, camera_status, live.utc_iso(ts))
            for camera_id, camera_status, ts in rows
        ]
        # The stored I2 message keeps the snapshot_id it arrived with; a snapshot linked
        # later (snapshot_stored) is only in the snapshot_id column.
        rows = conn.execute(
            """
            SELECT message, late, snapshot_id::text FROM (
                SELECT message, late, snapshot_id, ts FROM incidents
                WHERE ts > now() - make_interval(hours => %s)
                ORDER BY ts DESC
                LIMIT %s
            ) AS recent
            ORDER BY ts
            """,
            (RECENT_CARDS_HOURS, RECENT_CARDS_LIMIT),
        )
        messages += [
            live.alert_card_message(message, late, snapshot_id)
            for message, late, snapshot_id in rows
        ]
    return messages


async def _serve(websocket: WebSocket, subscription: live.Subscription, expires: datetime) -> None:
    """Forward the hub's messages until the client leaves or the token expires.

    Three tasks in one anyio task group (as Starlette itself does): whichever ends first
    cancels the others, and a cancellation from outside (server shutdown) ends all three.
    """
    remaining_s = max(0.0, (expires - datetime.now(UTC)).total_seconds())

    async with anyio.create_task_group() as group:

        async def send() -> None:
            with contextlib.suppress(RuntimeError, WebSocketDisconnect):  # the client left
                while True:
                    message = await subscription.get()
                    if message is live.OVERFLOW:
                        await _close(websocket, TRY_AGAIN_LATER, "Too many messages; reconnect")
                        break
                    await websocket.send_json(message)
            group.cancel_scope.cancel()

        async def receive() -> None:
            # The dashboard sends nothing after `auth`; reading notices when it leaves.
            with contextlib.suppress(RuntimeError, WebSocketDisconnect):
                while (await websocket.receive())["type"] != "websocket.disconnect":
                    pass
            group.cancel_scope.cancel()

        async def expire() -> None:
            await anyio.sleep(remaining_s)
            await _close(websocket, UNAUTHORIZED, "Token expired")
            group.cancel_scope.cancel()

        group.start_soon(send)
        group.start_soon(receive)
        group.start_soon(expire)


async def _close(websocket: WebSocket, code: int, reason: str) -> None:
    # The client may already be gone.
    with contextlib.suppress(RuntimeError, WebSocketDisconnect):
        await websocket.close(code=code, reason=reason)
