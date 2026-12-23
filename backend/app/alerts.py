"""From an emergency-vehicle event to the I7 alert of the selected drivers (S4PT-75; D3).

When the event consumer stores an emergency-vehicle event that is not late (D1), the
backend builds the warning zone ahead of the vehicle (zone.build_zone, FR-15), selects the
drivers in it (zone.select_drivers, FR-16; positions at most 15 s old, K3) and sends each of
them the I7 `alert` over their open /ws/driver socket (FR-17). Every alert is recorded in
`alert_deliveries`, one row per incident and driver, so a driver is never alerted twice for
the same incident (part of FR-18), and the app's `ack` is stored there (D3).

Order. The rows are committed first and the messages are sent after the commit, so a failed
commit never leaves a driver with an alert that has no row (which a repeat would send again).
An alert that could not be handed to the driver's socket (no socket, or its queue is full)
keeps `delivered = false` and is sent again on the next repeat of the event. A crash between
the commit and `delivered = true` can therefore send one alert twice; the app ignores a
repeated event_id (I7). `delivered` means "handed to the socket"; the ack (`acked_at`) is
the proof that the app got it.

Vehicle position. An I2 event has no coordinates: the vehicle is placed at its camera, with
the event's `direction`, or the camera's `view_bearing` when the direction is unknown
(Pilot Routes decision, 06.12.2026).

All-clear (FR-19, NFR-24). Until the vehicle is followed from camera to camera (HLF-9) the
backend cannot see it pass a driver. An incident counts as ended when it has had no update
for `idle_timeout_s` (the vehicle has left the camera's view); `clearance_s` later, enough
for the vehicle to drive through the zone, every driver alerted for it gets `all_clear`.
A repeated event (same event_id) updates the incident and so starts both waits again. Both
times are long on purpose: an early all-clear is the failure NFR-24 forbids.

Known limit (NFR-24). NFR-24 also asks for the all-clear at most 30 s after the vehicle has
passed. With the defaults the all-clear can come about 4 min after that (60 s + 180 s from
the last update), so this part of NFR-24 is not met until the vehicle is followed (HLF-9).

Not handled yet: FCM for drivers without an open socket (I8; such a driver is logged),
moving the zone with the vehicle (rest of FR-18) and configurable templates (FR-48).

Settings (environment):
    ALERT_IDLE_TIMEOUT_S   seconds without an update after which an incident has ended (60)
    ALERT_CLEARANCE_S      seconds after the end until all_clear is sent (180)
    ALERT_CHECK_S          how often ended incidents are looked for (1)
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import psycopg

from app import events, live, zone
from app.db import connect

log = logging.getLogger("atlas.alerts")

I7_SCHEMA = "i7-driver-messages"
EMERGENCY_VEHICLE = "emergency_vehicle"
GRAPH_RELOAD_S = 300.0  # the road network changes only with a new import (S4PT-79)

DEFAULT_IDLE_TIMEOUT_S = 60.0
DEFAULT_CLEARANCE_S = 180.0  # 1 km zone at 20 km/h; an ambulance in traffic is faster
DEFAULT_CHECK_S = 1.0

# FR-46: what is happening, where (behind the driver) and what to do; never a side or lane.
ALERT_TEMPLATE = "Arkanızdan {vehicle} yaklaşıyor, güvenli şekilde yol verin."
VEHICLE_NAMES = {
    "ambulance": "ambulans",
    "police_car": "polis aracı",
    "fire_truck": "itfaiye aracı",
}
UNKNOWN_VEHICLE = "acil durum aracı"


# Implements: FR-46 rev 1
def alert_text(vehicle_type: str | None) -> str:
    """The Turkish alert of FR-46 for an emergency vehicle; an unknown or missing vehicle
    type becomes "acil durum aracı". FR-48 will replace the fixed template."""
    return ALERT_TEMPLATE.format(vehicle=VEHICLE_NAMES.get(vehicle_type or "", UNKNOWN_VEHICLE))


def alert_message(event: dict) -> dict:
    """The I7 `alert` for an emergency-vehicle event (contracts, i7-driver-messages)."""
    return {
        "schema_version": 1,
        "msg": "alert",
        "event_id": event["event_id"],
        "type": event["type"],
        "text": alert_text(event.get("vehicle_type")),
        # The vehicle comes from behind; `lanes` is empty for an emergency vehicle (I7).
        "params": {"position": "behind", "lanes": []},
        "ts": event["ts"],  # the confirming frame, so the app can log NFR-09
    }


def all_clear_message(event_id: str, now: datetime) -> dict:
    return {"schema_version": 1, "msg": "all_clear", "event_id": event_id, "ts": live.utc_iso(now)}


def check(message: dict) -> dict:
    """Raise ValueError if a message to the app does not match the I7 schema."""
    errors = list(events.validators()[I7_SCHEMA].iter_errors(message))
    if errors:
        raise ValueError(f"I7 {message.get('msg')} does not match the schema: {errors[0].message}")
    return message


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "")
    try:
        return float(value) if value else default
    except ValueError:
        log.warning("%s=%r is not a number; using %s", name, value, default)
        return default


@dataclass
class Alerter:
    """Sends the alerts of new events and the all-clears of ended incidents."""

    hub: live.DriverHub = field(default_factory=lambda: live.drivers)
    idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S
    clearance_s: float = DEFAULT_CLEARANCE_S
    max_age_s: float = zone.MAX_AGE_S
    main_roads: tuple[str, ...] = zone.DEFAULT_MAIN_ROADS
    _graph: zone.RoadGraph | None = field(default=None, init=False, repr=False)
    _graph_loaded: float = field(default=0.0, init=False, repr=False)

    @classmethod
    def from_environment(cls) -> Alerter:
        return cls(
            idle_timeout_s=env_float("ALERT_IDLE_TIMEOUT_S", DEFAULT_IDLE_TIMEOUT_S),
            clearance_s=env_float("ALERT_CLEARANCE_S", DEFAULT_CLEARANCE_S),
        )

    def graph(self, conn: psycopg.Connection) -> zone.RoadGraph:
        if self._graph is None or time.monotonic() - self._graph_loaded > GRAPH_RELOAD_S:
            self._graph = zone.RoadGraph.load(conn)
            self._graph_loaded = time.monotonic()
        return self._graph

    # Implements: FR-17 rev 1, FR-18 rev 1
    def dispatch(self, conn: psycopg.Connection, event: dict) -> list[str]:
        """Alert the drivers in the zone of a stored event; return the drivers alerted now.

        Called for a new event and for every repeat of it, so a driver who has entered the
        zone since the last message is alerted too, and a driver whose alert was not
        delivered is tried again, but nobody gets a delivered alert twice (alert_deliveries).
        Anything that is not an alert (late, not an emergency vehicle, unknown camera, not on
        the road network) is logged and skipped. The rows are committed before the alerts are
        sent (see the module docstring); `conn` must not be inside a transaction.
        """
        with conn.transaction():
            pending = self._record(conn, event)
        if not pending:
            return []
        message = check(alert_message(event))
        event_id = event["event_id"]
        alerted = []
        for driver_id in pending:
            if self.hub.send(driver_id, message):
                alerted.append(driver_id)
            else:
                log.info(
                    "event %s: driver %s has no open socket or a full queue, alert not "
                    "delivered; tried again on the next repeat (FCM fallback is a later issue)",
                    event_id,
                    driver_id,
                )
        if alerted:
            with conn.transaction():
                conn.execute(
                    "UPDATE alert_deliveries SET delivered = true "
                    "WHERE event_id = %s AND driver_id = ANY(%s)",
                    (event_id, alerted),
                )
        log.info(
            "event %s: %d drivers to alert, %d alerted now", event_id, len(pending), len(alerted)
        )
        return alerted

    def _record(self, conn: psycopg.Connection, event: dict) -> list[str]:
        """Record the alert for the drivers in the zone; return those to send it to now: new
        drivers and drivers whose earlier alert was not delivered."""
        event_id = event["event_id"]
        if event["type"] != EMERGENCY_VEHICLE:
            log.info("event %s: %s alerts are not built yet (HLF-4)", event_id, event["type"])
            return []
        incident = conn.execute(
            "SELECT late FROM incidents WHERE event_id = %s", (event_id,)
        ).fetchone()
        if incident is None or incident[0]:
            log.info("event %s: late or not stored, no alert (D1)", event_id)
            return []
        camera = conn.execute(
            "SELECT ST_X(geom), ST_Y(geom), view_bearing FROM cameras WHERE id = %s",
            (event["camera_id"],),
        ).fetchone()
        if camera is None:
            log.warning("event %s: unknown camera %s, no alert", event_id, event["camera_id"])
            return []
        lon, lat, view_bearing = camera
        direction = event.get("direction")
        heading = view_bearing if direction is None else direction
        graph = self.graph(conn)
        parts = zone.build_zone(conn, graph, lon, lat, heading, main_roads=self.main_roads)
        if not parts:
            camera_id = event["camera_id"]
            log.warning(
                "event %s: camera %s is not on the road network, no alert", event_id, camera_id
            )
            return []
        selected = zone.select_drivers(conn, parts, max_age_s=self.max_age_s)
        pending = []
        for driver_id in selected:
            row = conn.execute(
                """
                INSERT INTO alert_deliveries (event_id, driver_id, sent_at, delivered)
                VALUES (%s, %s, now(), false)
                ON CONFLICT (event_id, driver_id) DO UPDATE SET sent_at = now()
                WHERE NOT alert_deliveries.delivered AND alert_deliveries.cleared_at IS NULL
                RETURNING 1
                """,
                (event_id, driver_id),
            ).fetchone()
            if row is not None:  # None: already delivered for this incident (FR-18)
                pending.append(driver_id)
        if len(pending) < len(selected):
            log.info(
                "event %s: %d of %d drivers in the zone already alerted",
                event_id,
                len(selected) - len(pending),
                len(selected),
            )
        return pending

    # Implements: FR-19 rev 1
    def clear_ended(self, conn: psycopg.Connection, now: datetime | None = None) -> list[str]:
        """Send all_clear for the incidents that ended at least clearance_s ago; return
        their event_ids. `cleared_at` is committed before the messages are sent, so an
        all_clear is never sent twice; `conn` must not be inside a transaction."""
        now = now or datetime.now(UTC)
        due = now - timedelta(seconds=self.idle_timeout_s + self.clearance_s)
        with conn.transaction():
            rows = conn.execute(
                """
                UPDATE alert_deliveries d SET cleared_at = %s
                FROM incidents i
                WHERE i.event_id = d.event_id AND d.cleared_at IS NULL
                    AND i.last_received_at <= %s
                RETURNING d.event_id::text, d.driver_id, d.delivered
                """,
                (now, due),
            ).fetchall()
        cleared: dict[str, None] = {}
        for event_id, driver_id, delivered in rows:
            cleared[event_id] = None
            if delivered and not self.hub.send(driver_id, check(all_clear_message(event_id, now))):
                log.info("event %s: driver %s has no socket for all_clear", event_id, driver_id)
        for event_id in cleared:
            log.info("event %s ended: all_clear sent", event_id)
        return list(cleared)

    async def run_clearer(self, dsn: str | None = None, check_s: float = DEFAULT_CHECK_S) -> None:
        """Look for ended incidents every check_s seconds until cancelled."""
        conn: psycopg.Connection | None = None

        def step() -> None:
            nonlocal conn
            if conn is None or conn.closed:
                conn = connect(dsn)
            self.clear_ended(conn)

        try:
            while True:
                try:
                    await asyncio.to_thread(step)
                except psycopg.Error as error:
                    log.warning("all_clear check failed (%s); retrying", type(error).__name__)
                    if conn is not None:
                        conn.close()
                    conn = None
                await asyncio.sleep(check_s)
        finally:
            if conn is not None:
                conn.close()


# Implements: FR-17 rev 1
def store_ack(conn: psycopg.Connection, event_id: str, driver_id: str) -> bool:
    """Record the app's ack of an alert; the first ack time is kept. False if the driver
    was not alerted for this event."""
    cursor = conn.execute(
        """
        UPDATE alert_deliveries SET acked_at = COALESCE(acked_at, now())
        WHERE event_id = %s AND driver_id = %s
        """,
        (event_id, driver_id),
    )
    return cursor.rowcount == 1


async def run_clearer_from_environment() -> None:
    """Started by app/main.py together with the event consumer."""
    alerter = Alerter.from_environment()
    await alerter.run_clearer(check_s=env_float("ALERT_CHECK_S", DEFAULT_CHECK_S))
