"""Integration check (S4PT-94): keep the test phone's driver ahead of the camera izum-k54.

The app sends the real GPS position of the phone every 5 s. This script overwrites it in the
local database with a test point on the road, inside the warning zone of izum-k54, for
15 minutes and prints the times of every alert that the phone acknowledged. Only for a local
test database: it moves every connected driver. No coordinates are printed.

It runs inside the backend container; start Driving Mode on the phone first:

    docker compose exec -T backend python - < scripts/integration_driver.py
"""

import time

from app import zone
from app.db import connect

CAMERA = "izum-k54"
DURATION_S = 15 * 60

conn = connect()
conn.autocommit = True
lon, lat, heading = conn.execute(
    "SELECT ST_X(geom), ST_Y(geom), view_bearing FROM cameras WHERE id = %s", (CAMERA,)
).fetchone()
parts = zone.build_zone(conn, zone.RoadGraph.load(conn), lon, lat, heading)
if not parts:
    raise SystemExit("No warning zone: import the roads first (python -m app.roads)")
# The middle of the longest zone part, and the direction of the road there.
point = conn.execute(
    """
    SELECT ST_X(p), ST_Y(p), degrees(ST_Azimuth(p::geography, q::geography))
    FROM (SELECT ST_LineInterpolatePoint(e.geom, (z.a + z.b) / 2) AS p,
                 ST_LineInterpolatePoint(e.geom, least((z.a + z.b) / 2 + 0.01, 1)) AS q
          FROM unnest(%s::bigint[], %s::float8[], %s::float8[]) AS z(id, a, b)
          JOIN road_edges e ON e.id = z.id
          ORDER BY e.length_m * (z.b - z.a) DESC LIMIT 1) s
    """,
    ([p.edge_id for p in parts], [p.start for p in parts], [p.end for p in parts]),
).fetchone()
print(f"Zone of {CAMERA}: {len(parts)} road parts. Test point ready.", flush=True)

seen, shown, end = None, set(), time.monotonic() + DURATION_S
while time.monotonic() < end:
    moved = conn.execute(
        """
        UPDATE driver_positions SET geom = ST_SetSRID(ST_MakePoint(%s, %s), 4326),
            heading = %s, updated_at = now() WHERE driver_id NOT LIKE 'sim-%%'
        """,
        point,
    ).rowcount
    if moved != seen:
        text = f"{moved} phone(s) in the zone" if moved else "No phone yet: start Driving Mode"
        print(text, flush=True)
        seen = moved
    for row in conn.execute(
        """
        SELECT d.event_id, i.ts, i.first_received_at, d.sent_at, d.delivered, d.acked_at
        FROM alert_deliveries d JOIN incidents i USING (event_id)
        WHERE d.acked_at > now() - interval '15 minutes'
        """
    ):
        if row[0] not in shown:
            shown.add(row[0])
            print(
                f"ALERT ACKNOWLEDGED BY THE PHONE\n  frame    {row[1]}\n  received {row[2]}"
                f"\n  sent     {row[3]}\n  ack      {row[5]}\n  frame -> ack "
                f"{(row[5] - row[1]).total_seconds():.2f} s",
                flush=True,
            )
    time.sleep(0.2)
print("Finished.")
