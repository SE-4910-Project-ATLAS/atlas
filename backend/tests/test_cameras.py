"""The cameras of the pilot corridors I1 + I5 and I8 (S4PT-79).

The list is app/data/pilot_cameras.toml; the road network box is app.roads.PILOT_BBOX.
Tests that store cameras need DATABASE_URL.
"""

import re
from pathlib import Path

import pytest

from app.cameras import PILOT_CAMERAS, read_cameras, store_cameras
from app.roads import PILOT_BBOX

# İZUM cameras of the corridors (Pilot Routes decision, 2026-12-06).
I1_I5 = {
    "k54", "k52", "k62", "k68", "k69", "k16", "k9", "k97", "k25", "k19", "k20", "k111", "k113",
}  # fmt: skip
I8_ONLY = {"k60", "k59", "k57", "k56", "k55", "k66"}
# No frames in any measurement of S4PT-73 (12-13.12.2026).
NO_FRAMES = {"k62", "k16", "k9", "k25", "k19", "k20", "k111", "k57", "k56"}


def short_id(camera_id: str) -> str:
    return camera_id.removeprefix("izum-")


def write(tmp_path: Path, entry: str) -> Path:
    file = tmp_path / "cameras.toml"
    file.write_text(f'[[camera]]\nid = "c"\nname = "c"\nlat = 38.4\nlon = 27.1\n{entry}\n')
    return file


# Tests: FR-15 rev 2
def test_the_pilot_list_has_every_camera_of_the_corridors_once() -> None:
    cameras = read_cameras(PILOT_CAMERAS)

    assert {short_id(c.id) for c in cameras} == I1_I5 | I8_ONLY  # 13 + 6; K54 is on both routes
    assert len(cameras) == 19
    assert all(re.fullmatch(r"izum-k\d+", c.id) for c in cameras)


def test_cameras_without_frames_are_marked_and_have_no_viewing_direction() -> None:
    cameras = {short_id(c.id): c for c in read_cameras(PILOT_CAMERAS)}

    assert {k for k, c in cameras.items() if c.delivers_frames is False} == NO_FRAMES
    assert {k for k, c in cameras.items() if c.delivers_frames} == set(cameras) - NO_FRAMES
    for key, camera in cameras.items():
        if key in NO_FRAMES:
            assert camera.view_bearing is None
        else:
            assert camera.view_bearing is not None


def test_every_pilot_camera_lies_inside_the_road_network_box() -> None:
    south, west, north, east = (float(v) for v in PILOT_BBOX.split(","))

    for camera in read_cameras(PILOT_CAMERAS):
        assert south < camera.lat < north, camera.id
        assert west < camera.lon < east, camera.id


def test_the_pilot_list_holds_no_stream_address() -> None:
    text = PILOT_CAMERAS.read_text(encoding="utf-8").lower()

    assert "http" not in text
    assert "url" not in text


# Tests: FR-15 rev 2
def test_a_camera_without_viewing_direction_and_measurement_is_accepted(tmp_path: Path) -> None:
    [camera] = read_cameras(write(tmp_path, ""))

    assert camera.view_bearing is None
    assert camera.delivers_frames is None


def test_delivers_frames_must_be_true_or_false(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="delivers_frames"):
        read_cameras(write(tmp_path, 'delivers_frames = "yes"'))


# Tests: FR-15 rev 2
def test_the_pilot_cameras_are_stored_with_their_marks(db) -> None:
    store_cameras(db, read_cameras(PILOT_CAMERAS))

    rows = {
        row[0]: row[1:]
        for row in db.execute(
            "SELECT id, view_bearing, delivers_frames, ST_Y(geom), ST_X(geom) FROM cameras"
        )
    }
    assert len(rows) == 19
    assert rows["izum-k54"] == (45.0, True, pytest.approx(38.42231), pytest.approx(27.13118))
    assert rows["izum-k16"][:2] == (None, False)  # marked, not removed


def test_storing_the_pilot_cameras_again_changes_nothing_else(db) -> None:
    db.execute(
        "INSERT INTO cameras (id, name, geom, view_bearing) "
        "VALUES ('izum-001', 'Test', ST_SetSRID(ST_MakePoint(27.095, 38.399), 4326), 90)"
    )

    store_cameras(db, read_cameras(PILOT_CAMERAS))
    store_cameras(db, read_cameras(PILOT_CAMERAS))

    assert db.execute("SELECT count(*) FROM cameras").fetchone() == (20,)
    # A camera that is not in the list is left as it is, including "not measured".
    row = db.execute("SELECT delivers_frames FROM cameras WHERE id = 'izum-001'").fetchone()
    assert row == (None,)


# Tests: FR-15 rev 2
def test_replace_removes_the_cameras_that_are_not_in_the_file(db) -> None:
    db.execute(
        "INSERT INTO cameras (id, name, geom, view_bearing) "
        "VALUES ('izum-001', 'Göztepe', ST_SetSRID(ST_MakePoint(27.095, 38.399), 4326), 90)"
    )

    removed = store_cameras(db, read_cameras(PILOT_CAMERAS), replace=True)

    assert removed == 1
    ids = {row[0] for row in db.execute("SELECT id FROM cameras")}
    assert ids == {c.id for c in read_cameras(PILOT_CAMERAS)}


def test_replace_with_an_empty_list_is_refused(db) -> None:
    with pytest.raises(ValueError, match="empty"):
        store_cameras(db, [], replace=True)
