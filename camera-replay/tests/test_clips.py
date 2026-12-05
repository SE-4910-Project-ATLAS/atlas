from pathlib import Path

from app.clips import discover


def test_single_file_and_folder_are_cameras(clip_folder: Path) -> None:
    cameras = discover(clip_folder)
    assert list(cameras) == ["single", "two-clips"]
    assert [p.name for p in cameras["single"].clips] == ["single.mp4"]


def test_clips_of_a_folder_are_in_file_name_order(clip_folder: Path) -> None:
    clips = discover(clip_folder)["two-clips"].clips
    assert [p.name for p in clips] == ["a_first.mp4", "b_second.mp4"]


def test_other_files_and_empty_folders_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    (tmp_path / "sidecar.json").write_text("{}", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    assert discover(tmp_path) == {}


def test_invalid_camera_id_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "bad id.mp4").write_bytes(b"")
    (tmp_path / ".hidden.mp4").write_bytes(b"")
    (tmp_path / "good-1.mp4").write_bytes(b"")
    assert list(discover(tmp_path)) == ["good-1"]


def test_folder_replaces_a_single_clip_of_the_same_id(tmp_path: Path) -> None:
    (tmp_path / "cam.mp4").write_bytes(b"")
    (tmp_path / "cam").mkdir()
    (tmp_path / "cam" / "part.mp4").write_bytes(b"")
    assert [p.name for p in discover(tmp_path)["cam"].clips] == ["part.mp4"]


def test_missing_folder_gives_no_cameras(tmp_path: Path) -> None:
    assert discover(tmp_path / "does-not-exist") == {}
