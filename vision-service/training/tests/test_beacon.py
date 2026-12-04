import numpy as np
import pytest

from atlas_training.beacon import box_in_crop, counts, flicker_rule, roof_box, subsample, vote


def test_box_in_crop_is_centred_with_padding():
    # 100 x 50 box, pad 0.2: crop side 140, box from 20 to 120 horizontally
    x1, y1, x2, y2 = box_in_crop([0, 0, 100, 50], 0.2)
    assert x1 == pytest.approx(20 / 140, abs=1e-3)
    assert x2 == pytest.approx(120 / 140, abs=1e-3)
    assert (y1 + y2) / 2 == pytest.approx(0.5, abs=1e-3)


def test_roof_box_is_upper_part():
    assert roof_box([10, 100, 50, 200], 0.4) == [10, 100, 50, 140]


def test_subsample_keeps_rate():
    times = [i * 0.08 for i in range(26)]  # 12.5 fps, 2 s
    assert len(subsample(times, 12.5)) == 26
    assert len(subsample(times, 5.0)) in (10, 11)
    assert len(subsample(times, 2.0)) in (4, 5)


def test_vote_needs_min_frames_and_share():
    lit = [0.05, 0.0, 0.05, 0.05, 0.0, 0.05]
    assert vote(lit, level=0.02, share=0.5, min_frames=6)          # 4 of 6
    assert not vote(lit[:5], level=0.02, share=0.5, min_frames=6)  # too few frames
    assert not vote([0.0] * 10 + [0.05], level=0.02, share=0.3, min_frames=6)


def test_vote_uses_last_frames_only():
    lit = [0.0] * 30 + [0.05] * 20
    assert vote(lit, level=0.02, share=0.5, min_frames=6, last=25)


def test_flicker_rule_sees_change_not_steady_light():
    times = [i * 0.2 for i in range(10)]
    steady = [0.05] * 10
    flashing = [0.05, 0.0] * 5
    zeros = [0.0] * 10
    assert not flicker_rule(times, steady, zeros, min_flicker=0.01)
    assert flicker_rule(times, flashing, zeros, min_flicker=0.01)


def test_counts():
    c = counts([True, True, False, False], [True, False, True, False])
    assert (c["tp"], c["fp"], c["fn"]) == (1, 1, 1)
    assert c["precision"] == 0.5 and c["recall"] == 0.5
    assert np.isclose(c["f1"], 0.5)


def _track(root, video, track, p, ambulance_p, n=25, dt=0.08):
    import json

    folder = root / video / track
    folder.mkdir(parents=True)
    frames = [{"t": i * dt, "p": ambulance_p, "red": 0.0, "blue": 0.0, "width": 120.0, "beacon_p_v2": p[i % len(p)]}
              for i in range(n)]
    (folder / "track.json").write_text(json.dumps(frames), encoding="utf-8")


def test_test_command_applies_the_fixed_rule_once_with_intervals(tmp_path):
    import argparse
    import json

    from atlas_training.beacon import cmd_test

    _track(tmp_path, "v1", "1", [0.9, 0.1, 0.1], ambulance_p=0.9)   # flashing beacon, accepted ambulance
    _track(tmp_path, "v1", "2", [0.1], ambulance_p=0.9)             # beacon off
    _track(tmp_path, "v2", "3", [0.9], ambulance_p=0.2)             # lit look-alike, not an ambulance
    (tmp_path / "labels.csv").write_text(
        "video,track,kind,beacon,note\nv1,1,ambulance,on,\nv1,2,ambulance,off,\nv2,3,vehicle,off,\n", encoding="utf-8")
    out = tmp_path / "result.json"
    cmd_test(argparse.Namespace(roots=[tmp_path], key="beacon_p_v2", level=0.7, share=0.2, min_frames=3,
                                accepted_p=0.7, out=out))
    report = json.loads(out.read_text(encoding="utf-8"))
    at5 = report["groups"]["all"]["rates"]["5.0"]
    assert (at5["tp"], at5["fp"], at5["fn"]) == (1, 1, 0)
    assert [e["track"] for e in at5["errors"]] == ["3"]
    assert at5["precision_ci"][0] < 0.5 < at5["precision_ci"][1]
    accepted = report["groups"]["accepted"]
    assert accepted["tracks"] == 2 and accepted["rates"]["5.0"]["fp"] == 0


def test_test_command_scores_several_held_out_sets_together(tmp_path):
    import argparse
    import json

    from atlas_training.beacon import cmd_test

    for name, video, p in (("set_a", "va", [0.9, 0.1, 0.1]), ("set_b", "vb", [0.1])):
        root = tmp_path / name
        _track(root, video, "1", p, ambulance_p=0.9)
        beacon = "on" if p[0] > 0.5 else "off"
        (root / "labels.csv").write_text(f"video,track,kind,beacon,note\n{video},1,ambulance,{beacon},\n",
                                         encoding="utf-8")
    out = tmp_path / "result.json"
    cmd_test(argparse.Namespace(roots=[tmp_path / "set_a", tmp_path / "set_b"], key="beacon_p_v2", level=0.7,
                                share=0.2, min_frames=3, accepted_p=0.7, out=out))
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["roots"] == ["set_a", "set_b"]
    assert report["groups"]["all"]["tracks"] == 2 and report["groups"]["all"]["on"] == 1
