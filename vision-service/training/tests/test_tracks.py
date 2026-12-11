from atlas_training.tracks import TrackVotes, alarm_from_tracks


def test_track_mean_needs_enough_frames_and_mean():
    v = TrackVotes()
    for p in (0.9, 0.9):
        v.add(1, p)
    assert not v.is_ambulance(1, min_frames=3, threshold=0.5)
    v.add(1, 0.0)
    assert v.is_ambulance(1, min_frames=3, threshold=0.5)
    assert not v.is_ambulance(1, min_frames=3, threshold=0.7)


def test_one_confident_frame_does_not_raise_an_alarm():
    frames = [{1: 0.1}, {1: 0.99}, {1: 0.1}, {1: 0.1}]
    assert alarm_from_tracks(frames, min_frames=3, threshold=0.5) == [False] * 4


def test_alarm_follows_the_track_while_it_is_visible():
    frames = [{1: 0.8}, {1: 0.8}, {1: 0.8, 2: 0.1}, {2: 0.1}, {1: 0.8}]
    assert alarm_from_tracks(frames, min_frames=3, threshold=0.5) == [False, False, True, False, True]


def test_sprt_needs_several_confident_frames():
    from atlas_training.tracks import alarm_sprt

    frames = [{1: 0.99}, {1: 0.99}, {1: 0.99}]
    assert alarm_sprt(frames, upper=5.0, clip=2.0) == [False, False, True]
    assert alarm_sprt([{1: 0.99}, {1: 0.01}, {1: 0.99}, {1: 0.99}], upper=5.0) == [False] * 4


def test_time_rule_does_not_depend_on_read_rate():
    from atlas_training.tracks import alarm_from_tracks_time

    slow = alarm_from_tracks_time([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], [{1: 0.9}] * 6, 1.0, 0.5)
    fast = alarm_from_tracks_time([i * 0.08 for i in range(14)], [{1: 0.9}] * 14, 1.0, 0.5)
    assert slow[-1] and not any(slow[:-1])
    assert fast[-1] and not any(fast[:-1])


def test_only_moving_drops_parked_tracks():
    from atlas_training.tracks import only_moving

    frames = [{1: 0.9, 2: 0.9}] * 3
    boxes = [{"1": [100, 100, 50], "2": [300, 300, 50]},
             {"1": [100, 101, 50], "2": [330, 300, 50]},
             {"1": [101, 100, 50], "2": [360, 300, 50]}]
    out = only_moving(frames, boxes, 1.0)
    assert out == [{}, {}, {2: 0.9}]


def test_a_parked_vehicle_found_again_alarms_once():
    from atlas_training.tracks import alarm_once_per_place

    # Track 1 meets the rule at (100, 100), is lost; track 2 is found at the same place.
    times = [i * 0.2 for i in range(20)]
    frames = [{1: 0.9}] * 8 + [{}] * 2 + [{2: 0.9}] * 10
    boxes = [{1: [100, 100, 50]}] * 8 + [{}] * 2 + [{2: [102, 101, 50]}] * 10
    alarm = alarm_once_per_place(times, frames, boxes, min_frames=5, threshold=0.5)
    assert any(alarm[:8])
    assert not any(alarm[10:])


def test_a_track_held_back_at_an_old_place_is_released_when_it_moves():
    from atlas_training.tracks import alarm_once_per_place

    times = [i * 0.2 for i in range(20)]
    frames = [{1: 0.9}] * 6 + [{2: 0.9}] * 14
    boxes = [{1: [100, 100, 50]}] * 6 + [{2: [100 + 2 * i, 100, 50]} for i in range(14)]
    alarm = alarm_once_per_place(times, frames, boxes, min_frames=5, threshold=0.5)
    assert alarm[5]        # track 1 alarms at a new place
    assert not alarm[11]   # track 2 meets the rule 10 px from that place: held back
    assert alarm[19]       # 26 px away (more than half a box width): released


def test_a_short_confident_track_alarms_only_with_the_short_rule():
    from atlas_training.tracks import alarm_once_per_place

    times = [i * 0.2 for i in range(4)]
    frames = [{1: 0.99}] * 3 + [{}]
    boxes = [{1: [100, 100, 50]}] * 3 + [{}]
    assert not any(alarm_once_per_place(times, frames, boxes, min_frames=5, threshold=0.7))
    assert alarm_once_per_place(times, frames, boxes, 5, 0.7, short_frames=3, short_threshold=0.9)[2]
    weak = [{1: 0.8}] * 3 + [{}]          # confident enough for the long rule, not the short one
    assert not any(alarm_once_per_place(times, weak, boxes, 5, 0.7, short_frames=3, short_threshold=0.9))


def _parked(track_id, seconds, x=100.0):
    times = [i * 1.0 for i in range(seconds)]
    return times, [{track_id: 0.9}] * seconds, [{track_id: [x, 100.0, 50.0]}] * seconds


def test_a_parked_place_is_held_back_for_hours_when_static_memory_is_on():
    from atlas_training.tracks import alarm_once_per_place

    # Clip 1: a van stands still for 2 min and alarms once. Clip 2, 1 h later: found again.
    places: list = []
    t1, f1, b1 = _parked(1, 120)
    first = alarm_once_per_place(t1, f1, b1, 5, 0.5, static_seconds=60, places=places)
    assert any(first) and places[0][4]
    t2, f2, b2 = _parked(1, 120, x=102.0)
    again = alarm_once_per_place(t2, f2, b2, 5, 0.5, static_seconds=60, places=places, t_offset=3600)
    assert not any(again)
    # Without static memory the 30-min window has passed and it alarms again.
    places = []
    alarm_once_per_place(t1, f1, b1, 5, 0.5, places=places)
    assert any(alarm_once_per_place(t2, f2, b2, 5, 0.5, places=places, t_offset=3600))


def test_static_memory_does_not_mark_a_moving_track():
    from atlas_training.tracks import alarm_once_per_place

    times = [i * 1.0 for i in range(120)]
    frames = [{1: 0.9}] * 120
    boxes = [{1: [100.0 + i, 100.0, 50.0]} for i in range(120)]
    places: list = []
    alarm_once_per_place(times, frames, boxes, 5, 0.5, static_seconds=60, places=places)
    assert places and not any(p[4] for p in places)
    # One hour later a track at the first alarm place alarms again (window 30 min).
    t2, f2, b2 = _parked(2, 20)
    assert any(alarm_once_per_place(t2, f2, b2, 5, 0.5, static_seconds=60, places=places, t_offset=3600))


def test_a_moving_track_crossing_a_static_place_is_released():
    from atlas_training.tracks import alarm_once_per_place

    places = [[100.0, 100.0, 50.0, 0.0, True]]
    times = [i * 0.2 for i in range(20)]
    frames = [{5: 0.9}] * 20
    boxes = [{5: [100.0 + 3 * i, 100.0, 50.0]} for i in range(20)]
    alarm = alarm_once_per_place(times, frames, boxes, 5, 0.5, static_seconds=60, places=places, t_offset=600)
    assert not alarm[5] and alarm[19]


# S4PT-67: simulating the İZUM 240 px stream with --degrade-width.
def test_prepare_frame_keeps_size_and_blurs_detail():
    import numpy as np

    from atlas_training.tracks import prepare_frame

    image = np.zeros((720, 1280, 3), np.uint8)
    image[:, ::2] = 255  # 1 px stripes
    out = prepare_frame(image, 240)
    assert out.shape == image.shape
    assert out.std() < image.std() / 4  # the stripes are lost at 240 px


def test_prepare_frame_without_width_returns_the_frame():
    import numpy as np

    from atlas_training.tracks import prepare_frame

    image = np.zeros((10, 10, 3), np.uint8)
    assert prepare_frame(image, None) is image


def test_run_video_with_no_vehicle_boxes_after_degrading(tmp_path):
    """A shrunk frame in which the detector finds no vehicle gives empty frames, not an error."""
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from atlas_training.tracks import run_video

    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    stripes = np.zeros((240, 320, 3), np.uint8)
    stripes[:, ::8] = stripes[:, 1::8] = stripes[:, 2::8] = stripes[:, 3::8] = 255  # 4 px stripes
    for _ in range(6):
        writer.write(stripes)
    writer.release()

    seen = []

    class NoBoxes:
        def track(self, image, **kwargs):
            seen.append((image.shape, float(image.std())))
            return [SimpleNamespace(boxes=None)]

    args = SimpleNamespace(hw_decode=False, target_fps=None, stride=2, candidate_fps=None, tracker="t.yaml",
                           det_conf=0.1, imgsz=960, half=False, pad=0.2, size=224, tta=False, livery_gate=None,
                           candidate_lit=None, degrade_width=40)
    times, frames, *_ = run_video(video, NoBoxes(), classifier=None, amb=0, one_stage=None, args=args)
    assert frames == [{}, {}, {}]
    assert times == [0.0, 0.2, 0.4]
    assert [shape for shape, _ in seen] == [(240, 320, 3)] * 3  # degraded frames keep the video's size
    assert all(std < 30 for _, std in seen)  # 4 px stripes are lost at 40 px (about 127 when sharp)


def test_write_scores_records_the_degrade_width(tmp_path):
    import json
    from types import SimpleNamespace

    from atlas_training.tracks import write_scores

    args = SimpleNamespace(min_frames=[5], threshold=[0.7], merge=3.0, margin=1.0, out=tmp_path / "o.json",
                           degrade_width=240)
    write_scores({}, {}, args)
    assert json.loads(args.out.read_text(encoding="utf-8"))["degrade_width"] == 240
