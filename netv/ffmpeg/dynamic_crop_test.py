"""Tests for dynamic_crop.py: the live picture shape a channel's detections settle on."""

from collections.abc import Sequence

import pytest

from netv.ffmpeg.dynamic_crop import CropTracker, Detection, DetectionReader
from netv.ffmpeg.letterbox import CropBox


# cropdetect's crops of 1920x1080 frames, as x, y, w, h.
_SCOPE = (0, 140, 1920, 800)  # 2.40:1 letterbox.
_SCOPE_BOX = CropBox(top=round(140 / 1080, 4), height=round(800 / 1080, 4))
_FLAT = (0, 22, 1920, 1036)  # 1.85:1 letterbox.
_PILLAR = (240, 0, 1440, 1080)  # 4:3 pillarbox.
_FULL = (0, 0, 1920, 1080)


def _tracker(crops: Sequence[tuple[int, int, int, int]], *, start: float = 0.0) -> CropTracker:
    tracker = CropTracker(width=1920, height=1080)
    _feed(tracker, crops, start=start)
    return tracker


def _feed(
    tracker: CropTracker,
    crops: Sequence[tuple[int, int, int, int]],
    *,
    start: float = 0.0,
) -> None:
    """Feed one detection a second."""
    for i, (x, y, w, h) in enumerate(crops):
        tracker.feed(Detection(x=x, y=y, w=w, h=h, pts=start + i))


def test_the_whole_frame_shows_until_a_shape_holds():
    assert CropTracker(width=1920, height=1080).picture == CropBox()
    assert CropTracker(width=1920, height=1080).size == (1920, 1080)
    assert _tracker([_SCOPE, _SCOPE]).picture == CropBox()
    assert _tracker([_SCOPE] * 3).picture == _SCOPE_BOX


def test_the_widest_picture_spans_every_shape_detections_approved():
    """Later transcodes cut no picture any approved shape showed."""
    assert CropTracker(width=1920, height=1080).widest is None
    # The whole frame a tracker starts from was never detected.
    assert _tracker([_SCOPE] * 3).widest == _SCOPE_BOX
    tracker = _tracker([_SCOPE] * 3 + [_PILLAR] * 3)
    assert tracker.picture == CropBox(left=0.125, width=0.75)
    assert tracker.widest == CropBox()
    assert _tracker([_FULL] * 2 + [_SCOPE] * 3).widest == CropBox()
    flat = CropBox(top=round(21 / 1080, 4), height=round(1038 / 1080, 4))
    assert _tracker([_SCOPE] * 3 + [_FLAT] * 3).widest == flat
    unlisted = _tracker([_UNLISTED] * 41)
    assert unlisted.widest == _UNLISTED_BOX


def test_cropdetect_s_jitter_is_the_same_shape():
    """Edges within a few pixels of a standard shape are that shape, exactly."""
    assert _tracker([(0, 138, 1920, 804), (2, 141, 1916, 798), _SCOPE]).picture == _SCOPE_BOX


def test_a_shape_seen_before_or_the_whole_frame_returns_after_two_in_a_row():
    tracker = _tracker([_SCOPE] * 3)
    _feed(tracker, [_FULL], start=3)
    assert tracker.picture == _SCOPE_BOX
    _feed(tracker, [_FULL], start=4)
    assert tracker.picture == CropBox()
    _feed(tracker, [_SCOPE, _SCOPE], start=5)
    assert tracker.picture == _SCOPE_BOX


@pytest.mark.parametrize(
    "dark",
    [
        (0, 400, 1920, 200),  # A lit middle strip.
        (0, 100, 1920, 880),  # Centered, but 2.18:1 is no standard shape.
        (240, 140, 1440, 800),  # Bars on both axes at once.
        (1920, 1080, -1918, -1078),  # All black, as cropdetect reports it.
    ],
)
def test_other_detections_change_nothing(dark: tuple[int, int, int, int]):
    tracker = _tracker([_SCOPE] * 3 + [dark] * 10)
    assert tracker.picture == _SCOPE_BOX


def test_a_sliver_of_edge_is_no_bar():
    """A standard-definition frame's two-pixel edges are no picture shape at all."""
    tracker = CropTracker(width=720, height=480)
    _feed(tracker, [(0, 2, 720, 476)] * 50)
    assert tracker.picture == CropBox()


def test_a_shape_centers_in_an_odd_sized_frame():
    """The rounding of a frame with an odd row: the picture starts on a whole row."""
    tracker = CropTracker(width=1920, height=1081)
    _feed(tracker, [_SCOPE] * 3)
    assert tracker.picture == CropBox(top=round(140 / 1081, 4), height=round(800 / 1081, 4))


_SUNDANCE_BOX = CropBox(top=round(74 / 1080, 4), height=round(932 / 1080, 4))


def test_a_2_06_letterbox_is_a_standard_shape():
    """Sundance TV airs scope films at 2.06:1."""
    assert _tracker([(0, 74, 1920, 932)] * 3).picture == _SUNDANCE_BOX


_MGM_BOX = CropBox(top=round(133 / 1080, 4), height=round(814 / 1080, 4))


def test_a_2_36_letterbox_is_a_standard_shape():
    """MGM+ airs scope films at 2.36:1, between the 2.35 and 2.39 shapes."""
    assert _tracker([(0, 134, 1920, 812)] * 3).picture == _MGM_BOX
    # A 2.35 film's jitter is still 2.35.
    flat_scope = CropBox(top=round(131 / 1080, 4), height=round(818 / 1080, 4))
    assert _tracker([(0, 132, 1920, 816)] * 3).picture == flat_scope


def test_the_thinner_bar_is_both_bars():
    """Dark picture only widens a bar, so the thinner of a pair is the true one."""
    # Sundance TV's dark scenes of a 2.06:1 film: dark tops, dark right sides.
    dark = [(0, 118, 1920, 888), (0, 244, 1716, 762), (0, 130, 1920, 874)]
    assert _tracker(dark).picture == _SUNDANCE_BOX


# 2.29:1, near no standard shape.
_UNLISTED = (0, 120, 1920, 840)
_UNLISTED_BOX = CropBox(top=round(120 / 1080, 4), height=round(840 / 1080, 4))


def test_an_unlisted_shape_shows_once_it_held_forty_seconds():
    """dynamic-crop's fallback: a dark scene does not hold one box that long."""
    assert _tracker([_UNLISTED] * 40).picture == CropBox()
    tracker = _tracker([_UNLISTED] * 41)
    assert tracker.picture == _UNLISTED_BOX
    # Once seen, it returns like any shape seen before, however long it was away.
    _feed(tracker, [_FULL] * 70 + [_UNLISTED] * 2, start=41)
    assert tracker.picture == _UNLISTED_BOX


def test_a_shape_seen_before_returns_without_a_new_hold():
    tracker = _tracker([_SCOPE] * 3 + [_FLAT] * 3)
    _feed(tracker, [_SCOPE] * 2, start=6)
    assert tracker.picture == _SCOPE_BOX


def test_an_unlisted_hold_counts_seconds_ten_apart_but_not_repeats():
    """Ten seconds between keyframes is still the same stretch of stream."""
    sparse = CropTracker(width=1920, height=1080)
    for pts in (0, 10, 20, 30, 40):
        sparse.feed(Detection(x=0, y=120, w=1920, h=840, pts=pts))
    assert sparse.picture == _UNLISTED_BOX
    # A detection repeating a timestamp is a jump, which restarts the hold.
    repeated = _tracker([_UNLISTED] * 30)
    _feed(repeated, [_UNLISTED] * 16, start=29)
    assert repeated.picture == CropBox()


def test_an_unlisted_hold_forgets_what_is_a_minute_old():
    tracker = CropTracker(width=1920, height=1080)
    for i, pts in enumerate(range(0, 80, 10)):
        x, y, w, h = _UNLISTED if i % 2 else _dark(i)
        tracker.feed(Detection(x=x, y=y, w=w, h=h, pts=pts))
    # Its seconds at 10, 30, 50 and 70 made 40, but those at 10 are a minute old at 70.
    assert tracker.picture == CropBox()


def _dark(i: int) -> tuple[int, int, int, int]:
    """A dark scene's box, a different one every second."""
    return (0, 200 + 2 * (i % 50), 1920, 400)


def test_an_unlisted_shape_holds_across_other_detections_within_a_minute():
    # 40 s of it among 20 s of others.
    crops = [_UNLISTED if i % 3 else _dark(i) for i in range(61)]
    assert _tracker(crops).picture == _UNLISTED_BOX
    # Spread over more than a minute, its oldest seconds no longer count.
    assert _tracker([_dark(i) if i % 3 else _UNLISTED for i in range(120)]).picture == CropBox()


@pytest.mark.parametrize("jump", [100.0, -100.0])
def test_a_timestamp_jump_restarts_an_unlisted_hold(jump: float):
    tracker = _tracker([_UNLISTED] * 30)
    _feed(tracker, [_UNLISTED] * 30, start=30 + jump)
    assert tracker.picture == CropBox()


def test_a_stream_may_start_on_the_whole_frame():
    assert _tracker([_FULL, _SCOPE, _SCOPE, _SCOPE]).picture == _SCOPE_BOX


def test_a_dark_scene_s_unlit_side_leaves_the_bars_to_judge():
    """Each axis is judged alone: a scope movie's dark scene keeps scope's rows."""
    assert _tracker([(0, 140, 1300, 800), (600, 140, 1320, 800)] * 2).picture == _SCOPE_BOX
    pillar = _tracker([(240, 0, 1440, 700), (240, 300, 1440, 780)] * 2).picture
    assert pillar == CropBox(left=0.125, width=0.75)


def test_a_new_shape_waits_its_own_two_seconds():
    tracker = _tracker([_SCOPE] * 3 + [_FLAT] * 2)
    assert tracker.picture == _SCOPE_BOX
    _feed(tracker, [_FLAT], start=5)
    # 1.85:1 is exactly 1038 of 1080 rows; cropdetect saw 1036.
    assert tracker.picture == CropBox(top=round(21 / 1080, 4), height=round(1038 / 1080, 4))


def test_shapes_hold_across_other_detections():
    assert _tracker([_SCOPE, (0, 400, 1920, 200), _SCOPE]).picture == _SCOPE_BOX


@pytest.mark.parametrize("jump", [100.0, -100.0])
def test_a_timestamp_jump_restarts_a_hold(jump: float):
    tracker = _tracker([_PILLAR, _PILLAR])
    _feed(tracker, [_PILLAR], start=1 + jump)
    assert tracker.picture == CropBox()
    _feed(tracker, [_PILLAR, _PILLAR], start=2 + jump)
    assert tracker.picture == CropBox(left=0.125, width=0.75)


def test_detections_are_read_from_the_metadata_filter_s_lines():
    lines = [
        b"frame:0    pts:900000  pts_time:10\n",
        b"lavfi.cropdetect.x1=0\n",
        b"lavfi.cropdetect.w=1920\n",
        b"lavfi.cropdetect.h=800\n",
        b"lavfi.cropdetect.x=0\n",
        b"lavfi.cropdetect.y=140\n",
        b"lavfi.cropdetect.limit=0.094118\n",
        # A stray key between frames completes nothing; undecodable bytes are skipped.
        b"lavfi.cropdetect.limit=0.094118\n",
        b"\xff\xfe\n",
        b"frame:1    pts:990000  pts_time:11\n",
        b"lavfi.cropdetect.x=-2\n",
    ]
    reader = DetectionReader()
    parsed = [d for line in lines if (d := reader.feed(line)) is not None]
    assert parsed == [Detection(x=0, y=140, w=1920, h=800, pts=10.0)]


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
