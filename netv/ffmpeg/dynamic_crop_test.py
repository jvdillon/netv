"""Tests for dynamic_crop.py: the picture shape a stream's detections settle on."""

from collections.abc import Sequence

import pathlib

import pytest

from netv.ffmpeg.dynamic_crop import CropTracker, Detection, DetectionReader
from netv.ffmpeg.letterbox import CropBox, box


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


@pytest.mark.parametrize(
    ("first", "second", "agree"),
    [
        # Bars of 140 and 140 rows, then each bar 11 rows thicker: one shape.
        ((0, 140, 1920, 800), (0, 151, 1920, 778), True),
        # One bar 11 rows thicker and the other 22: the second shape is new.
        ((0, 140, 1920, 800), (0, 151, 1920, 767), False),
        ((0, 140, 1920, 800), (0, 162, 1920, 767), False),
        ((240, 0, 1440, 1080), (251, 0, 1407, 1080), False),
        ((240, 0, 1440, 1080), (262, 0, 1407, 1080), False),
    ],
)
def test_edges_are_judged_on_each_side(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    agree: bool,
):
    """A bar moving 12 rows changes the shape, whichever bar it is."""
    assert (_tracker([first, second]).picture != CropBox()) is agree


@pytest.mark.parametrize(
    ("bars", "cut"),
    [
        # A bar of 11 rows (1% of 1080) is no bar; 12 is.
        ((11, 11), (0, 0)),
        ((12, 12), (12, 12)),
        # Bars within 22 rows (2%) of each other are cut as measured.
        ((140, 151), (140, 151)),
        ((140, 152), (140, 152)),
        ((140, 162), (140, 162)),
    ],
)
def test_bars_are_measured_to_the_row(bars: tuple[int, int], cut: tuple[int, int]):
    top, bottom = bars
    picture = _tracker([(0, top, 1920, 1080 - top - bottom)] * 2).picture
    cut_top, cut_bottom = cut
    assert picture == CropBox(
        top=round(cut_top / 1080, 4),
        height=round((1080 - cut_top - cut_bottom) / 1080, 4),
    )


@pytest.mark.parametrize(("bottom", "agreed"), [(192, True), (193, False)])
def test_a_new_shape_s_bars_may_differ_by_two_percent(bottom: int, agreed: bool):
    """Up to 22 of 1080's rows: a letterbox not quite centered, of no standard shape."""
    tracker = _tracker([(0, 170, 1920, 1080 - 170 - bottom)] * 2)
    assert (tracker.picture != CropBox()) is agreed


def test_a_known_shape_stands_in_for_a_dark_scene_s_uneven_bars():
    """The thinner bar alone would center the picture; the known shape keeps its edges."""
    known = CropBox(top=round(146 / 1080, 4), height=round(792 / 1080, 4))
    tracker = CropTracker(width=1920, height=1080, shapes=(known,))
    # 146 rows above; a dark scene adds 154 below the 142 of bar.
    _feed(tracker, [(0, 146, 1920, 634)] * 2)
    assert tracker.picture == known


def test_a_shape_learned_before_yields_to_the_bars_measured_now():
    """A remembered shape is near, not exact: this film's even bars are cut as they are."""
    tracker = CropTracker(width=1920, height=1080, shapes=(_SCOPE_BOX,))
    _feed(tracker, [(0, 146, 1920, 792)] * 2)
    assert tracker.picture == CropBox(top=round(146 / 1080, 4), height=round(792 / 1080, 4))


def test_the_whole_frame_shows_until_two_detections_agree():
    assert CropTracker(width=1920, height=1080).picture == CropBox()
    assert CropTracker(width=1920, height=1080).size == (1920, 1080)
    assert _tracker([_SCOPE]).picture == CropBox()
    assert _tracker([_SCOPE] * 2).picture == _SCOPE_BOX


def test_the_shapes_are_every_one_detections_approved():
    """What later sessions of the stream start from."""
    assert CropTracker(width=1920, height=1080).shapes == ()
    # The whole frame a tracker starts from was never detected.
    assert _tracker([_SCOPE] * 2).shapes == (_SCOPE_BOX,)
    pillar = CropBox(left=0.125, width=0.75)
    assert _tracker([_SCOPE] * 2 + [_PILLAR] * 2 + [_SCOPE] * 2).shapes == (_SCOPE_BOX, pillar)
    assert _tracker([_FULL] * 2 + [_SCOPE] * 2).shapes == (CropBox(), _SCOPE_BOX)


def test_a_shape_measured_again_within_jitter_is_one_shape():
    """Its newer edges replace the older: a channel's few learned shapes stay distinct."""
    again = (0, 142, 1920, 796)
    again_box = CropBox(top=round(142 / 1080, 4), height=round(796 / 1080, 4))
    tracker = _tracker([_SCOPE] * 2 + [_PILLAR] * 2 + [again] * 2)
    assert tracker.picture == again_box
    assert tracker.shapes == (again_box, CropBox(left=0.125, width=0.75))


@pytest.mark.parametrize(
    ("learned", "uneven"),
    [
        (_SCOPE_BOX, (0, 140, 1920, 700)),  # 140 rows above, 240 below.
        (CropBox(left=0.125, width=0.75), (240, 0, 1340, 1080)),  # 240 columns left, 340 right.
    ],
)
def test_a_shape_learned_before_returns_after_two_in_a_row(
    learned: CropBox,
    uneven: tuple[int, int, int, int],
):
    """A channel's film returns at once, its dark scenes' uneven bars included."""
    tracker = CropTracker(width=1920, height=1080, shapes=(learned,))
    _feed(tracker, [uneven] * 2)
    assert tracker.picture == learned
    # Only measured bars are recorded: a stand-in tells nothing new.
    assert tracker.shapes == ()


def test_edges_within_one_percent_are_one_shape():
    """cropdetect's jitter: a 2.40 film read at 800 and 804 rows does not flip."""
    jitter = [(0, 138, 1920, 804), (0, 140, 1920, 800)] * 5
    tracker = _tracker(jitter)
    assert tracker.picture == CropBox(top=round(138 / 1080, 4), height=round(804 / 1080, 4))
    # One percent of the frame's smaller side: 11 of 1080 rows, 5 of 480.
    assert _tracker([(0, 140, 1920, 800), (0, 152, 1920, 776)]).picture == CropBox()
    assert _tracker([(0, 140, 1920, 800), (0, 151, 1920, 778)]).picture == _SCOPE_BOX
    pillar = CropBox(left=0.125, width=0.75)
    assert _tracker([_PILLAR, (252, 0, 1416, 1080)]).picture == CropBox()
    assert _tracker([_PILLAR, (251, 0, 1418, 1080)]).picture == pillar


@pytest.mark.parametrize("jitter", [(0, 142, 1920, 798), (0, 140, 1920, 798), (0, 151, 1920, 778)])
def test_bars_within_one_percent_of_the_shape_shown_change_nothing(
    jitter: tuple[int, int, int, int],
):
    """cropdetect's jitter about a film's bars: each change would re-encode a cut channel."""
    assert _tracker([_SCOPE] * 2 + [jitter] * 3).picture == _SCOPE_BOX


def test_a_dark_scene_between_two_detections_of_a_shape_does_not_delay_it():
    """Cinemax Action's first seconds: a scope film whose dark sides read as bars too."""
    dark_sides = (80, 138, 1766, 804)
    assert _tracker([_SCOPE, dark_sides, dark_sides, _SCOPE]).picture == _SCOPE_BOX


@pytest.mark.parametrize(
    ("dark", "picture"),
    [
        # A 2.39:1 film's dark scene: 138 rows above, 240 below.
        ((0, 138, 1920, 702), CropBox(top=round(138 / 1080, 4), height=round(804 / 1080, 4))),
        # A 4:3 show's dark scene: 240 columns left, 400 right.
        ((240, 0, 1280, 1080), CropBox(left=0.125, width=0.75)),
    ],
)
def test_a_standard_shape_is_known_before_any_session_saw_it(
    dark: tuple[int, int, int, int],
    picture: CropBox,
):
    """A channel's first session crops a dark scene of a standard film or TV shape."""
    assert _tracker([dark] * 2).picture == picture
    assert _tracker([dark] * 2).shapes == ()


def test_standard_shapes_are_framed_in_the_frame_s_display_shape():
    """A 4:3 SD channel letterboxes a 16:9 show in 60 of its 480 rows."""
    tracker = CropTracker(width=720, height=480, aspect=4 / 3)
    # A dark scene: 60 rows above, 90 below.
    _feed(tracker, [(0, 60, 720, 330)] * 2)
    assert tracker.picture == CropBox(top=0.125, height=0.75)


@pytest.mark.parametrize(
    "measured",
    [
        # A 4:3 ad pillarboxed in the 16:9 letterbox of a 4:3 SD channel, measured live.
        (88, 60, 528, 364),
        # SD 4.2, off-centre: 62 rows of bar above, 58 below.
        (88, 62, 528, 360),
    ],
)
def test_a_windowboxed_sd_picture_is_cut_at_its_measured_edges(
    measured: tuple[int, int, int, int],
):
    """The standard shape recognizes the window; its measured edges leave no bar."""
    tracker = CropTracker(width=704, height=480, aspect=4 / 3)
    _feed(tracker, [measured] * 2)
    x, y, w, h = measured
    assert tracker.picture == box(x / 704, y / 480, (x + w) / 704, (y + h) / 480)


def test_a_wide_frame_knows_no_windowbox():
    """Bars on both axes of a 16:9 frame are a dark scene, as in a 4:3 frame's window."""
    tracker = CropTracker(width=1920, height=1080)
    _feed(tracker, [(240, 135, 1440, 810)] * 2)
    assert tracker.picture == CropBox()


def test_a_dark_edge_within_two_percent_of_the_shape_shown_changes_nothing():
    """Even within two percent, yet the shape shown explains it: a dark top, not new bars."""
    film = (0, 138, 1920, 804)
    dark_top = (0, 152, 1920, 790)  # 152 rows above, 138 below.
    assert _tracker([film] * 2 + [dark_top] * 3).picture == _tracker([film] * 2).picture


def test_a_measured_shape_outranks_a_standard_one_standing_in_for_a_dark_scene():
    """MGM+ started on a dark scene: 2.39:1's 138 rows stood in for its own 146 and 142."""
    dark = (0, 146, 1920, 700)
    mgm = (0, 146, 1920, 792)
    picture = CropBox(top=round(146 / 1080, 4), height=round(792 / 1080, 4))
    assert _tracker([dark, mgm]).picture == picture
    assert _tracker([mgm, dark]).picture == picture
    # A stand-in approved over two dark scenes yields to the bars once measured, once.
    assert _tracker([dark] * 2 + [mgm] * 2).picture == picture
    assert _tracker([dark] * 2 + [mgm] * 2 + [dark] * 2).shapes == (picture,)


def test_a_change_needs_two_detections_in_a_row():
    """One bright frame or one dark frame moves nothing."""
    tracker = _tracker([_SCOPE] * 2 + [_FULL, _SCOPE, _FULL])
    assert tracker.picture == _SCOPE_BOX
    _feed(tracker, [_FULL], start=5)
    assert tracker.picture == CropBox()


def test_a_shape_seen_before_returns_after_two_in_a_row():
    """A film's bars return after a commercial; dark scenes of it keep its crop."""
    tracker = _tracker([_SCOPE] * 2 + [_FULL] * 2)
    # Its dark scenes' bars are uneven, which a shape not seen before may not be.
    _feed(tracker, [(0, 140, 1920, 700), (0, 140, 1920, 690)], start=4)
    assert tracker.picture == _SCOPE_BOX


@pytest.mark.parametrize(
    "dark",
    [
        (0, 400, 1920, 200),  # A lit middle strip: its bars are uneven.
        (0, 300, 1920, 600),  # A lit middle strip with even bars, once.
        (240, 140, 1440, 800),  # Bars on both axes at once.
        (1920, 1080, -1918, -1078),  # All black, as cropdetect reports it.
    ],
)
def test_other_detections_change_nothing(dark: tuple[int, int, int, int]):
    tracker = _tracker([_SCOPE] * 2 + [dark, _SCOPE] * 5)
    assert tracker.picture == _SCOPE_BOX


@pytest.mark.parametrize(
    ("approved", "uneven", "widened"),
    [
        # Bright picture under one bar of each. The thicker bar may be dark picture, but
        # no more than two percent (22 px) beyond the thinner: real bars are even.
        (
            _SCOPE,
            (0, 100, 1920, 940),
            CropBox(top=round(62 / 1080, 4), height=round(978 / 1080, 4)),
        ),
        # A 1.85:1 film's 21 rows explain bars of 100 and 20.
        (
            _SCOPE,
            (0, 100, 1920, 960),
            CropBox(top=round(21 / 1080, 4), height=round(1038 / 1080, 4)),
        ),
        (
            _PILLAR,
            (200, 0, 1680, 1080),
            CropBox(left=round(62 / 1920, 4), width=round(1818 / 1920, 4)),
        ),
    ],
)
def test_uneven_bars_may_widen_the_picture(
    approved: tuple[int, int, int, int],
    uneven: tuple[int, int, int, int],
    widened: CropBox,
):
    """Showing picture is never refused: only a narrower new shape needs even bars."""
    assert _tracker([approved] * 2 + [uneven] * 2).picture == widened


@pytest.mark.parametrize(
    ("bars", "uneven", "cut"),
    [
        # Cinevault's dark scenes' left sides: centering on its right bar would show
        # 12 black columns.
        ((248, 236), [(298, 0, 1386, 1076), (324, 0, 1360, 1076)], (248, 236)),
        # A bar 11 columns thinner is jitter; 12 thinner shows picture, and the other
        # bar is then at most 22 columns thicker.
        ((236, 248), [(225, 0, 1395, 1076)] * 2, (236, 248)),
        ((236, 248), [(224, 0, 1396, 1076)] * 2, (224, 246)),
    ],
)
def test_only_a_thinner_bar_widens_the_picture(
    bars: tuple[int, int],
    uneven: list[tuple[int, int, int, int]],
    cut: tuple[int, int],
):
    """A pillarbox off center by 12 columns keeps its edges through dark scenes."""
    left, right = bars
    tracker = _tracker([(left, 0, 1920 - left - right, 1076)] * 2 + uneven)
    cut_left, cut_right = cut
    assert tracker.picture == CropBox(
        left=round(cut_left / 1920, 4),
        width=round((1920 - cut_left - cut_right) / 1920, 4),
    )


@pytest.mark.parametrize(
    ("approved", "narrower"),
    [
        (_SCOPE, (0, 300, 1920, 420)),  # 300 rows above, 360 below.
        (_PILLAR, (300, 0, 1240, 1080)),  # 300 columns left, 380 right.
    ],
)
def test_an_uneven_narrower_shape_is_refused(
    approved: tuple[int, int, int, int],
    narrower: tuple[int, int, int, int],
):
    """A dark scene inside a film's bars does not shrink its picture."""
    assert _tracker([approved] * 2 + [narrower] * 3).picture == _tracker([approved] * 2).picture


def test_a_new_shape_needs_even_bars():
    """A dark-edged picture reads as uneven bars; real bars are even."""
    # An SD advertisement's dark flag on its left: 70 columns left, 108 right.
    tracker = CropTracker(width=704, height=480)
    _feed(tracker, [(70, 0, 526, 480)] * 5)
    assert tracker.picture == CropBox()
    # Its pillarbox: 88 columns each side, in 704 squeezed pixels.
    _feed(tracker, [(88, 0, 528, 480)] * 2, start=5)
    assert tracker.picture == CropBox(left=round(88 / 704, 4), width=0.75)


@pytest.mark.parametrize(
    ("width", "height", "bar", "cut"),
    [
        # One percent of the frame's smaller side, rounded: 12 of 1150 rows is no bar.
        (2048, 1150, 12, False),
        (2048, 1150, 13, True),
        # At least two pixels, however small the frame.
        (160, 120, 2, False),
        (160, 120, 3, True),
    ],
)
def test_a_bar_must_pass_one_percent_of_the_frame(width: int, height: int, bar: int, cut: bool):
    tracker = CropTracker(width=width, height=height)
    _feed(tracker, [(0, bar, width, height - 2 * bar)] * 2)
    assert (tracker.picture != CropBox()) is cut


@pytest.mark.parametrize("band", [(0, 56), (5, 60)])
def test_a_band_along_one_edge_beside_a_pillarbox_is_no_letterbox(band: tuple[int, int]):
    """SD 4.2's 4:3 pillarbox sits over a black band along the bottom of the frame."""
    top, bottom = band
    tracker = CropTracker(width=704, height=480)
    _feed(tracker, [(88, top, 528, 480 - top - bottom)] * 2)
    assert tracker.picture == CropBox(left=round(88 / 704, 4), width=0.75)


def test_a_sliver_of_edge_is_no_bar():
    """A standard-definition frame's two-pixel edges are no picture shape at all."""
    tracker = CropTracker(width=720, height=480)
    _feed(tracker, [(0, 2, 720, 476)] * 5)
    assert tracker.picture == CropBox()


@pytest.mark.parametrize(
    ("height", "crop", "picture"),
    [
        # MGM+'s letterbox sits 4 rows low: 146 rows above, 142 below.
        (1080, (0, 146, 1920, 792), CropBox(top=round(146 / 1080, 4), height=round(792 / 1080, 4))),
        # Cinevault's pillarbox sits 12 columns right: 246 columns left, 234 right.
        (
            1080,
            (246, 0, 1440, 1080),
            CropBox(left=round(246 / 1920, 4), width=round(1440 / 1920, 4)),
        ),
        # A frame's odd row is bar like any other.
        (1081, _SCOPE, CropBox(top=round(140 / 1081, 4), height=round(800 / 1081, 4))),
    ],
)
def test_near_even_bars_are_cut_as_measured(
    height: int,
    crop: tuple[int, int, int, int],
    picture: CropBox,
):
    """Centering on the thinner bar would leave the thicker one's extra rows black."""
    tracker = CropTracker(width=1920, height=height)
    _feed(tracker, [crop] * 2)
    assert tracker.picture == picture


def test_the_thinner_bar_is_both_bars():
    """Dark picture only widens a bar, so the thinner of a pair is the true one."""
    # Sundance TV's dark scenes of a 2.06:1 film: dark tops, dark right sides.
    sundance = (0, 74, 1920, 932)
    dark = [(0, 118, 1920, 888), (0, 244, 1716, 762), (0, 130, 1920, 874)]
    tracker = _tracker([sundance] * 2 + [_FULL] * 2)
    _feed(tracker, dark, start=4)
    assert tracker.picture == CropBox(top=round(74 / 1080, 4), height=round(932 / 1080, 4))


def test_a_stream_may_start_on_the_whole_frame():
    assert _tracker([_FULL, _SCOPE, _SCOPE]).picture == _SCOPE_BOX


def test_a_dark_scene_s_unlit_side_leaves_the_bars_to_judge():
    """Each axis is judged alone: a scope movie's dark scene keeps scope's rows."""
    assert _tracker([(0, 140, 1300, 800), (600, 140, 1320, 800)]).picture == _SCOPE_BOX
    pillar = _tracker([(240, 0, 1440, 700), (240, 300, 1440, 780)]).picture
    assert pillar == CropBox(left=0.125, width=0.75)


@pytest.mark.parametrize(("gap", "agreed"), [(10.0, True), (10.1, False)])
def test_keyframes_ten_seconds_apart_still_agree(gap: float, agreed: bool):
    """Some channels send a keyframe only every few seconds."""
    tracker = _tracker([_PILLAR])
    _feed(tracker, [_PILLAR], start=gap)
    assert (tracker.picture == CropBox(left=0.125, width=0.75)) is agreed


@pytest.mark.parametrize("jump", [100.0, -100.0, 0.0])
def test_a_timestamp_jump_restarts_two_in_a_row(jump: float):
    """A seek or a stream restart: its detections are not the same stretch."""
    tracker = _tracker([_PILLAR])
    _feed(tracker, [_PILLAR], start=jump)
    assert tracker.picture == CropBox()
    _feed(tracker, [_PILLAR], start=jump + 1)
    assert tracker.picture == CropBox(left=0.125, width=0.75)


_SCOPE_239 = CropBox(top=0.1278, height=0.7444)


@pytest.mark.parametrize(
    ("recording", "size", "changes"),
    [
        # A 2.39:1 film whose bars read 138 to 148 rows: one change in 27 minutes.
        ("scope_jitter", (1920, 1080), [(1.0, _SCOPE_239)]),
        # Cinemax Action's dark sides between its first bars.
        ("cinemax_dark_sides", (1920, 1080), [(5.0, _SCOPE_239)]),
        # SD 4.2's pillarboxed shows over a black band: never cut as a letterbox.
        (
            "sd_pillarbox_bottom_band",
            (704, 480),
            [
                (1.6, CropBox(left=0.125, width=0.75)),
                (85.7, CropBox(left=0.1449, width=0.7188)),
                (148.3, CropBox(left=0.125, width=0.75)),
                (357.7, CropBox(left=0.142, width=0.7188)),
                (901.6, CropBox(left=0.125, width=0.75)),
                (1022.1, CropBox(left=0.142, width=0.7216)),
            ],
        ),
        ("mgm_uneven", (1920, 1080), [(2.0, CropBox(top=0.1333, height=0.7333))]),
        # Cinevault's pillarbox sits off center: 248 columns left, 234 right.
        ("cinevault_off_center", (1920, 1080), [(2.0, CropBox(left=0.1292, width=0.749))]),
    ],
)
def test_recorded_channels_change_shape_only_with_their_picture(
    recording: str,
    size: tuple[int, int],
    changes: list[tuple[float, CropBox]],
):
    """Keyframe detections recorded from live channels, replayed."""
    width, height = size
    tracker = CropTracker(width=width, height=height)
    shown = tracker.picture
    seen: list[tuple[float, CropBox]] = []
    path = pathlib.Path(__file__).resolve().parent / "dynamic_crop_testdata" / f"{recording}.txt"
    for line in path.read_text().splitlines():
        pts, x, y, w, h = line.split()
        tracker.feed(Detection(x=int(x), y=int(y), w=int(w), h=int(h), pts=float(pts)))
        if tracker.picture != shown:
            shown = tracker.picture
            seen.append((round(float(pts), 1), shown))
    assert seen == changes


def test_detections_are_read_from_the_metadata_filter_s_lines():
    lines = [
        # Keys before any frame, from output cut mid-frame, complete nothing.
        b"lavfi.cropdetect.x=0\n",
        b"lavfi.cropdetect.limit=0.094118\n",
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


def test_a_detection_carries_its_frame_s_size_from_showinfo():
    """A stream can change frame size mid-file: each crop is read against its own frame."""
    showinfo = (
        b"[Parsed_showinfo_0 @ 0x7f] n:   3 pts:  40 pts_time:0.04 duration:42 fmt:yuv420p "
        b"cl:topleft sar:%s s:%s i:P iskey:1 type:I\n"
    )
    lines = [
        showinfo % (b"10/11", b"704x480"),
        b"frame:0    pts:900000  pts_time:10\n",
        *(
            f"lavfi.cropdetect.{k}={v}\n".encode()
            for k, v in zip("xywh", (88, 60, 528, 360), strict=True)
        ),
        b"lavfi.cropdetect.limit=0.070588\n",
        showinfo % (b"1/1", b"1302x704"),
        b"frame:1    pts:990000  pts_time:11\n",
        *(
            f"lavfi.cropdetect.{k}={v}\n".encode()
            for k, v in zip("xywh", (0, 8, 1302, 696), strict=True)
        ),
        b"lavfi.cropdetect.limit=0.070588\n",
        # An unknown sample aspect (0/1) is square.
        showinfo % (b"0/1", b"720x576"),
        b"frame:2    pts:1080000  pts_time:12\n",
        *(
            f"lavfi.cropdetect.{k}={v}\n".encode()
            for k, v in zip("xywh", (0, 0, 720, 576), strict=True)
        ),
        b"lavfi.cropdetect.limit=0.070588\n",
    ]
    reader = DetectionReader()
    parsed = [d for line in lines if (d := reader.feed(line)) is not None]
    assert [(d.width, d.height, round(d.aspect, 3)) for d in parsed] == [
        (704, 480, 1.333),
        (1302, 704, 1.849),
        (720, 576, 1.25),
    ]


def test_a_picture_is_settled_once_measured():
    """Before, the whole frame or a seen shape standing in for a dark scene's bars."""
    assert not _tracker([]).settled
    # A dark scene a standard shape explains: no evidence of the bars.
    assert not _tracker([(0, 200, 1920, 600)] * 2).settled
    assert _tracker([_SCOPE] * 2).settled


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
