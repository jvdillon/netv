"""Tests for crop boxes: the picture's part of a frame."""

import pytest

from netv.ffmpeg.letterbox import CropBox, jitter_pixels


_FULL = CropBox()
_MGM = CropBox(top=0.1278, height=0.7444)
# A 2.40:1 picture letterboxed in 16:9: rows 140-939 of 1080; other tests share it.
SCOPE = CropBox(top=0.13, height=0.74)


class TestCropBox:
    def test_default_is_the_full_frame(self):
        assert _FULL.is_full
        assert not SCOPE.is_full

    def test_union_keeps_every_picture_seen(self):
        wide = CropBox(left=0.1, top=0.2, width=0.8, height=0.5)
        tall = CropBox(left=0.2, top=0.1, width=0.5, height=0.8)
        assert wide.union(tall) == CropBox(left=0.1, top=0.1, width=0.8, height=0.8)

    @pytest.mark.parametrize(
        ("box", "interlaced", "expected"),
        [
            (SCOPE, False, (1920, 800, 0, 140)),
            (_FULL, False, (1920, 1080, 0, 0)),
            # Odd edges round inward to even pixels: no line of bar is left.
            (CropBox(left=0.1005, top=0.1005, width=0.5, height=0.5), False, (958, 538, 194, 110)),
            # Fields of 4:2:0 video share chroma rows in fours. MGM+ is interlaced, its
            # bars ending on lines 138 and 942.
            (_MGM, False, (1920, 804, 0, 138)),
            (_MGM, True, (1920, 800, 0, 140)),
            (CropBox(left=0.1005, top=0.1005, width=0.5, height=0.5), True, (958, 536, 194, 112)),
        ],
    )
    def test_pixels_round_inward(
        self,
        box: CropBox,
        interlaced: bool,
        expected: tuple[int, int, int, int],
    ):
        assert box.pixels(1920, 1080, interlaced=interlaced) == expected

    def test_pixels_are_progressive_unless_told(self):
        assert _MGM.pixels(1920, 1080) == (1920, 804, 0, 138)

    # 0.1185 of 1080 lines is 127.98: a stored fraction's noise must not cost a step.
    def test_pixels_widen_from_the_nearest_pixel(self):
        mgm = CropBox(top=0.1185, height=0.763)
        assert mgm.pixels(1920, 1080, interlaced=True) == (1920, 824, 0, 128)

    def test_cache_round_trip(self):
        assert CropBox.from_cache(SCOPE.to_cache()) == SCOPE
        assert SCOPE.to_cache() == {"left": 0.0, "top": 0.13, "width": 1.0, "height": 0.74}


@pytest.mark.parametrize(
    ("width", "height", "pixels"),
    [(1920, 1080, 11), (1280, 720, 7), (704, 480, 5), (160, 120, 2)],
)
def test_detection_jitter_grows_with_the_frame_s_lines(width: int, height: int, pixels: int):
    assert jitter_pixels(width, height) == pixels


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
