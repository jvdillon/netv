"""Tests for crop boxes: the picture's part of a frame."""

import pytest

from netv.ffmpeg.letterbox import CropBox


_FULL = CropBox()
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

    def test_within_reframes_against_an_applied_crop(self):
        applied = CropBox(top=0.1, height=0.8)
        assert CropBox(top=0.2, height=0.6).within(applied) == CropBox(top=0.125, height=0.75)

    def test_inside_undoes_within(self):
        """A picture found in a cropped frame, as fractions of the uncropped frame."""
        applied = CropBox(left=0.1, top=0.1, width=0.8, height=0.8)
        found = CropBox(left=0.25, top=0.125, width=0.5, height=0.75)
        assert found.inside(applied) == CropBox(left=0.3, top=0.2, width=0.4, height=0.6)
        assert found.inside(applied).within(applied) == found
        assert _FULL.inside(SCOPE) == SCOPE

    def test_within_clamps_a_picture_larger_than_the_applied_crop(self):
        assert _FULL.within(SCOPE) == _FULL

    def test_within_ignores_slivers(self):
        """A bar under 1% is encoder noise, not letterboxing; cropping it shifts the frame."""
        assert CropBox(top=0.135, height=0.73).within(SCOPE) == _FULL

    @pytest.mark.parametrize(
        ("box", "interlaced", "expected"),
        [
            (SCOPE, False, (1920, 800, 0, 140)),
            (_FULL, False, (1920, 1080, 0, 0)),
            # Odd edges round outward to even pixels: no picture is cut.
            (CropBox(left=0.1001, top=0.1001, width=0.5, height=0.5), False, (962, 542, 192, 108)),
            # Fields of 4:2:0 video share chroma rows in fours.
            (CropBox(top=0.125, height=0.75), False, (1920, 812, 0, 134)),
            (CropBox(top=0.125, height=0.75), True, (1920, 816, 0, 132)),
            (CropBox(left=0.1001, top=0.1001, width=0.5, height=0.5), True, (962, 544, 192, 108)),
        ],
    )
    def test_pixels_round_outward(
        self,
        box: CropBox,
        interlaced: bool,
        expected: tuple[int, int, int, int],
    ):
        assert box.pixels(1920, 1080, interlaced=interlaced) == expected

    def test_pixels_are_progressive_unless_told(self):
        assert CropBox(top=0.125, height=0.75).pixels(1920, 1080) == (1920, 812, 0, 134)

    def test_cache_round_trip(self):
        assert CropBox.from_cache(SCOPE.to_cache()) == SCOPE
        assert SCOPE.to_cache() == {"left": 0.0, "top": 0.13, "width": 1.0, "height": 0.74}


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
