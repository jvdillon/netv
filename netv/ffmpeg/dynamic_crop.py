"""Live black-bar cropping: the picture shape a live channel's detections settle on.

A port of the core of mpv's dynamic-crop script
(https://github.com/Ashyni/mpv-scripts/blob/master/dynamic-crop.lua): a detection
counts only when the thinner of its bars on one axis leaves a standard picture shape;
a new shape shows once it held two seconds, a shape seen before or the whole frame once
detected twice in a row. Dark scenes read as other boxes and change nothing. Each axis
is judged alone, since a dark scene's unlit side says nothing of the other axis's bars.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import re

from netv.ffmpeg.letterbox import CropBox


# Picture shapes films and TV are framed in, from dynamic-crop; 2.06 is Sundance TV's.
_RATIOS: Final = (2.76, 2.55, 24 / 9, 2.4, 2.39, 2.35, 2.2, 2.1, 2.06, 2.0, 1.9, 1.85, 16 / 9)
_PILLAR_RATIOS: Final = (5 / 3, 1.5, 1.43, 4 / 3, 1.25)
# Slack in pixels for an edge or size to match: dynamic-crop's round times tolerance.
_MARGIN: Final = 4
_HOLD_SEC: Final = 2.0
# A longer gap between detections is a jump in the stream, which restarts a hold.
_MAX_GAP_SEC: Final = 10.0

_Box = tuple[int, int, int, int]  # `x`, y, w, h in pixels.


@dataclass(frozen=True, kw_only=True, slots=True)
class Detection:
    """One ``cropdetect`` result: its crop in pixels and its timestamp."""

    x: int
    y: int
    w: int
    h: int
    pts: float


class DetectionReader:
    """Reassembles detections from the lines ffmpeg's metadata filter prints."""

    def __init__(self) -> None:
        self._pts: float | None = None
        self._values: dict[str, float] = {}

    def feed(self, line: bytes) -> Detection | None:
        """Take one line; return the detection it completes, if any.

        Args:
            line: A line of ``metadata=mode=print`` output.

        Returns:
            detection: The frame's detection once its last key, the limit, arrives.
        """
        text = line.decode(errors="replace").strip()
        if frame := re.match(r"frame:\d+\s+pts:\S+\s+pts_time:(\S+)", text):
            self._pts = float(frame[1])
            self._values = {}
        elif value := re.fullmatch(r"lavfi\.cropdetect\.(\w+)=(-?[\d.]+)", text):
            self._values[value[1]] = float(value[2])
        if self._pts is None or "limit" not in self._values:
            return None
        values, pts = self._values, self._pts
        self._pts = None
        return Detection(
            x=int(values["x"]),
            y=int(values["y"]),
            w=int(values["w"]),
            h=int(values["h"]),
            pts=pts,
        )


class CropTracker:
    """Follows one live stream's detections to the crop to show."""

    def __init__(self, *, width: int, height: int) -> None:
        """Start from the whole frame.

        Args:
            width: Frame width, in pixels.
            height: Frame height, in pixels.
        """
        self._width, self._height = width, height
        self._approved: _Box = (0, 0, width, height)
        self._seen: set[_Box] = {self._approved}
        # The last detection's shape (None for other boxes) and timestamp.
        self._previous: tuple[_Box | None, float] | None = None
        # An unseen shape being held, and the timestamp its hold started.
        self._candidate: tuple[_Box, float] | None = None

    @property
    def picture(self) -> CropBox:
        """The crop to show, as fractions of the frame."""
        x, y, w, h = self._approved
        return CropBox(
            left=round(x / self._width, 4),
            top=round(y / self._height, 4),
            width=round(w / self._width, 4),
            height=round(h / self._height, 4),
        )

    def feed(self, detection: Detection) -> None:
        """Take the stream's next detection.

        Args:
            detection: A ``cropdetect`` result.
        """
        shape = self._shape(detection)
        previous, self._previous = self._previous, (shape, detection.pts)
        if shape is None:
            return
        if shape in self._seen:
            if previous is not None and previous[0] == shape:
                self._approved = shape
            return
        candidate = self._candidate
        if (
            candidate is None
            or candidate[0] != shape
            or previous is None
            or detection.pts <= previous[1]
            or detection.pts - previous[1] > _MAX_GAP_SEC
        ):
            self._candidate = (shape, detection.pts)
        elif detection.pts - candidate[1] >= _HOLD_SEC:
            self._seen.add(shape)
            self._approved = shape

    def _shape(self, d: Detection) -> _Box | None:
        """The standard picture ``d`` shows, as its exact box; None for any other."""
        width, height = self._width, self._height
        spans_width = d.x <= _MARGIN and d.x + d.w >= width - _MARGIN
        spans_height = d.y <= _MARGIN and d.y + d.h >= height - _MARGIN
        if spans_width and spans_height:
            return 0, 0, width, height
        rows = _standard_span(d.y, d.h, height, [width / r for r in _RATIOS])
        columns = _standard_span(d.x, d.w, width, [height * r for r in _PILLAR_RATIOS])
        if rows is not None and columns is None:
            y, h = rows
            return 0, y, width, h
        if columns is not None and rows is None:
            x, w = columns
            return x, 0, w, height
        return None


def _standard_span(
    start: int,
    length: int,
    size: int,
    spans: list[float],
) -> tuple[int, int] | None:
    """The exact centered span of one of ``spans`` that the thinner bar leaves."""
    # Dark picture beside a bar reads as more bar, never less, so the thinner bar is
    # the true one; bars of a letterbox or pillarbox are equal.
    leaves = size - 2 * min(start, size - start - length)
    for span in spans:
        exact = round(span / 2) * 2
        if exact < size - _MARGIN and abs(leaves - exact) <= _MARGIN:
            return (size - exact) // 2, exact
    return None
