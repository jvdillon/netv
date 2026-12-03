"""Black-bar cropping: the picture shape a stream's detections settle on.

A port of the core of mpv's dynamic-crop script
(https://github.com/Ashyni/mpv-scripts/blob/master/dynamic-crop.lua): a detection
counts only when it has bars on one axis, judged by the thinner of the two. A new
standard picture shape shows once it held two seconds; any other once it held forty
seconds within a minute, which a dark scene's changing box does not; a shape seen
before or the whole frame once detected twice in a row. Each axis is judged alone,
since a dark scene's unlit side says nothing of the other axis's bars.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Final

import re

from netv.ffmpeg.letterbox import CropBox


# Picture shapes films and TV are framed in, from dynamic-crop; 2.06 is Sundance TV's,
# 2.36 MGM+'s. A shape matches the first within _MARGIN, so 2.35 precedes 2.36.
_RATIOS: Final = (2.76, 2.55, 24 / 9, 2.4, 2.39, 2.35, 2.36, 2.2, 2.1, 2.06, 2.0, 1.9, 1.85, 16 / 9)
_PILLAR_RATIOS: Final = (5 / 3, 1.5, 1.43, 4 / 3, 1.25)
# Slack in pixels for an edge or size to match: dynamic-crop's round times tolerance.
_MARGIN: Final = 4
_HOLD_SEC: Final = 2.0
# dynamic-crop's fallback_timer, accumulated within its 50% segmentation.
_UNLISTED_HOLD_SEC: Final = 40.0
_UNLISTED_WINDOW_SEC: Final = 60.0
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
    """Follows one stream's detections to the crop to show."""

    def __init__(self, *, width: int, height: int) -> None:
        """Start from the whole frame.

        Args:
            width: Frame width, in pixels.
            height: Frame height, in pixels.
        """
        self._width, self._height = width, height
        self._approved: _Box = (0, 0, width, height)
        self._seen: set[_Box] = {self._approved}
        # Every shape detections approved; the whole frame starts approved undetected.
        self._approvals: set[_Box] = set()
        # The last detection's shape (None for other boxes) and timestamp.
        self._previous: tuple[_Box | None, float] | None = None
        # An unseen standard shape being held, and the timestamp its hold started.
        self._candidate: tuple[_Box, float] | None = None
        # Unlisted shapes detected within the window: when, for how long, which.
        self._unlisted: deque[tuple[float, float, _Box]] = deque()

    @property
    def size(self) -> tuple[int, int]:
        """The frame's width and height, in pixels."""
        return self._width, self._height

    @property
    def picture(self) -> CropBox:
        """The crop to show, as fractions of the frame."""
        return self._fractions(self._approved)

    @property
    def widest(self) -> CropBox | None:
        """The box spanning every shape detections approved; None before one was."""
        if not self._approvals:
            return None
        x = min(box[0] for box in self._approvals)
        y = min(box[1] for box in self._approvals)
        right = max(box[0] + box[2] for box in self._approvals)
        bottom = max(box[1] + box[3] for box in self._approvals)
        return self._fractions((x, y, right - x, bottom - y))

    def _fractions(self, box: _Box) -> CropBox:
        x, y, w, h = box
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
        found = self._shape(detection)
        shape = None if found is None else found[0]
        previous, self._previous = self._previous, (shape, detection.pts)
        gap = None if previous is None else detection.pts - previous[1]
        jumped = gap is None or gap <= 0 or gap > _MAX_GAP_SEC
        if jumped:
            self._unlisted.clear()
        if found is None:
            return
        shape, listed = found
        if shape in self._seen:
            if previous is not None and previous[0] == shape:
                self._approve(shape)
        elif not listed:
            self._hold_unlisted(shape, detection.pts, 0.0 if gap is None or jumped else gap)
        elif self._candidate is None or self._candidate[0] != shape or jumped:
            self._candidate = (shape, detection.pts)
        elif detection.pts - self._candidate[1] >= _HOLD_SEC:
            self._approve(shape)

    def _hold_unlisted(self, shape: _Box, pts: float, held: float) -> None:
        """Credit ``shape`` with the ``held`` seconds since the last detection."""
        unlisted = self._unlisted
        unlisted.append((pts, held, shape))
        while unlisted[0][0] <= pts - _UNLISTED_WINDOW_SEC:
            unlisted.popleft()
        if sum(seconds for _, seconds, box in unlisted if box == shape) >= _UNLISTED_HOLD_SEC:
            self._approve(shape)

    def _approve(self, shape: _Box) -> None:
        self._seen.add(shape)
        self._approvals.add(shape)
        self._approved = shape

    def _shape(self, d: Detection) -> tuple[_Box, bool] | None:
        """The picture ``d`` shows, as its exact box, and whether it is a standard shape."""
        width, height = self._width, self._height
        (y, h), rows_listed = _span(d.y, d.h, height, [width / r for r in _RATIOS])
        (x, w), columns_listed = _span(d.x, d.w, width, [height * r for r in _PILLAR_RATIOS])
        # Bars on both axes: a dark scene, or a black frame, which cropdetect reports
        # as a negative size.
        if h < height and w < width:
            return None
        return (x, y, w, h), rows_listed and columns_listed


def _span(
    start: int,
    length: int,
    size: int,
    spans: list[float],
) -> tuple[tuple[int, int], bool]:
    """The centered span the thinner bar leaves, snapped to one of ``spans`` if near."""
    # Dark picture beside a bar reads as more bar, never less, so the thinner bar is
    # the true one; bars of a letterbox or pillarbox are equal.
    bar = min(start, size - start - length)
    leaves = size - 2 * bar
    if leaves >= size - _MARGIN:
        return (0, size), True
    for span in spans:
        exact = round(span / 2) * 2
        if abs(leaves - exact) <= _MARGIN:
            return ((size - exact) // 2, exact), True
    return (bar, leaves), False
