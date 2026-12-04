"""Black-bar cropping: the picture shape a stream's detections settle on.

Two facts decide it. Dark picture beside a bar reads as more bar, never less, so a
measured bar bounds the real one from above. Real bars are even, within cropdetect's
jitter (``jitter_pixels``, a number of pixels set by the frame's size), and on one
axis, save a standard shape windowboxed in an SD frame. A detection's estimate is
therefore its bars with each one at most twice the jitter thicker than the other on its
axis, and none on an axis whose thinner bar is within the jitter.

The estimate is the next shape when its measured bars are even and on one axis, or when
a shape seen before explains them: each of its bars at most the one measured, and the
thinner bar of each axis matched; bars it explains within the jitter are cut where
measured. Otherwise the detection is a dark scene, which only widens the shape where it
shows picture. A shape changes once two detections in a row agree on it, and bars
within the jitter are one shape. Shapes an earlier session of the stream approved count
as seen.

Before changing anything about black bars, read docs/cropbox.md beside this file: the
streams to check by hand, and how.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import re

from netv.ffmpeg.letterbox import CropBox, box, jitter_pixels


# A longer gap between detections is a jump in the stream, which restarts agreement.
_MAX_GAP_SEC: Final = 10.0

_Bars = tuple[int, int, int, int]  # Top, bottom, left, and right bars, in pixels.

# Film and TV shapes every stream knows before any session saw them, so a channel's
# first dark scene of one is cropped. Only seen shapes: any even shape is still cut.
_STANDARD_RATIOS: Final = (4 / 3, 16 / 9, 1.85, 2.0, 2.2, 2.39)


@dataclass(frozen=True, kw_only=True, slots=True)
class Detection:
    """One ``cropdetect`` result: its crop in pixels and its timestamp."""

    x: int
    y: int
    w: int
    h: int
    pts: float
    # The frame's size and shown aspect, from its showinfo line; 0 when unknown.
    width: int = 0
    height: int = 0
    aspect: float = 0.0


class DetectionReader:
    """Reassembles detections from the lines ffmpeg's metadata and showinfo filters print."""

    def __init__(self) -> None:
        self._pts: float | None = None
        self._values: dict[str, float] = {}
        self._size = (0, 0, 0.0)

    def feed(self, line: bytes) -> Detection | None:
        """Take one line; return the detection it completes, if any.

        Args:
            line: A line of ``metadata=mode=print`` output.

        Returns:
            detection: The frame's detection once its last key, the limit, arrives.
        """
        text = line.decode(errors="replace").strip()
        # Showinfo describes each frame before cropdetect measures it.
        if shown := re.search(r"\bsar:(\d+)/(\d+) .*\bs:(\d+)x(\d+)", text):
            sar_num, sar_den, width, height = map(int, shown.groups())
            sar = sar_num / sar_den if sar_num and sar_den else 1.0
            self._size = (width, height, width * sar / height)
        elif frame := re.match(r"frame:\d+\s+pts:\S+\s+pts_time:(\S+)", text):
            self._pts = float(frame[1])
            self._values = {}
        elif value := re.fullmatch(r"lavfi\.cropdetect\.(\w+)=(-?[\d.]+)", text):
            self._values[value[1]] = float(value[2])
        if self._pts is None or "limit" not in self._values:
            return None
        values, pts = self._values, self._pts
        self._pts = None
        width, height, aspect = self._size
        return Detection(
            x=int(values["x"]),
            y=int(values["y"]),
            w=int(values["w"]),
            h=int(values["h"]),
            pts=pts,
            width=width,
            height=height,
            aspect=aspect,
        )


class CropTracker:
    """Follows one stream's detections to the crop to show."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        aspect: float = 0.0,
        shapes: Sequence[CropBox] = (),
    ) -> None:
        """Start from the whole frame.

        Args:
            width: Frame width, in pixels.
            height: Frame height, in pixels.
            aspect: Width over height as the frame is shown; 0 for square pixels.
            shapes: Shapes earlier sessions of the stream approved; each returns after
                two detections in a row, as one this session approved does.
        """
        self._width, self._height = width, height
        self._tolerance = jitter_pixels(width, height)
        self._approved: _Bars = (0, 0, 0, 0)
        self._seen: list[_Bars] = [self._approved]
        # Each standard shape centered in the frame as it is shown: a wider one has
        # rows of bar, a narrower one columns. A 4:3 frame also shows each inside its
        # 16:9 letterbox, as an SD feed of a 16:9 channel windowboxes a 4:3 show.
        aspect = aspect or width / height
        windows = [(0, aspect)]
        if aspect < 1.5:
            windows.append((round(height * (1 - aspect * 9 / 16) / 2), 16 / 9))
        for letterbox, shown in windows:
            window = height - 2 * letterbox
            for ratio in _STANDARD_RATIOS:
                rows = letterbox + round(window * max(0, 1 - shown / ratio) / 2)
                columns = round(width * max(0, 1 - ratio / shown) / 2)
                self._seen.append((rows, rows, columns, columns))
        self._seen += map(self._pixels, shapes)
        # Every shape measured bars approved. The shape shown is settled once measured:
        # the whole frame starts unmeasured, and a seen shape standing in for a dark
        # scene's bars yields to them once measured.
        self._approvals: list[_Bars] = []
        self._settled = False
        # The last detection's shape, when other than the approved one, its time, and
        # whether its bars were measured rather than a seen shape standing in.
        self._pending: tuple[_Bars, float, bool] | None = None

    @property
    def size(self) -> tuple[int, int]:
        """The frame's width and height, in pixels."""
        return self._width, self._height

    @property
    def picture(self) -> CropBox:
        """The crop to show, as fractions of the frame."""
        return self._fractions(self._approved)

    @property
    def settled(self) -> bool:
        """Whether the picture is measured, not the whole frame or a seen shape standing in."""
        return self._settled

    @property
    def shapes(self) -> tuple[CropBox, ...]:
        """Every shape detections approved, as fractions of the frame, first first."""
        return tuple(map(self._fractions, self._approvals))

    def feed(self, detection: Detection) -> None:
        """Take the stream's next detection.

        Args:
            detection: A ``cropdetect`` result.
        """
        # Cropdetect reports a black frame as a negative size.
        if detection.w <= 0 or detection.h <= 0:
            return
        tolerance = self._tolerance
        measured = (
            detection.y,
            self._height - detection.y - detection.h,
            detection.x,
            self._width - detection.x - detection.w,
        )
        # Each axis's bars, rows then columns: none when the thinner is within the jitter;
        # else each at most twice the jitter beyond the thinner, since real bars are even.
        estimate = [0, 0, 0, 0]
        even = True
        for i in (0, 2):
            thinner = min(measured[i], measured[i + 1])
            if thinner > tolerance:
                estimate[i] = min(measured[i], thinner + 2 * tolerance)
                estimate[i + 1] = min(measured[i + 1], thinner + 2 * tolerance)
                even = even and abs(measured[i] - measured[i + 1]) <= 2 * tolerance
        top, bottom, left, right = estimate
        bars = (top, bottom, left, right)
        known = [seen for seen in self._seen if self._explains(seen, measured)]
        # The shape shown explains a dark scene inside it, however even its edges.
        if self._settled and self._approved in known:
            self._pending = None
            return
        measured_shape = even and not ((top or bottom) and (left or right))
        if measured_shape:
            candidate = bars
        elif known:
            # The seen shape nearest the estimate, all sides together, recognizes it; bars
            # measured as that shape are cut where measured, so none is left.
            nearest = min(known, key=lambda seen: sum(abs(seen[i] - bars[i]) for i in range(4)))
            candidate = measured if self._near(measured, nearest) else nearest
        else:
            candidate = _thinner(self._approved, bars)
            # A dark scene showing no picture beyond the shape shown: no evidence.
            if self._near(candidate, self._approved):
                return
        pending = self._pending
        if (
            pending is None
            or not self._near(pending[0], candidate)
            # A seek or restart: its detections are not the same stretch.
            or detection.pts <= pending[1]
            or detection.pts - pending[1] > _MAX_GAP_SEC
        ):
            self._pending = (candidate, detection.pts, measured_shape)
            return
        # Bars measured outrank a seen shape standing in for a dark scene's; of two
        # alike, the thinner shows every picture either saw.
        agreeing = [(pending[0], pending[2]), (candidate, measured_shape)]
        chosen = [shape for shape, was_measured in agreeing if was_measured]
        self._pending = None
        self._settled = bool(chosen)
        shapes = chosen or [pending[0], candidate]
        self._approved = _thinner(shapes[0], shapes[-1])
        if self._settled:
            if self._approved not in self._seen:
                self._seen.append(self._approved)
            # A shape measured again within jitter is the same shape, at its newer edges.
            near = [
                i for i, shape in enumerate(self._approvals) if self._near(shape, self._approved)
            ]
            if near:
                self._approvals[near[0]] = self._approved
            else:
                self._approvals.append(self._approved)

    # No bar of ``shape`` is thicker than measured, and each axis's thinner bar matches.
    def _explains(self, shape: _Bars, measured: _Bars) -> bool:
        """Whether ``shape`` measures as ``measured`` in a dark scene: thicker bars only."""
        tolerance = self._tolerance
        for i in (0, 2):
            thinner = i if measured[i] <= measured[i + 1] else i + 1
            if (
                shape[i] - measured[i] > tolerance
                or shape[i + 1] - measured[i + 1] > tolerance
                or abs(shape[thinner] - measured[thinner]) > tolerance
            ):
                return False
        return True

    def _near(self, a: _Bars, b: _Bars) -> bool:
        """Whether bars ``a`` and ``b`` are one shape: every bar within tolerance."""
        return all(abs(a[i] - b[i]) <= self._tolerance for i in range(4))

    def _fractions(self, bars: _Bars) -> CropBox:
        top, bottom, left, right = bars
        return box(
            left / self._width,
            top / self._height,
            1 - right / self._width,
            1 - bottom / self._height,
        )

    def _pixels(self, box: CropBox) -> _Bars:
        top, left = round(box.top * self._height), round(box.left * self._width)
        return (
            top,
            self._height - top - round(box.height * self._height),
            left,
            self._width - left - round(box.width * self._width),
        )


def _thinner(a: _Bars, b: _Bars) -> _Bars:
    """Each side's thinner bar of ``a`` and ``b``: every picture either one shows."""
    return min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
