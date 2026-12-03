"""Crop boxes: where the picture sits in its frame, as fractions of the frame.

``dynamic_crop`` finds them from a session's detections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict


class CachedCrop(TypedDict):
    left: float
    top: float
    width: float
    height: float


@dataclass(kw_only=True, slots=True, frozen=True)
class CropBox:
    """The picture's part of a frame, as fractions of the frame's width and height."""

    left: float = 0.0
    top: float = 0.0
    width: float = 1.0
    height: float = 1.0

    @property
    def is_full(self) -> bool:
        return self == CropBox()

    def union(self, other: CropBox) -> CropBox:
        """The smallest box holding both: every picture either one saw.

        Args:
            other: Another picture area of the same frame.

        Returns:
            union: The box spanning both.
        """
        return box(
            min(self.left, other.left),
            min(self.top, other.top),
            max(self.left + self.width, other.left + other.width),
            max(self.top + self.height, other.top + other.height),
        )

    def pixels(
        self,
        width: int,
        height: int,
        *,
        interlaced: bool = False,
    ) -> tuple[int, int, int, int]:
        """The box in a ``width`` x ``height`` frame, rounded inward.

        Args:
            width: Frame width in pixels.
            height: Frame height in pixels.
            interlaced: Whether rows carry fields, which share 4:2:0 chroma in fours.

        Returns:
            crop_width: Box width.
            crop_height: Box height.
            x: Left edge.
            y: Top edge.
        """
        x, right = _span(self.left, self.width, width, step=2)
        y, bottom = _span(self.top, self.height, height, step=4 if interlaced else 2)
        return right - x, bottom - y, x, y

    def to_cache(self) -> CachedCrop:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}

    @classmethod
    def from_cache(cls, cached: CachedCrop) -> CropBox:
        return cls(
            left=cached["left"],
            top=cached["top"],
            width=cached["width"],
            height=cached["height"],
        )


# cropdetect's edges move by pixels with the picture beside them, more on a frame of more
# lines: a 2.39:1 film on 1080 lines read 138, 140, 142 and 148 rows of bar.
def jitter_pixels(width: int, height: int) -> int:
    """How many pixels two detections of one bar may differ by, in a frame this size."""
    return max(2, round(min(width, height) / 100))


def box(left: float, top: float, right: float, bottom: float) -> CropBox:
    """The box between edges given as fractions of the frame.

    Every box is built here: rounded alike, boxes compare equal without float noise.

    Args:
        left: Left edge.
        top: Top edge.
        right: Right edge.
        bottom: Bottom edge.

    Returns:
        box: The picture area between them.
    """
    return CropBox(
        left=round(left, 4),
        top=round(top, 4),
        width=round(right - left, 4),
        height=round(bottom - top, 4),
    )


# Inward: a line of bar left in the picture shows; under ``step`` lines of picture lost
# do not.
def _span(start: float, length: float, size: int, *, step: int) -> tuple[int, int]:
    """Pixel edges of a fractional span, narrowed to multiples of ``step``."""
    # Edges are whole pixels; a fraction's rounding noise must not move a whole step.
    first = -(-round(start * size) // step) * step
    last = round((start + length) * size) // step * step
    return first, last
