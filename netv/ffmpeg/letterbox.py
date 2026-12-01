"""Crop boxes: where the picture sits in its frame, as fractions of the frame.

``dynamic_crop`` finds them from a session's detections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import math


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
        return _box(
            min(self.left, other.left),
            min(self.top, other.top),
            max(self.left + self.width, other.left + other.width),
            max(self.top + self.height, other.top + other.height),
        )

    def within(self, outer: CropBox) -> CropBox:
        """This box as fractions of ``outer``, clamped to it and with slivers removed.

        Args:
            outer: The part of the frame this box is reframed against, such as a
                crop the encoder already applied.

        Returns:
            box: The picture area of ``outer``'s frame.
        """
        return _snapped(
            (self.left - outer.left) / outer.width,
            (self.top - outer.top) / outer.height,
            (self.left + self.width - outer.left) / outer.width,
            (self.top + self.height - outer.top) / outer.height,
        )

    def inside(self, outer: CropBox) -> CropBox:
        """This box, given as fractions of ``outer``, as fractions of the whole frame.

        Args:
            outer: The part of the frame this box was found in, such as a crop the
                encoder applied.

        Returns:
            box: The same picture area of the uncropped frame; ``within`` undoes it.
        """
        return _box(
            outer.left + self.left * outer.width,
            outer.top + self.top * outer.height,
            outer.left + (self.left + self.width) * outer.width,
            outer.top + (self.top + self.height) * outer.height,
        )

    def pixels(
        self,
        width: int,
        height: int,
        *,
        interlaced: bool = False,
    ) -> tuple[int, int, int, int]:
        """The box in a ``width`` x ``height`` frame, rounded outward.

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


def _box(left: float, top: float, right: float, bottom: float) -> CropBox:
    # Rounded so boxes compare and serialize without float noise.
    return CropBox(
        left=round(left, 4),
        top=round(top, 4),
        width=round(right - left, 4),
        height=round(bottom - top, 4),
    )


def _snapped(
    left: float,
    top: float,
    right: float,
    bottom: float,
    *,
    min_bar: float = 0.01,
) -> CropBox:
    """A box clamped to the frame, ignoring bars too thin to be letterboxing."""
    left, top = max(left, 0.0), max(top, 0.0)
    right, bottom = min(right, 1.0), min(bottom, 1.0)
    return _box(
        0.0 if left < min_bar else left,
        0.0 if top < min_bar else top,
        1.0 if right > 1 - min_bar else right,
        1.0 if bottom > 1 - min_bar else bottom,
    )


def _span(start: float, length: float, size: int, *, step: int) -> tuple[int, int]:
    """Pixel edges of a fractional span, widened to multiples of ``step``."""
    first = math.floor(start * size / step) * step
    last = min(size, math.ceil((start + length) * size / step) * step)
    return first, last
