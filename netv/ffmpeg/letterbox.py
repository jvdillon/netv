"""Black-bar detection: where the picture sits in its frame, and the crop that keeps it.

A transcode samples one decoded frame a second through ``cropdetect`` into a
detection file beside its playlist (``detection_file``). Frames are scaled to a fixed
grid first, so a detected box is a fraction of the frame, whatever the resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypedDict

import math
import pathlib
import re


# Frames are sampled on this square grid, so detections read as fractions of the frame.
_GRID: Final = 1000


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


def detection_file(playlist: str) -> str:
    """The name of the detections for the frames of ``playlist``, beside it."""
    return f"{pathlib.PurePath(playlist).stem}.cropdetect.txt"


def detection_args(
    path: str,
    hw_frames: str,
    *,
    cumulative: bool,
    is_10bit: bool = False,
) -> list[str]:
    """An extra ffmpeg output sampling decoded frames for black bars.

    Args:
        path: Detection file to write.
        hw_frames: ``-hwaccel_output_format`` of the decoded frames; "" for system memory.
        is_10bit: Whether VAAPI or QSV surfaces hold 10-bit frames.
        cumulative: Each sample holds every picture edge seen so far (a file, whose
            picture is fixed); otherwise each sample stands alone (a live channel).

    Returns:
        args: Output options to place before the command's main output.
    """
    # Cropdetect reads pixels in system memory; ffmpeg has no GPU version of it.
    download = {
        "cuda": (
            f"scale_cuda={_GRID}:{_GRID}:interp_algo=nearest:format=nv12,hwdownload,format=nv12,"
        ),
        "": "",
    }.get(hw_frames, f"hwdownload,format={'p010le' if is_10bit else 'nv12'},")
    scale = "" if hw_frames == "cuda" else f"scale={_GRID}:{_GRID}:flags=neighbor,"
    detect = "cropdetect=skip=0" if cumulative else "cropdetect=skip=0:reset=1"
    # direct=1: ffmpeg otherwise buffers ~32 KB (minutes of samples) before writing, and a
    # live transcode never exits to flush it.
    chain = f"fps=1,{download}{scale}{detect},metadata=mode=print:direct=1:file={_quoted(path)}"
    # -filter:v, not -vf: callers find the main output's filters by "-vf".
    return ["-map", "0:v:0", "-filter:v", chain, "-f", "null", "-"]


def detected_crop(
    path: str,
    *,
    min_samples: int = 60,
    window: int = 0,
    tail_bytes: int = 1 << 16,
) -> CropBox | None:
    """The picture area a transcode's detections found, once it has sampled enough.

    Args:
        path: Detection file.
        min_samples: Samples (seconds of video) needed before the box is trusted;
            dark opening scenes understate the picture.
        window: Samples a live channel's box spans, so it follows the channel; 0 reads
            cumulative detections, whose last sample spans them all.
        tail_bytes: How much of the file's end is read.

    Returns:
        crop: The picture area, or None before enough samples, for an all-black
            picture, or without readable detections.
    """
    samples = _samples(path, tail_bytes=tail_bytes)
    if not samples or samples[-1][0] + 1 < min_samples:
        return None
    pictures = [box for _, box in samples[-(window or 1) :] if box is not None]
    if not pictures:
        return None
    seen = pictures[0]
    for box in pictures[1:]:
        seen = seen.union(box)
    return seen


def _samples(path: str, *, tail_bytes: int) -> list[tuple[int, CropBox | None]]:
    """Whole samples at the end of the file: frame number and picture (None for none)."""
    try:
        with open(path, "rb") as detections:
            size = detections.seek(0, 2)
            detections.seek(max(0, size - tail_bytes))
            text = detections.read().decode(errors="replace")
    except OSError:
        return []
    blocks = text.split("frame:")
    # The first block is cut mid-sample when the tail starts inside the file; ffmpeg may
    # also be mid-write on the last.
    samples: list[tuple[int, CropBox | None]] = []
    for block in blocks[1:] if size <= tail_bytes else blocks[2:]:
        values = dict(re.findall(r"lavfi\.cropdetect\.(x1|x2|y1|y2)=(\d+)", block))
        frame = re.match(r"(\d+)", block)
        if len(values) < 4 or frame is None:
            continue
        x1, x2, y1, y2 = (int(values[key]) for key in ("x1", "x2", "y1", "y2"))
        picture = (
            None
            if x1 > x2 or y1 > y2
            else _snapped(x1 / _GRID, y1 / _GRID, (x2 + 1) / _GRID, (y2 + 1) / _GRID)
        )
        samples.append((int(frame[1]), picture))
    return samples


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


def _quoted(value: str) -> str:
    """Quote ``value`` for an option of one filter in an ffmpeg filtergraph."""
    quoted = "'" + value.replace("'", "'\\''") + "'"
    return "".join(f"\\{c}" if c in "\\'[],;" else c for c in quoted)
