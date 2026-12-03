"""A VOD subtitle track continued by later ffmpegs, served as one track.

ffmpeg cannot append to a subtitle file, so an ffmpeg continuing a session's playlist
writes each track's cues and segment list to parts of its own, named after its first
segment. Its cues are timed from the playlist's start, as the first ffmpeg's are.
"""

from __future__ import annotations

import math
import pathlib
import re

from netv.ffmpeg.fast_start import segment_durations


def part_name(name: str, first: int) -> str:
    """The file an ffmpeg starting at segment ``first`` writes in place of ``name``.

    Args:
        name: A track's file: ``sub0.vtt`` or its segment list ``sub0.m3u8``.
        first: The ffmpeg's first segment number.

    Returns:
        name: Such as ``sub0-12.vtt``.
    """
    stem, suffix = name.split(".", 1)
    return f"{stem}-{first}.{suffix}"


def joined_vtt(path: pathlib.Path) -> str:
    """A track's cues, then each part's.

    Args:
        path: The track's file, such as ``sub0.vtt``.

    Returns:
        content: WebVTT; a bare header while the track is unwritten or unreadable.
    """
    try:
        content = path.read_text()
    except (OSError, UnicodeDecodeError):
        return "WEBVTT\n\n"
    for part in _parts(path):
        try:
            _, _, cues = part.read_text().partition("\n\n")
        except (OSError, UnicodeDecodeError):
            continue
        content += cues
    return content


def joined_playlist(path: pathlib.Path) -> str:
    """A track's segment list, then each part's segments.

    A part's first segment spans from where the list before it ends: the segment muxer
    measures it from 0. Only the last list ends the playlist.

    Args:
        path: The track's segment list, such as ``sub0.m3u8``.

    Returns:
        content: The joined media playlist.
    """
    content = path.read_text()
    parts = [part.read_text() for part in _parts(path)]
    if not parts:
        return content
    endlist = "#EXT-X-ENDLIST"
    header = content.split("#EXTINF", 1)[0].replace(f"{endlist}\n", "").splitlines()
    entries = segment_durations(content)
    for part in parts:
        listed = segment_durations(part)
        if listed:
            (name, duration), *rest = listed
            before = sum(seconds for _, seconds in entries)
            entries += [(name, max(0.0, duration - before)), *rest]
    target = math.ceil(max((seconds for _, seconds in entries), default=1))
    lines = [
        re.sub(r"^#EXT-X-TARGETDURATION:.*", f"#EXT-X-TARGETDURATION:{target}", line)
        for line in header
    ]
    for name, seconds in entries:
        lines += [f"#EXTINF:{seconds:.6f},", name]
    if endlist in parts[-1]:
        lines.append(endlist)
    return "\n".join(lines) + "\n"


def _parts(path: pathlib.Path) -> list[pathlib.Path]:
    """The parts of the track at ``path``, in the order their ffmpegs ran."""
    stem, suffix = path.name.split(".", 1)
    numbered = (
        (int(match[1]), part)
        for part in path.parent.glob(f"{stem}-*.{suffix}")
        if (match := re.fullmatch(rf"{re.escape(stem)}-(\d+)\.{re.escape(suffix)}", part.name))
    )
    return [part for _, part in sorted(numbered)]
