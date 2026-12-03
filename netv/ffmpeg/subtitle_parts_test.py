"""Tests for subtitle_parts.py: a VOD subtitle continued by later ffmpegs, served whole."""

from __future__ import annotations

import pathlib

from netv.ffmpeg import subtitle_parts


def test_a_part_is_named_after_its_track_and_first_segment():
    assert subtitle_parts.part_name("sub0.vtt", 12) == "sub0-12.vtt"
    assert subtitle_parts.part_name("sub3.m3u8", 7) == "sub3-7.m3u8"


def test_a_track_without_parts_is_served_as_written(tmp_path: pathlib.Path):
    track = tmp_path / "sub0.vtt"
    assert subtitle_parts.joined_vtt(track) == "WEBVTT\n\n"
    track.write_text("WEBVTT\n\n00:01.000 --> 00:02.000\nhi\n\n")
    assert subtitle_parts.joined_vtt(track) == "WEBVTT\n\n00:01.000 --> 00:02.000\nhi\n\n"


def test_each_part_s_cues_follow_in_the_order_its_ffmpeg_ran(tmp_path: pathlib.Path):
    """Parts are ordered by first segment number, not by name: 12 after 9."""
    (tmp_path / "sub0.vtt").write_text("WEBVTT\n\n00:01.000 --> 00:02.000\na\n\n")
    (tmp_path / "sub0-12.vtt").write_text("WEBVTT\n\n00:40.000 --> 00:41.000\nc\n\n")
    (tmp_path / "sub0-9.vtt").write_text("WEBVTT\n\n00:25.000 --> 00:26.000\nb\n\n")
    # Another track's part, and a part not yet written past its header.
    (tmp_path / "sub1-9.vtt").write_text("WEBVTT\n\n00:25.000 --> 00:26.000\nx\n\n")
    (tmp_path / "sub0-15.vtt").write_text("WEBVTT\n")
    assert subtitle_parts.joined_vtt(tmp_path / "sub0.vtt") == (
        "WEBVTT\n\n00:01.000 --> 00:02.000\na\n\n"
        "00:25.000 --> 00:26.000\nb\n\n"
        "00:40.000 --> 00:41.000\nc\n\n"
    )


def test_an_unreadable_track_is_served_empty(tmp_path: pathlib.Path):
    """It may be partly written: a cut UTF-8 sequence."""
    (tmp_path / "sub0.vtt").write_bytes(b"WEBVTT\n\n\xe2\x82")
    assert subtitle_parts.joined_vtt(tmp_path / "sub0.vtt") == "WEBVTT\n\n"
    # A part being written is left out until it reads whole.
    (tmp_path / "sub0.vtt").write_text("WEBVTT\n\n")
    (tmp_path / "sub0-4.vtt").write_bytes(b"WEBVTT\n\n\xe2\x82")
    assert subtitle_parts.joined_vtt(tmp_path / "sub0.vtt") == "WEBVTT\n\n"


def _segment_list(*entries: tuple[float, str], ended: bool = True) -> str:
    """A segment list as ffmpeg's segment muxer writes it."""
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        "#EXT-X-MEDIA-SEQUENCE:0",
        "#EXT-X-ALLOW-CACHE:YES",
        f"#EXT-X-TARGETDURATION:{max([3, *(round(d) for d, _ in entries)])}",
    ]
    for duration, name in entries:
        lines += [f"#EXTINF:{duration:.6f},", name]
    if ended:
        lines.append("#EXT-X-ENDLIST")
    return "\n".join(lines) + "\n"


def test_a_playlist_without_parts_is_served_as_written(tmp_path: pathlib.Path):
    playlist = tmp_path / "sub0.m3u8"
    playlist.write_text(_segment_list((2.0, "sub0_000000.vtt"), ended=False))
    assert subtitle_parts.joined_playlist(playlist) == playlist.read_text()


def test_each_part_s_segments_continue_the_playlist(tmp_path: pathlib.Path):
    """Measured: a continuing ffmpeg's first segment spans from 0 to its first cut.

    It spans from where the playlist so far ends instead. Only the last list's end
    ends the playlist: a replaced ffmpeg ends its list as it stops.
    """
    (tmp_path / "sub0.m3u8").write_text(
        _segment_list((4.0, "sub0_000000.vtt"), (6.0, "sub0_000001.vtt")),
    )
    (tmp_path / "sub0-9.m3u8").write_text(
        _segment_list((26.959, "sub0_000002.vtt"), (3.0, "sub0_000003.vtt")),
    )
    (tmp_path / "sub0-12.m3u8").write_text(
        _segment_list((41.0, "sub0_000004.vtt"), ended=False),
    )
    assert subtitle_parts.joined_playlist(tmp_path / "sub0.m3u8") == "\n".join(
        [
            "#EXTM3U",
            "#EXT-X-VERSION:3",
            "#EXT-X-MEDIA-SEQUENCE:0",
            "#EXT-X-ALLOW-CACHE:YES",
            "#EXT-X-TARGETDURATION:17",
            "#EXTINF:4.000000,",
            "sub0_000000.vtt",
            "#EXTINF:6.000000,",
            "sub0_000001.vtt",
            "#EXTINF:16.959000,",
            "sub0_000002.vtt",
            "#EXTINF:3.000000,",
            "sub0_000003.vtt",
            "#EXTINF:11.041000,",
            "sub0_000004.vtt",
            "",
        ],
    )
    (tmp_path / "sub0-12.m3u8").write_text(_segment_list((41.0, "sub0_000004.vtt")))
    assert subtitle_parts.joined_playlist(tmp_path / "sub0.m3u8").endswith(
        "sub0_000004.vtt\n#EXT-X-ENDLIST\n",
    )


def test_a_part_s_first_segment_already_covered_lasts_nothing(tmp_path: pathlib.Path):
    (tmp_path / "sub0.m3u8").write_text(_segment_list((30.0, "sub0_000000.vtt")))
    (tmp_path / "sub0-9.m3u8").write_text(_segment_list((26.0, "sub0_000001.vtt")))
    assert "#EXTINF:0.000000,\nsub0_000001.vtt\n" in subtitle_parts.joined_playlist(
        tmp_path / "sub0.m3u8",
    )


def test_a_list_ended_before_its_first_cue_is_continued(tmp_path: pathlib.Path):
    """A movie's first cue may come after the first ffmpeg was replaced."""
    (tmp_path / "sub0.m3u8").write_text(_segment_list())
    (tmp_path / "sub0-9.m3u8").write_text(_segment_list(ended=False))
    assert subtitle_parts.joined_playlist(tmp_path / "sub0.m3u8") == (
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-MEDIA-SEQUENCE:0\n#EXT-X-ALLOW-CACHE:YES\n"
        "#EXT-X-TARGETDURATION:1\n"
    )
    (tmp_path / "sub0-9.m3u8").write_text(_segment_list((26.5, "sub0_000000.vtt")))
    assert subtitle_parts.joined_playlist(tmp_path / "sub0.m3u8").endswith(
        "#EXT-X-TARGETDURATION:27\n#EXTINF:26.500000,\nsub0_000000.vtt\n#EXT-X-ENDLIST\n",
    )


def test_a_part_not_yet_listing_segments_adds_none(tmp_path: pathlib.Path):
    base = _segment_list((4.0, "sub0_000000.vtt"), ended=False)
    (tmp_path / "sub0.m3u8").write_text(base)
    (tmp_path / "sub0-9.m3u8").write_text("#EXTM3U\n")
    assert subtitle_parts.joined_playlist(tmp_path / "sub0.m3u8") == base


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
