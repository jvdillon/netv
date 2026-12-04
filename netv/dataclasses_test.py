"""Netv records reject field reassignment; owners publish replacements."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from netv.cache import Source
from netv.chromecast import CastSession
from netv.epg import Program
from netv.ffmpeg.probe import MediaInfo, SubtitleStream
from netv.ffmpeg.transcode import (
    _FastLivePlan,
    _StartupGuard,
    _VodEncoding,
    _VodPlan,
)
from netv.gateway_catalog import CatalogSnapshot, GatewayStream
from netv.handoff import Channel, HandoffPolicy, _Watch
from netv.main import PlayerInfo
from netv.playback_policy import LiveRecoveryPolicy, PlaybackPolicy
from netv.xtream import XtreamClient


@pytest.mark.parametrize(
    ("record", "attribute"),
    [
        (Source(id="s", name="Source", type="m3u", url="http://source"), "id"),
        (
            CastSession(
                username="u",
                host="h",
                session_id="s",
                url="url",
                source_url="src",
                name="TV",
            ),
            "starting",
        ),
        (
            Program(
                channel_id="c",
                title="Program",
                start=datetime.fromtimestamp(0, timezone.utc),
                stop=datetime.fromtimestamp(1, timezone.utc),
            ),
            "title",
        ),
        (MediaInfo(video_codec="", audio_codec="", pix_fmt=""), "height"),
        (SubtitleStream(index=0, lang="eng", name="English"), "name"),
        (
            _VodPlan(
                encoding=_VodEncoding(
                    hw="software",
                    max_resolution="1080p",
                    quality="high",
                    bars="cut",
                ),
                probes=True,
                deinterlace_fallback=True,
            ),
            "probes",
        ),
        (
            _FastLivePlan(
                source_url="url",
                source_id="",
                user_agent=None,
                hw="software",
                resolution="1080p",
                deinterlace=False,
                bandwidth_saver=False,
                audio_passthrough=False,
                audio_lang="",
                dvr=False,
                bars="show",
            ),
            "source_url",
        ),
        (_StartupGuard(), "users"),
        (
            GatewayStream(
                local_id=1,
                source_id="s",
                source_type="m3u",
                stream_id="1",
                direct_url="url",
                access_group_ids=(),
                public={},
            ),
            "local_id",
        ),
        (
            CatalogSnapshot(categories=[], category_access_ids={}, streams=[], streams_by_id={}),
            "streams",
        ),
        (Channel(stream_id="s", name="Channel", url="url"), "name"),
        (HandoffPolicy(), "min_watch_secs"),
        (_Watch(stream_id="s", position=0, first_seen=0, last_seen=0), "position"),
        (PlayerInfo(), "url"),
        (PlaybackPolicy(), "started"),
        (LiveRecoveryPolicy(), "restart_limit"),
        (XtreamClient(base_url="http://source/", username="u", password="p"), "base_url"),
    ],
)
def test_record_fields_cannot_be_reassigned(record: object, attribute: str):
    with pytest.raises(FrozenInstanceError):
        setattr(record, attribute, None)


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
