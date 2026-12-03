"""Tests for catchup.py."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from urllib import error
from zoneinfo import ZoneInfo

from treekle import MutablePlainTree

import pytest

from netv import catchup, testing, util
from netv.xtream import ProviderRecord, XtreamClient


SERVER_INFO_URL = "http://upstream.test/player_api.php?username=u&password=p"


class TestArchiveDays:
    def test_reads_archive_length(self):
        assert catchup.archive_days(_stream()) == 3
        assert catchup.archive_days(_stream(tv_archive="1", tv_archive_duration=1)) == 1

    @pytest.mark.parametrize(
        "overrides",
        [
            {"tv_archive": 0},
            {"tv_archive": None},
            {"source_type": "m3u"},
            {"tv_archive_duration": "bad"},
            {"tv_archive_duration": None},
            {"tv_archive_duration": -2},
            {"tv_archive_duration": ""},
            {"tv_archive_duration": [3]},
        ],
    )
    def test_no_archive(self, overrides: ProviderRecord):
        assert catchup.archive_days(_stream(**overrides)) == 0

    def test_clamps_long_archives(self):
        assert catchup.archive_days(_stream(tv_archive_duration=90)) == 14


class TestCanPlay:
    now = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)

    def test_inside_window(self):
        assert catchup.can_play(_stream(), self.now - timedelta(hours=5), self.now)
        assert catchup.can_play(_stream(), self.now - timedelta(days=3), self.now)

    def test_outside_window(self):
        stream = _stream()
        assert not catchup.can_play(stream, self.now - timedelta(days=3, seconds=1), self.now)
        assert not catchup.can_play(stream, self.now, self.now)
        assert not catchup.can_play(stream, self.now + timedelta(hours=1), self.now)

    def test_without_archive(self):
        assert not catchup.can_play(_stream(tv_archive=0), self.now - timedelta(hours=1), self.now)

    def test_defaults_to_current_time(self):
        recent = datetime.now(timezone.utc) - timedelta(hours=1)
        assert catchup.can_play(_stream(), recent)
        assert not catchup.can_play(_stream(), recent + timedelta(hours=2))


def test_history_covers_longest_archive():
    assert catchup.history([]) == timedelta(hours=24)
    assert catchup.history([_stream(tv_archive=0)]) == timedelta(hours=24)
    assert catchup.history([_stream(tv_archive_duration=1), _stream()]) == timedelta(days=3)


def test_duration_minutes_rounds_up_and_clamps():
    start = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
    assert catchup.duration_minutes(start, start + timedelta(minutes=29, seconds=30)) == 30
    assert catchup.duration_minutes(start, start) == 1
    assert catchup.duration_minutes(start, start + timedelta(days=1)) == 12 * 60


class TestTimeshiftUrl:
    def test_uses_upstream_time_zone(self):
        start = datetime(2026, 7, 1, 18, 30, tzinfo=timezone.utc)
        url = catchup.timeshift_url(
            _source("http://upstream.test:8080/"),
            _stream(),
            start,
            60,
            ZoneInfo("Europe/Amsterdam"),
        )
        assert url == "http://upstream.test:8080/timeshift/user/p%23ss/60/2026-07-01:20-30/42.ts"

    def test_winter_offset_and_extension(self):
        start = datetime(2026, 1, 15, 23, 15, tzinfo=timezone.utc)
        url = catchup.timeshift_url(
            _source("http://upstream.test"),
            _stream(stream_id="7"),
            start,
            45,
            ZoneInfo("Europe/Amsterdam"),
            ext="m3u8",
        )
        assert url.endswith("/45/2026-01-16:00-15/7.m3u8")

    def test_keeps_base_path_and_takes_last_id_part(self):
        start = datetime(2026, 1, 15, 23, 15, tzinfo=timezone.utc)
        source = _source("http://upstream.test/X/")
        url = catchup.timeshift_url(
            source,
            _stream(stream_id="src_1_0:42"),
            start,
            45,
            timezone.utc,
        )
        assert url == "http://upstream.test/X/timeshift/user/p%23ss/45/2026-01-15:23-15/42.ts"


class TestServerTimezone:
    def test_reads_and_caches(self, monkeypatch: pytest.MonkeyPatch):
        web = _upstream(monkeypatch, b'{"server_info": {"timezone": "Europe/Amsterdam"}}')
        fetch = _client().get_server_info
        assert catchup.server_timezone("src1", fetch) == ZoneInfo("Europe/Amsterdam")
        assert catchup.server_timezone("src1", fetch) == ZoneInfo("Europe/Amsterdam")
        assert web.urls == [SERVER_INFO_URL]

    def test_cache_expires_after_ttl(self, monkeypatch: pytest.MonkeyPatch):
        web = _upstream(monkeypatch, b'{"server_info": {"timezone": "UTC"}}')
        clock = testing.FakeClock()
        testing.install_clock(monkeypatch, clock, catchup)
        fetch = _client().get_server_info
        catchup.server_timezone("src1", fetch, ttl_seconds=60)
        clock.advance(59)
        catchup.server_timezone("src1", fetch, ttl_seconds=60)
        assert len(web.urls) == 1
        clock.advance(1)
        catchup.server_timezone("src1", fetch, ttl_seconds=60)
        assert len(web.urls) == 2

    def test_unknown_zone_falls_back_to_utc(self, monkeypatch: pytest.MonkeyPatch):
        web = _upstream(monkeypatch, b'{"server_info": {"timezone": "Nowhere/Special"}}')
        fetch = _client().get_server_info
        assert catchup.server_timezone("src1", fetch) == timezone.utc
        catchup.server_timezone("src1", fetch)
        assert web.urls == [SERVER_INFO_URL]

    @pytest.mark.parametrize(
        "body",
        [b"{}", b'{"server_info": []}', b'{"server_info": {"timezone": ""}}'],
    )
    def test_missing_zone_is_utc(self, monkeypatch: pytest.MonkeyPatch, body: bytes):
        _upstream(monkeypatch, body)
        assert catchup.server_timezone("src1", _client().get_server_info) == timezone.utc

    def test_transient_failure_is_retried(self, monkeypatch: pytest.MonkeyPatch):
        web = testing.FakeWeb({SERVER_INFO_URL: error.URLError("down")})
        testing.install_web(monkeypatch, web, util)
        fetch = _client().get_server_info
        assert catchup.server_timezone("src1", fetch) == timezone.utc
        web.routes[SERVER_INFO_URL] = testing.FakeResponse(b'{"server_info": {"timezone": "UTC"}}')
        assert catchup.server_timezone("src1", fetch) == ZoneInfo("UTC")
        assert web.urls == [SERVER_INFO_URL, SERVER_INFO_URL]


def _client() -> XtreamClient:
    return XtreamClient(base_url="http://upstream.test", username="u", password="p")


def _upstream(monkeypatch: pytest.MonkeyPatch, body: bytes) -> testing.FakeWeb:
    web = testing.FakeWeb({SERVER_INFO_URL: lambda: testing.FakeResponse(body)})
    testing.install_web(monkeypatch, web, util)
    return web


def _source(base_url: str) -> XtreamClient:
    """The archive's source as configured now."""
    return XtreamClient(base_url=base_url, username="user", password="p#ss")


def _stream(**overrides: MutablePlainTree) -> ProviderRecord:
    stream: ProviderRecord = {
        "stream_id": "src1:42",
        "source_type": "xtream",
        "tv_archive": 1,
        "tv_archive_duration": "3",
    }
    stream.update(overrides)
    return stream


@pytest.fixture(autouse=True)
def _clear_tz_cache() -> Iterator[None]:
    catchup._tz_cache.clear()
    yield
    catchup._tz_cache.clear()


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
