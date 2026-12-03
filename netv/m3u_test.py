"""Tests for m3u.py."""

from __future__ import annotations

from urllib import parse

import json
import logging
import re
import time

import pytest

from netv import cache, m3u, testing, util
from netv.xtream import ProviderRecord, category_ids, text_field


@pytest.fixture(autouse=True)
def no_refresh_running(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m3u, "_refresh_in_progress", set())


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> testing.FakeWeb:
    web = testing.FakeWeb()
    testing.install_web(monkeypatch, web, util)
    return web


@pytest.fixture
def threads(monkeypatch: pytest.MonkeyPatch) -> testing.ThreadRecorder:
    recorder = testing.ThreadRecorder()
    testing.install_threads(monkeypatch, recorder, m3u)
    return recorder


def _configure(*sources: cache.SourceConfig) -> None:
    cache.save_server_settings({**cache.load_server_settings(), "sources": list(sources)})


def _stored_sources() -> list[cache.SourceConfig]:
    return cache.load_server_settings()["sources"]


def _api(base_url: str, action: str, *, username: str = "", password: str = "") -> str:
    query = parse.urlencode({"username": username, "password": password, "action": action})
    return f"{base_url}/player_api.php?{query}"


def _serve(web: testing.FakeWeb, url: str, body: object) -> None:
    payload = body.encode() if isinstance(body, str) else json.dumps(body).encode()
    web.routes[url] = lambda: testing.FakeResponse(payload)


_COPIED_CREDENTIALS = {"source_url", "source_username", "source_password"}


def _write_cache(name: str, data: object, timestamp: float) -> None:
    (cache.CACHE_DIR / f"{name}.json").write_text(
        json.dumps({"data": data, "timestamp": timestamp}),
    )


def _read_cache(name: str) -> object:
    return json.loads((cache.CACHE_DIR / f"{name}.json").read_text())["data"]


_PLAYLIST = '#EXTM3U url-tvg="http://n"\n#EXTINF:-1 group-title="N",New\nhttp://n/1\n'
_PLAYLIST_URL = "https://s.example/list.m3u"


def _serve_playlist(web: testing.FakeWeb) -> tuple[list[ProviderRecord], list[ProviderRecord]]:
    """Configure one M3U source ``s`` and return the live data it yields."""
    _configure({"id": "s", "name": "s", "type": "m3u", "url": _PLAYLIST_URL, "epg_timeout": 9})
    _serve(web, _PLAYLIST_URL, _PLAYLIST)
    cats, streams, _ = m3u.parse_m3u(_PLAYLIST, "s")
    return cats, streams


def _serve_xtream(
    web: testing.FakeWeb,
    source_id: str,
    **actions: object,
) -> cache.SourceConfig:
    """Return an Xtream source config whose provider answers ``actions``."""
    url = f"https://{source_id}.example"
    for action, body in actions.items():
        _serve(web, _api(url, action, username="u", password="p"), body)
    return {
        "id": source_id,
        "name": source_id,
        "type": "xtream",
        "url": url,
        "username": "u",
        "password": "p",
    }


class TestParseM3u:
    def test_parse_basic_m3u(self, caplog: pytest.LogCaptureFixture):
        content = """#EXTM3U
#EXTINF:-1 tvg-id="ch1" tvg-logo="http://logo.png" group-title="!X-News!",Channel One
http://stream.example.com/ch1.m3u8
#EXTINF:-1 tvg-id="ch2" group-title="Sports",Channel Two
http://stream.example.com/ch2.m3u8
#EXTINF:-1 group-title="Sports",Channel Three
http://stream.example.com/ch3.m3u8
"""
        with caplog.at_level(logging.DEBUG, logger="netv.m3u"):
            cats, streams, _ = m3u.parse_m3u(content, "src1")

        assert cats == [
            {
                "category_id": "src1_x_news",
                "category_name": "!X-News!",
                "parent_id": 0,
                "source_id": "src1",
            },
            {
                "category_id": "src1_sports",
                "category_name": "Sports",
                "parent_id": 0,
                "source_id": "src1",
            },
        ]
        assert streams[0] == {
            "stream_id": "src1:ch1.m3u8",
            "name": "Channel One",
            "stream_icon": "http://logo.png",
            "epg_channel_id": "ch1",
            "category_ids": ["src1_x_news"],
            "direct_url": "http://stream.example.com/ch1.m3u8",
            "source_id": "src1",
        }
        # A channel without a guide id or logo has empty ones, not missing ones.
        assert (streams[2]["epg_channel_id"], streams[2]["stream_icon"]) == ("", "")
        # Streams, those with and without a guide id, and categories.
        [record] = [r for r in caplog.records if r.name == "netv.m3u"]
        assert re.findall(r"\d+", record.getMessage().replace("M3U", "")) == ["3", "2", "1", "2"]

    def test_parse_m3u_with_epg_url(self):
        content = """#EXTM3U url-tvg="http://epg.example.com/guide.xml"
#EXTINF:-1,Test Channel
http://test.stream
"""
        _, _, epg_url = m3u.parse_m3u(content, "src1")
        assert epg_url == "http://epg.example.com/guide.xml"

    def test_parse_m3u_x_tvg_url(self):
        content = """#EXTM3U x-tvg-url="http://alt.epg.com/guide.xml"
#EXTINF:-1,Test Channel
http://test.stream
"""
        _, _, epg_url = m3u.parse_m3u(content, "src1")
        assert epg_url == "http://alt.epg.com/guide.xml"

    def test_parse_m3u_uncategorized(self):
        content = """#EXTM3U
#EXTINF:-1,No Group Channel
http://stream.example.com/nogroupch.m3u8
"""
        cats, streams, _ = m3u.parse_m3u(content, "src1")
        assert len(cats) == 1
        assert cats[0]["category_name"] == "Uncategorized"
        assert category_ids(streams[0])[0].endswith("_uncategorized")

    def test_parse_m3u_category_ids_prefixed(self):
        content = """#EXTM3U
#EXTINF:-1 group-title="Movies",Test
http://test
"""
        cats, streams, _ = m3u.parse_m3u(content, "mysource")
        assert text_field(cats[0], "category_id").startswith("mysource_")
        assert category_ids(streams[0])[0].startswith("mysource_")

    def test_parse_m3u_empty(self):
        cats, streams, epg_url = m3u.parse_m3u("", "src1")
        assert cats == []
        assert streams == []
        assert epg_url == ""


class TestRefreshState:
    def test_get_refresh_in_progress(self):
        assert m3u.get_refresh_in_progress() is m3u._refresh_in_progress


class TestMakeClientUserAgent:
    """m3u fetches must use the configured User-Agent (issue #57)."""

    def test_make_client_uses_persisted_user_agent(self):
        source = cache.Source(
            id="s",
            name="s",
            type="xtream",
            url="http://example.com",
            username="u",
            password="p",
        )
        cache.save_server_settings(
            {
                **cache.load_server_settings(),
                "user_agent_preset": "custom",
                "user_agent_custom": "MyAgent/9.9",
            },
        )
        assert m3u._make_client(source).user_agent == "MyAgent/9.9"

    def test_fetch_m3u_sends_user_agent(self, web: testing.FakeWeb):
        # Neither value is safe_urlopen's default, so each must be passed on.
        cache.save_server_settings(
            {
                **cache.load_server_settings(),
                "user_agent_preset": "custom",
                "user_agent_custom": "MyAgent/9.9",
            },
        )
        _serve(web, "http://example.com/list.m3u", "#EXTM3U\n")
        assert m3u.fetch_m3u("http://example.com/list.m3u", "src1", timeout=7) == ([], [], "")
        m3u.fetch_m3u("http://example.com/list.m3u", "src1")
        assert [(f.url, f.timeout, f.headers) for f in web.fetches] == [
            ("http://example.com/list.m3u", 7, {"User-agent": "MyAgent/9.9"}),
            ("http://example.com/list.m3u", 30, {"User-agent": "MyAgent/9.9"}),
        ]


class TestFetchSourceLiveData:
    def test_can_skip_epg_url_persistence(self, web: testing.FakeWeb):
        config = _serve_xtream(web, "a", get_live_categories=[], get_live_streams=[])
        _configure(config)

        result = m3u.fetch_source_live_data(m3u.get_sources()[0], persist_epg_url=False)

        assert result == ([], [], "https://a.example/xmltv.php?username=u&password=p", 120)
        assert "epg_url" not in _stored_sources()[0]

    def test_can_skip_keeping_a_playlists_guide(self, web: testing.FakeWeb):
        cats, streams = _serve_playlist(web)
        result = m3u.fetch_source_live_data(m3u.get_sources()[0], persist_epg_url=False)
        assert result == (cats, streams, "http://n", 9)
        assert "epg_url" not in _stored_sources()[0]


def test_xtream_live_url_of_a_removed_source_is_empty():
    assert m3u.xtream_live_url({"stream_id": "gone_1", "source_id": "gone"}) == ""


def test_xtream_live_url_names_the_sources_current_account():
    _configure(
        {
            "id": "x",
            "name": "x",
            "type": "xtream",
            "url": "https://x.example/",
            "username": "u",
            "password": "p#",
        },
    )
    stream: ProviderRecord = {"stream_id": "x:42", "source_id": "x"}
    assert m3u.xtream_live_url(stream, "ts") == "https://x.example/live/u/p%23/42.ts"


class TestAggregateSourceData:
    @pytest.mark.parametrize("epg_enabled", [True, False])
    def test_live_sources_share_normalization_and_keep_a_playlists_guide(
        self,
        web: testing.FakeWeb,
        epg_enabled: bool,
    ):
        sources: list[cache.SourceConfig] = [
            {
                "id": kind,
                "name": kind,
                "type": kind,
                "url": f"https://{kind}.example",
                "epg_enabled": epg_enabled,
                "epg_timeout": 90 + index,
            }
            for index, kind in enumerate(("xtream", "m3u", "epg"))
        ]
        _configure(*sources)
        _serve(
            web,
            _api("https://xtream.example", "get_live_categories"),
            [{"category_id": "news"}],
        )
        _serve(
            web,
            _api("https://xtream.example", "get_live_streams"),
            [
                {"stream_id": 1, "category_id": "news"},
                {"stream_id": 2, "category_ids": ["news", "sport"]},
            ],
        )
        playlist = '#EXTM3U url-tvg="https://m3u.example/guide.xml"\n#EXTINF:-1,One\nhttps://m3u.example/live\n'
        _serve(web, "https://m3u.example", playlist)
        m3u_cats, m3u_streams, _ = m3u.parse_m3u(playlist, "m3u")

        cats, streams, failed = m3u._fetch_all_live_data()

        assert failed == set()
        assert cats == [{"category_id": "xtream_news", "source_id": "xtream"}, *m3u_cats]
        # Providers number independently; the source makes every id unique.
        assert [s["stream_id"] for s in streams] == ["xtream:1", "xtream:2", "m3u:live"]
        assert streams[0]["category_ids"] == ["xtream_news"]
        assert streams[1]["category_ids"] == ["xtream_news", "xtream_sport"]
        assert all(s["source_id"] == "xtream" for s in streams[:2])
        # URLs come from the source's current settings, never from a copy in the cache.
        assert not any(_COPIED_CREDENTIALS & s.keys() for s in streams)
        assert streams[-1] == m3u_streams[0]
        # A playlist's advertised guide is kept, so finding it needs no second fetch.
        # An Xtream guide URL is built from the source's account, so it is not frozen.
        assert [s.get("epg_url") for s in _stored_sources()] == [
            None,
            "https://m3u.example/guide.xml",
            None,
        ]
        assert m3u.epg_urls() == (
            [
                ("https://xtream.example/xmltv.php?username=&password=", 90, "xtream"),
                ("https://m3u.example/guide.xml", 91, "m3u"),
                ("https://epg.example", 92, "epg"),
            ]
            if epg_enabled
            else []
        )

    def test_live_source_failure_does_not_drop_other_sources(
        self,
        web: testing.FakeWeb,
        caplog: pytest.LogCaptureFixture,
    ):
        _configure(
            {
                "id": "broken",
                "name": "Offline source",
                "type": "xtream",
                "url": "https://offline.example",
            },
            {"id": "working", "name": "EPG source", "type": "epg", "url": "https://epg.example"},
        )
        assert m3u._fetch_all_live_data() == ([], [], {"broken"})
        assert web.urls == [_api("https://offline.example", "get_live_categories")]
        assert "Error loading source Offline source" in caplog.text

    def test_guide_urls_follow_each_sources_current_settings(self, web: testing.FakeWeb):
        _configure(
            {
                "id": "x",
                "name": "x",
                "type": "xtream",
                "url": "https://x.example",
                "username": "u",
                "password": "old",
                "epg_timeout": 5,
            },
            {
                "id": "m",
                "name": "m",
                "type": "m3u",
                "url": "https://m.example",
                "epg_url": "https://m/e",
            },
            {"id": "p", "name": "p", "type": "m3u", "url": "https://p.example"},
        )
        settings = cache.load_server_settings()
        settings["sources"][0]["password"] = "new"
        cache.save_server_settings(settings)
        assert m3u.epg_urls() == [
            ("https://x.example/xmltv.php?username=u&password=new", 5, "x"),
            ("https://m/e", 120, "m"),
        ]
        # A playlist that advertised no guide is not fetched again to ask.
        assert web.urls == []

    def test_vod_sources_use_shared_loader_and_keep_order(self, web: testing.FakeWeb):
        vod = {
            "get_vod_categories": [{"category_id": "films"}],
            "get_vod_streams": [{"stream_id": 1, "category_id": "films"}],
        }
        _configure(
            _serve_xtream(web, "a", **vod),
            {
                "id": "playlist",
                "name": "Playlist",
                "type": "m3u",
                "url": "https://playlist.example",
            },
            _serve_xtream(web, "b", **vod),
        )

        cats, streams, failed = m3u._fetch_vod_data()

        assert failed == set()
        assert web.urls == [
            _api("https://a.example", "get_vod_categories", username="u", password="p"),
            _api("https://a.example", "get_vod_streams", username="u", password="p"),
            _api("https://b.example", "get_vod_categories", username="u", password="p"),
            _api("https://b.example", "get_vod_streams", username="u", password="p"),
        ]
        # Both providers list a "films" category and movie 1; each keeps distinct ids.
        assert cats == [
            {"category_id": "a_films", "source_id": "a"},
            {"category_id": "b_films", "source_id": "b"},
        ]
        assert streams == [
            {"stream_id": "a:1", "category_id": "a_films", "source_id": "a"},
            {"stream_id": "b:1", "category_id": "b_films", "source_id": "b"},
        ]

    def test_vod_source_failure_does_not_drop_other_sources(
        self,
        web: testing.FakeWeb,
        caplog: pytest.LogCaptureFixture,
    ):
        _configure(
            _serve_xtream(web, "broken"),
            _serve_xtream(
                web,
                "working",
                get_vod_categories=[{"category_id": "films"}],
                get_vod_streams=[{"stream_id": 1}],
            ),
        )
        cats, streams, failed = m3u._fetch_vod_data()
        assert failed == {"broken"}
        assert cats == [{"category_id": "working_films", "source_id": "working"}]
        assert streams == [{"stream_id": "working:1", "source_id": "working"}]
        assert "Failed to fetch VOD from source broken" in caplog.text


class TestParseM3uEdgeCases:
    @pytest.mark.parametrize("skipped", ["\n#EXTVLCOPT:http-user-agent=x\n", "#EXTGRP:x\n"])
    def test_skips_blank_and_directive_lines_before_url(self, skipped: str):
        content = f"#EXTM3U\n#EXTINF:-1,Alpha\n{skipped}http://a\n#EXTINF:-1,Beta\nhttp://b\n"
        _, streams, _ = m3u.parse_m3u(content, "s")
        assert [(s["name"], s["direct_url"]) for s in streams] == [
            ("Alpha", "http://a"),
            ("Beta", "http://b"),
        ]

    def test_trailing_extinf_without_url(self):
        _, streams, _ = m3u.parse_m3u("#EXTM3U\n#EXTINF:-1,Last\n", "s")
        assert streams[0]["direct_url"] == ""

    def test_extinf_without_url_does_not_steal_next_entry(self):
        content = "#EXTM3U\n#EXTINF:-1,A\n#EXTINF:-1,B\nhttp://b\n"
        _, streams, _ = m3u.parse_m3u(content, "s")
        assert [(s["name"], s["direct_url"]) for s in streams] == [("A", ""), ("B", "http://b")]

    def test_extinf_without_comma_is_unknown(self):
        _, streams, _ = m3u.parse_m3u('#EXTINF:-1 tvg-id="x"\nhttp://x\n', "s")
        assert streams[0]["name"] == "Unknown"
        assert streams[0]["epg_channel_id"] == "x"

    def test_category_slug(self):
        cats, streams, _ = m3u.parse_m3u(
            '#EXTINF:-1 group-title="US | News & Talk!",A\nhttp://a\n'
            '#EXTINF:-1 group-title="US | News & Talk!",B\nhttp://b\n',
            "s",
        )
        assert [c["category_id"] for c in cats] == ["s_us_news_talk"]
        assert len(streams) == 2


def _stream_ids(content: str) -> list[tuple[str, str]]:
    _, streams, _ = m3u.parse_m3u(content, "ota")
    return [(text_field(s, "name"), text_field(s, "stream_id")) for s in streams]


class TestStreamIds:
    def test_a_channel_keeps_its_id_when_the_lineup_reorders_or_moves_host(self):
        before = (
            "#EXTM3U\n#EXTINF:-1,KTVU\nhttp://192.168.1.87:5004/auto/v2.1\n"
            "#EXTINF:-1,KQED\nhttp://192.168.1.87:5004/auto/v9.1\n"
        )
        after = (
            "#EXTM3U\n#EXTINF:-1,KQED\nhttp://192.168.1.24:5004/auto/v9.1\n"
            "#EXTINF:-1,KICU\nhttp://192.168.1.24:5004/auto/v36.1\n"
            "#EXTINF:-1,KTVU\nhttp://192.168.1.24:5004/auto/v2.1\n"
        )
        assert _stream_ids(before) == [("KTVU", "ota:v2.1"), ("KQED", "ota:v9.1")]
        assert _stream_ids(after) == [
            ("KQED", "ota:v9.1"),
            ("KICU", "ota:v36.1"),
            ("KTVU", "ota:v2.1"),
        ]

    def test_an_id_carries_no_credentials_or_query(self):
        content = "#EXTINF:-1,News\nhttp://h/live/user/secret/123.ts?token=abc\n"
        assert _stream_ids(content) == [("News", "ota:123.ts")]

    def test_repeated_names_are_numbered_in_playlist_order(self):
        content = (
            "#EXTINF:-1,A\nhttp://h/a/index.m3u8\n"
            "#EXTINF:-1,B\nhttp://h/b/index.m3u8\n"
            "#EXTINF:-1,C\n"
        )
        assert _stream_ids(content) == [
            ("A", "ota:index.m3u8"),
            ("B", "ota:index.m3u8~2"),
            ("C", "ota:C"),
        ]

    def test_a_fetch_moves_view_counts_off_positional_ids(self, web: testing.FakeWeb):
        # Positional ids were counted as ``<source>:<source>_<n>``.
        cache.record_live_view("viewer", "ota:ota_2")
        _serve(web, _PLAYLIST_URL, "#EXTINF:-1,A\nhttp://h/a\n#EXTINF:-1,B\nhttp://h/b\n")
        m3u.fetch_m3u(_PLAYLIST_URL, "ota")
        assert cache.load_live_view_counts("viewer") == {"ota:b": 1}

    def test_an_id_never_takes_the_retired_positional_form(self):
        # Positional ids were "<source>_<n>"; a stored one must not name a new channel.
        content = "#EXTINF:-1,A\nhttp://h/live/u/p/2\n"
        assert _stream_ids(content) == [("A", "ota:2")]


class TestFetchSourceLiveDataPersistence:
    def test_xtream_keeps_no_guide_url_and_respects_disabled_epg(self, web: testing.FakeWeb):
        config = _serve_xtream(
            web,
            "x",
            get_live_categories=[{"category_id": "1"}],
            get_live_streams=[{"stream_id": 9, "category_id": None}],
        )
        _configure({**config, "epg_enabled": False, "epg_timeout": 33})
        cats, streams, epg_url, timeout = m3u.fetch_source_live_data(m3u.get_sources()[0])
        # Its guide URL names the account, so it is built anew from the settings.
        assert "epg_url" not in _stored_sources()[0]
        assert cats == [{"category_id": "x_1", "source_id": "x"}]
        assert streams[0]["stream_id"] == "x:9"
        assert streams[0]["category_ids"] == []
        assert not _COPIED_CREDENTIALS & streams[0].keys()
        assert streams[0]["source_type"] == "xtream"
        assert (epg_url, timeout) == ("", 33)

    @pytest.mark.parametrize(
        ("answer", "offered"),
        [
            ({"user_info": {"allowed_output_formats": ["m3u8", "ts"]}}, True),
            ({"user_info": {"allowed_output_formats": ["m3u8"]}}, False),
            ({"user_info": {"allowed_output_formats": "ts"}}, False),
            ({"user_info": []}, False),
            ({}, False),
        ],
    )
    def test_xtream_refresh_records_whether_live_is_served_as_ts(
        self,
        web: testing.FakeWeb,
        answer: object,
        offered: bool,
    ):
        """Live sessions read TS where offered; learning it here keeps it off the first play."""
        config = _serve_xtream(web, "x", get_live_categories=[], get_live_streams=[])
        _serve(web, "https://x.example/player_api.php?username=u&password=p", answer)
        _configure(config)
        m3u.fetch_source_live_data(m3u.get_sources()[0])
        assert cache.relay_hints()["live_ts"] == {"x": offered}

    def test_xtream_category_ids_fall_back_and_drop_empty_ids(self, web: testing.FakeWeb):
        config = _serve_xtream(
            web,
            "x",
            get_live_categories=[],
            get_live_streams=[
                {"stream_id": 1, "category_ids": [], "category_id": "4"},
                {"stream_id": 2, "category_ids": ["", 0, 1, None, "7"]},
            ],
        )
        _configure(config)
        _, streams, _, _ = m3u.fetch_source_live_data(m3u.get_sources()[0])
        assert [stream["category_ids"] for stream in streams] == [["x_4"], ["x_1", "x_7"]]

    def test_m3u_with_disabled_guide_returns_no_guide_url(self, web: testing.FakeWeb):
        _configure(
            {
                "id": "m",
                "name": "m",
                "type": "m3u",
                "url": "https://m.example/list.m3u",
                "epg_enabled": False,
            },
        )
        _serve(web, "https://m.example/list.m3u", '#EXTM3U url-tvg="https://m/epg"\n')
        assert m3u.fetch_source_live_data(m3u.get_sources()[0])[2] == ""

    def test_live_ts_is_asked_once_for_sources_not_refreshed_since(self, web: testing.FakeWeb):
        config = _serve_xtream(web, "x")
        api = "https://x.example/player_api.php?username=u&password=p"
        _serve(web, api, {"user_info": {"allowed_output_formats": ["ts"]}})
        _configure(config)
        assert m3u.live_ts_offered("x") is True
        assert m3u.live_ts_offered("x") is True
        assert web.urls == [api]
        # Only Xtream panels offer a TS form.
        assert m3u.live_ts_offered("gone") is False
        cache.remember_live_ts("x", False)
        assert m3u.live_ts_offered("x") is False

    def test_xtream_refresh_survives_an_unreachable_account_api(
        self,
        web: testing.FakeWeb,
        caplog: pytest.LogCaptureFixture,
    ):
        config = _serve_xtream(web, "x", get_live_categories=[], get_live_streams=[])
        _configure(config)
        assert m3u.fetch_source_live_data(m3u.get_sources()[0])[:2] == ([], [])
        assert cache.relay_hints()["live_ts"] == {}
        assert "Xtream source x did not report its output formats" in caplog.text

    def test_m3u_persists_detected_epg_url(self, web: testing.FakeWeb):
        _configure({"id": "m", "name": "m", "type": "m3u", "url": "https://m.example/list.m3u"})
        _serve(web, "https://m.example/list.m3u", '#EXTM3U url-tvg="https://m/epg"\n')
        result = m3u.fetch_source_live_data(m3u.get_sources()[0])
        assert web.urls == ["https://m.example/list.m3u"]
        assert _stored_sources()[0].get("epg_url") == "https://m/epg"
        assert result == ([], [], "https://m/epg", 120)

    def test_unknown_type_yields_nothing(self):
        source = cache.Source(id="z", name="z", type="other", url="https://z")
        assert m3u.fetch_source_live_data(source) == ([], [], "", 120)

    def test_vod_ignores_non_xtream(self):
        source = cache.Source(id="m", name="m", type="m3u", url="https://m")
        assert m3u.fetch_source_vod_data(source) == ([], [])


_ADVERTISING_PLAYLIST = "https://m.example/list.m3u"


class TestGuideUrl:
    """A source's guide: its saved URL, else the one it advertises, else its own if guide-only."""

    def test_live_data_prefers_the_saved_guide_url(self, web: testing.FakeWeb):
        _configure(
            {
                "id": "m",
                "name": "m",
                "type": "m3u",
                "url": _ADVERTISING_PLAYLIST,
                "epg_url": "https://saved/epg",
            },
        )
        _serve(web, _ADVERTISING_PLAYLIST, '#EXTM3U url-tvg="https://m/epg"\n')
        assert m3u.fetch_source_live_data(m3u.get_sources()[0])[2] == "https://saved/epg"

    @pytest.mark.parametrize(
        ("source", "url", "asked"),
        [
            (
                cache.Source(id="x", name="x", type="xtream", url="https://x", username="u"),
                "https://x/xmltv.php?username=u&password=",
                [],
            ),
            (
                cache.Source(id="m", name="m", type="m3u", url=_ADVERTISING_PLAYLIST),
                "https://m/epg",
                [_ADVERTISING_PLAYLIST],
            ),
            (
                cache.Source(id="m", name="m", type="m3u", url="https://m", epg_url="https://s"),
                "https://s",
                [],
            ),
            (cache.Source(id="e", name="e", type="epg", url="https://e"), "https://e", []),
            (
                cache.Source(id="e", name="e", type="epg", url="https://e", epg_url="https://s"),
                "https://s",
                [],
            ),
            (
                cache.Source(
                    id="x",
                    name="x",
                    type="xtream",
                    url="https://x",
                    epg_url="https://s",
                    epg_enabled=False,
                ),
                "",
                [],
            ),
            (cache.Source(id="o", name="o", type="other", url="https://o"), "", []),
        ],
    )
    def test_guide_url_asks_a_source_only_without_a_saved_url(
        self,
        web: testing.FakeWeb,
        source: cache.Source,
        url: str,
        asked: list[str],
    ):
        _serve(web, _ADVERTISING_PLAYLIST, '#EXTM3U url-tvg="https://m/epg"\n')
        assert m3u.guide_url(source) == url
        assert web.urls == asked


_LIVE: m3u.LiveData = {"cats": [{"category_id": "c"}], "streams": [{"stream_id": 1}]}


class TestLoadAllLiveData:
    def test_fresh_cache_returns_without_refresh(
        self,
        web: testing.FakeWeb,
        threads: testing.ThreadRecorder,
    ):
        _serve_playlist(web)
        _write_cache("live_data", _LIVE, time.time())
        result = m3u.load_all_live_data()
        assert result == (_LIVE["cats"], _LIVE["streams"])
        assert web.fetches == []
        assert threads.threads == []

    def test_cache_exactly_ttl_old_is_still_fresh(
        self,
        threads: testing.ThreadRecorder,
        monkeypatch: pytest.MonkeyPatch,
    ):
        _write_cache("live_data", _LIVE, 900.0)
        testing.install_clock(monkeypatch, testing.FakeClock(now=1000.0), m3u)
        assert m3u.load_all_live_data(ttl_seconds=100) == (_LIVE["cats"], _LIVE["streams"])
        assert threads.threads == []

    @pytest.mark.parametrize("memory_has_live_lists", [True, False])
    def test_stale_cache_refreshes_in_background(
        self,
        web: testing.FakeWeb,
        threads: testing.ThreadRecorder,
        caplog: pytest.LogCaptureFixture,
        memory_has_live_lists: bool,
    ):
        new = _serve_playlist(web)
        _write_cache("live_data", _LIVE, time.time() - 100)
        mem = cache.get_cache()
        mem["epg_error"] = "kept"
        if memory_has_live_lists:
            mem.update({"live_categories": [], "live_streams": []})
        caplog.set_level(logging.INFO, logger="netv.m3u")
        result = m3u.load_all_live_data(ttl_seconds=10)
        assert result == (_LIVE["cats"], _LIVE["streams"])
        assert len(threads.threads) == 1 and threads.threads[0].daemon
        assert threads.errors == []
        # No guide URL is cached: an Xtream one carries the account's password.
        assert _read_cache("live_data") == {"cats": new[0], "streams": new[1]}
        assert mem == {"epg_error": "kept"}
        assert m3u.get_refresh_in_progress() == set()
        assert caplog.messages == ["Refreshing live data in background", "Live data refreshed"]

    @pytest.mark.parametrize("up_has_channels", [False, True])
    def test_refresh_keeps_the_channels_of_a_source_that_failed(
        self,
        web: testing.FakeWeb,
        threads: testing.ThreadRecorder,
        up_has_channels: bool,
    ):
        up: list[ProviderRecord] = [{"stream_id": 7}] if up_has_channels else []
        _configure(
            _serve_xtream(web, "down"),
            _serve_xtream(
                web,
                "up",
                get_live_categories=[{"category_id": "x"}],
                get_live_streams=up,
            ),
        )
        old: m3u.LiveData = {
            "cats": [{"category_id": "down_x", "source_id": "down"}],
            "streams": [
                {"stream_id": "down:1", "source_id": "down"},
                {"stream_id": "up:gone", "source_id": "up"},
            ],
        }
        _write_cache("live_data", old, 0)
        m3u.load_all_live_data()
        assert threads.errors == []
        saved = m3u.cached_live_data()
        assert saved is not None
        assert saved[0]["cats"] == [{"category_id": "up_x", "source_id": "up"}, old["cats"][0]]
        assert [s["stream_id"] for s in saved[0]["streams"]] == [
            *(f"up:{s['stream_id']}" for s in up),
            "down:1",
        ]

    def test_refresh_with_every_source_down_keeps_the_channels(
        self,
        web: testing.FakeWeb,
        threads: testing.ThreadRecorder,
        caplog: pytest.LogCaptureFixture,
    ):
        _configure(_serve_xtream(web, "down"))
        old: m3u.LiveData = {
            "cats": [{"category_id": "down_x", "source_id": "down"}],
            "streams": [{"stream_id": "down:1", "source_id": "down"}],
        }
        _write_cache("live_data", old, 0)
        m3u.load_all_live_data()
        assert threads.errors == []
        # Unsaved, so the next load retries instead of waiting out the TTL.
        assert m3u.cached_live_data() == (old, 0)
        assert "Live refresh fetched nothing; keeping cached channels" in caplog.messages

    def test_failed_refresh_clears_in_progress_flag(self, threads: testing.ThreadRecorder):
        _write_cache("live_data", _LIVE, 0)
        cache.SERVER_SETTINGS_FILE.write_text(json.dumps({"live_dvr_mins": "corrupt"}))
        m3u.load_all_live_data()
        assert [type(e) for e in threads.errors] == [TypeError]
        assert m3u.get_refresh_in_progress() == set()
        assert _read_cache("live_data") == _LIVE

    def test_stale_cache_skips_refresh_already_running(self, threads: testing.ThreadRecorder):
        _write_cache("live_data", _LIVE, 0)
        m3u.get_refresh_in_progress().add("live")
        m3u.load_all_live_data()
        assert threads.threads == []

    def test_no_cache_fetches_and_saves(
        self,
        web: testing.FakeWeb,
        caplog: pytest.LogCaptureFixture,
    ):
        new = _serve_playlist(web)
        caplog.set_level(logging.INFO, logger="netv.m3u")
        assert m3u.load_all_live_data() == new
        assert caplog.messages == ["No live cache, fetching"]
        assert _read_cache("live_data") == {"cats": new[0], "streams": new[1]}
        # The playlist's guide is kept with the source instead.
        assert _stored_sources()[0].get("epg_url") == "http://n"

    def test_nothing_fetched_is_not_cached(self, web: testing.FakeWeb):
        _configure(_serve_xtream(web, "down"))
        assert m3u.load_all_live_data() == ([], [])
        assert not (cache.CACHE_DIR / "live_data.json").exists()

    def test_categories_alone_are_cached(self, web: testing.FakeWeb):
        _configure(
            _serve_xtream(
                web,
                "a",
                get_live_categories=[{"category_id": "x"}],
                get_live_streams=[],
            ),
        )
        m3u.load_all_live_data()
        saved = m3u.cached_live_data()
        assert saved is not None
        assert saved[0]["cats"] == [{"category_id": "a_x", "source_id": "a"}]

    def test_cache_filled_while_waiting_for_lock(
        self,
        web: testing.FakeWeb,
        monkeypatch: pytest.MonkeyPatch,
    ):
        _serve_playlist(web)
        lock = testing.ContendedLock(lambda: cache.save_file_cache("live_data", _LIVE))
        monkeypatch.setattr(m3u, "_fetch_locks", {**m3u._fetch_locks, "live": lock})
        result = m3u.load_all_live_data()
        assert result == (_LIVE["cats"], _LIVE["streams"])
        assert lock.acquired == 1
        assert web.fetches == []


class TestCachedReaders:
    @pytest.mark.parametrize("name", ["live_data", "vod_data", "series_data"])
    def test_unreadable_cache_is_absent(self, name: str):
        _write_cache(name, {"cats": "not a list"}, time.time())
        readers = {
            "live_data": m3u.cached_live_data,
            "vod_data": m3u.cached_vod_data,
            "series_data": m3u.cached_series_data,
        }
        assert readers[name]() is None

    def test_guide_urls_an_older_release_cached_are_dropped(self):
        _configure({"id": "m", "name": "m", "type": "m3u", "url": "https://m.example"})
        old = [["https://m/epg", 5, "m"], ["https://x/xmltv.php?password=old", 5, "x"]]
        _write_cache("live_data", {"cats": [], "streams": [], "epg_urls": old}, 5)
        assert m3u.cached_live_data() == ({"cats": [], "streams": []}, 5)
        # Reading the cache changes no settings; moving a guide is migrate's.
        assert "epg_url" not in _stored_sources()[0]

    def test_cached_streams_drop_credentials_an_older_release_copied(self):
        stream = {
            "stream_id": "x_1",
            "source_url": "http://old.test",
            "source_username": "u",
            "source_password": "stale",
        }
        _write_cache("live_data", {"cats": [], "streams": [stream]}, 5)
        assert m3u.cached_live_data() == ({"cats": [], "streams": [{"stream_id": "x_1"}]}, 5)

    def test_cached_streams_keep_unknown_provider_keys(self):
        stream = {"stream_id": 1, "provider_extension": {"x": [True]}}
        _write_cache("live_data", {"cats": [], "streams": [stream]}, 5)
        cached = m3u.cached_live_data()
        assert cached is not None
        assert cached[0]["streams"] == [stream]


_VOD: m3u.VodData = {"cats": [{"category_id": "c"}], "streams": [{"stream_id": 1}]}


def _serve_vod(web: testing.FakeWeb) -> None:
    _configure(_serve_xtream(web, "a", get_vod_categories=[{"n": 1}], get_vod_streams=[]))


class TestLoadVodData:
    def test_fresh_cache(self, threads: testing.ThreadRecorder):
        _write_cache("vod_data", _VOD, time.time())
        assert m3u.load_vod_data() == (_VOD["cats"], _VOD["streams"])
        assert threads.threads == []

    def test_stale_cache_refreshes(self, web: testing.FakeWeb, threads: testing.ThreadRecorder):
        _serve_vod(web)
        _write_cache("vod_data", _VOD, 0)
        mem = cache.get_cache()
        mem.update({"vod_categories": [], "vod_streams": [], "epg_error": "kept"})
        assert m3u.load_vod_data() == (_VOD["cats"], _VOD["streams"])
        assert _read_cache("vod_data") == {"cats": [{"n": 1, "source_id": "a"}], "streams": []}
        assert mem == {"epg_error": "kept"}
        assert m3u.get_refresh_in_progress() == set()
        assert len(threads.threads) == 1 and threads.errors == []

    def test_refresh_keeps_the_movies_of_a_source_that_failed(
        self,
        web: testing.FakeWeb,
        threads: testing.ThreadRecorder,
    ):
        _configure(
            _serve_xtream(web, "down"),
            _serve_xtream(web, "a", get_vod_categories=[{"n": 1}], get_vod_streams=[]),
        )
        old: m3u.VodData = {
            "cats": [{"category_id": "c", "source_id": "down"}],
            "streams": [{"stream_id": 9, "source_id": "down"}, {"stream_id": 8, "source_id": "a"}],
        }
        _write_cache("vod_data", old, 0)
        m3u.load_vod_data()
        assert threads.errors == []
        assert _read_cache("vod_data") == {
            "cats": [{"n": 1, "source_id": "a"}, old["cats"][0]],
            "streams": [old["streams"][0]],
        }

    def test_refresh_with_every_source_down_keeps_the_movies(
        self,
        web: testing.FakeWeb,
        threads: testing.ThreadRecorder,
        caplog: pytest.LogCaptureFixture,
    ):
        _configure(_serve_xtream(web, "down"))
        _write_cache("vod_data", _VOD, 0)
        m3u.load_vod_data()
        assert threads.errors == []
        assert m3u.cached_vod_data() == (_VOD, 0)
        assert "VOD refresh fetched nothing; keeping cached movies" in caplog.messages

    def test_stale_cache_skips_refresh_already_running(self, threads: testing.ThreadRecorder):
        _write_cache("vod_data", _VOD, 0)
        m3u.get_refresh_in_progress().add("vod")
        m3u.load_vod_data()
        assert threads.threads == []

    def test_no_cache_fetches_and_saves(self, web: testing.FakeWeb):
        _serve_vod(web)
        assert m3u.load_vod_data() == ([{"n": 1, "source_id": "a"}], [])
        assert _read_cache("vod_data") == {"cats": [{"n": 1, "source_id": "a"}], "streams": []}

    def test_empty_fetch_is_not_cached(self):
        assert m3u.load_vod_data() == ([], [])
        assert not (cache.CACHE_DIR / "vod_data.json").exists()

    def test_cache_filled_while_waiting_for_lock(
        self,
        web: testing.FakeWeb,
        monkeypatch: pytest.MonkeyPatch,
    ):
        _serve_vod(web)
        lock = testing.ContendedLock(lambda: cache.save_file_cache("vod_data", _VOD))
        monkeypatch.setattr(m3u, "_fetch_locks", {**m3u._fetch_locks, "vod": lock})
        assert m3u.load_vod_data() == (_VOD["cats"], _VOD["streams"])
        assert lock.acquired == 1
        assert web.fetches == []


_SERIES: m3u.SeriesData = {"cats": [{"category_id": "c"}], "series": [{"series_id": 1}]}


def _serve_series(web: testing.FakeWeb) -> None:
    _configure(_serve_xtream(web, "a", get_series_categories=[], get_series=[{"n": 1}]))


class TestLoadSeriesData:
    def test_fresh_cache(self, threads: testing.ThreadRecorder):
        _write_cache("series_data", _SERIES, time.time())
        assert m3u.load_series_data() == (_SERIES["cats"], _SERIES["series"])
        assert threads.threads == []

    def test_stale_cache_refreshes(self, web: testing.FakeWeb, threads: testing.ThreadRecorder):
        _serve_series(web)
        _write_cache("series_data", _SERIES, 0)
        mem = cache.get_cache()
        mem.update({"series_categories": [], "series": [], "epg_error": "kept"})
        assert m3u.load_series_data() == (_SERIES["cats"], _SERIES["series"])
        assert _read_cache("series_data") == {"cats": [], "series": [{"n": 1, "source_id": "a"}]}
        assert mem == {"epg_error": "kept"}
        assert m3u.get_refresh_in_progress() == set()
        assert len(threads.threads) == 1 and threads.errors == []

    def test_refresh_keeps_the_series_of_a_source_that_failed(
        self,
        web: testing.FakeWeb,
        threads: testing.ThreadRecorder,
    ):
        _configure(
            _serve_xtream(web, "down"),
            _serve_xtream(web, "a", get_series_categories=[], get_series=[{"n": 1}]),
        )
        old: m3u.SeriesData = {
            "cats": [{"category_id": "c", "source_id": "down"}],
            "series": [{"series_id": 1, "source_id": "down"}],
        }
        _write_cache("series_data", old, 0)
        m3u.load_series_data()
        assert threads.errors == []
        assert _read_cache("series_data") == {
            "cats": old["cats"],
            "series": [{"n": 1, "source_id": "a"}, old["series"][0]],
        }

    def test_refresh_with_every_source_down_keeps_the_series(
        self,
        web: testing.FakeWeb,
        threads: testing.ThreadRecorder,
        caplog: pytest.LogCaptureFixture,
    ):
        _configure(_serve_xtream(web, "down"))
        _write_cache("series_data", _SERIES, 0)
        m3u.load_series_data()
        assert threads.errors == []
        assert m3u.cached_series_data() == (_SERIES, 0)
        assert "Series refresh fetched nothing; keeping cached series" in caplog.messages

    def test_stale_cache_skips_refresh_already_running(self, threads: testing.ThreadRecorder):
        _write_cache("series_data", _SERIES, 0)
        m3u.get_refresh_in_progress().add("series")
        m3u.load_series_data()
        assert threads.threads == []

    def test_no_cache_fetches_and_saves(self, web: testing.FakeWeb):
        _serve_series(web)
        assert m3u.load_series_data() == ([], [{"n": 1, "source_id": "a"}])
        assert _read_cache("series_data") == {"cats": [], "series": [{"n": 1, "source_id": "a"}]}

    def test_empty_fetch_is_not_cached(self):
        assert m3u.load_series_data() == ([], [])
        assert not (cache.CACHE_DIR / "series_data.json").exists()

    def test_cache_filled_while_waiting_for_lock(
        self,
        web: testing.FakeWeb,
        monkeypatch: pytest.MonkeyPatch,
    ):
        _serve_series(web)
        lock = testing.ContendedLock(lambda: cache.save_file_cache("series_data", _SERIES))
        monkeypatch.setattr(m3u, "_fetch_locks", {**m3u._fetch_locks, "series": lock})
        assert m3u.load_series_data() == (_SERIES["cats"], _SERIES["series"])
        assert lock.acquired == 1
        assert web.fetches == []


_SOURCES: list[cache.SourceConfig] = [
    {"id": "m", "name": "m", "type": "m3u", "url": "https://m"},
    {"id": "a", "name": "a", "type": "xtream", "url": "https://a.example/", "username": "ua"},
    {"id": "b", "name": "b", "type": "xtream", "url": "https://b.example", "username": "ub"},
]


class TestXtreamClientLookup:
    def test_client_by_source(self):
        _configure(*_SOURCES)
        client = m3u.get_xtream_client_by_source("b")
        assert client is not None and client.username == "ub"
        assert m3u.get_xtream_client_by_source("m") is None
        assert m3u.get_xtream_client_by_source("missing") is None


class TestFetchSeriesData:
    def test_tags_sources_skips_non_xtream_and_survives_failures(
        self,
        web: testing.FakeWeb,
        caplog: pytest.LogCaptureFixture,
    ):
        _configure(
            _serve_xtream(web, "broken"),
            {"id": "m", "name": "m", "type": "m3u", "url": "https://m"},
            _serve_xtream(
                web,
                "ok",
                get_series_categories=[{"category_id": "1"}],
                get_series=[{"series_id": 5, "category_id": 1}, {"series_id": 6}],
            ),
        )
        cats, series, failed = m3u._fetch_series_data()
        assert failed == {"broken"}
        assert cats == [{"category_id": "ok_1", "source_id": "ok"}]
        # A listing without a category is left without one.
        assert series == [
            {"series_id": "ok:5", "category_id": "ok_1", "source_id": "ok"},
            {"series_id": "ok:6", "source_id": "ok"},
        ]
        assert "https://m" not in web.urls
        assert "Failed to fetch series from source broken" in caplog.text


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
