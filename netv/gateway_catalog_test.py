"""Tests for the native-player gateway catalog."""

from __future__ import annotations

from pathlib import Path
from urllib import error

import hashlib
import json

import pytest

from netv import cache, playlists, testing, util
from netv.cache import SourceConfig
from netv.gateway_catalog import CatalogSnapshot, GatewayCatalog, StreamIdRegistry, _safe_int
from netv.xtream import ProviderRecord


PROVIDER = "https://provider.example"
API = f"{PROVIDER}/player_api.php?username=remote-user&password=remote-password"
CATEGORIES_URL = f"{API}&action=get_live_categories"
STREAMS_URL = f"{API}&action=get_live_streams"
PLAYLIST_URL = "https://provider.example/list.m3u"


def _xtream(source_id: str = "source-a") -> SourceConfig:
    return {
        "id": source_id,
        "name": "Provider",
        "type": "xtream",
        "url": PROVIDER,
        "username": "remote-user",
        "password": "remote-password",
        "epg_enabled": False,
    }


def _other(source_type: str, source_id: str) -> SourceConfig:
    return {"id": source_id, "name": "Provider", "type": source_type, "url": PLAYLIST_URL}


def _configure(*sources: SourceConfig) -> None:
    cache.save_server_settings({**cache.load_server_settings(), "sources": list(sources)})


def _catalog(
    tmp_path: Path,
    *,
    ttl_seconds: int = 2 * 3600,
    failed_load_retry_seconds: int = 60,
) -> GatewayCatalog:
    return GatewayCatalog(
        registry=StreamIdRegistry(tmp_path / "ids.json"),
        ttl_seconds=ttl_seconds,
        failed_load_retry_seconds=failed_load_retry_seconds,
    )


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    categories: list[ProviderRecord],
    streams: list[ProviderRecord],
) -> testing.FakeWeb:
    """Configure one Xtream source whose provider answers with these listings."""
    _configure(_xtream())
    web = testing.FakeWeb(
        {
            CATEGORIES_URL: lambda: testing.FakeResponse(json.dumps(categories).encode()),
            STREAMS_URL: lambda: testing.FakeResponse(json.dumps(streams).encode()),
        },
    )
    testing.install_web(monkeypatch, web, util)
    return web


def _loads(web: testing.FakeWeb) -> int:
    """Number of times the catalog asked the provider for its categories."""
    return web.urls.count(CATEGORIES_URL)


def test_stream_id_registry_is_stable(tmp_path: Path):
    path = tmp_path / "stream_ids.json"
    first = StreamIdRegistry(path)
    assigned = first.get_or_create_many(["source-a:live:7", "source-b:live:7"])

    second = StreamIdRegistry(path)
    assert second.get_or_create_many(["source-b:live:7", "source-a:live:7"]) == assigned
    assert assigned["source-a:live:7"] != assigned["source-b:live:7"]


def test_stream_id_registry_persists_sorted_ids_and_continues_numbering(tmp_path: Path):
    path = tmp_path / "stream_ids.json"
    path.write_text(json.dumps({"ids": {"z": 4, "a": 2}}))

    assigned = StreamIdRegistry(path).get_or_create_many(["new", "a"])

    assert assigned == {"new": 5, "a": 2}
    assert json.loads(path.read_text()) == {"ids": {"a": 2, "new": 5, "z": 4}}
    assert list(json.loads(path.read_text())["ids"]) == ["a", "new", "z"]


def test_stream_id_registry_defaults_to_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    registry = StreamIdRegistry()

    assert registry.path == tmp_path / "gateway_stream_ids.json"
    assert registry.get_or_create_many(["k"]) == {"k": 1}
    assert json.loads((tmp_path / "gateway_stream_ids.json").read_text()) == {"ids": {"k": 1}}


def test_stream_id_registry_skips_save_when_unchanged(tmp_path: Path):
    path = tmp_path / "ids.json"
    registry = StreamIdRegistry(path)
    registry.get_or_create_many(["k"])
    path.write_text('{"ids":{"k":1}}')  # A save would rewrite it indented.

    assert registry.get_or_create_many(["k"]) == {"k": 1}
    assert path.read_text() == '{"ids":{"k":1}}'


def test_stream_id_registry_loads_file_only_once(tmp_path: Path):
    path = tmp_path / "ids.json"
    registry = StreamIdRegistry(path)
    registry.get_or_create_many(["k"])
    path.write_text("not json")

    assert registry.get_or_create_many(["k", "m"]) == {"k": 1, "m": 2}


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        "{",
        json.dumps({"ids": []}),
        json.dumps({"ids": {"a": True}}),
        json.dumps({"ids": {"a": 0}}),
        json.dumps({"ids": {"a": "1"}}),
        json.dumps({"ids": {"a": 1, "b": 1}}),
    ],
)
def test_stream_id_registry_rejects_invalid_existing_file(tmp_path: Path, content: str):
    path = tmp_path / "stream_ids.json"
    path.write_text(content)

    with pytest.raises(RuntimeError, match="Invalid gateway stream ID registry"):
        StreamIdRegistry(path).get_or_create_many(["source-a:live:7"])

    assert path.read_text() == content


def test_stream_id_registry_rejects_unreadable_file(tmp_path: Path):
    path = tmp_path / "stream_ids.json"
    path.mkdir()

    with pytest.raises(RuntimeError, match="Invalid gateway stream ID registry"):
        StreamIdRegistry(path).get_or_create_many(["k"])


def test_catalog_uses_default_registry():
    catalog = GatewayCatalog()

    assert isinstance(catalog._registry, StreamIdRegistry)


def test_catalog_removes_upstream_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _serve(
        monkeypatch,
        [{"category_id": "9", "category_name": "News", "parent_id": 0}],
        [{"stream_id": 7, "name": "News", "category_ids": ["9"]}],
    )
    snapshot = _catalog(tmp_path, ttl_seconds=60).get()

    encoded = json.dumps(snapshot.streams[0].public)
    assert snapshot.categories[0]["category_id"].isdigit()
    assert snapshot.streams[0].public["category_id"] == snapshot.categories[0]["category_id"]
    assert "remote-user" not in encoded
    assert "remote-password" not in encoded
    assert "provider.example" not in encoded


def test_catalog_maps_full_public_stream_and_access_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    web = _serve(
        monkeypatch,
        [{"category_id": "news", "category_name": "News"}, {"category_id": "kids"}],
        [
            # Entries without an id come first: they are skipped, not where listing stops.
            {"stream_id": None, "name": "No id", "category_ids": ["news"]},
            {"stream_id": "", "name": "Empty id", "category_ids": ["news"]},
            {
                "stream_id": 7,
                "num": 3,
                "name": "News HD",
                "stream_icon": "http://icon",
                "epg_channel_id": "news.hd",
                "added": 1_700_000_000,
                "category_ids": ["news", None, "", "extra"],
                "custom_sid": "sid",
                "tv_archive": "1",
                "tv_archive_duration": "bad",
            },
        ],
    )

    snapshot = _catalog(tmp_path).get()

    # Native apps keep these ids, so the keys naming them are a stored contract.
    assert set(json.loads((tmp_path / "ids.json").read_text())["ids"]) == {
        "source-a:category:source-a_news",
        "source-a:category:source-a_kids",
        "source-a:category:source-a_extra",
        "source-a:live:7",
    }

    # The account API tells live sessions whether the panel serves TS.
    assert web.urls == [CATEGORIES_URL, STREAMS_URL, API]
    # The guide URL the provider advertises is not saved into the settings.
    assert "epg_url" not in cache.load_server_settings()["sources"][0]
    by_name = {category["category_name"]: category for category in snapshot.categories}
    assert set(by_name) == {"News", "Uncategorized"}
    assert by_name["News"]["parent_id"] == 0
    news_id = by_name["News"]["category_id"]
    kids_id = by_name["Uncategorized"]["category_id"]
    assert snapshot.category_access_ids[news_id] == "source-a_news"
    assert snapshot.category_access_ids[kids_id] == "source-a_kids"
    assert set(snapshot.category_access_ids.values()) == {
        "source-a_news",
        "source-a_kids",
        "source-a_extra",
    }
    assert len(snapshot.streams) == 1
    stream = snapshot.streams[0]
    extra_id = next(k for k, v in snapshot.category_access_ids.items() if v == "source-a_extra")
    assert stream.source_id == "source-a"
    assert stream.source_type == "xtream"
    assert stream.stream_id == "source-a:7"
    assert stream.direct_url == ""
    assert stream.access_group_ids == ("source-a_news", "source-a_extra")
    assert stream.public == {
        "num": 3,
        "name": "News HD",
        "stream_type": "live",
        "stream_id": stream.local_id,
        "stream_icon": "http://icon",
        "epg_channel_id": "news.hd",
        "added": "1700000000",
        "category_id": news_id,
        "category_ids": [news_id, extra_id],
        "custom_sid": "sid",
        "tv_archive": 1,
        "tv_archive_duration": 0,
    }
    assert snapshot.streams_by_id == {stream.local_id: stream}


def test_catalog_uses_the_guide_ids_playlists_assign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _serve(
        monkeypatch,
        [],
        [
            {"stream_id": 7, "name": "News"},
            {"stream_id": 8, "name": "Sports", "epg_channel_id": "sports.own"},
        ],
    )
    playlists.create(
        "Picks",
        channels=[
            {"stream_id": "source-a:7", "source_id": "source-a", "epg_channel_id": "news.assigned"},
            {
                "stream_id": "source-a:8",
                "source_id": "source-a",
                "epg_channel_id": "sports.assigned",
            },
        ],
    )

    snapshot = _catalog(tmp_path).get()

    # The XMLTV, the playlist and the stream list all name a channel as the web app does.
    assert [s.public["epg_channel_id"] for s in snapshot.streams] == [
        "news.assigned",
        "sports.own",
    ]


def test_catalog_falls_back_to_primary_category_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # The provider lists no usable category_ids, so only category_id is left.
    _serve(
        monkeypatch,
        [{"category_id": "news", "category_name": "News"}],
        [
            {"stream_id": 1, "category_id": "source-a_news", "category_ids": [0]},
            {"stream_id": 2, "category_id": "missing", "category_ids": [0]},
        ],
    )

    snapshot = _catalog(tmp_path).get()

    names = {c["category_id"]: c["category_name"] for c in snapshot.categories}
    first, second = snapshot.streams
    assert names[first.public["category_id"]] == "News"
    assert first.public["category_ids"] == [first.public["category_id"]]
    assert first.access_group_ids == ("source-a_news",)
    assert first.public["name"] == "Unknown"
    assert first.public["num"] == first.local_id
    assert names[second.public["category_id"]] == "Uncategorized"
    assert second.access_group_ids == ()
    assert second.public["category_id"] not in snapshot.category_access_ids


def test_catalog_assigns_uncategorized_streams_numeric_category(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _serve(
        monkeypatch,
        [],
        [
            {"stream_id": 7, "name": "Uncategorized", "category_ids": []},
            # A provider listing one channel twice still gets an id per listing.
            {"stream_id": 8, "name": "Twice", "category_ids": []},
            {"stream_id": 8, "name": "Twice", "category_ids": []},
            {"stream_id": 8, "name": "Twice", "category_ids": []},
        ],
    )
    snapshot = _catalog(tmp_path, ttl_seconds=60).get()

    [category] = snapshot.categories
    category_id = category["category_id"]
    assert category == {
        "category_id": category_id,
        "category_name": "Uncategorized",
        "parent_id": 0,
    }
    assert category_id.isdigit()
    assert [(s.public["category_id"], s.access_group_ids) for s in snapshot.streams] == [
        (category_id, ()),
    ] * 4
    assert snapshot.streams[0].public["category_ids"] == [category_id]
    assert set(json.loads((tmp_path / "ids.json").read_text())["ids"]) == {
        "source-a:category:source-a_gateway_uncategorized",
        "source-a:live:7",
        "source-a:live:8",
        "source-a:live:8:duplicate:2",
        "source-a:live:8:duplicate:3",
    }


def test_a_failing_source_leaves_the_others_listed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _configure(_xtream("down"), _other("m3u", "up"))
    playlist = b"#EXTINF:-1,News\nhttps://streams.example/news\n"
    testing.install_web(
        monkeypatch,
        testing.FakeWeb({PLAYLIST_URL: testing.FakeResponse(playlist)}),
        util,
    )
    assert [s.public["name"] for s in _catalog(tmp_path).get().streams] == ["News"]


def test_catalog_skips_unsupported_source_types(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _configure(_other("vod", "v"), _other("epg", "e"), _other("m3u", "m"))
    web = testing.FakeWeb({PLAYLIST_URL: testing.FakeResponse(b"#EXTM3U\n")})
    testing.install_web(monkeypatch, web, util)

    snapshot = _catalog(tmp_path).get()

    assert web.urls == [PLAYLIST_URL]
    assert snapshot == CatalogSnapshot(
        categories=[],
        category_access_ids={},
        streams=[],
        streams_by_id={},
    )


def test_an_m3u_channel_keeps_its_id_when_the_playlist_reorders_or_rotates_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _configure(_other("m3u", "source-a"))
    web = testing.FakeWeb()
    testing.install_web(monkeypatch, web, util)
    catalog = _catalog(tmp_path, ttl_seconds=60)

    def ids(playlist: str) -> dict[str, int]:
        web.routes[PLAYLIST_URL] = testing.FakeResponse(playlist.encode())
        return {s.public["name"]: s.local_id for s in catalog.get(force=True).streams}

    first = ids(
        "#EXTINF:-1,News\nhttps://streams.example/news?token=first\n"
        "#EXTINF:-1,Sports\nhttps://streams.example/sports?token=first\n",
    )
    rotated = ids(
        "#EXTINF:-1,Weather\nhttps://streams.example/weather?token=rotated\n"
        "#EXTINF:-1,Sports\nhttps://streams.example/sports?token=rotated\n"
        "#EXTINF:-1,News\nhttps://streams.example/news?token=rotated\n",
    )

    assert {name: rotated[name] for name in first} == first
    assert rotated["Weather"] not in first.values()


def test_registry_key_formats():
    assert GatewayCatalog._stream_registry_key("s", "xtream", {"stream_id": 9}) == "s:live:9"
    # Native apps keep these ids: a source-tagged id keys as the provider's own did.
    assert GatewayCatalog._stream_registry_key("s", "xtream", {"stream_id": "s:9"}) == "s:live:9"
    # An M3U entry with no guide id, name or URL falls back to its stream id.
    digest = hashlib.sha256(b"s_3").hexdigest()
    assert GatewayCatalog._stream_registry_key("s", "m3u", {"stream_id": "s_3"}) == (
        f"s:live-url:{digest}"
    )


def test_catalog_assigns_distinct_ids_to_colliding_m3u_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _configure(_other("m3u", "source-a"))
    playlist = (
        "#EXTM3U\n"
        "#EXTINF:-1,News\nhttps://streams.example/play?id=1\n"
        "#EXTINF:-1,News\nhttps://streams.example/play?id=2\n"
    )
    testing.install_web(
        monkeypatch,
        testing.FakeWeb({PLAYLIST_URL: testing.FakeResponse(playlist.encode())}),
        util,
    )

    snapshot = _catalog(tmp_path, ttl_seconds=60).get()

    assert len(snapshot.streams) == 2
    assert len(snapshot.streams_by_id) == 2
    assert snapshot.streams[0].local_id != snapshot.streams[1].local_id
    assert snapshot.streams[1].direct_url == "https://streams.example/play?id=2"


def test_map_stream_without_any_category(tmp_path: Path):
    stream = _catalog(tmp_path)._map_stream("s", "xtream", {"stream_id": 4}, 1, {}, "u", "")

    assert stream.public["category_id"] == ""
    assert stream.public["category_ids"] == []
    assert stream.access_group_ids == ()


def test_catalog_get_returns_cached_snapshot_within_ttl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    web = _serve(monkeypatch, [], [{"stream_id": 1}])
    catalog = _catalog(tmp_path, ttl_seconds=60)

    first = catalog.get()

    assert catalog.get() is first
    assert _loads(web) == 1
    assert catalog.get(force=True) is not first
    assert _loads(web) == 2


def test_a_source_edit_reloads_the_catalog_at_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    web = _serve(monkeypatch, [], [{"stream_id": 1}])
    catalog = _catalog(tmp_path, ttl_seconds=3600)
    assert len(catalog.get().streams) == 1
    # Who may see a source is checked per request; it needs no reload.
    _configure({**_xtream(), "users": ["someone"]})
    assert _loads(web) == 1 and len(catalog.get().streams) == 1
    # A deleted source stops being listed and relayed now, not when the hour is up.
    _configure()
    assert catalog.get().streams == []
    _configure(_xtream())
    assert len(catalog.get().streams) == 1
    assert _loads(web) == 2


def test_catalog_get_reloads_after_ttl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    web = _serve(monkeypatch, [], [{"stream_id": 1}])
    catalog = _catalog(tmp_path, ttl_seconds=0)

    catalog.get()
    catalog.get()

    assert _loads(web) == 2


def test_catalog_get_rechecks_cache_after_acquiring_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    web = _serve(monkeypatch, [], [])
    catalog = _catalog(tmp_path, ttl_seconds=60)
    loaded_by_other_thread: list[CatalogSnapshot] = []
    lock = testing.ContendedLock(lambda: loaded_by_other_thread.append(catalog.get(force=True)))
    monkeypatch.setattr(catalog, "_lock", lock)

    assert [catalog.get()] == loaded_by_other_thread
    assert _loads(web) == 1


def test_catalog_retains_previous_snapshot_when_refresh_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    web = _serve(
        monkeypatch,
        [{"category_id": "9", "category_name": "News", "parent_id": 0}],
        [{"stream_id": 7, "name": "News", "category_ids": ["9"]}],
    )
    catalog = _catalog(tmp_path, ttl_seconds=60)
    original = catalog.get()
    web.routes[CATEGORIES_URL] = error.URLError("temporary failure")

    refreshed = catalog.get(force=True)

    assert refreshed is original
    assert len(refreshed.streams) == 1
    assert "Gateway failed to load source Provider (URLError)" in caplog.text
    assert "retaining the previous snapshot" in caplog.text
    assert catalog.get() is original
    assert _loads(web) == 2


def test_catalog_failed_initial_load_retries_after_short_delay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    web = _serve(monkeypatch, [{"category_name": "No id"}], [])
    catalog = _catalog(tmp_path, ttl_seconds=60, failed_load_retry_seconds=30)

    empty = catalog.get()

    assert "Gateway failed to load source Provider (KeyError)" in caplog.text
    assert empty.streams == []
    assert catalog.get() is empty
    assert _loads(web) == 1

    catalog = _catalog(tmp_path, ttl_seconds=60, failed_load_retry_seconds=0)
    catalog.get()
    catalog.get()
    assert _loads(web) == 3


@pytest.mark.parametrize(("value", "expected"), [("5", 5), (3.9, 3), (None, 0), ("x", 0)])
def test_safe_int(value: object, expected: int):
    assert _safe_int(value) == expected


def test_safe_int_custom_default():
    assert _safe_int("x", default=-1) == -1


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
