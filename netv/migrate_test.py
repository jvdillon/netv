"""Tests for migrate.py."""

from __future__ import annotations

import contextlib
import json
import sqlite3

from cryptography.fernet import Fernet
from treekle import MutablePlainTree, json_loads

import pytest

from netv import cache, credentials, migrate, playlists


def _write_settings(raw: dict[str, object]) -> None:
    """Store a settings file as an earlier release left it."""
    cache.SERVER_SETTINGS_FILE.write_text(json.dumps(raw))


def _stored() -> dict[str, MutablePlainTree]:
    return json_loads(cache.SERVER_SETTINGS_FILE.read_text(), dict[str, MutablePlainTree])


def _stored_sources() -> list[dict[str, MutablePlainTree]]:
    sources = _stored()["sources"]
    assert isinstance(sources, list)
    return [s for s in sources if isinstance(s, dict)]


def _write_live_cache(epg_urls: list[object]) -> None:
    """Store live data as an earlier release cached it, guide URLs included."""
    data: dict[str, list[object]] = {"cats": [], "streams": [], "epg_urls": epg_urls}
    (cache.CACHE_DIR / "live_data.json").write_text(json.dumps({"data": data, "timestamp": 1}))


def _xtream(source_id: str, epg_url: str) -> cache.SourceConfig:
    return {
        "id": source_id,
        "name": source_id,
        "type": "xtream",
        "url": "https://x.example/",
        "username": "u",
        "password": "new",
        "epg_url": epg_url,
    }


def test_a_frozen_xtream_guide_url_is_cleared_with_no_live_cache():
    # Saved by an earlier release's detection, before the password changed.
    detected = "https://x.example/xmltv.php?username=u&password=old"
    override = "https://guide.example/y.xml"
    # The panel's own guide, but asked for more than detection asks: an override.
    narrowed = "https://x.example/xmltv.php?username=u&password=new&days=1"
    playlist = {"id": "m", "name": "m", "type": "m3u", "url": "https://m", "epg_url": detected}
    _write_settings(
        {
            "sources": [
                _xtream("x", detected),
                _xtream("y", override),
                _xtream("z", narrowed),
                playlist,
            ],
        },
    )
    assert not (cache.CACHE_DIR / "live_data.json").exists()
    for _ in range(2):  # Once is enough; again changes nothing.
        migrate.run()
        assert _stored()["sources"] == [
            _xtream("x", ""),
            _xtream("y", override),
            _xtream("z", narrowed),
            playlist,
        ]
    assert cache.get_sources()[0].epg_url == ""


def test_guide_urls_settle_in_a_settings_file_that_encrypts_them(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(credentials.KEY_ENV, Fernet.generate_key().decode())
    detected = "https://x.example/xmltv.php?username=u&password=old"
    override = "https://guide.example/y.xml"
    sources: list[cache.SourceConfig] = [
        _xtream("x", detected),
        _xtream("y", override),
        {"id": "m", "name": "m", "type": "m3u", "url": "https://m"},
    ]
    cache.save_server_settings({**cache.load_server_settings(), "sources": sources})
    _write_live_cache([["https://m/epg", 5, "m"]])
    assert credentials.is_encrypted(_stored_sources()[0]["epg_url"])
    for _ in range(2):  # Once is enough; again changes nothing.
        migrate.run()
        assert [s.epg_url for s in cache.get_sources()] == ["", override, "https://m/epg"]
    # What the migration wrote stays encrypted, as every secret field is.
    for source in _stored_sources():
        assert all(
            credentials.is_encrypted(source[field]) or source[field] == ""
            for field in ("url", "epg_url")
        )


def test_an_old_live_caches_playlist_guides_move_to_their_sources():
    sources = [
        {"id": "m", "name": "m", "type": "m3u", "url": "https://m"},
        {"id": "n", "name": "n", "type": "m3u", "url": "https://n", "epg_url": "https://n/own"},
        _xtream("x", ""),
    ]
    _write_settings({"sources": sources})
    cached = [
        ["https://m/epg", 5, "m"],
        ["https://n/epg", 5, "n"],
        ["https://x.example/xmltv.php?username=u&password=old", 5, "x"],
        ["malformed", 5],
        "plain",
    ]
    (cache.CACHE_DIR / "live_data.json").write_text(
        json.dumps({"data": {"cats": [], "streams": [], "epg_urls": cached}, "timestamp": 1}),
    )
    migrate.run()
    # A playlist's guide, found by fetching it, is kept with it; a saved one stays.
    assert [s.epg_url for s in cache.get_sources()] == ["https://m/epg", "https://n/own", ""]


def test_a_live_cache_without_guide_urls_moves_nothing():
    _write_settings({"sources": [{"id": "m", "name": "m", "type": "m3u", "url": "https://m"}]})
    (cache.CACHE_DIR / "live_data.json").write_text(json.dumps({"data": [], "timestamp": 1}))
    migrate.run()
    assert cache.get_sources()[0].epg_url == ""


def test_bars_hidden_in_the_player_are_cut_on_the_server():
    _write_settings({"bars_live": "hide", "bars_vod": "show"})
    for _ in range(2):  # Once is enough; again changes nothing.
        migrate.run()
        assert _stored() == {"bars_live": "cut", "bars_vod": "show"}
    settings = cache.load_server_settings()
    assert (settings["bars_live"], settings["bars_vod"]) == ("cut", "show")


def test_the_shared_favorites_order_moves_to_each_user_once():
    _write_settings({"vod_order": ["3", "1"], "series_order": ["9"], "future": 1})
    for username in ("alice", "bob"):
        settings = cache.load_user_settings(username)
        settings["favorites"]["movies"] = {"1": "A", "2": "B", "3": "C"}
        cache.save_user_settings(username, settings)
    migrate.run()
    migrate.run()
    for username in ("alice", "bob"):
        movies = cache.load_user_settings(username)["favorites"]["movies"]
        assert list(movies) == ["3", "1", "2"]
    assert _stored() == {"future": 1}


def _write_json(name: str, data: object) -> None:
    path = cache.CACHE_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _read_json(name: str) -> MutablePlainTree:
    return json_loads((cache.CACHE_DIR / name).read_text())


def _play_links() -> list[tuple[str, str, str, str]]:
    with contextlib.closing(sqlite3.connect(cache.CACHE_DIR / "epg.db")) as conn:
        rows = conn.execute("SELECT link, kind, stream_id, series_id FROM play_links ORDER BY link")
        return [(str(a), str(b), str(c), str(d)) for a, b, c, d in rows]


def _store_bare_ids() -> None:
    """Store what an earlier release kept: ids its providers gave, without their source."""
    _write_settings(
        {
            "sources": [
                _xtream("a", ""),
                {**_xtream("b", ""), "url": "https://b.example/"},
                {"id": "m", "name": "m", "type": "m3u", "url": "https://m"},
            ],
        },
    )
    # A partial refresh appends a failed source's kept listings, so b's comes first.
    _write_json(
        "vod_data.json",
        {
            "data": {
                "cats": [],
                "streams": [
                    {"stream_id": 7, "source_id": "b"},
                    {"stream_id": 7, "source_id": "a"},
                    {"stream_id": 8, "source_id": "a"},
                ],
            },
            "timestamp": 1,
        },
    )
    _write_json(
        "series_data.json",
        {"data": {"cats": [], "series": [{"series_id": 5, "source_id": "a"}]}, "timestamp": 1},
    )
    live = [
        {"stream_id": 3, "source_id": "b", "source_type": "xtream"},
        {"stream_id": "m:x", "source_id": "m"},
        {"stream_id": "m_1", "source_id": "m"},
    ]
    _write_json("live_data.json", {"data": {"cats": [], "streams": live}, "timestamp": 1})
    _write_json(
        "users/alice/settings.json",
        {"favorites": {"movies": {"7": {"name": "Seven"}, "9": {}}, "series": {"5": {}, "6": {}}}},
    )
    _write_json("users/alice/live_views.json", {"counts": {"b:3": 2, "m:m:x": 1, "m:m_1": 1}})
    _write_json("users/alice/handoff.json", {"id": "h", "stream_id": "3", "position": 1.0})
    channels = [
        {"stream_id": "3", "source_id": "b", "name": "B3"},
        {"stream_id": "3", "name": "Bare"},
        {"stream_id": "m:x", "source_id": "m"},
    ]
    _write_json("playlists.json", {"playlists": [{"id": "p", "name": "P", "channels": channels}]})
    _write_json("series_probe_cache.json", {"5": {"name": "Five"}, "6": {"name": "Six"}})
    with contextlib.closing(sqlite3.connect(cache.CACHE_DIR / "epg.db")) as conn, conn:
        conn.execute(
            "CREATE TABLE play_links (link TEXT PRIMARY KEY, kind TEXT NOT NULL,"
            " stream_id TEXT NOT NULL, series_id INTEGER NOT NULL)",
        )
        conn.executemany(
            "INSERT INTO play_links VALUES (?, ?, ?, ?)",
            [
                ("l1", "movie", "7", 0),
                ("l2", "series", "99", 5),
                ("l3", "live", "3", 0),
                ("l4", "live", "m:x", 0),
                ("l5", "live", "4", 0),
            ],
        )


def test_bare_ids_take_the_source_whose_listing_an_earlier_release_showed():
    _store_bare_ids()
    for _ in range(2):  # Once is enough; again changes nothing.
        migrate.run()
        vod = _read_json("vod_data.json")
        assert isinstance(vod, dict) and vod["timestamp"] == 1
        assert vod["data"] == {
            "cats": [],
            "streams": [
                {"stream_id": "b:7", "source_id": "b"},
                {"stream_id": "a:7", "source_id": "a"},
                {"stream_id": "a:8", "source_id": "a"},
            ],
        }
        assert _cached_ids("live_data.json", "streams", "stream_id") == ["b:3", "m:x", "m_1"]
        assert _cached_ids("series_data.json", "series", "series_id") == ["a:5"]
        favorites = cache.load_user_settings("alice")["favorites"]
        # The first listing in catalog order, as the bare lookup found it; a title the
        # catalog lacks played from the first Xtream source.
        assert favorites["movies"] == {"b:7": {"name": "Seven"}, "a:9": {}}
        assert list(favorites["series"]) == ["a:5", "a:6"]
        # A stream's id is its view key; playlist channels were counted twice-sourced.
        assert cache.load_live_view_counts("alice") == {"b:3": 2, "m:x": 1, "m:m_1": 1}
        assert _read_json("users/alice/handoff.json") == {
            "id": "h",
            "stream_id": "b:3",
            "position": 1.0,
        }
        [playlist] = playlists.load()
        channels = playlist.get("channels", [])
        assert [(c.get("stream_id"), c.get("source_id")) for c in channels] == [
            ("b:3", "b"),
            ("b:3", "b"),
            ("m:x", "m"),
        ]
        probes = _read_json("series_probe_cache.json")
        assert isinstance(probes, dict) and list(probes) == ["a:5", "a:6"]
        # A channel no catalog lists has no source that played it, so it stays.
        assert _play_links() == [
            ("l1", "movie", "b:7", ""),
            ("l2", "series", "99", "a:5"),
            ("l3", "live", "b:3", ""),
            ("l4", "live", "m:x", ""),
            ("l5", "live", "4", ""),
        ]


def test_a_playlists_ids_are_not_mistaken_for_a_providers():
    _write_settings(
        {
            "sources": [
                {"id": "m", "name": "m", "type": "m3u", "url": "https://m"},
                _xtream("x", ""),
            ],
        },
    )
    # An earlier release compared whole ids: "m:42" never matched a bare 42.
    live = [
        {"stream_id": "m:42", "source_id": "m"},
        {"stream_id": 42, "source_id": "x", "source_type": "xtream"},
    ]
    _write_json("live_data.json", {"data": {"cats": [], "streams": live}, "timestamp": 1})
    _write_json("users/alice/handoff.json", {"id": "h", "stream_id": "42"})
    migrate.run()
    assert _read_json("users/alice/handoff.json") == {"id": "h", "stream_id": "x:42"}
    # Once the catalog is migrated, its listings still resolve an old id the same way.
    assert migrate.LegacyIds.of("live").tagged("42") == "x:42"


def test_vod_and_series_categories_take_their_source():
    _write_settings({"sources": [_xtream("a", ""), _xtream("b", "")]})
    for name, key, id_field in (
        ("vod_data", "streams", "stream_id"),
        ("series_data", "series", "series_id"),
    ):
        _write_json(
            f"{name}.json",
            {
                "data": {
                    "cats": [
                        {"category_id": "1", "source_id": "a"},
                        {"category_id": "1", "source_id": "b"},
                    ],
                    key: [{id_field: 7, "category_id": "1", "source_id": "b"}],
                },
                "timestamp": 1,
            },
        )
    # A filter of a bare category matched that category of every source.
    _write_json("users/alice/settings.json", {"vod_filter": ["1", "a_2"], "series_filter": ["1"]})
    for _ in range(2):  # Once is enough; again changes nothing.
        migrate.run()
        for name, key in (("vod_data", "streams"), ("series_data", "series")):
            assert _cached_ids(f"{name}.json", "cats", "category_id") == ["a_1", "b_1"]
            assert _cached_ids(f"{name}.json", key, "category_id") == ["b_1"]
        settings = cache.load_user_settings("alice")
        assert settings["vod_filter"] == ["a_1", "b_1", "a_2"]
        assert settings["series_filter"] == ["a_1", "b_1"]


def test_malformed_stored_ids_are_left_as_they_are():
    _write_settings({"sources": [_xtream("a", "")]})
    _write_json("vod_data.json", {"data": {"streams": ["junk", {"stream_id": 1}]}, "timestamp": 1})
    _write_json("users/bob/settings.json", {"favorites": "junk"})
    _write_json("users/bob/live_views.json", {"counts": {"a:a:1": "junk", "a:2": 3}})
    _write_json("users/carol/live_views.json", {"counts": "junk"})
    _write_json("users/bob/handoff.json", {"id": "h"})
    _write_json("playlists.json", {"playlists": [{"id": "p", "name": "P", "channels": ["junk"]}]})
    # A guide database no player link was issued from yet.
    sqlite3.connect(cache.CACHE_DIR / "epg.db").close()
    # A file that does not parse is left for its owner to report, not fail the start.
    unreadable = cache.CACHE_DIR / "users" / "carol" / "handoff.json"
    unreadable.write_text("{not json")
    migrate.run()
    assert unreadable.read_text() == "{not json"
    with contextlib.closing(sqlite3.connect(cache.CACHE_DIR / "epg.db")) as conn:
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == []
    assert _cached_ids("vod_data.json", "streams", "stream_id") == [1]
    assert _read_json("users/bob/settings.json") == {"favorites": "junk"}
    # A count that is not a number is dropped; the others keep their keys.
    assert _read_json("users/bob/live_views.json") == {"counts": {"a:2": 3}}
    assert _read_json("users/carol/live_views.json") == {"counts": "junk"}
    assert _read_json("users/bob/handoff.json") == {"id": "h"}
    playlists_file = _read_json("playlists.json")
    assert isinstance(playlists_file, dict) and playlists_file["playlists"] == [
        {"id": "p", "name": "P", "channels": ["junk"]},
    ]


def test_ids_stay_bare_without_an_xtream_source_to_name():
    _write_settings({})
    _write_json("users/alice/settings.json", {"favorites": {"movies": {"7": {}}}})
    migrate.run()
    assert list(cache.load_user_settings("alice")["favorites"]["movies"]) == ["7"]
    assert not (cache.CACHE_DIR / "epg.db").exists()


def _cached_ids(name: str, key: str, id_field: str) -> list[MutablePlainTree]:
    data = _read_json(name)
    assert isinstance(data, dict)
    tree = data["data"]
    assert isinstance(tree, dict)
    records = tree[key]
    assert isinstance(records, list)
    return [r[id_field] for r in records if isinstance(r, dict)]


def test_a_malformed_favorites_order_keeps_the_users_order():
    _write_settings({"vod_order": "not a list"})
    settings = cache.load_user_settings("alice")
    settings["favorites"]["movies"] = {"1": "A", "2": "B"}
    cache.save_user_settings("alice", settings)
    migrate.run()
    assert list(cache.load_user_settings("alice")["favorites"]["movies"]) == ["1", "2"]
    assert _stored() == {}


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
