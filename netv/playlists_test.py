"""Tests for playlists.py - shared Live TV playlists."""

from __future__ import annotations

from pathlib import Path

import json

from treekle import MutablePlainTree

import pytest

from netv import cache, playlists
from netv.xtream import ProviderRecord


@pytest.fixture(autouse=True)
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    return tmp_path


STREAMS: list[ProviderRecord] = [
    {
        "stream_id": 1,
        "name": "US| ESPN HD",
        "source_id": "a",
        "epg_channel_id": "espn.us",
        "category_ids": ["10"],
    },
    {
        "stream_id": 2,
        "name": "US| FOX SPORTS 1 HD",
        "source_id": "a",
        "epg_channel_id": "",
        "category_ids": ["10"],
    },
    {
        "stream_id": 3,
        "name": "US| ABC 7 SAN FRANCISCO CA (KGO)",
        "source_id": "a",
        "epg_channel_id": "",
        "category_ids": ["20"],
    },
    {
        "stream_id": 4,
        "name": "UK| ESPN",
        "source_id": "a",
        "epg_channel_id": "",
        "category_ids": ["30"],
    },
    {
        "stream_id": 5,
        "name": "##### SPORTS #####",
        "source_id": "a",
        "epg_channel_id": "",
        "category_ids": ["10"],
    },
]
CATEGORY_NAMES = {"10": "US| SPORTS", "20": "US| ABC NETWORK", "30": "UK| SPORTS"}


def test_crud_and_order():
    first = playlists.create("Favorites")
    second = playlists.create("Kids")
    assert [p["name"] for p in playlists.load()] == ["Favorites", "Kids"]

    updated = playlists.update(
        first["id"],
        name="  YTTV  ",
        channels=[
            {"stream_id": 1, "name": "US| ESPN HD", "source_id": "a"},
            {"stream_id": "1", "name": "US| ESPN HD", "source_id": "a"},
            "garbage",
            {},
        ],
    )
    assert updated is not None
    assert updated["name"] == "YTTV"
    assert [c.get("stream_id") for c in updated.get("channels", [])] == ["1"]

    playlists.reorder([second["id"], first["id"]])
    assert [p["id"] for p in playlists.load()] == [second["id"], first["id"]]

    assert playlists.delete(second["id"])
    assert not playlists.delete(second["id"])
    assert playlists.update("missing", name="x") is None


def test_create_requires_name():
    with pytest.raises(ValueError):
        playlists.create("   ")


def test_resolve_survives_stream_id_changes():
    playlist: playlists.Playlist = {
        "id": "p",
        "name": "P",
        "channels": [
            {"stream_id": "999", "name": "US| ESPN HD", "source_id": "a", "epg_channel_id": ""},
            {"stream_id": "3", "name": "US| ABC 7 SAN FRANCISCO CA (KGO)", "source_id": "a"},
            {"stream_id": "888", "name": "Renamed", "source_id": "a", "epg_channel_id": "espn.us"},
            {"stream_id": "777", "name": "Gone", "source_id": "a", "epg_channel_id": ""},
        ],
    }
    resolved = playlists.resolve(playlist, STREAMS)
    # ESPN resolves by name, KGO by id; the EPG-id fallback duplicates ESPN and is dropped.
    assert [s["stream_id"] for s in resolved] == [1, 3]


def test_resolve_prefers_name_when_stream_id_was_reused():
    playlist: playlists.Playlist = {
        "id": "p",
        "name": "P",
        "channels": [{"stream_id": "2", "name": "US| ESPN HD", "source_id": "a"}],
    }
    assert [s["stream_id"] for s in playlists.resolve(playlist, STREAMS)] == [1]


def test_match_names_uses_aliases_and_category_prefix():
    matches = playlists.match_names(
        ["FS1", "KGO", "ESPN", "Nope Channel"],
        STREAMS,
        CATEGORY_NAMES,
        "US|",
    )
    best = {
        m["query"]: (m["candidates"][0]["stream_id"] if m["candidates"] else None) for m in matches
    }
    assert best == {"FS1": "2", "KGO": "3", "ESPN": "1", "Nope Channel": None}
    espn = next(m for m in matches if m["query"] == "ESPN")
    assert all(c["category"].startswith("US|") for c in espn["candidates"])


def test_search_skips_separators_and_filters():
    results = playlists.search(STREAMS, CATEGORY_NAMES, query="espn")
    assert [r["stream_id"] for r in results] == ["1", "4"]
    assert playlists.search(STREAMS, CATEGORY_NAMES, category_id="10") == [
        playlists.summarize(STREAMS[0], CATEGORY_NAMES),
        playlists.summarize(STREAMS[1], CATEGORY_NAMES),
    ]


def test_resolve_keeps_sources_apart():
    streams: list[ProviderRecord] = [
        {"stream_id": "a:7", "name": "CNN", "source_id": "a"},
        {"stream_id": "b:7", "name": "BBC", "source_id": "b"},
    ]
    playlist: playlists.Playlist = {
        "id": "p",
        "name": "P",
        "channels": [
            {"stream_id": "b:7", "name": "BBC", "source_id": "b"},
            {"stream_id": "a:7", "name": "CNN", "source_id": "a"},
        ],
    }
    assert [s["name"] for s in playlists.resolve(playlist, streams)] == ["BBC", "CNN"]


def test_resolve_entry_epg_overrides_stream():
    streams: list[ProviderRecord] = [
        {"stream_id": 1, "name": "Alpha", "source_id": "a", "epg_channel_id": ""},
        {"stream_id": 2, "name": "Beta", "source_id": "a", "epg_channel_id": "beta.guide"},
    ]
    playlist: playlists.Playlist = {
        "id": "p",
        "name": "P",
        "channels": [
            {"stream_id": "1", "name": "Alpha", "source_id": "a", "epg_channel_id": "alpha.guide"},
            {"stream_id": "2", "name": "Beta", "source_id": "a", "epg_channel_id": "old.beta"},
        ],
    }
    resolved = playlists.resolve(playlist, streams)
    assert [s["epg_channel_id"] for s in resolved] == ["alpha.guide", "old.beta"]
    assert streams[0]["epg_channel_id"] == ""


def test_assigned_guide_ids_keep_each_stream_s_first_assignment():
    playlists.create(
        "First",
        channels=[
            {"stream_id": "1", "source_id": "a", "name": "US| ESPN HD", "epg_channel_id": "other"},
            {"stream_id": "2", "source_id": "a", "name": "US| FOX SPORTS 1 HD"},
            {"stream_id": "3", "source_id": "a", "epg_channel_id": "kgo.first"},
            {"stream_id": "9", "source_id": "a", "epg_channel_id": "gone"},
        ],
    )
    playlists.create(
        "Second",
        channels=[
            {"stream_id": "3", "source_id": "a", "epg_channel_id": "kgo.second"},
            {"stream_id": "4", "source_id": "a", "epg_channel_id": "espn.uk"},
        ],
    )
    assert playlists.assigned_guide_ids(STREAMS) == {
        "1": "other",
        "3": "kgo.first",
        "4": "espn.uk",
    }


def test_assigned_guide_ids_without_playlists_are_none(cache_dir: Path):
    assert not (cache_dir / "playlists.json").exists()
    assert playlists.assigned_guide_ids(STREAMS) == {}


def test_assigned_guide_ids_are_reused_until_playlists_or_streams_change(
    monkeypatch: pytest.MonkeyPatch,
):
    channel: dict[str, MutablePlainTree] = {"stream_id": "2", "source_id": "a"}
    playlist = playlists.create("P", channels=[{**channel, "epg_channel_id": "fox"}])
    loads: list[int] = []
    load = playlists.load

    def counted() -> list[playlists.Playlist]:
        loads.append(1)
        return load()

    monkeypatch.setattr(playlists, "load", counted)
    assert playlists.assigned_guide_ids(STREAMS) == {"2": "fox"}
    assert playlists.assigned_guide_ids(STREAMS) == {"2": "fox"}
    assert len(loads) == 1
    playlists.update(playlist["id"], channels=[{**channel, "epg_channel_id": "fs1"}])
    assert playlists.assigned_guide_ids(STREAMS) == {"2": "fs1"}
    streams = [*STREAMS[:1], {**STREAMS[1], "stream_id": 9}]
    assert playlists.assigned_guide_ids(streams) == {}


@pytest.mark.parametrize(
    ("own", "entry", "expected"),
    [
        ("own", {"epg_channel_id": "entry"}, "entry"),
        ("own", {"stream_id": "1"}, "own"),
        ("own", None, "own"),
        ("", None, "assigned"),
    ],
)
def test_guide_id_prefers_the_entry_then_the_stream_then_its_first_assignment(
    own: str,
    entry: playlists.PlaylistChannel | None,
    expected: str,
):
    stream: ProviderRecord = {"stream_id": 1, "source_id": "a", "epg_channel_id": own}
    assert playlists.guide_id(stream, {"1": "assigned"}, entry) == expected
    assert playlists.guide_id({**stream, "stream_id": 2}, {"1": "assigned"}) == own


def test_resolve_prefers_epg_over_reused_id():
    streams: list[ProviderRecord] = [
        {"stream_id": 1, "name": "Other", "source_id": "a", "epg_channel_id": ""},
        {"stream_id": 2, "name": "ESPN East", "source_id": "a", "epg_channel_id": "espn.us"},
    ]
    entry: playlists.PlaylistChannel = {
        "stream_id": "1",
        "name": "ESPN",
        "source_id": "a",
        "epg_channel_id": "espn.us",
    }
    stream = playlists.resolve_channel(entry, streams)
    assert stream is not None and stream["stream_id"] == 2


def test_non_string_ids_and_names_are_accepted():
    assert playlists.is_playlist_id("pl:abc")
    assert not playlists.is_playlist_id(42)
    assert playlists.normalize(None) == []
    assert playlists.normalize(7) == ["7"]


def test_index_rebuilds_for_new_stream_list():
    entry: playlists.PlaylistChannel = {"stream_id": "1", "name": "A", "source_id": "s"}
    for name in ("A", "B"):
        stream = playlists.resolve_channel(
            entry,
            [{"stream_id": 1, "name": name, "source_id": "s"}],
        )
        assert stream is not None and stream["name"] == name


def test_load_tolerates_corrupt_or_foreign_files(cache_dir: Path):
    path = cache_dir / "playlists.json"
    path.write_text("{not json")
    assert playlists.load() == []
    path.write_text("[1, 2]")
    assert playlists.load() == []
    path.write_text('{"playlists": {"id": "x"}}')
    assert playlists.load() == []
    path.write_text(
        '{"playlists": [{"id": "x", "name": "X"}, {"name": "no id"}, {"id": "", "name": "E"}, 3]}',
    )
    assert playlists.load() == [{"id": "x", "name": "X"}]


def test_save_keeps_unknown_playlist_fields_and_drops_deleted(cache_dir: Path):
    path = cache_dir / "playlists.json"
    path.write_text(
        json.dumps(
            {
                "playlists": [
                    {"id": "a", "name": "A", "channels": [], "color": "red"},
                    {"id": "b", "name": "B", "channels": [], "color": "blue"},
                ],
            },
        ),
    )
    assert playlists.delete("a")
    playlists.update("b", name="Renamed")
    assert json.loads(path.read_text())["playlists"] == [
        {"id": "b", "name": "Renamed", "channels": [], "color": "blue"},
    ]


def test_save_keeps_unknown_top_level_keys(cache_dir: Path):
    path = cache_dir / "playlists.json"
    path.write_text('{"playlists": [], "version": 2}')
    playlists.create("News")
    saved = json.loads(path.read_text())
    assert saved["version"] == 2
    assert [p["name"] for p in saved["playlists"]] == ["News"]


def test_get_by_id():
    created = playlists.create("News", channels=[{"stream_id": 1, "name": "CNN"}])
    assert playlists.get(created["id"]) == created
    assert created.get("channels") == [
        {"stream_id": "1", "name": "CNN", "source_id": "", "epg_channel_id": ""},
    ]
    assert playlists.get("missing") is None


def test_create_enforces_playlist_limit():
    playlists.create("One", max_playlists=1)
    with pytest.raises(ValueError, match="At most 1 playlists"):
        playlists.create("Two", max_playlists=1)
    assert [p["name"] for p in playlists.load()] == ["One"]


def test_clean_channels_validation():
    with pytest.raises(ValueError, match="must be a list"):
        playlists.create("Bad", channels="nope")
    with pytest.raises(ValueError, match="at most 2 channels"):
        playlists._clean_channels([{"name": "a"}, {"name": "b"}, {"name": "c"}], max_channels=2)
    cleaned = playlists._clean_channels(
        [{"name": "Name Only", "source_id": "s"}, {"name": "Name Only", "source_id": "s"}],
    )
    assert cleaned == [
        {"stream_id": "", "name": "Name Only", "source_id": "s", "epg_channel_id": ""},
    ]


def test_search_respects_limit_and_category_prefix():
    assert [r["stream_id"] for r in playlists.search(STREAMS, CATEGORY_NAMES, limit=2)] == [
        "1",
        "2",
    ]
    uk = playlists.search(STREAMS, CATEGORY_NAMES, category_prefix="uk|")
    assert [r["stream_id"] for r in uk] == ["4"]


def test_match_names_dedupes_names_and_caps_candidates():
    streams: list[ProviderRecord] = [
        {"stream_id": 1, "name": "ESPN", "source_id": "a"},
        {"stream_id": 2, "name": "ESPN", "source_id": "b"},
        {"stream_id": 3, "name": "ESPN NEWS", "source_id": "a"},
        {"stream_id": 4, "name": "ESPN 2", "source_id": "a"},
    ]
    [result] = playlists.match_names(["  ", "ESPN"], streams, {}, candidates_per_line=2)
    assert result["query"] == "ESPN"
    # Exact name scores 150; "ESPN NEWS" gets the prefix bonus: 100 - 3 + 20.
    assert [(c["stream_id"], c["score"]) for c in result["candidates"]] == [
        ("1", 150.0),
        ("3", 117.0),
    ]


def test_score_edge_cases():
    assert playlists._score([], ["ESPN"]) == 0.0
    assert playlists._score(["ESPN"], []) == 0.0
    assert playlists._score(["CNN"], ["ESPN"]) == 0.0
    assert playlists._score(["ESPN"], ["ESPN", "NEWS"]) == 117.0
    assert playlists._score(["NEWS"], ["ESPN", "NEWS"]) == 97.0


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
