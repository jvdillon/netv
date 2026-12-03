"""One-time startup migrations of stored data.

The one place for data an earlier release stored that this one stores otherwise.
Both servers (the web app and the gateway) call ``run`` at startup, after
``cache.initialize``. Each migration is idempotent: once applied, it finds
nothing more to change, so running it on every start is safe.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal
from urllib import parse

import contextlib
import functools
import pathlib
import sqlite3

from treekle import MutablePlainTree

from netv import cache
from netv.util import update_json_object
from netv.xtream import (
    XtreamClient,
    split_id,
    tag_categories,
    tagged_category_id,
    tagged_id,
    text_field,
)


Kind = Literal["live", "movies", "series"]
_Change = Callable[[dict[str, MutablePlainTree]], None]

# Each kind's cached catalog: file, list of records, and their id field.
_CATALOGS: Final[dict[Kind, tuple[str, str, str]]] = {
    "live": ("live_data", "streams", "stream_id"),
    "movies": ("vod_data", "streams", "stream_id"),
    "series": ("series_data", "series", "series_id"),
}


def run() -> None:
    """Apply every migration, each under the server settings' write lock."""
    # Keys this release no longer has are edited in the raw file; sources go
    # through the typed settings, which decrypt and encrypt their secret fields.
    # One after the other: the file lock is not reentrant.
    update_json_object(cache.SERVER_SETTINGS_FILE, _move_favorite_orders_to_users)
    update_json_object(cache.SERVER_SETTINGS_FILE, _cut_hidden_bars)
    _settle_guide_urls()
    _tag_ids()


@dataclass(kw_only=True, slots=True, frozen=True)
class LegacyIds:
    """Tags ids an earlier release stored without their source, as it resolved them.

    It found a title by its bare id: the first listing in the cached catalog's order,
    else, for a movie or series, the first Xtream source. That source tags the id
    now, so a migrated favorite or link names what the user was shown.
    """

    sources: dict[str, str]  # Provider id -> source of its first cached listing.
    fallback: str  # Source an unlisted id played from; "" for a channel, which none did.

    @classmethod
    def of(cls, kind: Kind) -> LegacyIds:
        """The resolution an earlier release made for ``kind``'s ids.

        Args:
            kind: Whose catalog the ids name: channels, movies or series.

        Returns:
            ids: Each cached listing's source by provider id, and the fallback.
        """
        name, key, id_field = _CATALOGS[kind]
        cached = cache.load_file_cache(name)
        tree = cached[0] if cached is not None else None
        records = tree.get(key) if isinstance(tree, dict) else None
        xtream = [s.id for s in cache.get_sources() if s.type == "xtream"]
        sources: dict[str, str] = {}
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, dict):
                continue
            # An earlier release compared whole ids: a provider's bare id, which a
            # migrated cache keeps tagged, matched; a playlist's ("m:42") never did.
            source_id, upstream = split_id(text_field(record, id_field))
            if not source_id or text_field(record, "source_id") in xtream:
                sources.setdefault(upstream, text_field(record, "source_id"))
        fallback = xtream[0] if xtream and kind != "live" else ""
        return cls(sources=sources, fallback=fallback)

    def tagged(self, item_id: str) -> str:
        """``item_id`` tagged; one already tagged, or no source served, is kept."""
        if ":" in item_id:
            return item_id
        source = self.sources.get(item_id, self.fallback)
        return tagged_id(source, item_id) if source else item_id


def _tag_ids() -> None:
    """Qualify every id an earlier release stored with the source that listed it."""
    movies, series, live = LegacyIds.of("movies"), LegacyIds.of("series"), LegacyIds.of("live")
    xtream = [s.id for s in cache.get_sources() if s.type == "xtream"]
    for name, key, id_field in _CATALOGS.values():
        _update(
            cache.CACHE_DIR / f"{name}.json",
            functools.partial(_tag_catalog, key=key, id_field=id_field, xtream=set(xtream)),
        )
    for path in cache.USERS_DIR.glob("*/settings.json"):
        _update(
            path,
            functools.partial(_tag_user_settings, movies=movies, series=series, xtream=xtream),
        )
    for path in cache.USERS_DIR.glob("*/live_views.json"):
        _update(path, _collapse_view_keys)
    for path in cache.USERS_DIR.glob("*/handoff.json"):
        _update(path, functools.partial(_tag_handoff, live=live))
    _update(
        cache.CACHE_DIR / "playlists.json",
        functools.partial(_tag_playlists, live=live, xtream=set(xtream)),
    )
    _update(cache.CACHE_DIR / "series_probe_cache.json", functools.partial(_retag, ids=series))
    _tag_play_links(movies=movies, series=series, live=live)


def _update(path: pathlib.Path, change: _Change) -> None:
    """Apply ``change`` to the JSON object at ``path``, if there is one."""
    if path.exists():
        update_json_object(path, change, unreadable_as_empty=True)


def _tag_catalog(
    stored: dict[str, MutablePlainTree],
    *,
    key: str,
    id_field: str,
    xtream: set[str],
) -> None:
    """Tag the ids of a cached catalog's Xtream listings; its write time is kept."""
    data = stored.get("data")
    if not isinstance(data, dict):
        return
    for records_key in ("cats", key):
        records = data.get(records_key)
        for record in records if isinstance(records, list) else []:
            if (
                isinstance(record, dict)
                and (source_id := text_field(record, "source_id")) in xtream
            ):
                tag_categories(record, source_id)
                if records_key == key:
                    record[id_field] = tagged_id(source_id, text_field(record, id_field))


def _tag_user_settings(
    stored: dict[str, MutablePlainTree],
    *,
    movies: LegacyIds,
    series: LegacyIds,
    xtream: list[str],
) -> None:
    """Tag a user's favorites, and the movie and series categories they filter to."""
    favorites = stored.get("favorites")
    for kind, ids in (("movies", movies), ("series", series)):
        entries = favorites.get(kind) if isinstance(favorites, dict) else None
        if isinstance(favorites, dict) and isinstance(entries, dict):
            favorites[kind] = {ids.tagged(item_id): entry for item_id, entry in entries.items()}
    # A bare category id named that category of every source.
    for setting in ("vod_filter", "series_filter"):
        chosen = stored.get(setting)
        if isinstance(chosen, list):
            tagged = (
                [str(c)]
                if any(str(c).startswith(f"{s}_") for s in xtream)
                else [tagged_category_id(s, c) for s in xtream] or [str(c)]
                for c in chosen
            )
            stored[setting] = list(dict.fromkeys(c for group in tagged for c in group))


# Views were counted as ``<source>:<stream id>``; a playlist's ids already named their
# source, so their keys named it twice.
def _collapse_view_keys(stored: dict[str, MutablePlainTree]) -> None:
    """Key each view count by its stream's id."""
    counts = stored.get("counts")
    if not isinstance(counts, dict):
        return
    collapsed: dict[str, MutablePlainTree] = {}
    for key, count in counts.items():
        source, _, rest = key.partition(":")
        stream_id = rest if rest.startswith(f"{source}:") else key
        earlier = collapsed.get(stream_id, 0)
        if isinstance(earlier, int) and isinstance(count, int):
            collapsed[stream_id] = earlier + count
    stored["counts"] = collapsed


def _tag_handoff(stored: dict[str, MutablePlainTree], *, live: LegacyIds) -> None:
    if isinstance(stream_id := stored.get("stream_id"), str):
        stored["stream_id"] = live.tagged(stream_id)


def _tag_playlists(
    stored: dict[str, MutablePlainTree],
    *,
    live: LegacyIds,
    xtream: set[str],
) -> None:
    """Tag each channel a playlist saved: by the source it names, else as resolved."""
    saved = stored.get("playlists")
    for playlist in saved if isinstance(saved, list) else []:
        channels = playlist.get("channels") if isinstance(playlist, dict) else None
        for entry in channels if isinstance(channels, list) else []:
            if not isinstance(entry, dict):
                continue
            stream_id, source_id = text_field(entry, "stream_id"), text_field(entry, "source_id")
            if source_id in xtream:
                entry["stream_id"] = tagged_id(source_id, stream_id)
            elif not source_id and stream_id:
                entry["stream_id"] = live.tagged(stream_id)
                entry["source_id"] = split_id(text_field(entry, "stream_id"))[0]


def _retag(stored: dict[str, MutablePlainTree], *, ids: LegacyIds) -> None:
    """Re-key ``stored`` by tagged ids, keeping its order."""
    tagged = {ids.tagged(key): value for key, value in stored.items()}
    stored.clear()
    stored.update(tagged)


def _tag_play_links(*, movies: LegacyIds, series: LegacyIds, live: LegacyIds) -> None:
    """Tag what each issued player link plays; the link itself stays valid."""
    path = cache.CACHE_DIR / "epg.db"
    if not path.exists():
        return
    by_kind = {"live": live, "movie": movies}
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'play_links'").fetchone() is None:
            return
        rows = conn.execute("SELECT link, kind, stream_id, series_id FROM play_links").fetchall()
        updates = [
            (
                by_kind[kind].tagged(stream_id) if kind in by_kind else stream_id,
                series.tagged(str(series_id)) if series_id not in (0, "", "0") else "",
                link,
            )
            for link, kind, stream_id, series_id in rows
        ]
        conn.executemany(
            "UPDATE play_links SET stream_id = ?, series_id = ? WHERE link = ?",
            updates,
        )


def _move_favorite_orders_to_users(stored: dict[str, MutablePlainTree]) -> None:
    """Older releases kept one favorites order, for every user, in the server settings."""
    orders = {
        kind: stored.pop(key)
        for kind, key in (("movies", "vod_order"), ("series", "series_order"))
        if key in stored
    }
    if not orders:
        return
    for path in cache.USERS_DIR.glob("*/settings.json"):
        user = cache.load_user_settings(path.parent.name)
        for kind, order in orders.items():
            cache.reorder_favorites(
                user,
                kind,
                [str(i) for i in order] if isinstance(order, list) else [],
            )
        cache.save_user_settings(path.parent.name, user)


def _cut_hidden_bars(stored: dict[str, MutablePlainTree]) -> None:
    """Older releases could hide bars in the web player; the server now cuts them."""
    for key in ("bars_live", "bars_vod"):
        if stored.get(key) == "hide":
            stored[key] = "cut"


# An Xtream guide URL is built from the source's account when needed, so one an earlier
# release saved by detection, with the password then in use, is cleared: a saved URL
# that is the source's own panel guide, whatever the account. Any other saved URL is the
# user's override and stays. A playlist's guide, which took fetching the playlist to
# find, moves from the old live cache to its source, unless the source already names
# one. Settings are written only when one changes, so a settled file is left as it is.
def _settle_guide_urls() -> None:
    """Keep each source's guide URL where this release looks for it."""
    playlist_guides = _cached_guide_urls()
    settings = cache.load_server_settings()
    changed = False
    for source in settings["sources"]:
        saved = source.get("epg_url", "")
        if source["type"] == "xtream" and _is_panel_guide(saved, source["url"]):
            source["epg_url"] = ""
            changed = True
        elif source["type"] == "m3u" and not saved and source["id"] in playlist_guides:
            source["epg_url"] = playlist_guides[source["id"]]
            changed = True
    if changed:
        cache.save_server_settings(settings)


def _cached_guide_urls() -> dict[str, str]:
    """Guide URLs by source id, as an earlier release cached them with live data."""
    cached = cache.load_file_cache("live_data")
    tree = cached[0] if cached is not None else None
    entries = tree.get("epg_urls") if isinstance(tree, dict) else None
    # Each entry was ``[url, timeout, source_id]``; anything else is skipped.
    return {
        entry[2]: entry[0]
        for entry in (entries if isinstance(entries, list) else [])
        if isinstance(entry, list)
        and len(entry) >= 3
        and isinstance(entry[0], str)
        and isinstance(entry[2], str)
    }


def _is_panel_guide(url: str, panel: str) -> bool:
    """Whether ``url`` is ``panel``'s own XMLTV guide, for any account."""
    own = parse.urlsplit(XtreamClient(base_url=panel, username="", password="").epg_url)
    found = parse.urlsplit(url)
    keys = sorted(key for key, _ in parse.parse_qsl(found.query, keep_blank_values=True))
    same_place = (found.scheme, found.netloc, found.path) == (own.scheme, own.netloc, own.path)
    return same_place and keys == ["password", "username"]
