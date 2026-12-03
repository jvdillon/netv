"""Xtream Codes API client."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias
from urllib import parse

from treekle import MutablePlainTree, json_loads

from netv.util import safe_urlopen


# Provider objects keep every upstream key: providers extend the API freely and
# the app forwards records it does not fully understand.
ProviderRecord: TypeAlias = dict[str, MutablePlainTree]


def text_field(record: Mapping[str, MutablePlainTree], key: str) -> str:
    """Return a provider field as text; missing and null are empty."""
    value = record.get(key)
    return "" if value is None else str(value)


def list_field(record: Mapping[str, MutablePlainTree], key: str) -> list[MutablePlainTree]:
    """Return a provider field that should be a list, or an empty list."""
    value = record.get(key)
    return value if isinstance(value, list) else []


def record_field(record: Mapping[str, MutablePlainTree], key: str) -> ProviderRecord:
    """Return a provider field that should be an object, or an empty one."""
    value = record.get(key)
    return value if isinstance(value, dict) else {}


def category_ids(record: Mapping[str, MutablePlainTree]) -> list[str]:
    """Return a stream's category ids as text."""
    return [str(c) for c in list_field(record, "category_ids")]


def credentials_path(username: str, password: str) -> str:
    """The ``user/password`` path segments of Xtream stream URLs.

    Each is percent-encoded whole, so a ``/`` or ``#`` in a password cannot
    split or end the path.

    Args:
        username: Provider account name.
        password: Provider account password.

    Returns:
        path: ``<user>/<password>``, both encoded.
    """
    return f"{_path_segment(username)}/{_path_segment(password)}"


def tagged_id(source_id: str, upstream: str | int) -> str:
    """The catalog id of a source's channel, movie or series: ``<source>:<upstream>``.

    Providers number their titles independently, so only the source makes an id
    unique. An id that already names its source is kept as it is, as is a missing one.

    Args:
        source_id: Configured source that lists the title.
        upstream: The provider's own id, or an id already tagged.

    Returns:
        item_id: The source-qualified id, or "" for a missing one.
    """
    text = str(upstream)
    return text if not text or ":" in text else f"{source_id}:{text}"


def tagged_category_id(source_id: str, category_id: MutablePlainTree) -> str:
    """The catalog id of a source's category: ``<source>_<category>``.

    Providers number categories independently too. An id that already names its
    source is kept as it is, as is a missing one.

    Args:
        source_id: Configured source that lists the category.
        category_id: The provider's own id, or an id already tagged.

    Returns:
        category_id: The source-qualified id, or "" for a missing one.
    """
    text = "" if category_id is None else str(category_id)
    return text if not text or text.startswith(f"{source_id}_") else f"{source_id}_{text}"


def tag_categories(record: ProviderRecord, source_id: str) -> None:
    """Qualify a category's, movie's or series' category ids with its source, in place."""
    if "category_id" in record:
        record["category_id"] = tagged_category_id(source_id, record["category_id"])
    if isinstance(ids := record.get("category_ids"), list):
        record["category_ids"] = [tagged_category_id(source_id, c) for c in ids]


def split_id(item_id: str) -> tuple[str, str]:
    """Split a ``tagged_id`` into its source and the provider's own id.

    Args:
        item_id: A catalog id; an untagged one names no source.

    Returns:
        source_id: The source the id names, or "".
        upstream: The provider's own id, as its API and stream URLs take it.
    """
    source_id, _, upstream = item_id.rpartition(":")
    return source_id, upstream


@dataclass(kw_only=True, slots=True, frozen=True)
class XtreamClient:
    """Client for Xtream Codes API.

    Handles authentication and API calls to Xtream-compatible IPTV providers.
    """

    base_url: str
    username: str
    password: str
    # Some providers reject API requests with an unexpected User-Agent (HTTP 403).
    user_agent: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))

    @property
    def api_url(self) -> str:
        params = parse.urlencode(self._base_params)
        return f"{self.base_url}/player_api.php?{params}"

    def get_server_info(self, timeout: int = 15) -> ProviderRecord:
        """Returns user_info and server_info; check user_info['auth'] == 1."""
        return json_loads(self._api(timeout=timeout), dict[str, MutablePlainTree])

    def get_live_categories(self) -> list[ProviderRecord]:
        return json_loads(self._api("get_live_categories"), list[ProviderRecord])

    def get_live_streams(self, category_id: int | None = None) -> list[ProviderRecord]:
        return json_loads(
            self._api("get_live_streams", category_id=_category_filter(category_id)),
            list[ProviderRecord],
        )

    def get_vod_categories(self) -> list[ProviderRecord]:
        return json_loads(self._api("get_vod_categories"), list[ProviderRecord])

    def get_vod_streams(self, category_id: int | None = None) -> list[ProviderRecord]:
        return json_loads(
            self._api("get_vod_streams", category_id=_category_filter(category_id)),
            list[ProviderRecord],
        )

    def get_series_categories(self) -> list[ProviderRecord]:
        return json_loads(self._api("get_series_categories"), list[ProviderRecord])

    def get_series(self, category_id: int | None = None) -> list[ProviderRecord]:
        return json_loads(
            self._api("get_series", category_id=_category_filter(category_id)),
            list[ProviderRecord],
        )

    def get_series_info(self, series_id: int | str) -> ProviderRecord:
        return json_loads(
            self._api("get_series_info", series_id=series_id),
            dict[str, MutablePlainTree],
        )

    def get_vod_info(self, vod_id: int | str) -> ProviderRecord:
        return json_loads(self._api("get_vod_info", vod_id=vod_id), dict[str, MutablePlainTree])

    def get_short_epg(self, stream_id: int, limit: int = 10) -> ProviderRecord:
        """Returns epg_listings for stream; some providers ignore limit."""
        return json_loads(
            self._api("get_short_epg", stream_id=stream_id, limit=limit),
            dict[str, MutablePlainTree],
        )

    def build_stream_url(self, stream_type: str, stream_id: int | str, ext: str = "") -> str:
        credentials = credentials_path(self.username, self.password)
        base = f"{self.base_url}/{stream_type}/{credentials}/{stream_id}"
        return f"{base}.{ext}" if ext else base

    def build_timeshift_url(
        self,
        stream_id: int | str,
        duration: int,
        start: str,
        ext: str = "ts",
    ) -> str:
        """For streams with tv_archive=1. start format: YYYY-MM-DD:HH-MM."""
        credentials = credentials_path(self.username, self.password)
        return f"{self.base_url}/timeshift/{credentials}/{duration}/{start}/{stream_id}.{ext}"

    @property
    def epg_url(self) -> str:
        params = parse.urlencode(self._base_params)
        return f"{self.base_url}/xmltv.php?{params}"

    @property
    def _base_params(self) -> dict[str, str]:
        return {"username": self.username, "password": self.password}

    def _fetch(self, url: str, timeout: int = 30) -> str:
        with safe_urlopen(url, timeout=timeout, user_agent=self.user_agent) as resp:
            return resp.read().decode("utf-8")

    def _api(
        self,
        action: str = "",
        timeout: int = 30,
        **params: str | int | None,
    ) -> str:
        """Return the raw JSON text of one API call; ``None`` params are omitted."""
        query = dict(self._base_params)
        if action:
            query["action"] = action
        query.update({k: str(v) for k, v in params.items() if v is not None})
        url = f"{self.base_url}/player_api.php?{parse.urlencode(query)}"
        return self._fetch(url, timeout=timeout)


def _category_filter(category_id: int | None) -> int | None:
    """Return the id to send; ``None`` and ``0`` both mean every category."""
    return None if category_id is None or category_id == 0 else category_id


def _path_segment(value: str) -> str:
    # quote() keeps "/" by default; encode it too so the value stays one segment.
    return parse.quote(value).replace("/", "%2F")
