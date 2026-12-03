"""Filtered XMLTV generation for native-player users."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import io
import pathlib
import sqlite3
import xml.etree.ElementTree as ET

from netv import epg
from netv.gateway_catalog import GatewayStream


class EpgUnavailableError(RuntimeError):
    """Raised when the shared neTV EPG database is not ready."""


def build_filtered_xmltv(
    database_path: pathlib.Path,
    streams: list[GatewayStream],
    now: datetime | None = None,
    *,
    history_hours: int = 12,
    guide_days: int = 7,
) -> bytes:
    """Build XMLTV containing only guide entries for the supplied streams.

    Args:
        database_path: Shared EPG SQLite database.
        streams: Authorized streams whose channels should be included.
        now: Window reference instant; defaults to the current UTC time.
        history_hours: Past guide hours to include.
        guide_days: Future guide days to include.

    Returns:
        xmltv: UTF-8 XMLTV document.
    """
    stream_channels: dict[str, dict[str, object]] = {}
    # A channel shared by several streams is listed as the first of them plays it.
    guides: dict[str, str] = {}
    for stream in streams:
        channel_id = str(stream.public.get("epg_channel_id") or "")
        if not channel_id:
            continue
        stream_channels.setdefault(
            channel_id,
            {
                "name": stream.public.get("name") or channel_id,
                "icon": stream.public.get("stream_icon") or "",
            },
        )
        guides.setdefault(channel_id, stream.source_id)

    root = ET.Element("tv", {"generator-info-name": "neTV"})
    if not stream_channels:
        return _xml_bytes(root)
    if not database_path.exists():
        raise EpgUnavailableError("EPG database is not ready")

    try:
        connection = sqlite3.connect(
            f"{database_path.absolute().as_uri()}?mode=ro",
            uri=True,
            timeout=10,
        )
        connection.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        raise EpgUnavailableError("EPG database is not available") from exc

    current = now or datetime.now(timezone.utc)
    try:
        connection.execute("PRAGMA query_only=ON")
        for chunk in _chunks(list(stream_channels)):
            placeholders = ",".join("?" for _ in chunk)
            channel_rows = connection.execute(
                f"""
                SELECT channels.id, channels.name, icons.url
                FROM channels
                LEFT JOIN icons ON icons.channel_id = channels.id
                WHERE channels.id IN ({placeholders})
                """,
                chunk,
            ).fetchall()
            for row in channel_rows:
                stream_channels[row["id"]]["name"] = row["name"] or row["id"]
                if row["url"]:
                    stream_channels[row["id"]]["icon"] = row["url"]
        programs = epg.get_programs_batch(
            guides.items(),
            current - timedelta(hours=history_hours),
            current + timedelta(days=guide_days),
            conn=connection,
        )
    except sqlite3.Error as exc:
        raise EpgUnavailableError("EPG database schema is not ready") from exc
    finally:
        connection.close()

    for channel_id, metadata in stream_channels.items():
        channel_element = ET.SubElement(root, "channel", {"id": _xml_text(channel_id)})
        ET.SubElement(channel_element, "display-name").text = _xml_text(metadata["name"])
        icon = _xml_text(metadata["icon"])
        if icon:
            ET.SubElement(channel_element, "icon", {"src": icon})

    for channel_programs in programs.values():
        for program in channel_programs:
            programme = ET.SubElement(
                root,
                "programme",
                {
                    "start": _xmltv_time(program.start),
                    "stop": _xmltv_time(program.stop),
                    "channel": _xml_text(program.channel_id),
                },
            )
            ET.SubElement(programme, "title").text = _xml_text(program.title or "Unknown")
            if program.desc:
                ET.SubElement(programme, "desc").text = _xml_text(program.desc)

    return _xml_bytes(root)


def _xml_bytes(root: ET.Element) -> bytes:
    """Serialize ``root`` as UTF-8 XML with a declaration."""
    # ``ET.tostring`` with an explicit encoding is typed Any; this is what it does.
    buffer = io.BytesIO()
    ET.ElementTree(root).write(buffer, encoding="utf-8", xml_declaration=True)
    return buffer.getvalue()


def _xml_text(value: object) -> str:
    text = str(value or "")
    return "".join(char for char in text if char in ("\t", "\n", "\r") or ord(char) >= 0x20)


def _xmltv_time(instant: datetime) -> str:
    return instant.astimezone(timezone.utc).strftime("%Y%m%d%H%M%S +0000")


def _chunks(values: list[str], *, chunk_size: int = 400) -> list[list[str]]:
    return [values[index : index + chunk_size] for index in range(0, len(values), chunk_size)]
