"""Transcode sessions: starting, seeking, recovering, and stopping each ffmpeg."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    NotRequired,
    Protocol,
    Required,
    TypeAlias,
    TypedDict,
    TypeGuard,
    cast,
)
from urllib import parse

import asyncio
import contextlib
import functools
import io
import itertools
import json
import logging
import pathlib
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
import weakref

from treekle import json_loads

from netv import proxy
from netv.cache import (
    BarsMode,
    HwAccel,
    MaxResolution,
    Quality,
    ServerSettings,
    get_user_agent,
    load_user_settings,
    relay_hints,
    remember_burst_gap,
)
from netv.ffmpeg.commands import (
    build_hls_ffmpeg_cmd,
    can_remux_live,
    encoder_crop,
    get_hls_segment_duration,
    get_live_hls_list_size,
    get_settings,
    get_transcode_dir,
    live_video_bitrates,
    uses_audio_passthrough,
    vod_segment,
)
from netv.ffmpeg.dynamic_crop import CropTracker, DetectionReader
from netv.ffmpeg.fast_start import (
    LIVE_SEGMENT_SEC,
    closed_caption_master_playlist,
    dated_playlist,
    detector_command,
    encoder_command,
    first_video_pts,
    keyframe_replay,
    last_media_sequence,
    live_buffer_durations,
    live_segment,
    master_playlist,
    playlist_end_pts,
    playlist_start_pts,
    ready_bitrate,
    recorder_command,
    remux_command,
    segment_durations,
    segment_pts,
    source_command,
    splice_playlists,
    splice_point,
    surround_audio_bitrate,
)
from netv.ffmpeg.letterbox import CachedCrop, CropBox
from netv.ffmpeg.probe import (
    CachedProbe,
    MediaInfo,
    SubtitleStream,
    has_cached_probe,
    is_hls_url,
    learned_shapes,
    probe_closed_captions,
    probe_from_cache,
    probe_media,
    probe_segment,
    probe_to_cache,
    remember_probe,
    remember_shapes,
    resolve_hls_master_playlist,
    restore_probe_cache_entry,
    with_audio_language,
)
from netv.m3u import live_ts_offered
from netv.playback_policy import LiveRecoveryPolicy, PlaybackHealth, PlaybackPolicy
from netv.relay import Readable, Relay, Subscription
from netv.util import safe_urlopen


if TYPE_CHECKING:
    import fastapi
else:
    from wrapt import lazy_import

    # A module proxy, not lazy_import("fastapi", "HTTPException"): `except` and
    # pytest.raises need the real class, which attribute access returns.
    fastapi = lazy_import("fastapi")


log = logging.getLogger(__name__)


class ManagedProcess(Protocol):
    """An ffmpeg process handle, or a placeholder for one that has exited."""

    @property
    def returncode(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    async def wait(self) -> int | None: ...


VodType: TypeAlias = Literal["movie", "series"]
Rendition: TypeAlias = Literal["low", "up"]
ContentType: TypeAlias = Literal["live"] | VodType


class SubtitleInfo(TypedDict):
    lang: str
    name: str


class SubtitleTrack(TypedDict):
    url: str
    lang: str
    label: str
    default: bool


class StoredSubtitle(TypedDict):
    """A subtitle as sessions and session.json keep it; older files may omit lang or name."""

    index: int
    lang: NotRequired[str]
    name: NotRequired[str]


class TranscodeSession(TypedDict, total=False):
    """Mutable state of one transcode session; `get_session` returns a shallow copy."""

    dir: Required[str]
    process: Required[ManagedProcess | None]
    started: Required[float]
    url: Required[str]
    last_access: float
    is_vod: bool
    username: str
    guests: frozenset[str]  # Other users a shared VOD session was handed to.
    source_id: str
    # Recovered pre-dict sessions stored bare stream indices.
    subtitles: list[StoredSubtitle | int]
    duration: float
    seek_offset: float
    series_id: str | None
    episode_id: int | None
    audio_passthrough: bool
    audio_lang: str  # Preferred audio language the session was started for.
    bandwidth_saver: bool
    recovery_bitrate: float
    caption_timestamp_origin: float
    fast_start: bool
    playlist_generation: int
    playback_buffer_seconds: float
    closed_captions: bool
    origin_pts: float | None
    origin_time: float
    segment_dates: dict[str, float]
    finished: bool  # A VOD session's ffmpeg exited cleanly: its segments reach the end.
    audio_info: MediaInfo | None
    watchdog_stale_after: float
    watchdog_task: asyncio.Task[None]
    watchdog_recovering: str
    pipeline_restart_log_at: float
    # The crop every ffmpeg of a VOD session cuts, so its segments share a frame size;
    # for a cut live channel, the crop its current worker cuts.
    crop: CropBox
    # The session's black-bar verdicts, from its detector: the picture to cut to.
    crop_tracker: CropTracker
    # The tracker's picture a cut VOD session's crop was last decided from, a copied
    # session's included, whose crop stays none.
    picture: CropBox
    # A cut VOD session is being re-encoded at its tracker's new picture.
    recutting: bool
    # How a VOD session's every ffmpeg encodes, decided at its start.
    vod_plan: _VodPlan
    # The process finding black bars (`crop_tracker`): in a live relay's frames, or in a
    # VOD session's segments.
    detector: asyncio.subprocess.Process


@dataclass(frozen=True, kw_only=True, slots=True)
class _FastLivePlan:
    """What a fast-start session reads and how each of its workers publishes it."""

    source_url: str
    # The configured source that listed it, whose network its relay may reach.
    source_id: str
    user_agent: str | None
    hw: HwAccel
    resolution: MaxResolution
    deinterlace: bool
    bandwidth_saver: bool
    # Whether the client can play Dolby audio, not whether this source has it.
    audio_passthrough: bool
    # The viewer's preferred audio language; "" plays the source's default track.
    audio_lang: str
    dvr: bool
    # "cut" runs a bar detector and re-encodes at each new picture; "show" keeps the frame.
    bars: BarsMode
    # A finite file played as a broadcast (an archive, or a movie that cannot seek):
    # paced to real time, and ending with its last byte, not stalled.
    recording: bool = False

    def relay(self) -> Relay:
        """A relay opening the session's one upstream connection.

        Returns:
            relay: Not yet started; its stats keep wall-clock time.
        """
        return _relay(self.source_url, self.user_agent, self.source_id, recording=self.recording)

    def worker(
        self,
        directory: str,
        source: MediaInfo | None,
        *,
        restarting: bool,
        rendition: Rendition = "low",
        output: str | None = None,
        grid_offset: float = 0.0,
        crop: CropBox | None = None,
    ) -> tuple[list[str], str]:
        """Choose the worker for ``source``: a stream copy when every client plays it.

        Args:
            directory: Session directory.
            source: Probed source facts, or None when unknown.
            restarting: Append to the rendition an earlier worker published.
            rendition: "low" starts at once; "up" applies AI Upscale where available.
            output: Name of the playlist it writes, without ".m3u8"; the rendition's.
            grid_offset: Source time of the worker's first frame, modulo one second.
            crop: Picture area to cut from ``source``'s frames, or None for all of them.

        Returns:
            cmd: FFmpeg arguments reading the relay from stdin.
            role: "remux", "encoder", or "upscale", for logs.
        """
        upscale = rendition == "up"
        output = output or rendition
        # A DVR session needs only server-side retention, so a source every client
        # plays is copied rather than re-encoded; a copy keeps every pixel.
        if (
            not upscale
            and not self.bandwidth_saver
            and self.dvr
            and crop is None
            and can_remux_live(source, self.resolution, audio_passthrough=self.audio_passthrough)
        ):
            return remux_command(directory, source, restarting=restarting, output=output), "remux"
        cmd = encoder_command(
            directory,
            self.hw,
            self.resolution,
            self.deinterlace,
            allow_upscale=upscale,
            source=source,
            audio_passthrough=self.audio_passthrough,
            restarting=restarting,
            rendition=output,
            grid_offset=grid_offset,
            crop=crop,
        )
        return cmd, "upscale" if upscale else "encoder"

    def upscales(self, source: MediaInfo | None) -> bool:
        """Whether an AI Upscale worker would apply to ``source`` (a TensorRT engine fits)."""
        if self.bandwidth_saver:
            return False
        cmd, _ = self.worker("", source, restarting=False, rendition="up")
        return any("dnn_processing" in arg for arg in cmd)


class FastLiveSession(TranscodeSession):
    """A fast-start session: one relay reading upstream, feeding one worker."""

    # Player page loads sharing the session -> when each last reported. A reloaded
    # page joins before its old page's stop arrives, so stops count viewers.
    viewers: dict[str, float]
    viewer_joined: asyncio.Event  # Set when a page becomes a viewer.
    live_recovery: LiveRecoveryPolicy
    playback_policy: PlaybackPolicy
    plan: _FastLivePlan
    relay: Relay
    # Set once the source is probed and a worker launches.
    subscription: NotRequired[Subscription]
    detector_subscription: NotRequired[Subscription]
    master_audio_bitrate: NotRequired[int]
    # The rendition low.m3u8 serves: "up" once the AI Upscale worker caught up.
    rendition: NotRequired[Rendition]
    # The playlist the current worker writes, without ".m3u8": each worker switched
    # to, for AI Upscale or a new picture shape, writes its own. "low" until then.
    output: NotRequired[str]
    # Playlists of stopped workers whose segments the live window may still list.
    retired: NotRequired[list[str]]
    # The live playlist as served at the last switch, which the new worker continues.
    splice_low: NotRequired[str]
    # The new worker's media sequence number that continues it, once known.
    splice_point: NotRequired[int]
    # Until a client is served: the first worker's keyframe replay and the relay's byte
    # count when it was taken, from which a cut worker replaces it whole.
    opening: NotRequired[tuple[bytes, int]]
    # A cut channel's: set once its detector judged a keyframe and any cut is held.
    judged: NotRequired[asyncio.Event]
    # Seconds of fetched picture ahead of a viewer's playhead, as it last reported:
    # what it plays before a cut published now.
    viewer_buffer: NotRequired[float]
    # A recording's connection dropped before its end, as logged once.
    recording_cut_short: NotRequired[bool]


class TranscodeResponse(TypedDict):
    session_id: str
    playlist: str
    subtitles: list[SubtitleTrack]
    duration: float
    seek_offset: float
    caption_playlist: NotRequired[str]
    master_playlist: NotRequired[str]
    playback_buffer_seconds: NotRequired[float]
    transcoded_duration: NotRequired[float]
    # This page load's id in a shared live session; sent back with health and stop.
    viewer_id: NotRequired[str]
    # Whether the player may seek it: a VOD session restarts at any position; a live
    # one, a recording's included, plays forward from its window.
    seekable: bool


class HealthResponse(TypedDict):
    bandwidth_saver: bool
    playlist: NotRequired[str]
    caption_playlist: NotRequired[str]


class SeekResponse(TypedDict):
    ok: bool
    time: float


class SessionProgress(TypedDict):
    segment_count: int
    duration: float


# Module state.
_transcode_sessions: dict[str, TranscodeSession] = {}
_url_to_session: dict[str, str] = {}  # URL -> session_id (all content types)
_transcode_lock = threading.Lock()
_background_tasks: set[asyncio.Task[None]] = set()
_startup_guards: dict[str, _StartupGuard] = {}  # URL -> in-flight lookup-or-start.
# A VOD session's seeks, resumes, and re-cuts replace its ffmpeg one at a time; a lock
# lives while one of them holds or awaits it.
_vod_restarts: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

# The source video a cut VOD session's detector reads, as its ffmpegs copy it.
_SOURCE_PLAYLIST: Final = "source.m3u8"
# Seconds a VOD ffmpeg reads ahead of real time. A cut session's new shape is cut after
# what it already encoded, so it reads little ahead: a change lands within seconds.
_SHOWN_READ_AHEAD_SEC: Final = 120
_CUT_READ_AHEAD_SEC: Final = 10


# ===========================================================================
# Cache Timeout Helpers
# ===========================================================================


def get_vod_cache_timeout() -> int:
    """Get VOD session cache timeout in seconds."""
    return get_settings().get("vod_transcode_cache_mins", 60) * 60


# ===========================================================================
# Session Validity
# ===========================================================================


def is_session_valid(
    session: TranscodeSession,
    *,
    heartbeat_timeout_sec: float = 30.0,
) -> bool:
    """Check heartbeat freshness and process or cache availability.

    Args:
        session: Session state to inspect.
        heartbeat_timeout_sec: Maximum time without a client heartbeat.

    Returns:
        valid: Whether the session remains available for playback.
    """
    last_access = session.get("last_access", session["started"])
    time_since_heartbeat = time.time() - last_access

    if time_since_heartbeat > heartbeat_timeout_sec:
        return False

    # Keep a recently-accessed live session addressable while its watchdog
    # replaces a dead primary process.
    if session.get("fast_start") is True and _is_fast_live(session):
        return True

    # Active process with recent heartbeat = valid.
    if _is_process_alive(session.get("process")):
        return True

    # Dead process: only VOD keeps a cached session, for the cache timeout (0 for none).
    return time_since_heartbeat < get_vod_cache_timeout()


# ===========================================================================
# Session Start/Stop
# ===========================================================================


async def stop_session(
    session_id: str,
    force: bool = False,
    *,
    viewer: str = "",
    heartbeat_timeout_sec: float = 30.0,
) -> None:
    """Stop a transcode session once its processes have exited.

    Args:
        session_id: Session to stop.
        force: Bypass recent-access protection and remove cached segments.
        viewer: The leaving page's ``viewer_id``. A live session another viewer
            reported to within ``heartbeat_timeout_sec`` keeps playing; without
            one, it stops after a grace (``stop_when_unwatched``).
        heartbeat_timeout_sec: How long a silent viewer still counts.
    """
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None:
            return
        if viewer and _is_fast_live(session):
            viewers = session["viewers"]
            viewers.pop(viewer, None)
            cutoff = time.time() - heartbeat_timeout_sec
            for silent in [v for v, heard in viewers.items() if heard < cutoff]:
                del viewers[silent]
            if viewers:
                log.info("Viewer left session %s; %d remain", session_id, len(viewers))
            else:
                log.info("Last viewer left session %s", session_id)
                _spawn_background_task(stop_when_unwatched(session_id))
            return

        # A fast-start session cannot resume once its pipeline stops: no cached slot.
        force = force or session.get("fast_start", False)
        # Skip stop if session was accessed recently (race with seeking/resume,
        # or multiple users watching same stream)
        last_access = session.get("last_access")
        if not force and last_access is not None and time.time() - last_access < 5.0:
            log.info("Ignoring stop for recently-accessed session %s", session_id)
            return

        processes = _retire_session(session)
        # Only VOD reaches here unforced; cache it if a timeout is set.
        cached = not force and bool(get_vod_cache_timeout())
        if cached:
            session["last_access"] = time.time()
        else:
            del _transcode_sessions[session_id]
            if _url_to_session.get(session["url"]) == session_id:
                del _url_to_session[session["url"]]

    await _terminate_processes(processes)
    if _is_fast_live(session):
        for subscription in (session.get("subscription"), session.get("detector_subscription")):
            if subscription is not None:
                subscription.cancel()
                await subscription.wait_closed()
        # A recording reading this relay keeps it open until the recording ends.
        await session["relay"].release()
    await asyncio.to_thread(_keep_learned, session)
    if cached:
        log.info("Session %s cached (ffmpeg stopped, segments kept)", session_id)
        return
    await asyncio.to_thread(shutil.rmtree, session["dir"], ignore_errors=True)
    log.info("Stopped transcode session %s", session_id)


@dataclass(frozen=True, kw_only=True, slots=True)
class LiveRecording:
    """A recording of a live stream, controllable from any thread."""

    process: asyncio.subprocess.Process
    relay: Relay
    loop: asyncio.AbstractEventLoop

    def finished(self) -> bool:
        return self.process.returncode is not None

    def stop(self) -> None:
        """Stop recording, keeping what was recorded; call from outside the event loop."""
        asyncio.run_coroutine_threadsafe(_terminate_process(self.process), self.loop).result()


_recordings: set[LiveRecording] = set()


async def record_live(
    username: str,
    url: str,
    source_id: str,
    directory: str,
    seconds: float,
) -> LiveRecording:
    """Record a live stream, taking over the user's session of it if one is playing.

    The recording reads the session's relay, so no second upstream connection
    opens; the viewer's session stops and the relay closes when the recording ends.

    Args:
        username: User whose stream is recorded.
        url: Live URL as the client requested it.
        source_id: Source the URL belongs to.
        directory: Recording directory receiving stream.m3u8.
        seconds: Recording length.

    Returns:
        recording: The running recording.
    """
    with _transcode_lock:
        viewing = [
            (sid, s)
            for sid, s in _transcode_sessions.items()
            if _is_fast_live(s) and s.get("username") == username and s["url"] == url
        ]
    if viewing:
        stream = viewing[0][1]["relay"]
    else:
        source_url = await asyncio.to_thread(_relay_url, url, source_id)
        stream = _relay(source_url, get_user_agent(), source_id)
        await stream.start()
    process: asyncio.subprocess.Process | None = None  # pragma: no mutate[truthiness]
    try:
        sample = await _wait_for_keyframe(stream)
        received = stream.stats.bytes_received
        path = pathlib.Path(directory) / "probe.ts"
        await asyncio.to_thread(path.write_bytes, sample)
        source = await asyncio.to_thread(probe_segment, str(path))
        remember_probe(url, source)
        source = _user_audio(source, username)
        settings = get_settings()
        cmd = recorder_command(
            directory,
            settings["transcode_hw"],
            settings["max_resolution"],
            settings["quality"],
            seconds,
            source,
        )
        process = await _launch_ffmpeg(cmd, stdin=asyncio.subprocess.PIPE)
        if process.stdin is None:
            raise ValueError("Expected process.stdin is not None.")
        subscription = stream.subscribe(process.stdin, replay=_since(stream, sample, received))
    except BaseException:
        await _terminate_process(process)
        if not viewing:
            await stream.close()
        raise
    recording = LiveRecording(process=process, relay=stream, loop=asyncio.get_running_loop())
    _recordings.add(recording)
    _spawn_background_task(_finish_recording(recording, subscription, pathlib.Path(directory)))
    # A live session stops whatever its last access: it cannot resume.
    for session_id, _ in viewing:
        await stop_session(session_id)
    await stream.release()
    log.info(
        "Recording %s for %.0fs from %s",
        directory,
        seconds,
        "its session" if viewing else "upstream",
    )
    return recording


async def cleanup_expired_sessions() -> None:
    """Clean up all expired sessions (VOD and live)."""
    with _transcode_lock:
        expired = [
            sid
            for sid, session in list(_transcode_sessions.items())
            if not is_session_valid(session)
        ]
    for session_id in expired:
        await stop_session(session_id, force=True)


async def shutdown() -> None:
    """Stop every ffmpeg process and upstream connection for a clean shutdown."""
    with _transcode_lock:
        sessions = list(_transcode_sessions.values())
        processes = [process for session in sessions for process in _retire_session(session)]
        _transcode_sessions.clear()
    recordings = list(_recordings)
    _recordings.clear()
    processes += [recording.process for recording in recordings]
    await _terminate_processes(processes)
    for session in sessions:
        await asyncio.to_thread(_keep_learned, session)
    relays = {id(r.relay): r.relay for r in recordings}
    relays.update({id(s["relay"]): s["relay"] for s in sessions if _is_fast_live(s)})
    await asyncio.gather(*(relay.close() for relay in relays.values()))


# ===========================================================================
# Stream Limits
# ===========================================================================


def get_user_sessions(username: str) -> list[tuple[str, TranscodeSession]]:
    """Get all active sessions for a user, sorted by start time (oldest first)."""
    with _transcode_lock:
        sessions = [
            (sid, s) for sid, s in _transcode_sessions.items() if s.get("username") == username
        ]
    return sorted(sessions, key=lambda x: x[1].get("started", 0))


def get_source_sessions(source_id: str) -> list[tuple[str, TranscodeSession]]:
    """Get all active sessions for a source, sorted by start time (oldest first)."""
    with _transcode_lock:
        sessions = [
            (sid, s) for sid, s in _transcode_sessions.items() if s.get("source_id") == source_id
        ]
    return sorted(sessions, key=lambda x: x[1].get("started", 0))


async def enforce_stream_limits(
    username: str,
    source_id: str | None,
    user_max: int,
    source_max: int,
) -> str | None:
    """Enforce stream limits, stopping oldest sessions if needed.

    Args:
        username: User starting a stream.
        source_id: Upstream source, or None when unknown.
        user_max: Per-user stream limit; zero disables it.
        source_max: Per-source stream limit; zero disables it.

    Returns:
        error: Capacity message when the user cannot reclaim a source slot, else None.
    """
    # Check source limit first (hard limit - can only reclaim own slots)
    if source_id is not None and source_id and source_max > 0:
        source_sessions = get_source_sessions(source_id)
        if len(source_sessions) >= source_max:
            user_source_sessions = [
                (sid, s) for sid, s in source_sessions if s.get("username") == username
            ]
            if user_source_sessions:
                oldest_sid, _ = user_source_sessions[0]
                log.info(
                    "Source %s at limit (%d), stopping user %s's oldest session %s",
                    source_id,
                    source_max,
                    username,
                    oldest_sid,
                )
                await stop_session(oldest_sid, force=True)
            else:
                return f"Source at capacity ({source_max} streams)"

    # Check user limit (soft limit - auto-rotate oldest)
    if user_max > 0:
        user_sessions = get_user_sessions(username)
        if len(user_sessions) >= user_max:
            oldest_sid, _ = user_sessions[0]
            log.info(
                "User %s at limit (%d), stopping oldest session %s",
                username,
                user_max,
                oldest_sid,
            )
            await stop_session(oldest_sid, force=True)

    return None


# ===========================================================================
# Session Recovery (Startup)
# ===========================================================================


def cleanup_and_recover_sessions() -> None:
    """Clean up orphaned transcode dirs and recover valid VOD sessions.

    Called on startup to:
    1. Remove all orphaned dirs (no session.json - leftover live sessions)
    2. Remove expired VOD dirs (older than cache timeout)
    3. Recover valid VOD sessions for resume
    """
    cache_timeout = get_vod_cache_timeout()
    now = time.time()
    removed = recovered = 0

    for d in get_transcode_dir().glob("netv_transcode_*"):
        try:
            entry = d.stat()
        except OSError:  # Dangling symlink, or removed since the glob.
            continue
        if not stat.S_ISDIR(entry.st_mode):
            continue
        mtime = entry.st_mtime

        info_file = d / "session.json"

        # No session.json = orphaned (live session or failed VOD)
        if not info_file.exists():
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
            continue

        # Expired VOD session.
        if now - mtime > cache_timeout:
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
            continue

        # No segments = nothing to recover.
        if not list(d.glob(vod_segment("*"))):
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
            continue

        # Try to recover VOD session.
        try:
            info = json_loads(info_file.read_text(), _SessionInfo)
            url = info.get("url", "")
            if not (info.get("is_vod", False) and url):
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
                continue

            session_id = info["session_id"]
            new_seek = info.get("seek_offset", 0)
            subtitles: list[StoredSubtitle | int] = info.get("subtitles", []) or [
                *info.get("subtitle_indices", []),
            ]

            with _transcode_lock:
                _transcode_sessions[session_id] = {
                    "dir": str(d),
                    "process": _DeadProcess(),
                    "started": info.get("started", mtime),
                    "url": url,
                    "is_vod": True,
                    "last_access": now,  # Use current time, not mtime, to avoid immediate expiration.
                    "subtitles": subtitles,
                    "duration": info.get("duration", 0),
                    "seek_offset": new_seek,
                    "series_id": info.get("series_id"),
                    "episode_id": info.get("episode_id"),
                    "username": info.get("username", ""),
                    "source_id": info.get("source_id", ""),
                    "audio_passthrough": info.get("audio_passthrough", False),
                    "audio_lang": info.get("audio_lang", ""),
                    "vod_plan": _VodPlan.from_cache(info["plan"]),
                }
                if "crop" in info:
                    _transcode_sessions[session_id]["crop"] = CropBox.from_cache(info["crop"])
                # Prefer session with seek_offset or more recent mtime.
                existing_id = _url_to_session.get(url)
                existing = None if existing_id is None else _transcode_sessions.get(existing_id)
                if existing_id is None:
                    _url_to_session[url] = session_id
                else:
                    existing_seek = 0.0 if existing is None else existing.get("seek_offset", 0)
                    existing_mtime = 0.0 if existing is None else existing.get("last_access", 0)
                    if (new_seek > 0 and existing_seek == 0) or (
                        existing_seek == 0 and new_seek == 0 and mtime > existing_mtime
                    ):
                        _url_to_session[url] = session_id

            # Restore probe cache.
            if (p := info.get("probe")) is not None and (cached := probe_from_cache(p)):
                _, media_info, subs = cached
                restore_probe_cache_entry(
                    url,
                    media_info,
                    subs,
                    info.get("series_id"),
                    info.get("episode_id"),
                )
            recovered += 1
            log.debug("Recovered VOD session %s for %s", session_id, url[:50])
        except Exception as e:
            log.warning("Failed to recover session from %s: %s", d, e)
            shutil.rmtree(d, ignore_errors=True)
            removed += 1

    if removed or recovered:
        log.info(
            "Startup cleanup: removed %d orphaned dirs, recovered %d VOD sessions",
            removed,
            recovered,
        )


# ===========================================================================
# FFmpeg Monitoring
# ===========================================================================


# ===========================================================================
# Playlist Helpers
# ===========================================================================


def get_caption_timestamp_origin(session_id: str) -> float | None:
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None:
            return None
        existing = session.get("caption_timestamp_origin")
        if existing is not None:
            return float(existing)
        output_dir = session["dir"]

    origin = _caption_timestamp_origin(output_dir)
    if origin is None:
        return None
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None:
            return None
        return float(session.setdefault("caption_timestamp_origin", origin))


def dated_fast_playlist(session_id: str, content: str) -> str:
    """Add program dates to a fast-start playlist, dating each segment once.

    Args:
        session_id: Fast-start session whose clock dates the segments.
        content: Text of the session's media playlist.

    Returns:
        playlist: Playlist with program dates, or ``content`` when the clock is unknown.
    """
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None:
            return content
        origin_pts = session.get("origin_pts")
        if origin_pts is None:
            return content
        directory = session["dir"]
        if "origin_time" not in session:
            raise KeyError("origin_time")
        origin_time = session["origin_time"]
        dates = session.get("segment_dates", {})
    content, dates = dated_playlist(directory, content, origin_pts, origin_time, dates)
    with _transcode_lock:
        session["segment_dates"] = dates
    return content


def add_webvtt_timestamp_map(content: str, origin_pts: float | None) -> str:
    if origin_pts is None or "X-TIMESTAMP-MAP=" in content:
        return content
    line_ending = "\r\n" if content.startswith("WEBVTT\r\n") else "\n"
    header = f"WEBVTT{line_ending}"
    if not content.startswith(header):
        return content
    timestamp = round(origin_pts * 90_000) % (1 << 33)
    mapping = f"X-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:{timestamp}{line_ending}"
    return content.replace(header, header + mapping, 1)


# ===========================================================================
# Session Snapshots
# ===========================================================================


# ===========================================================================
# Existing Session Handling
# ===========================================================================


# ===========================================================================
# Core Transcode Logic
# ===========================================================================


async def start_transcode(
    url: str,
    content_type: ContentType = "live",
    series_id: str | None = None,
    episode_id: int | None = None,
    series_name: str = "",
    deinterlace_fallback: bool = True,
    username: str = "",
    source_id: str = "",
    user_max_streams: int = 0,
    source_max_streams: int = 0,
    bandwidth_saver: bool = False,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    audio_passthrough: bool = False,
    min_segments: int = 2,
    position: float = 0.0,
) -> TranscodeResponse:
    """Start or reuse a transcode session; every live stream is read through a relay.

    Args:
        url: Requested stream URL.
        content_type: "live", "movie", or "series".
        series_id: Series probe cache key.
        episode_id: Episode probe cache key.
        series_name: Series display name for the probe cache.
        deinterlace_fallback: Deinterlace when probe data is unavailable.
        username: Session owner.
        source_id: Upstream source used for stream limits.
        user_max_streams: Per-user stream limit; zero disables it.
        source_max_streams: Per-source stream limit; zero disables it.
        bandwidth_saver: Start live playback at reduced quality.
        is_disconnected: Reports whether the requesting client has gone away.
        audio_passthrough: The client decodes AC-3/E-AC-3, so Dolby may be copied.
        min_segments: Live segments a new session publishes before it is returned;
            one for a client that waits for its own buffer, two for any player.
        position: Seconds into a movie or episode the player starts at, such as its
            saved position.

    Returns:
        response: Session identifier, playlist URLs, and playback metadata.
    """
    # An archive is a channel from a past start: live, whatever the client calls it.
    content_type = "live" if _is_archive_url(url) else content_type
    if bandwidth_saver and content_type != "live":
        raise fastapi.HTTPException(400, "Adaptive playback is only supported for live streams")
    # Until a start registers its session, a concurrent request for the URL
    # would open a second upstream connection or reuse an unfinished startup.
    async with _url_startup(url):
        return await _start_or_reuse(
            url,
            content_type,
            series_id,
            episode_id,
            series_name,
            deinterlace_fallback,
            username,
            source_id,
            user_max_streams,
            source_max_streams,
            bandwidth_saver,
            is_disconnected,
            audio_passthrough,
            min_segments,
            position,
        )


# A reload's old page sends its stop as it unloads, usually before the new page asks
# for the stream: stopping at once would make the new page start it from scratch.
async def stop_when_unwatched(session_id: str, *, grace_sec: float = 10.0) -> None:
    """Stop a live session that still has no viewer ``grace_sec`` from now.

    Args:
        session_id: Live session whose last viewer left, or that no page joined yet.
        grace_sec: How long a page has to join before the stream stops.
    """
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None or not _is_fast_live(session) or session["viewers"]:
            return
        joined = session["viewer_joined"]
        joined.clear()
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(joined.wait(), grace_sec)
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None or not _is_fast_live(session) or session["viewers"]:
            return
    log.info("No viewer joined session %s within %.0fs", session_id, grace_sec)
    await stop_session(session_id)


def prestart_live(
    url: str,
    *,
    username: str,
    source_id: str,
    deinterlace_fallback: bool,
    user_max_streams: int,
    source_max_streams: int,
) -> None:
    """Start the live session a play page is about to request, without a viewer.

    The tuner, probe, and encoder start while the page's scripts load; the page's
    ``/transcode/start`` then joins the startup in progress and becomes its viewer.
    A start that fails is left for the page's own request to report.

    Args:
        url: Live stream URL the page will play.
        username: Viewer the page belongs to.
        source_id: Source used for access checks and stream limits.
        deinterlace_fallback: Deinterlace when probe data is unavailable.
        user_max_streams: Per-user stream limit; zero disables it.
        source_max_streams: Per-source stream limit; zero disables it.
    """
    _spawn_background_task(
        _prestart(
            url,
            username,
            source_id,
            deinterlace_fallback,
            user_max_streams,
            source_max_streams,
        ),
    )


# The channel each viewer's guide focus rests on, started before they press Enter.
_pretuned: dict[str, str] = {}


def pretune_live(
    url: str,
    *,
    username: str,
    source_id: str,
    deinterlace_fallback: bool,
    user_max_streams: int,
    source_max_streams: int,
) -> None:
    """Start the channel a viewer rests on in the guide, releasing their previous one.

    Like ``prestart_live``, the session has no viewer until a page joins it, so it stops
    ``stop_when_unwatched``'s grace after starting if none does. A viewer holds one
    pretune at a time.

    Args:
        url: Live stream URL the guide's focus rests on.
        username: Viewer browsing the guide.
        source_id: Source used for access checks and stream limits.
        deinterlace_fallback: Deinterlace when probe data is unavailable.
        user_max_streams: Per-user stream limit; zero disables it.
        source_max_streams: Per-source stream limit; zero disables it.
    """
    previous = _pretuned.get(username)
    _pretuned[username] = url
    if previous is not None and previous != url:
        _spawn_background_task(_stop_if_unwatched(previous))
    prestart_live(
        url,
        username=username,
        source_id=source_id,
        deinterlace_fallback=deinterlace_fallback,
        user_max_streams=user_max_streams,
        source_max_streams=source_max_streams,
    )


async def release_pretune(username: str) -> None:
    """Stop ``username``'s pretuned channel now, unless a page has joined it."""
    url = _pretuned.pop(username, None)
    if url is not None:
        await _stop_if_unwatched(url)


# ===========================================================================
# Session Query/Update
# ===========================================================================


def get_session(session_id: str) -> TranscodeSession | None:
    """Get a shallow copy of the session state (safe to read outside the lock)."""
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        return None if session is None else session.copy()


def user_session(session_id: str, username: str) -> TranscodeSession | None:
    """A copy of the session ``username`` started or was handed, else None."""
    session = get_session(session_id)
    if session is None or username not in {session.get("username"), *session.get("guests", ())}:
        return None
    return session


def touch_session(session_id: str) -> bool:
    """Record a session heartbeat.

    Args:
        session_id: Session to refresh.

    Returns:
        exists: Whether the session was found.
    """
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is not None:
            session["last_access"] = time.time()
            return True
        return False


def note_segment_served(
    session_id: str,
    filename: str,
    *,
    keep_behind_sec: float = 1_200,
) -> int:
    """Delete VOD segments far behind the one a player just fetched.

    A long movie transcoded whole would not fit a RAM-backed transcode dir. A seek
    back to a deleted segment restarts ffmpeg there, as any seek past the transcode does.

    Args:
        session_id: Session the segment belongs to.
        filename: Served file name.
        keep_behind_sec: Seconds of played segments kept for seeking back.

    Returns:
        deleted: Number of segment files removed.
    """
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if (
            session is None
            or session.get("is_vod") is not True
            or session.get("fast_start") is True
        ):
            return 0
        directory = pathlib.Path(session["dir"])
    try:
        listed = segment_durations((directory / "stream.m3u8").read_text())
    except OSError:
        return 0
    names = [name for name, _ in listed]
    if filename not in names:
        return 0
    deleted = 0
    behind = 0.0  # Seconds from a segment's end to the served segment's start.
    for name, duration in reversed(listed[: names.index(filename)]):
        if behind >= keep_behind_sec:
            # Eviction deletes a prefix of the playlist: the newest missing one ends it.
            try:
                (directory / name).unlink()
            except FileNotFoundError:
                break
            deleted += 1
        behind += duration
    return deleted


def note_viewer(session_id: str, viewer: str) -> None:
    """Record that a player page still watches a live session.

    Args:
        session_id: Live session the page reported on.
        viewer: The page's ``viewer_id``; empty for clients without one.
    """
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        # Only a page still counted is refreshed: a report in flight when its page
        # left must not bring it back and hold the stream.
        if session is not None and _is_fast_live(session) and viewer in session["viewers"]:
            session["viewers"][viewer] = time.time()


def get_session_progress(session_id: str, username: str) -> SessionProgress | None:
    """Get transcode progress for a session, recording a heartbeat.

    Args:
        session_id: Session to inspect.
        username: Viewer asking; another user's session reads as absent.

    Returns:
        progress: Segment count and duration of the selected playlist, or None.
    """
    session = user_session(session_id, username)
    if session is None:
        return None
    touch_session(session_id)
    try:
        content = (pathlib.Path(session["dir"]) / playlist_file(session)).read_text()
    except FileNotFoundError:
        return {"segment_count": 0, "duration": 0.0}
    listed = segment_durations(content)
    return {
        "segment_count": len(listed),
        "duration": sum(duration for _, duration in listed),
    }


def clear_url_session(url: str) -> str | None:
    """Clear URL-to-session mapping."""
    with _transcode_lock:
        return _url_to_session.pop(url, None)


# ===========================================================================
# Seek
# ===========================================================================


# Players seek within the session's playlist themselves; a seek past it restarts the
# playlist there. An earlier run's segments start where its keyframes fell, which no
# segment number tells, so none is reused.
async def seek_transcode(
    session_id: str,
    seek_time: float,
    *,
    playlist_wait_timeout_sec: float = 30.0,
) -> SeekResponse:
    """Restart a VOD session's playlist at ``seek_time`` seconds.

    Args:
        session_id: Existing VOD session identifier.
        seek_time: Requested position in seconds.
        playlist_wait_timeout_sec: Deadline for the restarted playlist.

    Returns:
        response: The position the playlist now starts at.
    """
    async with _vod_restart(session_id):
        info = _vod_session(session_id)
        if info is None:
            raise fastapi.HTTPException(404, "Session not found or not VOD")
        source = await asyncio.to_thread(
            resolve_hls_master_playlist,
            info["url"],
            _session_source(info),
        )
        await _play_from(
            session_id,
            info,
            source,
            seek_time,
            await _vod_probe(info),
            role="Seek",
            seek_wait_timeout_sec=playlist_wait_timeout_sec,
        )
    return {"ok": True, "time": seek_time}


def report_playback_health(
    session_id: str,
    username: str,
    health: PlaybackHealth,
) -> HealthResponse:
    """Evaluate playback pressure for the current live stream.

    Args:
        session_id: Live session reporting health.
        username: Reporting user; must own the session.
        health: Client buffer and throughput sample.

    Returns:
        decision: Bandwidth-saver state and, for fast start, the session playlists.
    """
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None or session.get("username") != username:
            raise fastapi.HTTPException(404, "Session not found")
        if not _is_fast_live(session):
            raise fastapi.HTTPException(400, "Playback feedback is only supported for live streams")
        session["last_access"] = time.time()
        session["viewer_buffer"] = health.buffer_seconds
        now = time.monotonic()
        policy = session["playback_policy"]
        bandwidth_saver = session.get("bandwidth_saver", False)
        # Remember actual full-quality requirements, since the configured
        # bitrate may only be an estimate.
        if not policy.bandwidth_saver and not bandwidth_saver:
            session["recovery_bitrate"] = max(
                session.get("recovery_bitrate", 0),
                health.required_bitrate,
            )
        # A full-quality encoder's output measures what recovery must sustain;
        # a saver session's 720p output would understate it.
        if not bandwidth_saver and _is_process_alive(session.get("process")):
            session["recovery_bitrate"] = max(
                session.get("recovery_bitrate", 0),
                ready_bitrate(session["dir"], playlist_file(session)),
            )
        # The single encoder has no second rendition to wait for.
        policy = policy.observe(health, now, session.get("recovery_bitrate", 0))
        session["playback_policy"] = policy
        saver = policy.bandwidth_saver
        result: HealthResponse = {"bandwidth_saver": saver}
        # A saver change needs a differently configured encoder. Without a
        # playlist, clients retune to a new session instead of staying here.
        if saver == bandwidth_saver:
            generation = session.get("playlist_generation", 0)
            result["playlist"] = _fast_playlist_url(session_id, "low.m3u8", generation)
            if session.get("closed_captions") is True:
                result["caption_playlist"] = _fast_playlist_url(
                    session_id,
                    "low-captions.m3u8",
                    generation,
                )
        return result


def _relay(
    source_url: str,
    user_agent: str | None,
    source_id: str,
    *,
    recording: bool = False,
) -> Relay:
    """A relay of the one upstream connection to ``source_url``, not yet started."""
    # Wall-clock stats date the source: the first byte's time is its origin.
    return Relay(
        functools.partial(_open_source, source_url, user_agent, source_id, recording=recording),
        clock=time.time,
    )


# The read timeout turns a silent upstream into a relay end the watchdog acts on;
# panels relaying HLS deliver TS in segment-sized bursts up to ~10 s apart.
# HLS is remuxed into one stream; a recording is paced to play as a broadcast does.
def _open_source(
    url: str,
    user_agent: str | None,
    source_id: str,
    timeout_sec: int = 30,
    *,
    recording: bool = False,
    recording_burst_sec: float = 10.0,
) -> Readable:
    """Open a session's one upstream connection: MPEG-TS directly, else through a remuxer."""
    if recording:
        cmd = source_command(url, user_agent, source_id, recording_burst_sec=recording_burst_sec)
    elif is_hls_url(url):
        # Ffmpeg reads the first-listed variant of a master playlist; pick the best one.
        # Resolved per connection: redirect targets carry tokens that expire.
        cmd = source_command(resolve_hls_master_playlist(url, source_id), user_agent, source_id)
    else:
        # The provider's redirects may not point the stream at this server or the LAN.
        return safe_urlopen(
            url,
            timeout_sec,
            user_agent,
            allow_address=proxy.address_rule(url, source_id),
        )
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        env=proxy.ffmpeg_env(),
    )
    return _ProcessOutput(process=process, stdout=cast(io.BufferedReader, process.stdout))


@dataclass(frozen=True, kw_only=True, slots=True)
class _ProcessOutput:
    """A remuxer's stdout read as an upstream body; closing it stops the remuxer."""

    process: subprocess.Popen[bytes]
    stdout: io.BufferedReader

    def read1(self, amt: int, /) -> bytes:
        return self.stdout.read1(amt)

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        self.stdout.close()


def playlist_file(session: TranscodeSession) -> str:
    """The playlist file a session's clients read: stream.m3u8, or its live rendition's."""
    if not _is_fast_live(session):
        return "stream.m3u8"
    return f"{session.get('output', 'low')}.m3u8"


async def wait_for_segment(
    session_id: str,
    msn: int,
    *,
    timeout_sec: float = 3.0,
    poll_sec: float = 0.02,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Return once the session's live playlist lists segment ``msn``, or at the timeout.

    Args:
        session_id: Fast-start session.
        msn: Media sequence number a blocking playlist reload asked for.
        timeout_sec: Longest wait; the client then gets the playlist as it is.
        poll_sec: How often the playlist is checked.
        sleep: Waits between checks.
    """
    for _ in range(round(timeout_sec / poll_sec)):
        content = live_playlist(session_id)
        if content is None or last_media_sequence(content) >= msn:
            return
        await sleep(poll_sec)


def live_playlist(session_id: str) -> str | None:
    """The live playlist a session's clients read, continuing across a rendition switch.

    Args:
        session_id: Fast-start session.

    Returns:
        content: Playlist text, or None for an unknown session or an unwritten playlist.
    """
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None or not _is_fast_live(session):
            return None
    try:
        return _served_playlist(session)
    except OSError:
        return None


def _is_process_alive(proc: object) -> bool:
    """Check if process is still running; anything without a return code is not."""
    return getattr(proc, "returncode", 0) is None


async def _terminate_process(process: ManagedProcess | None) -> None:
    """Stop a process with SIGTERM so ffmpeg can flush, then SIGKILL after 5 s."""
    if process is None or not _is_process_alive(process):
        return
    try:
        process.terminate()
    except (ProcessLookupError, OSError):
        return
    try:
        await asyncio.wait_for(process.wait(), timeout=5)
    # asyncio.TimeoutError is distinct from the builtin before Python 3.11.
    except asyncio.TimeoutError:
        with contextlib.suppress(ProcessLookupError, OSError):
            process.kill()
        with contextlib.suppress(Exception):
            await process.wait()
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError, OSError):
            process.kill()
        with contextlib.suppress(Exception):
            await asyncio.shield(process.wait())
        raise


@dataclass(frozen=True, kw_only=True, slots=True)
class _ExistingSession:
    """A URL's current session, read atomically."""

    session_id: str
    session: TranscodeSession  # Shallow copy.
    is_valid: bool


@dataclass(frozen=True, kw_only=True, slots=True)
class _VodEncoding:
    """How a VOD session's ffmpegs encode: its start, seeks, and resumes alike."""

    hw: HwAccel
    max_resolution: MaxResolution
    quality: Quality
    bars: BarsMode

    @property
    def detects_bars(self) -> bool:
        return self.bars != "show"


class CachedVodPlan(TypedDict):
    hw: HwAccel
    max_resolution: MaxResolution
    quality: Quality
    bars: BarsMode
    probes: bool
    deinterlace_fallback: bool


# Seeks and resumes add segments to the playlist its start began, so they encode as the
# start did, whatever the settings became.
@dataclass(frozen=True, kw_only=True, slots=True)
class _VodPlan:
    """How every ffmpeg of a VOD session encodes: its start, seeks, and resumes alike."""

    encoding: _VodEncoding
    probes: bool  # Whether the session's source is probed.
    deinterlace_fallback: bool  # Deinterlace when probe data is unavailable.

    def to_cache(self) -> CachedVodPlan:
        encoding = self.encoding
        return {
            "hw": encoding.hw,
            "max_resolution": encoding.max_resolution,
            "quality": encoding.quality,
            "bars": encoding.bars,
            "probes": self.probes,
            "deinterlace_fallback": self.deinterlace_fallback,
        }

    @classmethod
    def from_cache(cls, cached: CachedVodPlan) -> _VodPlan:
        return cls(
            encoding=_VodEncoding(
                hw=cached["hw"],
                max_resolution=cached["max_resolution"],
                quality=cached["quality"],
                bars=cached["bars"],
            ),
            probes=cached["probes"],
            deinterlace_fallback=cached["deinterlace_fallback"],
        )


def _session_source(session: TranscodeSession) -> str:
    """The configured source that listed the session's URL; "" when unknown."""
    return session.get("source_id", "")


def _vod_plan(session: TranscodeSession) -> _VodPlan:
    """How the VOD session ``session`` encodes; KeyError for another kind."""
    plan = session.get("vod_plan")
    if plan is None:
        raise KeyError("vod_plan")
    return plan


# A session that cuts bars needs the frame size its crop is cut from; its probe is cached.
async def _vod_probe(session: TranscodeSession) -> MediaInfo | None:
    """The probed facts a seek, resume, or re-cut of ``session`` encodes by."""
    plan = _vod_plan(session)
    if not plan.probes and not plan.encoding.detects_bars:
        return None
    media_info, _ = await asyncio.to_thread(
        functools.partial(
            probe_media,
            session["url"],
            session.get("series_id"),
            session.get("episode_id"),
            source_id=_session_source(session),
        ),
    )
    return _user_audio(media_info, session.get("username", ""))


# A continuing ffmpeg (``subtitle_part``) writes its subtitles to files of its own,
# timed from the session's playlist start, ``subtitle_offset`` seconds before it.
def _vod_command(
    session: TranscodeSession,
    url: str,
    media_info: MediaInfo | None,
    *,
    subtitle_part: int | None,
    subtitle_offset: float,
) -> list[str]:
    """The ffmpeg command adding ``url``'s segments to ``session``, before its position."""
    plan = _vod_plan(session)
    directory = pathlib.Path(session["dir"])
    return build_hls_ffmpeg_cmd(
        url,
        plan.encoding.hw,
        session["dir"],
        True,
        _subtitle_streams(session.get("subtitles", [])),
        media_info,
        get_user_agent(),
        plan.deinterlace_fallback,
        max_resolution=plan.encoding.max_resolution,
        rate=plan.encoding.quality,
        audio_passthrough=session.get("audio_passthrough", False),
        input_args=proxy.ffmpeg_input_args(url, _session_source(session)),
        vod_read_burst_sec=(
            _CUT_READ_AHEAD_SEC if plan.encoding.detects_bars else _SHOWN_READ_AHEAD_SEC
        ),
        crop=session.get("crop"),
        subtitle_part=subtitle_part,
        subtitle_start_number=_next_number(directory, "sub*_*.vtt"),
        subtitle_offset=subtitle_offset,
    )


def _subtitle_streams(stored: Sequence[StoredSubtitle | int]) -> list[SubtitleStream]:
    """A session's stored subtitles as probed streams; bare indices are skipped."""
    return [
        SubtitleStream(index=s["index"], lang=s.get("lang", "und"), name=s.get("name", "Unknown"))
        for s in stored
        if not isinstance(s, int)
    ]


def _before_output(command: Sequence[str], *options: str) -> list[str]:
    """``command`` with ``options`` before its last output: ffmpeg ignores later ones."""
    *head, output = command
    return [*head, *options, output]


async def _do_start_transcode(
    url: str,
    content_type: VodType,
    series_id: str | None,
    episode_id: int | None,
    position: float,
    series_name: str = "",
    deinterlace_fallback: bool = True,
    username: str = "",
    source_id: str = "",
    audio_passthrough: bool = False,
    *,
    use_probe_cache: bool = True,
) -> TranscodeResponse:
    """Start a VOD transcode (a movie or episode) at ``position`` seconds in."""
    # The URL a player asks for keys the session and its probe; ffmpeg reads the best
    # variant of a master playlist, which may carry a token that changes.
    source = await asyncio.to_thread(resolve_hls_master_playlist, url, source_id)
    settings = get_settings()
    plan = _VodPlan(
        encoding=_vod_encoding(settings),
        probes=settings["probe_movies" if content_type == "movie" else "probe_series"],
        deinterlace_fallback=deinterlace_fallback,
    )
    encoding = plan.encoding

    media_info: MediaInfo | None = None
    subtitles: list[SubtitleStream] = []
    if plan.probes:
        media_info, subtitles = await asyncio.to_thread(
            functools.partial(
                probe_media,
                url,
                series_id,
                episode_id,
                series_name,
                source_id=source_id,
                use_cache=use_probe_cache,
            ),
        )
        media_info = _user_audio(media_info, username)
        if media_info is not None:
            codecs = media_info.subtitle_codecs
            # Probing stores None, never [], for a source without subtitles.
            subs_str = ",".join(codecs) if codecs is not None else "none"
            if subtitles:
                subs_str += f" [extract:{','.join(s.lang for s in subtitles)}]"
            bitrate_str = (
                f"{media_info.video_bitrate / 1_000_000:.1f}Mbps"
                if media_info.video_bitrate
                else "?"
            )
            log.info(
                "Probe: video=%s/%s/%dp/%s%s audio=%s/%dch/%dHz duration=%.0fs subs=%s",
                media_info.video_codec,
                media_info.pix_fmt,
                media_info.height,
                bitrate_str,
                "/interlaced" if media_info.interlaced else "",
                media_info.audio_codec,
                media_info.audio_channels,
                media_info.audio_sample_rate,
                media_info.duration,
                subs_str,
            )

    session_id = str(uuid.uuid4())
    output_dir = tempfile.mkdtemp(
        prefix=f"netv_transcode_{session_id}_",
        dir=get_transcode_dir(),
    )
    # Decided once: every later ffmpeg of the session cuts the same crop.
    crop = encoder_crop(media_info) if encoding.bars == "cut" else None
    stored_subtitles: list[StoredSubtitle | int] = [
        {"index": subtitle.index, "lang": subtitle.lang, "name": subtitle.name}
        for subtitle in subtitles
    ]
    total_duration = 0.0 if media_info is None else media_info.duration
    session: TranscodeSession = {
        "dir": output_dir,
        "process": None,
        "started": time.time(),
        "url": url,
        "is_vod": True,
        "last_access": time.time(),
        "subtitles": stored_subtitles,
        "duration": total_duration,
        "seek_offset": position,
        "series_id": series_id,
        "episode_id": episode_id,
        "username": username,
        "source_id": source_id,
        "audio_passthrough": uses_audio_passthrough(media_info, audio_passthrough),
        "audio_lang": _audio_lang(username),
        "vod_plan": plan,
    }
    if crop is not None:
        # Its detector's verdicts are compared with the shape the start cut.
        session.update(crop=crop, picture=crop)
    try:
        _write_caption_master(
            output_dir,
            [{"lang": subtitle.lang, "name": subtitle.name} for subtitle in subtitles],
            encoding.max_resolution,
        )
        _write_session_info(session_id, session, media_info)
    except OSError as error:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise fastapi.HTTPException(500, "Could not start the transcoder") from error
    log.info("Starting transcode session %s", session_id)
    await _play_from(
        session_id,
        session,
        source,
        position,
        media_info,
        role="Transcode",
        starting=True,
    )
    return _build_session_response(session_id, _vod_session(session_id) or session)


def _write_session_info(
    session_id: str,
    session: TranscodeSession,
    media_info: MediaInfo | None,
) -> None:
    """Persist what recovers ``session`` after a restart: session.json in its directory."""
    session_info: _SessionInfo = {
        "session_id": session_id,
        "url": session["url"],
        "is_vod": True,
        "started": session["started"],
        "subtitles": session.get("subtitles", []),
        "duration": session.get("duration", 0),
        "seek_offset": session.get("seek_offset", 0),
        "series_id": session.get("series_id"),
        "episode_id": session.get("episode_id"),
        "username": session.get("username", ""),
        "source_id": _session_source(session),
        "audio_passthrough": session.get("audio_passthrough", False),
        "audio_lang": session.get("audio_lang", ""),
        "plan": _vod_plan(session).to_cache(),
    }
    if media_info is not None:
        session_info["probe"] = probe_to_cache(
            session["started"],
            media_info,
            _subtitle_streams(session.get("subtitles", [])),
        )
    if (crop := session.get("crop")) is not None:
        session_info["crop"] = crop.to_cache()
    (pathlib.Path(session["dir"]) / "session.json").write_text(json.dumps(session_info))


# Every ffmpeg of a VOD session plays its source from a position: its start, a seek, a
# resume. Its playlist restarts at that position, replacing every earlier segment and
# numbering its own after them, so no player holds an older segment of the same name.
# ffmpeg runs without -y, so the subtitle files it writes must be gone.
# With ``continuing``, ``position`` is where the session's playlist ends: ffmpeg appends
# to it after a discontinuity, numbering on from its last segment, and the playlist
# keeps its start.
async def _play_from(
    session_id: str,
    session: TranscodeSession,
    url: str,
    position: float,
    media_info: MediaInfo | None,
    *,
    role: str,
    starting: bool = False,
    continuing: bool = False,
    playlist_wait_timeout_sec: float = 30.0,
    seek_wait_timeout_sec: float = 40.0,
) -> None:
    """Run the session's next ffmpeg from ``position`` seconds into ``url``."""
    directory = pathlib.Path(session["dir"])
    subtitles = _subtitle_streams(session.get("subtitles", []))
    # Stands in for the session's ffmpeg until this one is adopted; a stop meanwhile
    # replaces it, so the new ffmpeg is not adopted into a stopped session.
    replacing = _DeadProcess()
    try:
        # The ffmpeg it replaces stops first, so it writes nothing after its files are
        # cleared; no longer the session's, its exit is no failure of the session.
        with _transcode_lock:
            if (current := _transcode_sessions.get(session_id)) is not None:
                current["process"] = replacing
        if continuing:
            # Killed, it writes no ENDLIST a player could reload before this one
            # appends; its playlist's end is then final.
            await _kill_process(session["process"])
            position = session.get("seek_offset", 0) + _calc_hls_duration(
                directory / "stream.m3u8",
            )
            first = _next_number(directory, vod_segment("*"))
        else:
            await _terminate_process(session["process"])
            # In the loop, not a thread: a cancelled start removes the directory after it.
            first = _prepare_from(directory, position, len(subtitles))
        cmd = _vod_command(
            session,
            url,
            media_info,
            subtitle_part=first if continuing else None,
            # A restarted playlist starts at ``position``; a continued one keeps its start.
            subtitle_offset=position - session.get("seek_offset", 0) if continuing else 0.0,
        )
        if position > 0:
            i_idx = cmd.index("-i")
            cmd[i_idx:i_idx] = ["-ss", str(position)]
            # Keep the main HLS timeline aligned with the requested input position.
            main_output_idx = cmd.index("-max_delay")
            cmd[main_output_idx:main_output_idx] = ["-output_ts_offset", str(-position)]
        if continuing:
            cmd[cmd.index("-hls_flags") + 1] += "+append_list+discont_start"
        else:
            cmd = _before_output(cmd, "-start_number", str(first))
        if _vod_plan(session).encoding.detects_bars:
            # After the input, so the main playlist stays the last argument.
            i = cmd.index("-i") + 2
            cmd[i:i] = _source_output(directory, first)
        log.info("%s ffmpeg for %s from %.1fs: %s", role, session_id, position, " ".join(cmd))
        process = await _launch_ffmpeg(cmd)
    except OSError as error:
        await _abandon(session_id, session, starting=starting)
        raise fastapi.HTTPException(500, "Could not start the transcoder") from error
    except BaseException:
        await _abandon(session_id, session, starting=starting)
        raise
    with _transcode_lock:
        adopted = _adopt(
            session_id,
            session,
            process,
            position,
            starting=starting,
            continuing=continuing,
            replacing=replacing,
        )
    if not adopted:
        await _terminate_process(process)
        raise fastapi.HTTPException(404, "Session disappeared")
    stderr_lines: list[str] = []
    stderr_done = asyncio.Event()
    try:
        _spawn_background_task(
            _monitor_vod_ffmpeg(
                process,
                session_id,
                role=role,
                stderr_lines=stderr_lines,
                done=stderr_done,
            ),
        )
        ready = await _wait_for_playlist(
            directory / "stream.m3u8",
            process,
            min_segments=2,
            timeout_sec=seek_wait_timeout_sec if position > 0 else playlist_wait_timeout_sec,
        )
    except BaseException:
        await stop_session(session_id, force=True)
        raise
    if not ready:
        # The exit code and the last stderr lines name the failure; both arrive as ffmpeg exits.
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=1.0)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stderr_done.wait(), timeout=1.0)
        log.error(
            "ffmpeg:%s failed (exit %d): %s",
            session_id,
            -1 if process.returncode in (None, 0) else process.returncode,
            "\n".join(stderr_lines[-10:]) or "unknown",
        )
        await stop_session(session_id, force=True)
        raise fastapi.HTTPException(500, "Transcode failed - check server logs for details")
    log.info("%s ready: %s", role, directory / "stream.m3u8")
    _detect_vod_bars(session_id)
    if subtitles:
        get_caption_timestamp_origin(session_id)


def _prepare_from(directory: pathlib.Path, position: float, subtitles: int) -> int:
    """Record ``position``; drop the playlist, segments, subtitles; the next segment number."""
    _persist_seek_offset(directory, position)
    (directory / "stream.m3u8").unlink(missing_ok=True)
    first = _next_number(directory, vod_segment("*"))
    for seg_file in directory.glob(vod_segment("*")):
        seg_file.unlink(missing_ok=True)
    for subtitle_file in (*directory.glob("sub*.vtt"), *directory.glob("sub*.m3u8")):
        subtitle_file.unlink(missing_ok=True)
    _write_empty_caption_playlists(str(directory), subtitles)
    return first


def _next_number(directory: pathlib.Path, pattern: str) -> int:
    """The number after every numbered file ``pattern`` matches, so no ffmpeg reuses a name."""
    numbers = [-1]
    for path in directory.glob(pattern):
        if found := re.search(r"(\d+)$", path.stem):
            numbers.append(int(found.group(1)))
    return max(numbers) + 1


# The detector reads the source's frames: the session's own may be cut, and a cut frame
# hides the picture a widening shape shows. Copied, they cost no decode and no second
# upstream connection.
def _source_output(directory: pathlib.Path, first: int) -> list[str]:
    """Options copying an ffmpeg's source video to segments for the session's detector."""
    return [
        "-map",
        "0:v:0",
        "-c:v",
        "copy",
        "-f",
        "segment",
        "-segment_time",
        "2",
        "-segment_list",
        str(directory / _SOURCE_PLAYLIST),
        "-segment_list_type",
        "m3u8",
        str(directory / f"src{first}_%06d.ts"),
    ]


def _adopt(
    session_id: str,
    session: TranscodeSession,
    process: ManagedProcess,
    position: float,
    *,
    starting: bool,
    continuing: bool,
    replacing: ManagedProcess,
) -> bool:
    """Make ``process`` the session's ffmpeg, in place of ``replacing``; the caller holds the lock."""
    if starting:
        _transcode_sessions[session_id] = {**session, "process": process}
    elif (current := _transcode_sessions.get(session_id)) is not None and current.get(
        "process",
    ) is replacing:
        current["process"] = process
        current.pop("finished", None)
        # A continued playlist keeps its start; a restarted one moves its timeline.
        if not continuing:
            current["seek_offset"] = position
            current.pop("caption_timestamp_origin", None)
    else:
        return False
    _url_to_session[session["url"]] = session_id
    return True


async def _abandon(session_id: str, session: TranscodeSession, *, starting: bool) -> None:
    """End a session whose next ffmpeg could not launch."""
    if starting:
        await asyncio.to_thread(shutil.rmtree, session["dir"], ignore_errors=True)
    else:
        await stop_session(session_id, force=True)


def _persist_seek_offset(directory: pathlib.Path, position: float) -> None:
    """Record where the session's playlist starts in its session.json, if it keeps one."""
    session_json = directory / "session.json"
    try:
        # A plain tree, not _SessionInfo, so keys this version does not declare survive.
        data = json_loads(session_json.read_text())
    except FileNotFoundError:  # Removed by a stop meanwhile.
        return
    except ValueError as error:
        log.warning("Failed to update %s: %s", session_json, error)
        return
    assert isinstance(data, dict)
    data["seek_offset"] = position
    session_json.write_text(json.dumps(data))


def _vod_session(session_id: str) -> TranscodeSession | None:
    """A copy of the VOD session ``session_id``, just accessed; None for another kind."""
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None or not session.get("is_vod", False):
            return None
        session["last_access"] = time.time()
        return session.copy()


def _playlist_marker(path: pathlib.Path) -> tuple[int, int, int] | None:
    try:
        info = path.stat()
        return info.st_ino, info.st_mtime_ns, info.st_size
    except OSError:
        return None


def _listed_segments(path: pathlib.Path) -> list[str]:
    """The local segments of the playlist at ``path``, in order; none when it is unreadable."""
    try:
        listed = segment_durations(path.read_text())
    except OSError:
        return []
    return [name for name, _ in listed if pathlib.Path(name).name == name]


def _prepare_encoder_restart(command: list[str], previous_segments: set[str]) -> list[str]:
    if previous_segments or "-hls_start_number_source" in command:
        return command
    return _before_output(command, "-hls_start_number_source", "epoch_us")


async def _wait_for_fresh_fast_playlist(
    directory: str,
    name: str,
    process: ManagedProcess,
    previous_marker: tuple[int, int, int] | None,
    *,
    previous_segments: set[str] | None = None,
    minimum_segments: int = 2,
    minimum_seconds: float = 0,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.05,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> bool:
    path = pathlib.Path(directory) / name
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if process.returncode is not None:
            return False
        if is_disconnected is not None and await is_disconnected():
            raise fastapi.HTTPException(499, "Playback request disconnected")
        marker = _playlist_marker(path)
        if (
            marker is not None
            and marker != previous_marker
            and (
                previous_segments is None
                or len(set(_listed_segments(path)) - previous_segments) >= minimum_segments
            )
            and ready_bitrate(directory, name, minimum_segments=minimum_segments)
            and _calc_hls_duration(path) >= minimum_seconds
        ):
            return True
        await sleep(poll_interval_sec)
    return False


# Players start at a fresh playlist's head, and the provider's opening burst fills it
# with many seconds, so a cut spliced after the first worker's output would play them
# all with bars. A cut channel waits for its detector's first keyframe; a cut under way
# before any client is served replaces that worker whole (``_switch_worker``). A
# detector past ``verdict_wait_sec`` is probing for a frame size sent late, which takes
# up to its ten-second give-up; the start goes ahead and a later cut is spliced.
async def _wait_until_servable(
    session_id: str,
    session: FastLiveSession,
    *,
    minimum_segments: int,
    minimum_seconds: float,
    is_disconnected: Callable[[], Awaitable[bool]] | None,
    verdict_wait_sec: float = 2.0,
    poll_interval_sec: float = 0.05,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> ManagedProcess | None:
    """Wait until the current worker is ready, the bars judged, and no cut under way."""
    judged = session.get("judged")
    verdict_deadline: float | None = None
    while True:
        with _transcode_lock:
            _require_current(session_id, session)
            process, name = session["process"], playlist_file(session)
        if process is None:
            raise ValueError("Expected process is not None.")
        ready = await _wait_for_fresh_fast_playlist(
            session["dir"],
            name,
            process,
            None,
            minimum_segments=minimum_segments,
            minimum_seconds=minimum_seconds,
            is_disconnected=is_disconnected,
        )
        with _transcode_lock:
            replaced = session["process"] is not process
            if not (replaced or ready):
                return process
            if not replaced and "pipeline" not in session["live_recovery"].pending:
                now = time.monotonic()
                if verdict_deadline is None:
                    verdict_deadline = now + verdict_wait_sec
                if judged is None or judged.is_set() or now >= verdict_deadline:
                    session.pop("opening", None)
                    return None
        await sleep(poll_interval_sec)


async def _monitor_process(
    process: asyncio.subprocess.Process,
    role: str,
    session_id: str,
) -> None:
    if process.stderr is None:
        raise ValueError("Expected process.stderr is not None.")
    recent: list[str] = []
    while line := await process.stderr.readline():
        recent = (recent + [line.decode(errors="replace").rstrip()])[-10:]
    await process.wait()
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        current = session is not None and process in (
            session.get("process"),
            session.get("detector"),
        )
    if current:
        log.warning(
            "%s exited for %s (code %s): %s",
            role.capitalize(),
            session_id,
            process.returncode,
            " | ".join(recent) or "no stderr",
        )


def _publish_fast_master(session: FastLiveSession) -> None:
    directory = pathlib.Path(session["dir"])
    resolution = session["plan"].resolution
    # Startup publishes only after the worker launch recorded it.
    audio_bitrate = session.get("master_audio_bitrate")
    assert isinstance(audio_bitrate, int)
    _publish(directory / "master.m3u8", master_playlist(resolution, audio_bitrate=audio_bitrate))
    if session.get("closed_captions") is True:
        _publish(
            directory / "low-captions.m3u8",
            closed_caption_master_playlist(resolution, audio_bitrate=audio_bitrate),
        )


def _publish(path: pathlib.Path, content: str) -> None:
    """Replace ``path`` atomically, so a client never reads a partial playlist."""
    temporary = path.with_name(f".{path.name}.tmp")  # pragma: no mutate
    temporary.write_text(content)
    temporary.replace(path)


async def _replace_worker(
    session_id: str,
    session: FastLiveSession,
    *,
    reconnect: bool,
) -> None:
    """Stop the session's worker and append a new one's output after a discontinuity."""
    replacement: ManagedProcess | None = None  # pragma: no mutate[truthiness]
    try:
        with _transcode_lock:
            _require_current(session_id, session)
            old_process = session.get("process")
            old_subscription = session.get("subscription")
            session["process"] = _DeadProcess()
        if old_subscription is not None:
            old_subscription.cancel()
        await _terminate_process(old_process)
        if reconnect:
            await session["relay"].close()
            stream = session["plan"].relay()
            with _transcode_lock:
                _require_current(session_id, session)
                session["relay"] = stream
            await stream.start()

        playlist = pathlib.Path(session["dir"]) / playlist_file(session)
        segments = set(_listed_segments(playlist))
        replacement = await _launch_worker(
            session_id,
            session,
            fresh_relay=reconnect,
            previous_segments=segments,
        )
        # New segments are a new playlist: no older marker to compare.
        if not await _wait_for_fresh_fast_playlist(
            session["dir"],
            playlist.name,
            replacement,
            None,
            previous_segments=segments,
        ):
            raise TimeoutError("low output did not become ready")
    except BaseException:
        with _transcode_lock:
            if session.get("process") is replacement:
                session["process"] = _DeadProcess()
        await _terminate_process(replacement)
        raise


async def _restart_fast_pipeline(
    session_id: str,
    session: FastLiveSession,
    stalled_stage: str,
) -> None:
    """Replace the session's worker; a stalled input also reconnects the relay."""
    recovery = session["live_recovery"]
    try:
        with _transcode_lock:
            if _transcode_sessions.get(session_id) is not session:
                return
            session["watchdog_recovering"] = stalled_stage
        await _replace_worker(session_id, session, reconnect=stalled_stage == "input")
        with _transcode_lock:
            _require_current(session_id, session)
            session["playlist_generation"] = session.get("playlist_generation", 0) + 1
            recovery = recovery.reset_pipeline()
            session["live_recovery"] = recovery
        log.warning(
            "Live watchdog %s recovered pipeline generation %d after %s stalled",
            session_id,
            session.get("playlist_generation", 0),
            stalled_stage,
        )
    except KeyError:
        log.info("Live watchdog %s stopped recovering: the session ended", session_id)
    except OSError:
        log.exception(
            "Live watchdog %s failed to recover the pipeline after %s stalled",
            session_id,
            stalled_stage,
        )
    finally:
        with _transcode_lock:
            if _transcode_sessions.get(session_id) is session:
                session["live_recovery"] = recovery.finish_restart("pipeline")
                session.pop("watchdog_recovering", None)


def _cutter(session: FastLiveSession) -> CropTracker | None:
    """The tracker whose picture a cut channel's worker cuts; None to cut nothing."""
    tracker = session.get("crop_tracker")
    if session["plan"].bars != "cut" or tracker is None or tracker.picture.is_full:
        return None
    return tracker


# The size is the detector's: some H.264 channels send their parameter sets seconds
# into the stream, after the keyframe a worker's sample starts at.
def _cut(
    session: FastLiveSession,
    source: MediaInfo | None,
) -> tuple[CropBox | None, MediaInfo | None]:
    """The picture a worker of ``source`` cuts, and ``source`` sized to cut it from."""
    cutter = _cutter(session)
    if cutter is None or source is None:
        return None, source
    width, height = cutter.size
    return cutter.picture, replace(source, width=width, height=height)


def _set_crop(session: FastLiveSession, crop: CropBox | None) -> None:
    """Record the picture the session's worker now cuts; the caller holds the lock."""
    if crop is None:
        session.pop("crop", None)
    else:
        session["crop"] = crop


async def _recut(session_id: str, session: FastLiveSession) -> None:
    """Re-encode the session at its channel's new picture; the caller held the pipeline."""
    try:
        if await _switch_worker(
            session_id,
            session,
            session.get("audio_info"),
            rendition=session.get("rendition", "low"),
        ):
            buffered = session.get("viewer_buffer")
            log.info(
                "Fast-start session %s cut its picture to %s%s",
                session_id,
                session.get("crop") or "the whole frame",
                ""
                if buffered is None
                else f"; a viewer last had {buffered:.1f}s buffered before it",
            )
        else:
            log.warning(
                "Fast-start session %s could not cut its picture: its worker fell behind",
                session_id,
            )
    except KeyError:
        return
    except OSError as error:
        log.warning("Fast-start session %s could not cut its picture: %s", session_id, error)
    finally:
        with _transcode_lock:
            if _transcode_sessions.get(session_id) is session:
                session["live_recovery"] = session["live_recovery"].finish_restart("pipeline")


# A fresh relay may start on a new source clock, so its segments need a new origin;
# segments already listed keep the dates the old origin gave them.
async def _restart_session_clock(
    session_id: str,
    session: TranscodeSession,
    origin_pts: float | None,
    origin_time: float,
) -> None:
    """Date the old worker's segments, then move the clock to the new relay."""
    with contextlib.suppress(OSError):
        content = (pathlib.Path(session["dir"]) / playlist_file(session)).read_text()
        await asyncio.to_thread(dated_fast_playlist, session_id, content)
    with _transcode_lock:
        _require_current(session_id, session)
        session.update(origin_pts=origin_pts, origin_time=origin_time)


def _log_watchdog_delay(
    session_id: str,
    session: TranscodeSession,
    action: Literal["pipeline"],
    now: float,
) -> None:
    if now - session.get("pipeline_restart_log_at", float("-inf")) >= 30:
        log.warning(
            "Live watchdog %s is delaying %s recovery because its restart budget is cooling down",
            session_id,
            action,
        )
        session["pipeline_restart_log_at"] = now


async def _check_fast_live_session(session_id: str, session: TranscodeSession) -> None:
    if not _is_fast_live(session):
        raise KeyError("live_recovery")
    await asyncio.to_thread(_drop_unserved_segments, session_id, session)
    recovery = session["live_recovery"]
    now = time.monotonic()

    stream = session["relay"]
    # A recording's URL names its start: reconnecting would replay what was shown. It
    # ends with its relay, early when the connection dropped; its workers then finish.
    recording = session["plan"].recording
    if recording and stream.finished:
        if stream.error is not None and not session.get("recording_cut_short", False):
            session["recording_cut_short"] = True
            log.warning("Recording %s ended early: %s", session_id, stream.error)
        return
    input_alive = not stream.finished
    stale_after = session.get("watchdog_stale_after", 10)
    last_byte_at = stream.stats.last_byte_at
    input_ready = last_byte_at is not None and time.time() - last_byte_at <= stale_after
    low_alive = _is_process_alive(session.get("process"))
    playlist = playlist_file(session)
    low_ready = bool(low_alive and ready_bitrate(session["dir"], playlist, max_age=stale_after))

    recovery, input_stalled = recovery.stalled("input", input_alive, input_ready, now)
    input_stalled = input_stalled and not recording
    recovery, low_stalled = recovery.stalled("low", low_alive, low_ready, now)
    session["live_recovery"] = recovery
    if not (input_stalled or low_stalled):
        return
    stage = "input" if input_stalled else "low output"
    recovery, permitted = recovery.permit_restart("pipeline", now)
    session["live_recovery"] = recovery
    if permitted:
        await _restart_fast_pipeline(session_id, session, stage)
    elif "pipeline" in recovery.pending:
        return
    elif recovery.exhausted("pipeline", now):
        # Clients keep a session alive by polling it; without a pipeline it
        # would be reused until the window allows another restart.
        log.error(
            "Live watchdog %s stopped the session: %s stalled and its restart budget is spent",
            session_id,
            stage,
        )
        await stop_session(session_id, force=True)
    else:
        _log_watchdog_delay(session_id, session, "pipeline", now)


async def _watch_fast_live(
    session_id: str,
    *,
    watchdog_interval_sec: float = 2.0,
    heartbeat_timeout_sec: float = 30.0,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> None:
    while True:
        await sleep(watchdog_interval_sec)
        with _transcode_lock:
            session = _transcode_sessions.get(session_id)
            if session is None:
                return
            recently_accessed = time.time() - session.get("last_access", 0) <= heartbeat_timeout_sec
        if not recently_accessed:
            continue
        try:
            await _check_fast_live_session(session_id, session)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Live watchdog %s failed while checking pipeline health", session_id)


def _retire_session(session: TranscodeSession) -> list[ManagedProcess | None]:
    """Cancel the session's watchdog and list the processes to terminate."""
    task = session.get("watchdog_task")
    # The watchdog stops a session it cannot restart; it must finish that stop.
    if task is not None and task is not asyncio.current_task():
        task.cancel()
    # A cached VOD session's resume launches its next detector. An ffmpeg launching to
    # replace its process finds it gone and stops (``_adopt``).
    process, session["process"] = session["process"], None
    return [process, session.pop("detector", None)]


async def _start_or_reuse(
    url: str,
    content_type: ContentType,
    series_id: str | None,
    episode_id: int | None,
    series_name: str,
    deinterlace_fallback: bool,
    username: str,
    source_id: str,
    user_max_streams: int,
    source_max_streams: int,
    bandwidth_saver: bool,
    is_disconnected: Callable[[], Awaitable[bool]] | None,
    audio_passthrough: bool,
    min_segments: int,
    position: float,
) -> TranscodeResponse:
    """Reuse the URL's session or start one; callers hold the URL's startup guard."""
    # A quality change replaces the current stream; release its slot first.
    existing = _get_existing_session(url)
    if existing is not None:
        owner = existing.session.get("username")
        if bandwidth_saver:
            if owner != username:
                raise fastapi.HTTPException(404, "Session not found")
            await stop_session(existing.session_id, force=True)
            existing = None
        elif not audio_passthrough and existing.session.get("audio_passthrough") is True:
            # This client cannot decode the session's Dolby audio.
            if owner != username:
                raise fastapi.HTTPException(409, "This stream is playing on another device.")
            await stop_session(existing.session_id, force=True)
            existing = None

    if existing is not None and existing.is_valid:
        if existing.session.get("fast_start") is True:
            if existing.session.get("username") != username:
                raise fastapi.HTTPException(404, "Session not found")
            touch_session(existing.session_id)
            return _adaptive_session_response(existing.session_id)
        if (
            content_type != "live"
            and existing.session.get("username") == username
            and existing.session.get("audio_lang") != _audio_lang(username)
        ):
            # Its segments carry another audio track; restart at the same position.
            log.info("Restarting session %s for audio language", existing.session_id)
            await stop_session(existing.session_id, force=True)
            existing = None
        elif content_type != "live":
            log.info("Found valid existing VOD session %s", existing.session_id)
            result = await _reuse_vod_session(existing.session_id, url, position)
            if result:
                with _transcode_lock:
                    if (admitted := _transcode_sessions.get(existing.session_id)) is not None:
                        admitted["guests"] = admitted.get("guests", frozenset()) | {username}
                return result

    if existing is not None:
        log.info("Cleaning up invalid session %s", existing.session_id)
        await stop_session(existing.session_id, force=True)

    # Limits count upstream connections, so only a new session is checked; a
    # reused one already holds its slot.
    if username:
        error = await enforce_stream_limits(
            username,
            source_id,
            user_max_streams,
            source_max_streams,
        )
        if error is not None:
            raise fastapi.HTTPException(status_code=429, detail=error)

    # A movie reopens at each seek and recut; one its server cannot seek would replay
    # from its start, so it is read once, as a broadcast is.
    movie_as_recording = (
        content_type != "live"
        and not is_hls_url(url)
        and not await asyncio.to_thread(_seekable, url, source_id)
    )
    if content_type == "live" or movie_as_recording:
        return await _start_fast_live(
            url,
            username,
            source_id,
            deinterlace_fallback,
            bandwidth_saver=bandwidth_saver,
            is_disconnected=is_disconnected,
            audio_passthrough=audio_passthrough,
            min_segments=min_segments,
            movie=movie_as_recording,
        )

    # A cached probe makes the start fast; if the source changed since, or the episode
    # differs from the series probe it shared, ffmpeg rejects the stale facts, so
    # re-probe and retry once.
    probe_was_cached = has_cached_probe(url, series_id)
    try:
        return await _do_start_transcode(
            url,
            content_type,
            series_id,
            episode_id,
            position,
            series_name,
            deinterlace_fallback,
            username,
            source_id,
            audio_passthrough=audio_passthrough,
        )
    except fastapi.HTTPException:
        if not probe_was_cached:
            raise
        log.info("Transcode failed on a cached probe, re-probing and retrying")
        return await _do_start_transcode(
            url,
            content_type,
            series_id,
            episode_id,
            position,
            series_name,
            deinterlace_fallback,
            username,
            source_id,
            audio_passthrough=audio_passthrough,
            use_probe_cache=False,  # pragma: no mutate[truthiness]
        )


@dataclass(kw_only=True, slots=True, frozen=True)
class _StartupGuard:
    """Serializes one URL's lookup-or-start; removed when no request holds it."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


@contextlib.asynccontextmanager
async def _url_startup(url: str) -> AsyncGenerator[None]:
    guard = _startup_guards.setdefault(url, _StartupGuard())
    _startup_guards[url] = replace(guard, users=guard.users + 1)
    try:
        async with guard.lock:
            yield
    finally:
        guard = _startup_guards[url]
        if guard.users == 1:
            del _startup_guards[url]
        else:
            _startup_guards[url] = replace(guard, users=guard.users - 1)


class _SessionInfo(TypedDict, total=False):
    """The session.json a VOD session persists for recovery after restart."""

    session_id: Required[str]
    url: str
    is_vod: bool
    started: float
    subtitles: list[StoredSubtitle | int]
    subtitle_indices: list[int]
    duration: float
    seek_offset: float
    series_id: str | None
    episode_id: int | None
    username: str
    source_id: str
    audio_passthrough: bool
    audio_lang: str
    probe: CachedProbe
    crop: CachedCrop
    plan: Required[CachedVodPlan]


async def _finish_recording(
    recording: LiveRecording,
    subscription: Subscription,
    directory: pathlib.Path,
) -> None:
    """Keep the recorder's stderr in ffmpeg.log; once it exits, stop feeding it."""
    process = recording.process
    if process.stderr is None:
        raise ValueError("Expected process.stderr is not None.")
    with (directory / "ffmpeg.log").open("ab") as log_file:
        while line := await process.stderr.readline():
            log_file.write(line)
    await process.wait()
    subscription.cancel()
    _recordings.discard(recording)


# A ``movie`` (one its server cannot seek) and an archive play as recordings: their
# files are read once, at the pace they play. A movie cuts as movies are set to.
async def _start_fast_live(
    url: str,
    username: str,
    source_id: str,
    deinterlace: bool,
    *,
    bandwidth_saver: bool = False,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    audio_passthrough: bool = False,
    min_segments: int = 2,
    movie: bool = False,
    watchdog_stale_floor_sec: float = 45.0,
) -> TranscodeResponse:
    """One upstream reader (the relay), one worker, one session/stream slot."""
    settings = get_settings()
    session_id = str(uuid.uuid4())
    directory = tempfile.mkdtemp(prefix=f"netv_transcode_{session_id}_", dir=get_transcode_dir())
    started = time.time()
    try:
        plan = _FastLivePlan(
            source_url=await asyncio.to_thread(_relay_url, url, source_id),
            source_id=source_id,
            user_agent=get_user_agent(),
            hw=settings["transcode_hw"],
            resolution=_live_resolution(settings, bandwidth_saver=bandwidth_saver),
            deinterlace=deinterlace,
            bandwidth_saver=bandwidth_saver,
            audio_passthrough=audio_passthrough,
            audio_lang=_audio_lang(username),
            dvr=settings["live_dvr_mins"] > 0,
            bars=settings["bars_vod" if movie else "bars_live"],
            recording=movie or _is_archive_url(url),
        )
        session: FastLiveSession = {
            "dir": directory,
            "process": None,
            "started": started,
            "last_access": started,
            "url": url,
            "is_vod": False,
            "username": username,
            "source_id": source_id,
            "bandwidth_saver": bandwidth_saver,
            "playback_policy": PlaybackPolicy(bandwidth_saver=bandwidth_saver),
            "live_recovery": LiveRecoveryPolicy(),
            # Full-quality requirement a saver session must sustain to recover.
            "recovery_bitrate": live_video_bitrates(settings["max_resolution"]).peak * 1.1,
            "fast_start": True,
            "viewers": {},
            "viewer_joined": asyncio.Event(),
            "playlist_generation": 0,
            "playback_buffer_seconds": 12.0,
            "closed_captions": False,
            "plan": plan,
            "relay": plan.relay(),
            # Conservative until the probe settles it, so AAC-only clients never
            # reuse a session that may start copying Dolby.
            "audio_passthrough": audio_passthrough,
            "subtitles": [],
            "duration": 0,
            "seek_offset": 0,
        }
        if plan.bars == "cut":
            session["judged"] = asyncio.Event()
        with _transcode_lock:
            _transcode_sessions[session_id] = session
            _url_to_session[url] = session_id
        await session["relay"].start()
        await _launch_worker(
            session_id,
            session,
            fresh_relay=True,
            previous_segments=None,
        )
        first_byte_at = session["relay"].stats.first_byte_at or started
        # A source that went silent between bursts before needs output that bridges it.
        hints = await asyncio.to_thread(relay_hints)
        burst_gap = hints["recurring_gaps"].get(parse.urlsplit(plan.source_url).netloc, 0.0)
        log.info(
            "Fast-start session %s: first byte after %.2fs, worker launched after %.2fs",
            session_id,
            first_byte_at - started,
            time.time() - started,
        )
        failed = await _wait_until_servable(
            session_id,
            session,
            minimum_segments=min_segments,
            minimum_seconds=burst_gap,
            is_disconnected=is_disconnected,
        )
        if failed is not None:
            log.error(
                "Fast-start session %s failed waiting for %s after %.2fs (exit=%s, upstream=%s)",
                session_id,
                playlist_file(session),
                time.time() - started,
                failed.returncode,
                session["relay"].error or "open",
            )
            raise fastapi.HTTPException(500, "Fast-start stream failed to become ready")
        content = (pathlib.Path(directory) / playlist_file(session)).read_text()
        # Clients hold two of the longest waits for new output: a segment, or a burst gap.
        reserve, playback_buffer = live_buffer_durations(
            [burst_gap, *(duration for _, duration in segment_durations(content))],
        )
        with _transcode_lock:
            _require_current(session_id, session)
            session["watchdog_stale_after"] = max(watchdog_stale_floor_sec, reserve + 2)
            session["playback_buffer_seconds"] = playback_buffer
            session["watchdog_task"] = _spawn_background_task(_watch_fast_live(session_id))
        log.info(
            "Fast-start session %s ready at %s after %.2fs with %.1fs playback buffer",
            session_id,
            plan.resolution,
            time.time() - started,
            playback_buffer,
        )
        _publish_fast_master(session)
        source = session.get("audio_info")
        if plan.upscales(source):
            _spawn_background_task(_upgrade_to_upscale(session_id, session, source))
        return _adaptive_session_response(session_id)
    except BaseException:
        # Stopping a fast-start session always forces: it has no cached slot to keep.
        await stop_session(session_id)
        await asyncio.to_thread(shutil.rmtree, directory, ignore_errors=True)
        raise


# Nothing before a keyframe decodes, so starting there costs no picture and makes the
# probe and the worker's own stream analysis nearly instant. A fresh relay also starts
# the session clock.
async def _launch_worker(
    session_id: str,
    session: FastLiveSession,
    *,
    fresh_relay: bool,
    previous_segments: set[str] | None,
) -> asyncio.subprocess.Process:
    """Launch the worker that suits the source, fed from the relay's last keyframe."""
    stream = session["relay"]
    plan = session["plan"]
    started = time.time()
    sample = await _wait_for_keyframe(stream)
    received = stream.stats.bytes_received
    path = pathlib.Path(session["dir"]) / "probe.ts"
    await asyncio.to_thread(path.write_bytes, sample)
    # Captions only shape the master playlist, published once the worker is ready.
    captions = asyncio.ensure_future(asyncio.to_thread(probe_closed_captions, str(path)))
    source = await asyncio.to_thread(probe_segment, str(path))
    remember_probe(session["url"], source)
    source = with_audio_language(source, plan.audio_lang)
    if fresh_relay:
        history = stream.history()
        origin_time = stream.stats.first_byte_at or time.time()
        await _restart_session_clock(session_id, session, first_video_pts(history), origin_time)
    # A source unprobed cannot be cut; the detector's next keyframe tries again.
    crop, cut_from = _cut(session, source)
    cmd, role = plan.worker(
        session["dir"],
        cut_from,
        restarting=previous_segments is not None,
        rendition=session.get("rendition", "low"),
        output=session.get("output"),
        grid_offset=_grid_offset(sample),
        crop=crop,
    )
    if previous_segments is not None:
        cmd = _prepare_encoder_restart(cmd, previous_segments)
    try:
        process = await _launch_ffmpeg(cmd, stdin=asyncio.subprocess.PIPE)
    except BaseException:
        captions.cancel()
        raise
    try:
        with _transcode_lock:
            _require_current(session_id, session)
            if process.stdin is None:
                raise ValueError("Expected process.stdin is not None.")
            session["process"] = process
            session["subscription"] = stream.subscribe(
                process.stdin,
                replay=_since(stream, sample, received),
            )
            if previous_segments is None:
                session["opening"] = sample, received
            _set_crop(session, crop)
            session["audio_info"] = source
            session["audio_passthrough"] = uses_audio_passthrough(source, plan.audio_passthrough)
            session["master_audio_bitrate"] = surround_audio_bitrate(source, plan.audio_passthrough)
        _spawn_background_task(_monitor_process(process, role, session_id))
        # Each relay gets a detector: a reconnect's new relay ends the old one's input.
        if fresh_relay and plan.bars != "show":
            _spawn_background_task(_launch_detector(session_id, session))
        closed_captions = await captions
        with _transcode_lock:
            _require_current(session_id, session)
            session["closed_captions"] = closed_captions
    except BaseException:
        captions.cancel()
        await _terminate_process(process)
        raise
    log.info(
        "Fast-start session %s probed from its keyframe in %.2fs and launched its %s%s",
        session_id,
        time.time() - started,
        role,
        " (embedded captions)" if closed_captions else "",
    )
    return process


def _detect_vod_bars(session_id: str) -> None:
    """Follow a VOD session's black bars, unless shown or already followed."""
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if (
            session is None
            or not _vod_plan(session).encoding.detects_bars
            or _is_process_alive(session.get("detector"))
        ):
            return
    _spawn_background_task(_launch_detector(session_id, session))


# A live detector starts from the relay's earliest keyframe: the seconds a shape must
# hold before it is cropped are often already buffered. It probes that replay for the
# frame size, a second at a time as it grows: some H.264 channels send their parameter
# sets seconds into the stream, so the worker's one-keyframe sample can lack them. A VOD
# session's detector reads the source video its ffmpegs copy (``_source_output``).
async def _launch_detector(
    session_id: str,
    session: TranscodeSession,
    *,
    size_attempts: int = 10,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> None:
    """Follow the session's black bars in a process of its own."""
    path = pathlib.Path(session["dir"]) / "detector.ts"
    # A live session and its relay's byte count when the sample was taken; a VOD
    # session's detector reads no relay.
    relay: tuple[FastLiveSession, int] | None = None
    for attempt in range(size_attempts):
        if attempt:
            await sleep(1.0)
        if _is_fast_live(session):
            stream = session["relay"]
            history = stream.history()
            sample = keyframe_replay(history, earliest=True) or history
            relay = session, stream.stats.bytes_received
        else:
            sample = await asyncio.to_thread(_first_segment, session["dir"])
        try:
            await asyncio.to_thread(path.write_bytes, sample)
        except FileNotFoundError:  # A failed start removed the session's directory.
            return
        source = await asyncio.to_thread(probe_segment, str(path))
        if source is not None and source.width and source.height:
            break
    else:
        log.warning("Session %s finds no bars: no frame size was probed", session_id)
        return
    process = await _launch_ffmpeg(
        detector_command(),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    if process.stdin is None:
        raise ValueError("Expected process.stdin is not None.")
    # A reconnected relay's detector keeps the picture found, which a cut channel's
    # worker already cuts.
    tracker = _sized_tracker(session, source.width, source.height, source.aspect)
    with _transcode_lock:
        current = _transcode_sessions.get(session_id) is session
        if current:
            session["detector"] = process
            session["crop_tracker"] = tracker
            if relay is not None:
                live, received = relay
                stream = live["relay"]
                live["detector_subscription"] = stream.subscribe(
                    process.stdin,
                    replay=_since(stream, sample, received),
                )
    if not current:
        # The session stopped while the detector launched.
        await _terminate_process(process)
        return
    _spawn_background_task(_follow_detections(session_id, session, process, tracker))
    if not _is_fast_live(session):
        _spawn_background_task(_feed_segments(session_id, session, process))


# Detections are measured in their frames: a stream changing frame size (a movie's intro,
# an SD advertisement in an HD channel) gets a tracker of the new size.
def _sized_tracker(
    session: TranscodeSession,
    width: int,
    height: int,
    aspect: float,
) -> CropTracker:
    """The session's tracker when it measures ``width`` x ``height`` frames, else a new one."""
    tracker = session.get("crop_tracker")
    if tracker is not None and tracker.size == (width, height):
        return tracker
    return CropTracker(
        width=width,
        height=height,
        aspect=aspect,
        shapes=learned_shapes(
            session["url"],
            series_id=session.get("series_id"),
            episode_id=session.get("episode_id"),
        ),
    )


def _first_segment(directory: str) -> bytes:
    """The first source segment a VOD session's ffmpeg copied; empty before one is readable."""
    names = _listed_segments(pathlib.Path(directory) / _SOURCE_PLAYLIST)
    try:
        return (pathlib.Path(directory) / names[0]).read_bytes() if names else b""
    except OSError:
        return b""


# Each is deleted once read: nothing else reads them.
async def _feed_segments(
    session_id: str,
    session: TranscodeSession,
    process: asyncio.subprocess.Process,
    *,
    poll_interval_sec: float = 1.0,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> None:
    """Write each source segment the session's ffmpegs copy, once, to the detector's stdin."""
    stdin = process.stdin
    if stdin is None:
        raise ValueError("Expected process.stdin is not None.")
    playlist = pathlib.Path(session["dir"]) / _SOURCE_PLAYLIST
    fed: set[str] = set()
    try:
        while process.returncode is None:
            with _transcode_lock:
                if _transcode_sessions.get(session_id) is not session:
                    return
            for name in await asyncio.to_thread(_listed_segments, playlist):
                if name in fed:
                    continue
                fed.add(name)
                segment = await asyncio.to_thread(_read_segment, playlist.parent / name)
                if segment is None:
                    continue
                stdin.write(segment)
                await stdin.drain()
            await sleep(poll_interval_sec)
    except OSError:  # The detector exited.
        return
    finally:
        stdin.close()


def _read_segment(path: pathlib.Path) -> bytes | None:
    """The segment at ``path``, which is deleted; None once gone."""
    try:
        segment = path.read_bytes()
    except OSError:
        return None
    path.unlink(missing_ok=True)
    return segment


# Re-cut on a change.
#
# Its log shares its stdout (``detector_command``); its last lines explain an exit.
async def _follow_detections(
    session_id: str,
    session: TranscodeSession,
    process: asyncio.subprocess.Process,
    tracker: CropTracker,
) -> None:
    """Feed the detector's detections to ``tracker`` until it exits."""
    if process.stdout is None:
        raise ValueError("Expected process.stdout is not None.")
    reader = DetectionReader()
    recent: list[str] = []
    while line := await process.stdout.readline():
        if (detection := reader.feed(line)) is None:
            if not line.startswith((b"lavfi.", b"frame:", b"[Parsed_")):
                recent = (recent + [line.decode(errors="replace").rstrip()])[-10:]
            continue
        if detection.width and (detection.width, detection.height) != tracker.size:
            log.info(
                "Session %s frames changed from %dx%d to %dx%d",
                session_id,
                *tracker.size,
                detection.width,
                detection.height,
            )
            tracker = _sized_tracker(session, detection.width, detection.height, detection.aspect)
            with _transcode_lock:
                if _transcode_sessions.get(session_id) is session:
                    session["crop_tracker"] = tracker
        before = tracker.picture
        tracker.feed(detection)
        if tracker.picture != before:
            log.info(
                "Session %s detected %s at %.1fs: picture %s",
                session_id,
                detection,
                detection.pts,
                tracker.picture,
            )
        if _is_fast_live(session):
            if _recut_due(session_id, session):
                _spawn_background_task(_recut(session_id, session))
            judged = session.get("judged")
            if judged is not None and (tracker.settled or not tracker.picture.is_full):
                judged.set()
        elif _vod_recut_due(session_id, session, tracker):
            _spawn_background_task(_recut_vod(session_id, session))
    _spawn_background_task(_report_detector_exit(session_id, session, process, recent))


async def _report_detector_exit(
    session_id: str,
    session: TranscodeSession,
    process: asyncio.subprocess.Process,
    recent: list[str],
) -> None:
    """Log a session's detector exiting: the session plays on, so only the log shows it."""
    await process.wait()
    with _transcode_lock:
        current = (
            _transcode_sessions.get(session_id) is session and session.get("detector") is process
        )
    if current:
        log.warning(
            "Bar detector exited for %s (code %s): %s",
            session_id,
            process.returncode,
            " | ".join(recent) or "no output",
        )


def _vod_recut_due(session_id: str, session: TranscodeSession, tracker: CropTracker) -> bool:
    """Whether a cut VOD session must continue at its tracker's new picture."""
    with _transcode_lock:
        if (
            _transcode_sessions.get(session_id) is not session
            or session.get("recutting", False)
            # Only measured bars move a cut: a shape standing in for a dark scene's
            # tells nothing the start's learned shape did not.
            or not tracker.settled
            or tracker.picture == session.get("picture", CropBox())
        ):
            return False
        session["recutting"] = True
        return True


# Its playlist keeps every segment a player may have listed; new ones follow its end, as
# a resume's do. A seek or resume meanwhile waits, then replaces this ffmpeg in turn.
async def _recut_vod(session_id: str, session: TranscodeSession) -> None:
    """Continue a cut VOD session's playlist at its tracker's picture."""
    try:
        async with _vod_restart(session_id):
            with _transcode_lock:
                tracker = session.get("crop_tracker")
                if (
                    _transcode_sessions.get(session_id) is not session
                    or tracker is None
                    or session.get("finished", False)
                    or not _is_process_alive(session["process"])
                ):
                    return
                picture = tracker.picture
                session["picture"] = picture
                snapshot = session.copy()
            media_info = await _vod_probe(snapshot)
            # Sized by the detector, as a live cut is: a probe may find no frame size.
            width, height = tracker.size
            if media_info is not None:
                media_info = replace(media_info, width=width, height=height)
            crop = (
                None if media_info is None else encoder_crop(replace(media_info, shapes=(picture,)))
            )
            with _transcode_lock:
                if crop is None:
                    session.pop("crop", None)
                else:
                    session["crop"] = crop
                snapshot = session.copy()
            await asyncio.to_thread(_write_session_info, session_id, snapshot, media_info)
            end = snapshot.get("seek_offset", 0) + await asyncio.to_thread(
                _calc_hls_duration,
                pathlib.Path(snapshot["dir"]) / "stream.m3u8",
            )
            source = await asyncio.to_thread(
                resolve_hls_master_playlist,
                snapshot["url"],
                _session_source(snapshot),
            )
            await _play_from(
                session_id,
                snapshot,
                source,
                end,
                media_info,
                role="Recut",
                continuing=True,
            )
        log.info("VOD session %s cut its picture to %s from %.1fs", session_id, crop, end)
    except (fastapi.HTTPException, OSError) as error:
        log.warning("VOD session %s could not cut its picture: %s", session_id, error)
    finally:
        with _transcode_lock:
            session.pop("recutting", None)


def _vod_restart(session_id: str) -> asyncio.Lock:
    """The lock a VOD session's ffmpeg replacements take turns by."""
    with _transcode_lock:
        lock = _vod_restarts.get(session_id)
        if lock is None:
            lock = _vod_restarts[session_id] = asyncio.Lock()
        return lock


def _recut_due(session_id: str, session: FastLiveSession) -> bool:
    """Whether a cut channel's worker must re-encode at its tracker's new picture."""
    with _transcode_lock:
        if _transcode_sessions.get(session_id) is not session:
            return False
        cutter = _cutter(session)
        if (None if cutter is None else cutter.picture) == session.get("crop"):
            return False
        # A replacement already under way, the watchdog's or a cut, cuts the picture
        # current when it launches; the next keyframe checks again.
        recovery, held = session["live_recovery"].hold("pipeline")
        if held:
            session["live_recovery"] = recovery
        return held


def _grid_offset(replay: bytes) -> float:
    """Source time of a worker's first frame, modulo one second; 0 without one."""
    pts = first_video_pts(replay)
    return 0.0 if pts is None else pts % 1


async def _wait_for_keyframe(stream: Relay, *, max_bytes: int = 4 << 20) -> bytes:
    """Wait until the relay holds a video keyframe and return the stream from it."""
    while True:
        history = stream.history()
        if (replay := keyframe_replay(history)) is not None:
            return replay
        if stream.finished or len(history) >= max_bytes:
            return history
        await stream.wait_for_bytes(len(history) + 1)


# Panels serve every live channel at both ``.m3u8`` and ``.ts``. The TS stream has no
# playlist or redirect round trips and needs no remuxer; it measured 2.5-4.3 s to
# playable output against 5.8-10.3 s through HLS.
def _relay_url(url: str, source_id: str) -> str:
    """The URL the relay reads: an Xtream live stream as one continuous MPEG-TS stream."""
    if url.endswith(".m3u8") and live_ts_offered(source_id):
        return url.removesuffix(".m3u8") + ".ts"
    return url


def _live_resolution(settings: ServerSettings, *, bandwidth_saver: bool) -> MaxResolution:
    """The resolution a live worker encodes: the configured maximum, or at most 720p for saver."""
    maximum = settings["max_resolution"]
    if bandwidth_saver and maximum != "480p":
        return "720p"
    return maximum


# A worker's keyframe grid is computed from its replay's first frame, so it must get
# that replay, not a newer keyframe that arrived while it launched.
def _since(stream: Relay, replay: bytes, received: int) -> bytes:
    """``replay`` plus the bytes the relay received after it was taken."""
    arrived = stream.stats.bytes_received - received
    return replay + stream.history()[-arrived:] if arrived else replay


# TensorRT takes seconds to load, so playback starts on the plain worker. The upscaled
# rendition replaces it at the next playlist generation.
async def _upgrade_to_upscale(
    session_id: str,
    session: FastLiveSession,
    source: MediaInfo | None,
) -> None:
    """Run the AI Upscale worker beside the fast one; serve it once it has caught up."""
    try:
        if await _switch_worker(session_id, session, source, rendition="up"):
            log.info("Fast-start session %s switched to its AI Upscale rendition", session_id)
        else:
            log.warning(
                "Fast-start session %s keeps its plain rendition: AI Upscale failed",
                session_id,
            )
    except KeyError:
        log.info("Fast-start session %s ended before AI Upscale caught up", session_id)


# The new worker starts at the relay's last keyframe, which can be seconds past where
# the old one's output has got to; a switch waits until the two overlap, so the old
# playlist ends where a new segment starts, on the shared keyframe grid.
# Serve its playlist from where the old ends. Before any client is served, the new
# worker starts at the old one's keyframe instead and its playlist replaces the old.
async def _switch_worker(
    session_id: str,
    session: FastLiveSession,
    source: MediaInfo | None,
    *,
    rendition: Rendition,
) -> bool:
    """Run a new worker beside the session's."""
    stream = session["relay"]
    directory = session["dir"]
    history = stream.history()
    with _transcode_lock:
        opening = session.get("opening")
        output = _new_output(session, rendition)
    replay, received = opening or (keyframe_replay(history) or history, stream.stats.bytes_received)
    crop, cut_from = _cut(session, source)
    cmd, role = session["plan"].worker(
        directory,
        cut_from,
        restarting=False,  # pragma: no mutate[truthiness]
        rendition=rendition,
        output=output,
        grid_offset=_grid_offset(replay),
        crop=crop,
    )
    process = await _launch_ffmpeg(cmd, stdin=asyncio.subprocess.PIPE)
    subscription: Subscription | None = None
    switched = False  # pragma: no mutate[truthiness]
    try:
        if process.stdin is None:
            raise ValueError("Expected process.stdin is not None.")
        subscription = stream.subscribe(process.stdin, replay=_since(stream, replay, received))
        _spawn_background_task(_monitor_process(process, role, session_id))
        launched = time.monotonic()
        if not await _wait_for_fresh_fast_playlist(directory, f"{output}.m3u8", process, None):
            return False
        published = time.monotonic()
        if opening is None and not await _caught_up(
            directory,
            playlist_file(session),
            f"{output}.m3u8",
            process,
        ):
            return False
        # Where a switch's seconds go, for the bars shown until it lands.
        log.info(
            "Fast-start session %s %s %s published after %.1fs, overlapped after %.1fs more",  # pragma: no mutate[diagnostic-text]
            session_id,
            role,
            output,
            published - launched,
            time.monotonic() - published,
        )
        # Snapshot what clients are served before stopping the old worker: a stopped
        # worker flushes a short last segment, and published sequence numbers stay fixed.
        served = None if opening else _served_playlist(session)
        with _transcode_lock:
            _require_current(session_id, session)
            old_process, old_subscription = session["process"], session.get("subscription")
            session.update(
                process=process,
                subscription=subscription,
                rendition=rendition,
                retired=[*session.get("retired", []), session.get("output", "low")],
                output=output,
                playlist_generation=session.get("playlist_generation", 0) + 1,
            )
            if served is not None:
                session["splice_low"] = served
            session.pop("splice_point", None)
            _set_crop(session, crop)
        switched = True
        if old_subscription is not None:
            old_subscription.cancel()
        await _terminate_process(old_process)
        return True
    finally:
        if not switched:
            if subscription is not None:
                subscription.cancel()
            await _terminate_process(process)


def _new_output(session: FastLiveSession, rendition: Rendition) -> str:
    """A playlist name no worker of the session wrote or holds: the rendition's, then numbered."""
    taken = {session.get("output", "low"), *session.get("retired", [])}
    names = (f"{rendition}{n or ''}" for n in itertools.count())
    return next(
        name
        for name in names
        if name not in taken and not (pathlib.Path(session["dir"]) / f"{name}.m3u8").exists()
    )


async def _caught_up(
    directory: str,
    old: str,
    new: str,
    process: ManagedProcess,
    *,
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.2,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> bool:
    """Wait until the new worker's playlist ``new`` overlaps the end of ``old``."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline and process.returncode is None:
        old_text, new_text = [
            await asyncio.to_thread((pathlib.Path(directory) / name).read_text)
            for name in (old, new)
        ]
        old_end = playlist_end_pts(directory, old_text)
        new_start = playlist_start_pts(directory, new_text)
        new_end = playlist_end_pts(directory, new_text)
        if (
            old_end is not None
            and new_start is not None
            and new_end is not None
            and new_start <= old_end <= new_end
        ):
            return True
        await sleep(poll_interval_sec)
    return False


async def _prestart(
    url: str,
    username: str,
    source_id: str,
    deinterlace_fallback: bool,
    user_max_streams: int,
    source_max_streams: int,
) -> None:
    try:
        response = await start_transcode(
            url,
            "live",
            deinterlace_fallback=deinterlace_fallback,
            username=username,
            source_id=source_id,
            user_max_streams=user_max_streams,
            source_max_streams=source_max_streams,
            min_segments=1,
        )
    except fastapi.HTTPException as error:
        log.info("Live prestart did not start: %s", error.detail)
        return
    except KeyError:
        log.info("Live prestart ended before it started")
        return
    # Not a viewer itself: a page that never asks for the stream lets it stop.
    if "viewer_id" in response:
        await stop_session(response["session_id"], viewer=response["viewer_id"])


def _audio_lang(username: str) -> str:
    """The user's preferred audio language; "" plays the file's default track."""
    return load_user_settings(username)["audio_lang"] if username else ""


def _user_audio(media_info: MediaInfo | None, username: str) -> MediaInfo | None:
    """``media_info`` playing the audio track in the user's preferred language."""
    return with_audio_language(media_info, _audio_lang(username))


# An archive's URL names one airing, which no later session plays.
def _remember_shapes(session: TranscodeSession) -> None:
    """Cache the shapes the session's detector approved, for later sessions of its URL."""
    tracker = session.get("crop_tracker")
    if tracker is None or _is_archive_url(session["url"]):
        return
    remember_shapes(
        session["url"],
        list(tracker.shapes),
        series_id=session.get("series_id"),
        episode_id=session.get("episode_id"),
    )


async def _stop_if_unwatched(url: str) -> None:
    existing = _get_existing_session(url)
    if existing is not None and _is_fast_live(existing.session) and not existing.session["viewers"]:
        await stop_session(existing.session_id)


def _served_playlist(session: FastLiveSession) -> str:
    """The live playlist of ``session``; OSError until its worker wrote one."""
    with _transcode_lock:
        directory, name = session["dir"], playlist_file(session)
        low, point = session.get("splice_low"), session.get("splice_point")
    content = (pathlib.Path(directory) / name).read_text()
    if low is None:
        return content
    if point is None:
        point = splice_point(directory, low, content)
        if point is not None:
            with _transcode_lock:
                session["splice_point"] = point
    return splice_playlists(low, content, point, list_size=get_live_hls_list_size(LIVE_SEGMENT_SEC))


# A stopped worker's ffmpeg no longer deletes its own; its playlist is kept so no later
# worker reuses its name.
def _drop_unserved_segments(session_id: str, session: FastLiveSession) -> None:
    """Delete stopped workers' segments the live window, rewind included, no longer lists."""
    served = live_playlist(session_id)
    if served is None:
        return
    listed = set(served.splitlines())
    still: list[str] = []
    for name in session.get("retired", []):
        segments = list(pathlib.Path(session["dir"]).glob(live_segment(name, "*")))
        for segment in segments:
            if segment.name not in listed:
                # Gone already when the session stopped meanwhile.
                segment.unlink(missing_ok=True)
        if any(segment.name in listed for segment in segments):
            still.append(name)
    with _transcode_lock:
        session["retired"] = still


def _require_current(session_id: str, session: TranscodeSession) -> None:
    """Abort a startup step once its session was stopped or replaced."""
    if _transcode_sessions.get(session_id) is not session:
        raise KeyError(session_id)


def _is_fast_live(session: TranscodeSession) -> TypeGuard[FastLiveSession]:
    return "live_recovery" in session


# An unreachable server counts as seekable: the movie's own start reports it.
def _seekable(url: str, source_id: str, *, timeout_sec: int = 10) -> bool:
    """Whether ffmpeg can open a file ``url`` at a position: its server serves byte ranges."""
    try:
        with safe_urlopen(
            url,
            timeout_sec,
            get_user_agent(),
            {
                "Range": (  # pragma: no mutate[case-insensitive]
                    "bytes=0-0"
                ),
            },
            allow_address=proxy.address_rule(url, source_id),
        ) as response:
            return response.status == 206
    except OSError:
        return True


def _is_archive_url(url: str) -> bool:
    return "/timeshift/" in parse.urlsplit(url).path


class _DeadProcess:
    """Placeholder for dead/recovered processes."""

    returncode = -1

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass

    async def wait(self) -> int:
        return self.returncode


async def _launch_ffmpeg(
    cmd: list[str],
    *,
    stdin: int = asyncio.subprocess.DEVNULL,
    stdout: int = asyncio.subprocess.DEVNULL,
    stderr: int = asyncio.subprocess.PIPE,
) -> asyncio.subprocess.Process:
    """Launch ffmpeg; a caller cancelled mid-launch still terminates the process."""
    launch = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *cmd,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            env=proxy.ffmpeg_env(),
        ),
    )
    try:
        return await asyncio.shield(launch)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await _terminate_process(await launch)
        raise


async def _terminate_processes(processes: Sequence[ManagedProcess | None]) -> None:
    await asyncio.gather(*(_terminate_process(process) for process in processes))


async def _monitor_ffmpeg_stderr(
    process: asyncio.subprocess.Process,
    session_id: str,
    stderr_lines: list[str] | None = None,
    done: asyncio.Event | None = None,
) -> None:
    if process.stderr is None:
        raise ValueError(
            "Expected process.stderr is not None.",  # pragma: no mutate[diagnostic-text]
        )
    while True:
        line = await process.stderr.readline()
        if not line:
            break
        text = line.decode().rstrip()
        if stderr_lines is not None:
            stderr_lines.append(text)
        is_fatal = "fatal" in text.lower() or "aborting" in text.lower()
        level = logging.WARNING if is_fatal else logging.DEBUG
        log.log(level, "ffmpeg:%s %s", session_id, text)
    if done is not None:
        done.set()


# A seek or resume stops the ffmpeg it replaces; only the session's own ffmpeg speaks for it.
async def _monitor_vod_ffmpeg(
    process: asyncio.subprocess.Process,
    session_id: str,
    *,
    role: str,
    stderr_lines: list[str] | None = None,
    done: asyncio.Event | None = None,
    quick_failure_threshold_sec: float = 10.0,
) -> None:
    """Log a VOD session's ffmpeg until it exits; end the session if it failed at once."""
    start_time = time.time()
    await _monitor_ffmpeg_stderr(process, session_id, stderr_lines, done)
    await process.wait()
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None or session.get("process") is not process:
            return
        if process.returncode == 0:
            # Stopped, ffmpeg also ends its playlist; only a clean exit reached the end.
            session["finished"] = True
            return
    log.warning(
        "%s ffmpeg exited with code %s for session %s",
        role,
        process.returncode,
        session_id,
    )
    if time.time() - start_time < quick_failure_threshold_sec:
        log.info("%s failed quickly, invalidating session %s", role, session_id)
        await stop_session(session_id, force=True)


def _spawn_background_task(coro: Coroutine[object, object, None]) -> asyncio.Task[None]:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


async def _wait_for_playlist(
    playlist_path: pathlib.Path,
    process: ManagedProcess,
    min_segments: int = 1,
    timeout_sec: float = 30.0,
    *,
    poll_interval_sec: float = 0.2,
    min_segment_size_bytes: int = 1_000,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> bool:
    """Wait for playlist with min_segments, checking process health."""
    output_dir = playlist_path.parent
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if process.returncode is not None:
            return False
        if playlist_path.exists():
            content = playlist_path.read_text()
            seg_count = content.count("#EXTINF")
            if seg_count >= min_segments:
                seg_files = list(output_dir.glob(vod_segment("*")))
                if len(seg_files) >= min_segments:
                    first_seg = min(seg_files, key=lambda f: f.name)
                    if first_seg.stat().st_size > min_segment_size_bytes and _is_process_alive(
                        process,
                    ):
                        return True
        await sleep(poll_interval_sec)
    return False


def _calc_hls_duration(playlist_path: pathlib.Path) -> float:
    """Seconds the playlist at ``playlist_path`` lists; 0 before it is written."""
    try:
        content = playlist_path.read_text()
    except FileNotFoundError:
        return 0.0
    return sum(duration for _, duration in segment_durations(content))


def _build_subtitle_tracks(
    session_id: str,
    sub_info: Sequence[StoredSubtitle | int] | None,
) -> list[SubtitleTrack]:
    tracks: list[SubtitleTrack] = []
    for index, subtitle in enumerate(() if sub_info is None else sub_info):
        if isinstance(subtitle, int):
            return []
        lang = subtitle.get("lang")
        name = subtitle.get("name")
        assert isinstance(lang, str) and isinstance(name, str)
        tracks.append(
            {
                "url": f"/subs/{session_id}/sub{index}.vtt",
                "lang": lang,
                "label": name,
                "default": index == 0,
            },
        )
    return tracks


def _caption_master_playlist(
    sub_info: Sequence[SubtitleInfo],
    max_resolution: MaxResolution,
) -> str:
    maximum_bitrate = live_video_bitrates(max_resolution).peak
    lines = ["#EXTM3U", "#EXT-X-VERSION:3"]
    used_names: dict[str, int] = {}
    for i, subtitle in enumerate(sub_info):
        base_name = _caption_attribute(subtitle["name"], f"Captions {i + 1}")
        occurrence = used_names.get(base_name, 0)
        used_names[base_name] = occurrence + 1
        name = base_name if occurrence == 0 else f"{base_name} {occurrence + 1}"
        language = _caption_attribute(subtitle["lang"], "und")
        lines.append(
            '#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="captions",'
            f'NAME="{name}",LANGUAGE="{language}",DEFAULT=NO,AUTOSELECT=YES,'
            f'FORCED=NO,URI="sub{i}.m3u8"',
        )
    bandwidth = int(maximum_bitrate * 1.1) + 640_000
    lines += [
        f'#EXT-X-STREAM-INF:BANDWIDTH={bandwidth},SUBTITLES="captions"',
        "stream.m3u8",
    ]
    return "\n".join(lines) + "\n"


def _caption_attribute(value: str, fallback: str) -> str:
    cleaned = " ".join((value or fallback).split())
    return cleaned.replace('"', "'")


def _write_caption_master(
    output_dir: str,
    sub_info: Sequence[SubtitleInfo],
    max_resolution: MaxResolution,
) -> pathlib.Path | None:
    if not sub_info:
        return None
    path = pathlib.Path(output_dir) / "captions.m3u8"
    temporary = path.with_name(".captions.m3u8.tmp")
    temporary.write_text(_caption_master_playlist(sub_info, max_resolution))
    temporary.replace(path)
    _write_empty_caption_playlists(output_dir, len(sub_info))
    return path


def _write_empty_caption_playlists(output_dir: str, count: int) -> None:
    target_duration = max(1, int(get_hls_segment_duration() + 0.999))
    content = "\n".join(
        [
            "#EXTM3U",
            "#EXT-X-VERSION:3",
            f"#EXT-X-TARGETDURATION:{target_duration}",
            "#EXT-X-MEDIA-SEQUENCE:0",
            "",
        ],
    )
    for index in range(count):
        (pathlib.Path(output_dir) / f"sub{index}.m3u8").write_text(content)


def _caption_playlist_url(
    session_id: str,
    output_dir: str,
    sub_info: Sequence[StoredSubtitle | int],
) -> str | None:
    if sub_info and (pathlib.Path(output_dir) / "captions.m3u8").exists():
        return f"/transcode/{session_id}/captions.m3u8"
    return None


def _caption_timestamp_origin(output_dir: str) -> float | None:
    playlist_path = pathlib.Path(output_dir) / "stream.m3u8"
    try:
        listed = segment_durations(playlist_path.read_text())
    except OSError:
        return None
    elapsed = 0.0
    for name, duration in listed:
        if pathlib.Path(name).name != name:
            continue
        pts = segment_pts(pathlib.Path(output_dir) / name)
        if pts is not None:
            return pts - elapsed
        elapsed += duration
    return None


def _build_session_response(session_id: str, session: TranscodeSession) -> TranscodeResponse:
    """The response handing the VOD session ``session`` to a player."""
    playlist_path = pathlib.Path(session["dir"]) / "stream.m3u8"
    subtitles = session.get("subtitles", [])
    response: TranscodeResponse = {
        "session_id": session_id,
        "playlist": f"/transcode/{session_id}/stream.m3u8",
        "subtitles": _build_subtitle_tracks(session_id, subtitles),
        "duration": session.get("duration", 0),
        "seek_offset": session.get("seek_offset", 0),
        "transcoded_duration": _calc_hls_duration(playlist_path),
        "seekable": True,
    }
    caption_playlist = _caption_playlist_url(session_id, session["dir"], subtitles)
    if caption_playlist is not None:
        response["caption_playlist"] = caption_playlist
    return response


def _fast_playlist_url(session_id: str, name: str, generation: int) -> str:
    url = f"/transcode/{session_id}/{name}"
    return f"{url}?generation={generation}" if generation > 0 else url


def _adaptive_session_response(
    session_id: str,
    *,
    default_playback_buffer_seconds: float = 12.0,
) -> TranscodeResponse:
    """The response handing a live session to one more player page, its new viewer."""
    viewer_id = ""
    with _transcode_lock:
        session = _transcode_sessions.get(session_id)
        if session is None:
            generation = 0
            closed_captions = False
            playback_buffer_seconds = default_playback_buffer_seconds
        else:
            generation = session.get("playlist_generation", 0)
            closed_captions = session.get("closed_captions", False)
            playback_buffer_seconds = session.get(
                "playback_buffer_seconds",
                default_playback_buffer_seconds,
            )
            if _is_fast_live(session):
                viewer_id = uuid.uuid4().hex
                session["viewers"][viewer_id] = time.time()
                session["viewer_joined"].set()
    response: TranscodeResponse = {
        "session_id": session_id,
        "playlist": _fast_playlist_url(session_id, "low.m3u8", generation),
        "master_playlist": f"/transcode/{session_id}/master.m3u8",
        "playback_buffer_seconds": playback_buffer_seconds,
        "subtitles": [],
        "duration": 0,
        "seek_offset": 0,
        "seekable": False,
    }
    if closed_captions:
        response["caption_playlist"] = _fast_playlist_url(
            session_id,
            "low-captions.m3u8",
            generation,
        )
    if viewer_id:
        response["viewer_id"] = viewer_id
    return response


def _get_existing_session(url: str) -> _ExistingSession | None:
    """The session ``url`` maps to, or None when there is none."""
    with _transcode_lock:
        session_id = _url_to_session.get(url)
        if session_id is None:
            return None
        session = _transcode_sessions.get(session_id)
        if session is None:
            return None
        return _ExistingSession(
            session_id=session_id,
            session=session.copy(),
            is_valid=is_session_valid(session),
        )


# Returns None to trigger a fresh start.
# A running session plays on where it is: another viewer may be watching it. A stopped
# one serves its finished playlist when that holds ``position``, or plays on from
# ``position``.
async def _reuse_vod_session(
    existing_id: str,
    url: str,
    position: float,
    *,
    reuse_wait_timeout_sec: float = 15.0,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> TranscodeResponse | None:
    """Hand an existing VOD session to a player starting at ``position``."""
    session = _vod_session(existing_id)
    if session is None:
        return None
    playlist_path = pathlib.Path(session["dir"]) / "stream.m3u8"
    process = session["process"]
    if process is not None and _is_process_alive(process):
        log.info("Reusing active session %s", existing_id)
        await _wait_for_playlist(
            playlist_path,
            process,
            timeout_sec=reuse_wait_timeout_sec,
            sleep=sleep,
        )
        return _build_session_response(existing_id, session)
    if not any(playlist_path.parent.glob(vod_segment("*"))):
        await stop_session(existing_id, force=True)
        with _transcode_lock:
            _url_to_session.pop(url, None)
        return None
    start = session.get("seek_offset", 0)
    end = start + _calc_hls_duration(playlist_path)
    holds = start <= position < end
    if session.get("finished") is True and holds:
        log.info("Returning cached session %s (seek_offset=%.1f)", existing_id, start)
        return _build_session_response(existing_id, session)
    # Its segments play while the next ffmpeg continues them from where they end.
    log.info("Resuming session %s from %.1fs", existing_id, end if holds else position)
    source = await asyncio.to_thread(
        resolve_hls_master_playlist,
        url,
        _session_source(session),
    )
    try:
        async with _vod_restart(existing_id):
            await _play_from(
                existing_id,
                session,
                source,
                end if holds else position,
                await _vod_probe(session),
                role="Resume",
                continuing=holds,
            )
    except fastapi.HTTPException:
        # It stopped the session; a fresh start opens the source anew.
        return None
    return _build_session_response(existing_id, _vod_session(existing_id) or session)


def _vod_encoding(settings: ServerSettings) -> _VodEncoding:
    """The encoding the server settings ask of VOD transcodes."""
    return _VodEncoding(
        hw=settings["transcode_hw"],
        max_resolution=settings["max_resolution"],
        quality=settings["quality"],
        bars=settings["bars_vod"],
    )


def _keep_learned(session: TranscodeSession) -> None:
    """Save what an ending session learned for later ones of its stream and its host."""
    _remember_shapes(session)
    # A recording is paced by its own remuxer: its gaps are not its host's.
    if _is_fast_live(session) and not session["plan"].recording:
        # Later sessions from this host buffer past the bursts this one saw.
        host = parse.urlsplit(session["plan"].source_url).netloc
        stats = session["relay"].stats
        remember_burst_gap(host, stats.burst_gap_sec, stats.delivery_sec)


async def _kill_process(process: ManagedProcess | None) -> None:
    """Stop a process with SIGKILL: an ffmpeg so stopped writes no trailer."""
    if process is None or not _is_process_alive(process):
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        process.kill()
    with contextlib.suppress(Exception):
        await process.wait()
