"""Tests for ffmpeg session management."""

from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from types import CoroutineType
from typing import cast
from urllib import parse

import asyncio
import functools
import inspect
import ipaddress
import itertools
import json
import logging
import os
import pathlib
import re
import subprocess
import threading
import time
import uuid

from fastapi import HTTPException

import pytest
import pytest_asyncio

from netv import cache, proxy, testing, util
from netv.ffmpeg import commands, fast_start, probe, transcode
from netv.ffmpeg.dynamic_crop import CropTracker, Detection
from netv.ffmpeg.fast_start import master_playlist
from netv.ffmpeg.fast_start_test import playlist
from netv.ffmpeg.letterbox import CropBox
from netv.ffmpeg.letterbox_test import SCOPE
from netv.ffmpeg.probe import AudioTrack, MediaInfo, SubtitleStream
from netv.playback_policy import LiveRecoveryPolicy, PlaybackHealth, PlaybackPolicy
from netv.relay import Subscription
from netv.testing import (
    BackgroundTasks,
    FakeClock,
    FakeProcess,
    FakeResponse,
    FakeRun,
    FakeSink,
    FakeTask,
    FakeUpstream,
    FakeUpstreams,
    FakeWeb,
    PopenRecorder,
    ProcessLauncher,
    Program,
    install_clock,
    install_launcher,
    install_subprocess,
    install_web,
    pat_packet,
    pmt_packet,
    probe_capture,
    probed_video_json,
    ts_source,
    video_packet,
)


_NOW = 1_700_000_000.0
_SOFTWARE = transcode._VodEncoding(
    hw="software",
    max_resolution="1080p",
    quality="high",
    bars="cut",
)
# What a seek or resume of a test's VOD session encodes as, its start decided.
_PLAN = transcode._VodPlan(encoding=_SOFTWARE, probes=False, deinterlace_fallback=False)
# A live upstream that sends nothing until the test feeds it.
_TUNER = "http://tuner"
ARCHIVE_URL = "https://upstream.test/timeshift/user/pass/60/2026-09-28:10-00/1.ts"
_MOVIE_URL = "https://upstream.test/movie/user/pass/1.ts"
_MOVIE_PROBE = json.dumps(
    {
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "pix_fmt": "yuv420p",
                "height": 1080,
                "field_order": "tt",
                "bit_rate": "8000000",
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "sample_rate": "48000",
            },
            {
                "index": 2,
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "tags": {"language": "eng"},
            },
        ],
        "format": {"format_name": "mpegts", "duration": "120"},
    },
)
# Interlaced 720p with Dolby 5.1 and two extractable subtitle tracks beside a bitmap one.
_DOLBY_PROBE = json.dumps(
    {
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "pix_fmt": "yuv420p",
                "height": 720,
                "field_order": "tt",
                "bit_rate": "1050000",
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "ac3",
                "channels": 6,
                "sample_rate": "48000",
            },
            {
                "index": 2,
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "tags": {"language": "eng"},
            },
            {
                "index": 3,
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "tags": {"language": "spa"},
            },
            {"index": 4, "codec_type": "subtitle", "codec_name": "hdmv_pgs_subtitle"},
        ],
        "format": {"format_name": "mpegts", "duration": "1500"},
    },
)


@dataclass(kw_only=True, slots=True, frozen=True)
class _Env:
    sessions: dict[str, transcode.TranscodeSession]
    urls: dict[str, str]
    root: pathlib.Path
    launcher: ProcessLauncher
    run: FakeRun
    web: FakeWeb
    clock: FakeClock


def _media_playlist(
    path: pathlib.Path,
    segments: Sequence[str],
    *,
    duration: float = 3.0,
    start_pts: float = 10.0,
) -> None:
    lines: list[str] = []
    for index, name in enumerate(segments):
        (path.parent / name).write_bytes(video_packet(start_pts + index * duration) * 10)
        lines += [f"#EXTINF:{duration},", name]
    path.write_text("\n".join(lines) + "\n")


def _ffmpeg_output(command: list[str]) -> None:
    """Write the playlist and segments the launched ffmpeg command would publish."""
    playlists = [arg for arg in command if arg.endswith(".m3u8")]
    if not playlists:
        return
    output = pathlib.Path(playlists[-1])
    if output.name != "stream.m3u8":
        segments = [f"{output.stem}_000009.ts", f"{output.stem}_000010.ts"]
        _media_playlist(output, segments, duration=4.0)
    else:
        start = (
            int(command[command.index("-start_number") + 1]) if "-start_number" in command else 0
        )
        _media_playlist(output, [f"seg{start:03d}.ts", f"seg{start + 1:03d}.ts"])


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> _Env:
    sessions: dict[str, transcode.TranscodeSession] = {}
    urls: dict[str, str] = {}
    monkeypatch.setattr(transcode, "_transcode_sessions", sessions)
    monkeypatch.setattr(transcode, "_url_to_session", urls)
    monkeypatch.setattr(transcode, "_startup_guards", {})
    monkeypatch.setattr(transcode, "_recordings", set())
    monkeypatch.setattr(transcode, "_pretuned", {})
    monkeypatch.setattr(commands, "_load_settings", cache.load_server_settings)
    monkeypatch.setattr(commands, "_sr_engine_dir", None)
    monkeypatch.setattr(probe, "_probe_cache", {})
    monkeypatch.setattr(probe, "_series_probe_cache", {})
    monkeypatch.setattr(commands, "_gpu_nvdec_codecs", set())
    root = tmp_path / "transcode"
    cache.save_server_settings({**cache.load_server_settings(), "transcode_dir": str(root)})
    run = FakeRun()
    install_subprocess(monkeypatch, probe, commands, run=run)
    web = FakeWeb()
    install_web(monkeypatch, web, util)
    clock = FakeClock(now=_NOW)
    install_clock(monkeypatch, clock, transcode)
    launcher = ProcessLauncher(on_launch=_ffmpeg_output)
    install_launcher(monkeypatch, launcher, transcode)
    return _Env(
        sessions=sessions,
        urls=urls,
        root=root,
        launcher=launcher,
        run=run,
        web=web,
        clock=clock,
    )


@pytest_asyncio.fixture(autouse=True)
async def upstreams(env: _Env) -> AsyncIterator[FakeUpstreams]:
    """Live connections: http://live sends a keyframe-led source at once; the tuner waits.

    Closed before the event loop ends, so no relay reader thread outlives the test.
    """
    opened = FakeUpstreams()

    def tuned() -> FakeUpstream:
        upstream = opened()
        upstream.feed(ts_source())
        return upstream

    env.web.routes.update({"http://live": tuned, _TUNER: opened})
    yield opened
    opened.close()


@pytest.fixture
def tasks(monkeypatch: pytest.MonkeyPatch) -> Iterator[BackgroundTasks]:
    background = BackgroundTasks()
    monkeypatch.setattr(transcode, "_spawn_background_task", background)
    yield background
    background.discard()


def _relaunch(
    monkeypatch: pytest.MonkeyPatch,
    processes: Sequence[FakeProcess],
    *,
    error: OSError | None = None,
) -> ProcessLauncher:
    launcher = ProcessLauncher(processes, error=error, on_launch=_ffmpeg_output)
    install_launcher(monkeypatch, launcher, transcode)
    return launcher


def _proc(process: FakeProcess) -> asyncio.subprocess.Process:
    return cast(asyncio.subprocess.Process, process)


def _coroutine_names(background: BackgroundTasks) -> list[str]:
    names: list[str] = []
    for task in background.tasks:
        assert isinstance(task.coroutine, CoroutineType)
        names.append(task.coroutine.__name__)
    return names


def _tasks(background: BackgroundTasks, name: str) -> list[FakeTask]:
    """The recorded tasks running coroutine ``name``."""
    names = _coroutine_names(background)
    return [
        task for task, task_name in zip(background.tasks, names, strict=True) if task_name == name
    ]


async def _idle() -> None:
    await asyncio.Event().wait()


async def _connected() -> bool:
    return False


async def _disconnected() -> bool:
    return True


async def until(condition: Callable[[], object]) -> None:
    """Yield to the event loop until ``condition`` holds; real worker threads may run."""
    deadline = time.monotonic() + 1
    while not condition():
        assert time.monotonic() < deadline, "condition never held"
        await asyncio.sleep(0)


def _live(directory: pathlib.Path, url: str = "http://live") -> transcode.TranscodeSession:
    return transcode.TranscodeSession(
        dir=str(directory),
        process=FakeProcess(exit_code=None),
        started=_NOW,
        last_access=_NOW,
        url=url,
    )


def _save_sources(*sources: cache.SourceConfig) -> None:
    cache.save_server_settings({**cache.load_server_settings(), "sources": list(sources)})


def _plan(
    source_url: str = "http://live",
    *,
    hw: cache.HwAccel = "software",
    deinterlace: bool = False,
    source_id: str = "",
    dvr: bool = False,
    bars: cache.BarsMode = "cut",
) -> transcode._FastLivePlan:
    return transcode._FastLivePlan(
        source_url=source_url,
        source_id=source_id,
        user_agent=None,
        hw=hw,
        resolution="1080p",
        deinterlace=deinterlace,
        bandwidth_saver=False,
        audio_passthrough=False,
        audio_lang="",
        dvr=dvr,
        bars=bars,
    )


# Captured probes (testing.probe_capture). Each row is what the live encoder must do:
# (capture, deinterlaced, tone-mapped, GPU-decoded on an h264-only NVDEC, 5.1 audio).
_PROBED_SOURCES = [
    ("ota_1080i_mpeg2", True, False, False, True),
    # The startup sample was progressive, but the channel switches to 60i content.
    ("ota_1080_mpeg2_progressive_segment", True, False, False, True),
    ("ota_480i_mpeg2", True, False, False, False),
    ("ota_720p_mpeg2", False, False, False, True),
    ("ota_720p_h264", False, False, True, False),
    # 1080 H.264 may carry fields later; frames marked progressive pass untouched.
    ("iptv_1080p_h264_aac", True, False, True, False),
    ("iptv_2160p_hevc_hdr", False, True, False, True),
]


@pytest.mark.parametrize(
    ("capture", "deinterlaced", "tone_mapped", "gpu_decoded", "surround"),
    _PROBED_SOURCES,
)
@pytest.mark.parametrize("hw", ["software", "nvenc+software"])
def test_the_live_encoder_acts_on_what_the_startup_probe_found(
    env: _Env,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capture: str,
    deinterlaced: bool,
    tone_mapped: bool,
    gpu_decoded: bool,
    surround: bool,
    hw: cache.HwAccel,
):
    """The probe the worker takes at startup decides decoding, filters and audio.

    The source's deinterlace setting is off here: it applies only when no probe is had.
    """
    monkeypatch.setattr(commands, "_gpu_nvdec_codecs", {"h264"})
    env.run.program("ffprobe", Program(stdout=probe_capture(capture)), when="-show_streams")
    source = probe.probe_segment(str(tmp_path / "probe.ts"))
    assert source is not None

    cmd, role = _plan(hw=hw).worker(str(tmp_path), source, restarting=False)

    assert role == "encoder"
    video_filter = cmd[cmd.index("-vf") + 1]
    assert ("yadif" in video_filter) == deinterlaced
    assert ("tonemap" in video_filter or "libplacebo" in video_filter) == tone_mapped
    assert ("-hwaccel" in cmd) == (gpu_decoded and hw == "nvenc+software")
    assert ("aformat=channel_layouts=5.1" in cmd) == surround


@pytest.mark.parametrize("fallback", [False, True])
def test_without_a_probe_the_source_setting_decides_deinterlacing(
    env: _Env,
    tmp_path: pathlib.Path,
    fallback: bool,
):
    del env
    cmd, _ = _plan(deinterlace=fallback).worker(str(tmp_path), None, restarting=False)
    assert ("yadif" in cmd[cmd.index("-vf") + 1]) == fallback


@pytest.mark.parametrize("restarting", [False, True])
def test_each_worker_role_gets_its_command(
    env: _Env,
    tmp_path: pathlib.Path,
    restarting: bool,
):
    del env
    directory = str(tmp_path)
    copyable = MediaInfo(
        video_codec="h264",
        audio_codec="aac",
        pix_fmt="yuv420p",
        height=1080,
        audio_sample_rate=48_000,
    )
    assert _plan(dvr=True).worker(directory, copyable, restarting=restarting) == (
        fast_start.remux_command(directory, copyable, restarting=restarting),
        "remux",
    )

    def encoder(*, rendition: transcode.Rendition, grid_offset: float) -> list[str]:
        return fast_start.encoder_command(
            directory,
            "software",
            "1080p",
            False,
            allow_upscale=rendition == "up",
            source=copyable,
            restarting=restarting,
            rendition=rendition,
            grid_offset=grid_offset,
        )

    assert _plan().worker(directory, copyable, restarting=restarting) == (
        encoder(rendition="low", grid_offset=0.0),
        "encoder",
    )
    up = _plan().worker(
        directory,
        copyable,
        restarting=restarting,
        rendition="up",
        grid_offset=0.25,
    )
    assert up == (encoder(rendition="up", grid_offset=0.25), "upscale")


@pytest.mark.parametrize("rendition", ["low", "up"])
def test_a_worker_cuts_the_crop_it_is_given_even_from_a_copyable_source(
    env: _Env,
    tmp_path: pathlib.Path,
    rendition: transcode.Rendition,
):
    """A stream copy keeps every pixel, so a cut channel re-encodes."""
    del env
    copyable = MediaInfo(
        video_codec="h264",
        audio_codec="aac",
        pix_fmt="yuv420p",
        width=1920,
        height=1080,
        audio_sample_rate=48_000,
    )
    cmd, role = _plan(dvr=True).worker(
        str(tmp_path),
        copyable,
        restarting=False,
        rendition=rendition,
        crop=SCOPE,
    )
    assert role != "remux"
    assert "crop=1920:800:0:140," in _option(cmd, "-vf")


def _fast_session(
    directory: pathlib.Path,
    process: transcode.ManagedProcess | None = None,
    *,
    live_recovery: LiveRecoveryPolicy | None = None,
    source_url: str = "http://live",
    bars: cache.BarsMode = "cut",
) -> transcode.FastLiveSession:
    """A fast-start session whose relay is built but not started."""
    plan = _plan(source_url, bars=bars)
    return transcode.FastLiveSession(
        dir=str(directory),
        process=process,
        started=_NOW,
        last_access=_NOW,
        url="http://live",
        is_vod=False,
        viewers={},
        viewer_joined=asyncio.Event(),
        live_recovery=live_recovery or LiveRecoveryPolicy(),
        playback_policy=PlaybackPolicy(),
        plan=plan,
        relay=plan.relay(),
        playlist_generation=0,
    )


async def _receiving(session: transcode.FastLiveSession) -> None:
    """Start the session's relay and wait until it holds the upstream's first bytes."""
    await session["relay"].start()
    await session["relay"].wait_for_bytes(1)


def _save_settings_cache(*, vod_mins: int = 60) -> None:
    cache.save_server_settings(
        {**cache.load_server_settings(), "vod_transcode_cache_mins": vod_mins},
    )


# =============================================================================
# Process liveness, cache timeouts, validity
# =============================================================================


class TestIsProcessAlive:
    """Tests for _is_process_alive."""

    def test_none_is_dead(self):
        assert transcode._is_process_alive(None) is False

    def test_dead_process_placeholder(self):
        assert transcode._is_process_alive(transcode._DeadProcess()) is False

    def test_alive_process(self):
        assert transcode._is_process_alive(FakeProcess(exit_code=None)) is True

    def test_dead_process(self):
        assert transcode._is_process_alive(FakeProcess(exited=True)) is False

    def test_object_without_process_state_is_dead(self):
        assert transcode._is_process_alive(object()) is False


class TestCacheTimeouts:
    """Tests for cache timeout getters."""

    def test_vod_cache_timeout_default(self):
        """VOD cache default is 60 min = 3600 sec."""
        assert transcode.get_vod_cache_timeout() == 3600

    def test_vod_cache_timeout_custom(self):
        _save_settings_cache(vod_mins=30)
        assert transcode.get_vod_cache_timeout() == 1800


class TestIsSessionValid:
    """Tests for is_session_valid with heartbeat timeout."""

    def _session(
        self,
        tmp_path: pathlib.Path,
        *,
        alive: bool,
        age: float,
    ) -> transcode.TranscodeSession:
        return transcode.TranscodeSession(
            process=FakeProcess(exit_code=None) if alive else FakeProcess(exited=True),
            started=_NOW - age,
            last_access=_NOW - age,
            is_vod=True,
            vod_plan=_PLAN,
            dir=str(tmp_path),
            url="http://stream.test/movie",
        )

    def test_active_process_with_recent_heartbeat(self, tmp_path: pathlib.Path):
        assert transcode.is_session_valid(self._session(tmp_path, alive=True, age=0)) is True

    def test_active_process_stale_heartbeat(self, tmp_path: pathlib.Path):
        session = self._session(tmp_path, alive=True, age=400)
        assert transcode.is_session_valid(session) is False

    def test_dead_process_vod_session_without_cache(self, tmp_path: pathlib.Path):
        _save_settings_cache(vod_mins=0)
        session = self._session(tmp_path, alive=False, age=0)
        assert transcode.is_session_valid(session) is False

    def test_dead_process_vod_session_within_cache(self, tmp_path: pathlib.Path):
        _save_settings_cache(vod_mins=60)
        session = self._session(tmp_path, alive=False, age=10)
        assert transcode.is_session_valid(session, heartbeat_timeout_sec=3600) is True

    def test_dead_process_vod_session_expired_cache(self, tmp_path: pathlib.Path):
        _save_settings_cache(vod_mins=1)
        session = self._session(tmp_path, alive=False, age=120)
        assert transcode.is_session_valid(session, heartbeat_timeout_sec=3600) is False

    def test_heartbeat_timeout_boundary(self, tmp_path: pathlib.Path):
        session = self._session(tmp_path, alive=True, age=30)
        assert transcode.is_session_valid(session) is True
        session["last_access"] = _NOW - 30.5
        assert transcode.is_session_valid(session) is False

    def test_missing_last_access_uses_started(self, tmp_path: pathlib.Path):
        session = transcode.TranscodeSession(
            process=FakeProcess(exit_code=None),
            started=_NOW - 31,
            dir=str(tmp_path),
            url="http://stream.test/live",
        )
        assert transcode.is_session_valid(session) is False
        session["started"] = _NOW
        assert transcode.is_session_valid(session) is True


def test_fast_start_session_with_recovery_stays_valid_without_process(
    env: _Env,
    tmp_path: pathlib.Path,
):
    """Its watchdog is replacing the worker; nothing else outlives its process."""
    del env
    _save_settings_cache(vod_mins=0)
    session = _fast_session(tmp_path, FakeProcess(exited=True))
    assert transcode.is_session_valid(session) is False
    session["fast_start"] = True
    assert transcode.is_session_valid(session) is True
    session["process"] = FakeProcess(exit_code=None)
    del session["fast_start"]
    assert transcode.is_session_valid(session) is True


def test_a_cached_session_expires_at_the_cache_timeout(env: _Env, tmp_path: pathlib.Path):
    del env
    _save_settings_cache(vod_mins=1)
    session = _live(tmp_path)
    session.update(process=FakeProcess(exited=True), last_access=_NOW - 60)
    assert transcode.is_session_valid(session, heartbeat_timeout_sec=3600) is False
    session["last_access"] = _NOW - 59
    assert transcode.is_session_valid(session, heartbeat_timeout_sec=3600) is True


# =============================================================================
# Stop, cleanup, shutdown
# =============================================================================


class TestStopSession:
    """Tests for stop_session."""

    def test_stop_nonexistent_session(self):
        asyncio.run(transcode.stop_session("nonexistent"))

    def test_stop_session_force(self, env: _Env, tmp_path: pathlib.Path):
        process = FakeProcess(exit_code=None)
        env.sessions["s"] = transcode.TranscodeSession(
            process=process,
            dir=str(tmp_path),
            url="http://test",
            last_access=_NOW,
            started=_NOW,
        )
        env.urls["http://test"] = "s"
        asyncio.run(transcode.stop_session("s", force=True))
        assert "s" not in env.sessions
        assert "http://test" not in env.urls
        assert process.signals == ["TERM"]
        assert not tmp_path.exists()

    def test_stop_keeps_url_mapped_to_another_session(self, env: _Env, tmp_path: pathlib.Path):
        env.sessions["s"] = _live(tmp_path, url="http://test")
        env.urls["http://test"] = "newer"
        asyncio.run(transcode.stop_session("s", force=True))
        assert env.urls == {"http://test": "newer"}

    def test_stop_skips_recently_accessed_session(self, env: _Env, tmp_path: pathlib.Path):
        """Seeking or another viewer touched the session within the last 5 s."""
        process = FakeProcess(exit_code=None)
        env.sessions["s"] = transcode.TranscodeSession(
            process=process,
            dir=str(tmp_path),
            url="http://test",
            is_vod=True,
            vod_plan=_PLAN,
            last_access=_NOW - 4.9,
            started=_NOW,
        )
        asyncio.run(transcode.stop_session("s", force=False))
        assert "s" in env.sessions
        assert process.returncode is None

    def test_stop_session_multi_user_grace_period(self, env: _Env, tmp_path: pathlib.Path):
        """Stopping session while another user watching should preserve session."""
        process = FakeProcess(exit_code=None)
        env.sessions["s"] = transcode.TranscodeSession(
            process=process,
            dir=str(tmp_path),
            url="http://shared-stream",
            is_vod=True,
            vod_plan=_PLAN,
            last_access=_NOW - 10,
            started=_NOW,
        )
        transcode.touch_session("s")
        asyncio.run(transcode.stop_session("s", force=False))
        assert "s" in env.sessions
        assert process.returncode is None

    def test_stop_spares_a_recently_accessed_session_by_default(
        self,
        env: _Env,
        tmp_path: pathlib.Path,
        caplog: pytest.LogCaptureFixture,
    ):
        env.sessions["s"] = _live(tmp_path)
        env.sessions["s"]["is_vod"] = True
        with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
            asyncio.run(transcode.stop_session("s"))
        assert "s" in env.sessions
        assert "Ignoring stop for recently-accessed session s" in caplog.messages

    def test_a_session_never_accessed_stops(
        self,
        env: _Env,
        tmp_path: pathlib.Path,
        caplog: pytest.LogCaptureFixture,
    ):
        _save_settings_cache(vod_mins=0)
        session = _live(tmp_path, url="http://vod")
        del session["last_access"]
        env.sessions["s"] = session
        env.urls["http://vod"] = "s"
        with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
            asyncio.run(transcode.stop_session("s"))
        assert not env.sessions
        assert not env.urls
        assert "Stopped transcode session s" in caplog.messages

    def test_stop_session_caches_vod(
        self,
        env: _Env,
        tmp_path: pathlib.Path,
        caplog: pytest.LogCaptureFixture,
    ):
        """Stop caches VOD session instead of removing it, even for one minute."""
        process, detector = FakeProcess(exit_code=None), FakeProcess(exit_code=None)
        env.sessions["s"] = transcode.TranscodeSession(
            process=process,
            dir=str(tmp_path),
            url="http://vod",
            is_vod=True,
            vod_plan=_PLAN,
            last_access=_NOW - 5,
            started=_NOW,
            detector=_proc(detector),
        )
        _save_settings_cache(vod_mins=1)
        with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
            asyncio.run(transcode.stop_session("s", force=False))
        assert "s" in env.sessions
        assert env.sessions["s"].get("last_access") == _NOW
        assert process.signals == ["TERM"]
        # A resume launches the cached session's next detector.
        assert detector.signals == ["TERM"]
        assert "detector" not in env.sessions["s"]
        assert tmp_path.exists()
        assert "Session s cached (ffmpeg stopped, segments kept)" in caplog.messages

    def test_stale_vod_session_without_cache_is_removed(self, env: _Env, tmp_path: pathlib.Path):
        _save_settings_cache(vod_mins=0)
        env.sessions["s"] = _live(tmp_path)
        env.sessions["s"].update(is_vod=True, vod_plan=_PLAN, last_access=_NOW - 10)
        asyncio.run(transcode.stop_session("s"))
        assert not env.sessions
        assert not tmp_path.exists()


@pytest.mark.asyncio
async def test_stop_fast_session_cancels_the_watchdog_and_closes_the_relay(
    env: _Env,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
):
    """A fast-start session cannot resume, so even a just-polled one stops."""
    watchdog = asyncio.create_task(_idle())
    worker = FakeProcess(exit_code=None)
    session = _fast_session(tmp_path, worker)
    session.update(watchdog_task=watchdog, fast_start=True)
    env.sessions["s"] = session
    await _receiving(session)
    session["subscription"] = session["relay"].subscribe(worker.stdin)
    await transcode.stop_session("s")
    await asyncio.sleep(0)
    assert watchdog.cancelled()
    assert worker.signals == ["TERM"]
    assert upstreams.opened[0].closed
    assert session["relay"].finished
    assert worker.stdin.closed
    assert "s" not in env.sessions
    assert not tmp_path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["stop", "shutdown"])
async def test_every_ending_of_a_live_session_keeps_its_burst_gap(
    env: _Env,
    tmp_path: pathlib.Path,
    ending: str,
):
    """The next session from the host buffers past the bursts this one saw."""
    session = _fast_session(tmp_path, FakeProcess(exit_code=None))
    session["fast_start"] = True
    env.sessions["s"] = session
    await _receiving(session)
    await (transcode.stop_session("s") if ending == "stop" else transcode.shutdown())
    assert "live" in cache.relay_hints()["recurring_gaps"]


@pytest.mark.asyncio
async def test_a_short_session_keeps_the_burst_gap_a_longer_one_learned(
    env: _Env,
    tmp_path: pathlib.Path,
):
    cache.remember_burst_gap("live", 9.5, 30)
    session = _fast_session(tmp_path, FakeProcess(exit_code=None))
    session["fast_start"] = True
    env.sessions["s"] = session
    await _receiving(session)
    await transcode.stop_session("s")
    assert cache.relay_hints()["recurring_gaps"] == {"live": 9.5}


def _watched(
    env: _Env,
    directory: pathlib.Path,
    viewers: dict[str, float],
) -> transcode.FastLiveSession:
    """A running fast-start session ``s`` whose pages last reported at ``viewers``."""
    session = _fast_session(directory, FakeProcess(exit_code=None))
    session.update(fast_start=True, viewers=viewers)
    env.sessions["s"] = session
    env.urls["http://live"] = "s"
    return session


@pytest.mark.asyncio
async def test_a_page_leaving_a_shared_session_keeps_it_for_the_others(
    env: _Env,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """A reloaded page joins before its old page's stop arrives."""
    session = _watched(env, tmp_path, {"old": _NOW, "new": _NOW})
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await transcode.stop_session("s", force=True, viewer="old")
    assert env.sessions == {"s": session}
    assert session["viewers"] == {"new": _NOW}
    assert "Viewer left session s; 1 remain" in caplog.messages


@pytest.mark.asyncio
async def test_the_last_viewer_leaving_stops_the_session_after_a_grace(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """A reloaded page's old stop often lands before the new page asks again."""
    _watched(env, tmp_path, {"page": _NOW})
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await transcode.stop_session("s", force=True, viewer="page")
        assert "s" in env.sessions
        assert caplog.messages == ["Last viewer left session s"]
        await tasks.run_all()
    assert env.clock.now == _NOW + 10
    assert not env.sessions
    assert not tmp_path.exists()
    assert "No viewer joined session s within 10s" in caplog.messages


@pytest.mark.asyncio
async def test_a_session_already_gone_is_not_waited_on(env: _Env):
    await transcode.stop_when_unwatched("gone")
    assert env.clock.now == _NOW
    assert not env.sessions


@pytest.mark.asyncio
async def test_a_session_gone_during_the_grace_needs_no_stop(
    env: _Env,
    tmp_path: pathlib.Path,
):
    _watched(env, tmp_path, {})
    grace = asyncio.ensure_future(transcode.stop_when_unwatched("s"))
    asyncio.get_running_loop().call_soon(env.sessions.clear)
    await grace
    assert env.clock.now == _NOW + 10
    assert tmp_path.exists()


@pytest.mark.asyncio
async def test_a_page_joining_during_the_grace_ends_it_at_once(
    env: _Env,
    tmp_path: pathlib.Path,
):
    session = _watched(env, tmp_path, {})
    grace = asyncio.ensure_future(transcode.stop_when_unwatched("s"))
    # The join lands while the grace waits; the wait ends then, not 10 s later.
    loop = asyncio.get_running_loop()
    loop.call_soon(transcode._adaptive_session_response, "s")
    await grace
    assert env.clock.now == _NOW
    assert env.sessions == {"s": session}
    assert len(session["viewers"]) == 1


@pytest.mark.asyncio
async def test_a_page_joining_within_the_grace_keeps_the_session(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    session = _watched(env, tmp_path, {"old": _NOW})
    await transcode.stop_session("s", force=True, viewer="old")
    # A new page joins as start hands it the session.
    response = transcode._adaptive_session_response("s")
    assert session["viewers"] == {response.get("viewer_id"): _NOW}
    await tasks.run_all()
    assert env.sessions == {"s": session}


@pytest.mark.asyncio
async def test_pages_silent_past_the_heartbeat_no_longer_hold_the_session(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    _watched(env, tmp_path, {"leaving": _NOW, "silent": _NOW - 30.5, "recent": _NOW - 30})
    await transcode.stop_session("s", force=True, viewer="leaving")
    assert env.sessions["s"].get("viewers") == {"recent": _NOW - 30}
    await transcode.stop_session("s", force=True, viewer="unknown", heartbeat_timeout_sec=29)
    await tasks.run_all()
    assert not env.sessions


@pytest.mark.asyncio
async def test_only_live_sessions_count_viewers(env: _Env, tmp_path: pathlib.Path):
    env.sessions["s"] = _live(tmp_path)
    await transcode.stop_session("s", force=True, viewer="page")
    assert not env.sessions


def test_a_reporting_page_counts_as_watching(env: _Env, tmp_path: pathlib.Path):
    session = _watched(env, tmp_path, {"page": _NOW - 20})
    env.clock.advance(5)
    transcode.note_viewer("s", "page")
    transcode.note_viewer("s", "")
    transcode.note_viewer("missing", "page")
    env.sessions["vod"] = _live(tmp_path)
    transcode.note_viewer("vod", "page")
    assert session["viewers"] == {"page": _NOW + 5}
    assert "viewers" not in env.sessions["vod"]


@pytest.mark.asyncio
async def test_a_report_landing_after_its_page_left_does_not_bring_it_back(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    """A page's last health report can be in flight when its stop arrives."""
    session = _watched(env, tmp_path, {"page": _NOW})
    await transcode.stop_session("s", force=True, viewer="page")
    transcode.note_viewer("s", "page")
    assert session["viewers"] == {}
    await tasks.run_all()
    assert not env.sessions


class _Sleeps:
    """Records each poll's sleep and runs ``on_sleep`` instead of waiting."""

    def __init__(self, on_sleep: Callable[[], object] = lambda: None) -> None:
        self.calls: list[float] = []
        self.on_sleep = on_sleep

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)
        self.on_sleep()


@pytest.mark.asyncio
async def test_a_blocking_reload_returns_once_the_segment_is_listed(
    env: _Env,
    tmp_path: pathlib.Path,
):
    session = _fast_session(tmp_path)
    env.sessions["s"] = session
    playlist = tmp_path / "low.m3u8"
    playlist.write_text("#EXTM3U\n#EXTINF:1,\nlow_0.ts\n")
    sleeps = _Sleeps(lambda: playlist.write_text(playlist.read_text() + "#EXTINF:1,\nlow_1.ts\n"))

    await transcode.wait_for_segment("s", 1, sleep=sleeps)

    assert sleeps.calls == [0.02]
    # A listed segment returns at once.
    await transcode.wait_for_segment("s", 0, sleep=sleeps)
    assert sleeps.calls == [0.02]


@pytest.mark.asyncio
async def test_a_blocking_reload_gives_up_after_its_timeout(env: _Env, tmp_path: pathlib.Path):
    env.sessions["s"] = _fast_session(tmp_path)
    (tmp_path / "low.m3u8").write_text("#EXTM3U\n#EXTINF:1,\nlow_0.ts\n")
    sleeps = _Sleeps()
    await transcode.wait_for_segment("s", 5, sleep=sleeps)
    assert sleeps.calls == [0.02] * 150
    # Unknown sessions have nothing to wait for.
    await transcode.wait_for_segment("missing", 0, sleep=sleeps)
    assert len(sleeps.calls) == 150


@pytest.mark.asyncio
async def test_watchdog_stopping_its_own_session_is_not_cancelled(
    env: _Env,
    tmp_path: pathlib.Path,
):
    finished = asyncio.Event()

    async def watchdog() -> None:
        await transcode.stop_session("s", force=True)
        finished.set()

    env.sessions["s"] = _live(tmp_path)
    env.sessions["s"]["fast_start"] = True
    task = asyncio.create_task(watchdog())
    env.sessions["s"]["watchdog_task"] = task
    await task
    assert finished.is_set()
    assert not env.sessions


class TestCleanupExpiredSessions:
    """Tests for cleanup_expired_sessions."""

    def test_cleanup_removes_expired_and_keeps_valid(self, env: _Env, tmp_path: pathlib.Path):
        expired, valid = tmp_path / "expired", tmp_path / "valid"
        expired.mkdir()
        valid.mkdir()
        env.sessions["expired"] = transcode.TranscodeSession(
            process=FakeProcess(exited=True),
            dir=str(expired),
            url="http://expired",
            started=_NOW - 400,
            last_access=_NOW - 400,
        )
        env.sessions["valid"] = _live(valid, url="http://valid")
        asyncio.run(transcode.cleanup_expired_sessions())
        assert set(env.sessions) == {"valid"}
        assert not expired.exists()
        assert valid.exists()


@pytest.mark.asyncio
async def test_shutdown_cancels_tasks_and_kills_every_process(env: _Env, tmp_path: pathlib.Path):
    task = asyncio.create_task(_idle())
    first, second = FakeProcess(exit_code=None), FakeProcess(exit_code=None)
    env.sessions["s"] = transcode.TranscodeSession(
        watchdog_task=task,
        process=first,
        dir=str(tmp_path),
        started=_NOW,
        url="http://stream.test/live",
    )
    env.sessions["t"] = _live(tmp_path)
    env.sessions["t"]["process"] = second
    await transcode.shutdown()
    await asyncio.sleep(0)
    assert task.cancelled()
    assert [p.returncode for p in (first, second)] == [-15, -15]
    assert not env.sessions


@pytest.mark.asyncio
async def test_shutdown_closes_every_relay(
    env: _Env,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
):
    """An open relay would keep its upstream connection, and for HLS a remuxer, after exit."""
    worker = FakeProcess(exit_code=None)
    session = _fast_session(tmp_path, worker)
    env.sessions["f"] = session
    await _receiving(session)
    await transcode.shutdown()
    assert worker.signals == ["TERM"]
    assert upstreams.opened[0].closed
    assert session["relay"].finished
    assert not env.sessions


# =============================================================================
# Live recording
# =============================================================================


@pytest.fixture
def recording_dir(env: _Env, tasks: BackgroundTasks, tmp_path: pathlib.Path) -> pathlib.Path:
    """A recording directory; ffprobe finds 1080p video in the relay's sample."""
    del tasks
    env.run.program("ffprobe", Program(stdout=probed_video_json()))
    directory = tmp_path / "recording"
    directory.mkdir()
    return directory


async def _viewer(
    env: _Env,
    tmp_path: pathlib.Path,
    username: str,
) -> tuple[transcode.FastLiveSession, FakeProcess]:
    """A user's playing fast-start session of http://live, its worker fed by the relay."""
    directory = tmp_path / username
    directory.mkdir()
    worker = FakeProcess(exit_code=None)
    session = _fast_session(directory, worker)
    session.update(username=username, fast_start=True)
    env.sessions[username] = session
    await _receiving(session)
    session["subscription"] = session["relay"].subscribe(worker.stdin)
    return session, worker


def _finish_task(background: BackgroundTasks) -> FakeTask:
    (task,) = [
        task
        for task, name in zip(background.tasks, _coroutine_names(background), strict=True)
        if name == "_finish_recording"
    ]
    return task


@pytest.mark.asyncio
async def test_recording_takes_over_the_users_playing_session(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    recording_dir: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """One upstream connection: the recorder reads the viewer's relay, which outlives the viewer."""
    viewer, worker = await _viewer(env, tmp_path, "alice")
    (recording_dir / "ffmpeg.log").write_bytes(b"earlier\n")
    recorder = FakeProcess(stderr=[b"frame=1\n", b"frame=2\n"])
    launcher = _relaunch(monkeypatch, [recorder])
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        recording = await transcode.record_live(
            "alice",
            "http://live",
            "src",
            str(recording_dir),
            60,
        )
    assert f"Recording {recording_dir} for 60s from its session" in caplog.messages
    relay = viewer["relay"]
    assert recording.relay is relay
    assert len(upstreams.opened) == 1
    assert "alice" not in env.sessions
    assert worker.signals == ["TERM"]
    assert worker.stdin.closed
    assert not relay.finished
    assert not upstreams.opened[0].closed
    (launch,) = launcher.launches
    assert launch.options["stdin"] == asyncio.subprocess.PIPE
    sample = recording_dir / "probe.ts"
    assert sample.read_bytes() == ts_source()
    assert launch.command == fast_start.recorder_command(
        str(recording_dir),
        cache.load_server_settings()["transcode_hw"],
        "1080p",
        "high",
        60,
        probe.probe_segment(str(sample)),
    )
    # The recorder starts at the source's keyframe.
    await recorder.stdin.wait_for(len(ts_source()))
    assert bytes(recorder.stdin.written) == ts_source()
    assert transcode._recordings == {recording}
    assert not recording.finished()
    await _finish_task(tasks).run()
    assert recording.finished()
    assert not transcode._recordings
    assert (recording_dir / "ffmpeg.log").read_bytes() == b"earlier\nframe=1\nframe=2\n"
    # With its last subscriber gone, the released relay closes its upstream.
    await until(lambda: relay.finished and upstreams.opened[0].closed)
    assert recorder.stdin.closed


@pytest.mark.asyncio
async def test_a_recording_keeps_the_users_audio_language(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    recording_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """It records the track the user would have watched."""
    del tasks, upstreams
    report = {
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "mpeg2video", "height": 1080},
            {"index": 1, "codec_type": "audio", "codec_name": "ac3", "tags": {"language": "eng"}},
            {"index": 2, "codec_type": "audio", "codec_name": "ac3", "tags": {"language": "spa"}},
        ],
    }
    env.run.program("ffprobe", Program(stdout=json.dumps(report)), when="-show_streams")
    cache.save_user_settings("alice", {**cache.load_user_settings("alice"), "audio_lang": "es"})
    launcher = _relaunch(monkeypatch, [FakeProcess(exit_code=None)])
    recording = await transcode.record_live("alice", "http://live", "src", str(recording_dir), 60)
    (command,) = launcher.commands
    assert command[command.index("0:v:0") + 2] == "0:2"
    await asyncio.to_thread(recording.stop)


@pytest.mark.asyncio
async def test_recording_without_a_session_opens_its_own_relay_and_stops_from_a_thread(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    recording_dir: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """Another user's session of the channel, or the user's of another, is left alone."""
    other, worker = await _viewer(env, tmp_path, "bob")
    elsewhere, _ = await _viewer(env, tmp_path, "alice")
    elsewhere["url"] = "http://other"
    recorder = FakeProcess(exit_code=None)
    _relaunch(monkeypatch, [recorder])
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        recording = await transcode.record_live(
            "alice",
            "http://live",
            "src",
            str(recording_dir),
            60,
        )
    assert f"Recording {recording_dir} for 60s from upstream" in caplog.messages
    assert recording.relay not in (other["relay"], elsewhere["relay"])
    assert len(upstreams.opened) == 3
    assert env.sessions == {"bob": other, "alice": elsewhere}
    assert worker.signals == []
    assert not recording.relay.finished
    await asyncio.to_thread(recording.stop)
    assert recorder.signals == ["TERM"]
    assert recording.finished()
    await _finish_task(tasks).run()
    await until(lambda: recording.relay.finished)
    assert [upstream.closed for upstream in upstreams.opened] == [False, False, True]


@pytest.mark.asyncio
async def test_a_recording_reads_its_channel_as_a_player_s_relay_would(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    recording_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Its source's TS stream, with the configured user agent; encoded as its sample probed.

    Later sessions of the channel start from that probe.
    """
    del tasks
    cache.remember_live_ts("src", True)
    env.web.routes["http://live.ts"] = env.web.routes["http://live"]
    sample = recording_dir / "probe.ts"
    hd = '{"streams": [{"codec_type": "video", "codec_name": "h264", "height": 720}]}'
    env.run.program("ffprobe", Program(stdout=hd), when=str(sample))
    launcher = _relaunch(monkeypatch, [FakeProcess(exit_code=None)])
    recording = await transcode.record_live(
        "alice",
        "http://live.m3u8",
        "src",
        str(recording_dir),
        60,
    )
    (fetch,) = env.web.fetches
    assert (fetch.url, fetch.headers) == ("http://live.ts", {"User-agent": cache.get_user_agent()})
    probed = probe.probe_segment(str(sample))
    assert probed is not None
    assert probed.height == 720
    (command,) = launcher.commands
    settings = cache.load_server_settings()
    assert command == fast_start.recorder_command(
        str(recording_dir),
        settings["transcode_hw"],
        settings["max_resolution"],
        settings["quality"],
        60,
        probed,
    )
    cached, _ = probe.probe_media("http://live.m3u8", source_id="src")
    assert cached == probed
    await asyncio.to_thread(recording.stop)
    assert len(upstreams.opened) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("viewing", [True, False])
async def test_recording_launch_failure_closes_only_a_relay_it_opened(
    env: _Env,
    upstreams: FakeUpstreams,
    recording_dir: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    viewing: bool,
):
    if viewing:
        await _viewer(env, tmp_path, "alice")
    _relaunch(monkeypatch, [], error=OSError("no ffmpeg"))
    with pytest.raises(OSError, match="no ffmpeg"):
        await transcode.record_live("alice", "http://live", "src", str(recording_dir), 60)
    (upstream,) = upstreams.opened
    assert upstream.closed is not viewing
    assert set(env.sessions) == ({"alice"} if viewing else set())
    assert not transcode._recordings


@pytest.mark.asyncio
async def test_recording_guards_the_recorder_pipes(
    env: _Env,
    tasks: BackgroundTasks,
    recording_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    deaf = FakeProcess(exit_code=None)
    monkeypatch.setattr(deaf, "stdin", None)
    mute = FakeProcess(exit_code=None)
    _relaunch(monkeypatch, [deaf, mute])
    with pytest.raises(ValueError, match=r"^Expected process\.stdin is not None\.$"):
        await transcode.record_live("alice", "http://live", "src", str(recording_dir), 60)
    # A recorder it cannot feed is stopped.
    assert deaf.signals == ["TERM"]
    await transcode.record_live("alice", "http://live", "src", str(recording_dir), 60)
    mute.stderr = None
    with pytest.raises(ValueError, match=r"^Expected process\.stderr is not None\.$"):
        await _finish_task(tasks).run()


@pytest.mark.asyncio
async def test_shutdown_stops_recordings_and_closes_their_relays(
    env: _Env,
    upstreams: FakeUpstreams,
    recording_dir: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    viewer, worker = await _viewer(env, tmp_path, "bob")
    recorder = FakeProcess(exit_code=None)
    _relaunch(monkeypatch, [recorder])
    recording = await transcode.record_live(
        "alice",
        "http://live",
        "src",
        str(recording_dir),
        60,
    )
    await transcode.shutdown()
    assert (recorder.signals, worker.signals) == (["TERM"], ["TERM"])
    assert recording.relay.finished
    assert viewer["relay"].finished
    assert [upstream.closed for upstream in upstreams.opened] == [True, True]
    assert not transcode._recordings
    assert not env.sessions


# =============================================================================
# Stream limits and session queries
# =============================================================================


def _owned(
    tmp_path: pathlib.Path,
    *,
    started: float,
    username: str = "",
    source_id: str = "",
) -> transcode.TranscodeSession:
    return transcode.TranscodeSession(
        username=username,
        source_id=source_id,
        started=started,
        dir=str(tmp_path),
        process=None,
        url="http://stream.test/live",
    )


def test_user_and_source_sessions_filter_and_sort_by_start(
    env: _Env,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    env.sessions["a3"] = _owned(tmp_path, started=3, username="alice", source_id="src1")
    env.sessions["m1"] = _owned(tmp_path, started=1, username="alice", source_id="src1")
    env.sessions["s2"] = _owned(tmp_path, started=2, username="bob", source_id="src2")
    # Ids sort opposite to start order, so only the start key orders them.
    legacy = _owned(tmp_path, started=99, username="alice", source_id="src1")
    # Sessions recovered from before start times were recorded lack "started".
    monkeypatch.delitem(cast(Mapping[str, object], legacy), "started")
    env.sessions["z-legacy"] = legacy
    assert [sid for sid, _ in transcode.get_user_sessions("alice")] == [
        "z-legacy",
        "m1",
        "a3",
    ]
    assert [sid for sid, _ in transcode.get_source_sessions("src1")] == [
        "z-legacy",
        "m1",
        "a3",
    ]
    assert transcode.get_user_sessions("alice")[0][1] is legacy
    assert transcode.get_user_sessions("nobody") == []


class TestEnforceStreamLimits:
    """Tests for enforce_stream_limits."""

    def test_no_limits_returns_none(self):
        assert asyncio.run(transcode.enforce_stream_limits("alice", None, 0, 0)) is None

    def test_user_limit_stops_oldest(self, env: _Env, tmp_path: pathlib.Path):
        for sid, started in [("s1", 1), ("s2", 2)]:
            env.sessions[sid] = _live(tmp_path / sid)
            env.sessions[sid].update(username="alice", started=started)
        assert asyncio.run(transcode.enforce_stream_limits("alice", None, 2, 0)) is None
        assert set(env.sessions) == {"s2"}

    def test_user_below_limit_keeps_sessions(self, env: _Env, tmp_path: pathlib.Path):
        env.sessions["s1"] = _live(tmp_path)
        env.sessions["s1"]["username"] = "alice"
        assert asyncio.run(transcode.enforce_stream_limits("alice", None, 2, 0)) is None
        assert set(env.sessions) == {"s1"}

    def test_source_limit_stops_user_session(self, env: _Env, tmp_path: pathlib.Path):
        env.sessions["s1"] = _live(tmp_path)
        env.sessions["s1"].update(username="alice", source_id="src1")
        assert asyncio.run(transcode.enforce_stream_limits("alice", "src1", 0, 1)) is None
        assert not env.sessions

    def test_source_limit_returns_error_for_other_user(self, env: _Env, tmp_path: pathlib.Path):
        env.sessions["s1"] = _live(tmp_path)
        env.sessions["s1"].update(username="bob", source_id="src1")
        result = asyncio.run(transcode.enforce_stream_limits("alice", "src1", 0, 1))
        assert result == "Source at capacity (1 streams)"
        assert "s1" in env.sessions


def test_get_session_returns_a_copy(env: _Env, tmp_path: pathlib.Path):
    env.sessions["test"] = _live(tmp_path)
    session = transcode.get_session("test")
    assert session == env.sessions["test"]
    assert session is not env.sessions["test"]
    assert transcode.get_session("nonexistent") is None


def test_touch_session_records_heartbeat(env: _Env, tmp_path: pathlib.Path):
    env.sessions["test"] = _live(tmp_path)
    env.sessions["test"]["last_access"] = _NOW - 100
    assert transcode.touch_session("test") is True
    assert env.sessions["test"].get("last_access") == _NOW
    assert transcode.touch_session("nonexistent") is False


class TestGetSessionProgress:
    """Tests for get_session_progress."""

    def test_progress_with_playlist(self, env: _Env, tmp_path: pathlib.Path):
        (tmp_path / "stream.m3u8").write_text(
            "#EXTM3U\n#EXTINF:3.0,\nseg0.ts\n#EXTINF:3.5,\nseg1.ts\n",
        )
        env.sessions["test"] = _live(tmp_path)
        env.sessions["test"].update(last_access=0, username="alice")
        assert transcode.get_session_progress("test", "alice") == {
            "segment_count": 2,
            "duration": 6.5,
        }
        assert env.sessions["test"].get("last_access") == _NOW

    def test_progress_no_playlist(self, env: _Env, tmp_path: pathlib.Path):
        env.sessions["test"] = _live(tmp_path)
        env.sessions["test"]["username"] = "alice"
        assert transcode.get_session_progress("test", "alice") == {
            "segment_count": 0,
            "duration": 0.0,
        }

    def test_progress_nonexistent_session(self):
        assert transcode.get_session_progress("nonexistent", "alice") is None

    def test_another_users_progress_reads_as_absent_and_keeps_no_heartbeat(
        self,
        env: _Env,
        tmp_path: pathlib.Path,
    ):
        env.sessions["test"] = _live(tmp_path)
        env.sessions["test"].update(last_access=0, username="alice")
        assert transcode.get_session_progress("test", "eve") is None
        assert env.sessions["test"].get("last_access") == 0

    def test_progress_reads_the_fast_start_rendition(self, env: _Env, tmp_path: pathlib.Path):
        (tmp_path / "low.m3u8").write_text("#EXTINF:2.0,\nlow_0.ts\n")
        (tmp_path / "up.m3u8").write_text("#EXTINF:1.5,\nup_0.ts\n#EXTINF:1.5,\nup_1.ts\n")
        env.sessions["s"] = _fast_session(tmp_path)
        env.sessions["s"]["username"] = "alice"
        assert transcode.get_session_progress("s", "alice") == {
            "segment_count": 1,
            "duration": 2.0,
        }
        env.sessions["s"]["output"] = "up"
        assert transcode.get_session_progress("s", "alice") == {
            "segment_count": 2,
            "duration": 3.0,
        }


def test_clear_url_session(env: _Env):
    env.urls["http://test"] = "session-123"
    assert transcode.clear_url_session("http://test") == "session-123"
    assert not env.urls
    assert transcode.clear_url_session("http://nonexistent") is None


def test_a_new_ffmpeg_moves_its_session_to_where_it_plays_from(
    env: _Env,
    tmp_path: pathlib.Path,
):
    session = _live(tmp_path)
    replacing = transcode._DeadProcess()
    session.update(
        process=replacing,
        seek_offset=15,
        caption_timestamp_origin=3.0,
        finished=True,
    )
    env.sessions["resume"] = session
    process = FakeProcess(exit_code=None)
    adopt = functools.partial(transcode._adopt, continuing=False, replacing=replacing)
    with transcode._transcode_lock:
        assert adopt("resume", session.copy(), process, 30.0, starting=False)
    assert session["process"] is process
    assert session.get("seek_offset") == 30.0
    # The timeline moved, so the caption clock must be measured again; the new ffmpeg
    # has not reached the end.
    assert "caption_timestamp_origin" not in session
    assert "finished" not in session
    assert env.urls == {"http://live": "resume"}
    # A session that ended meanwhile is not brought back.
    with transcode._transcode_lock:
        assert not adopt("missing", session, process, 0.0, starting=False)
    assert "missing" not in env.sessions
    # Nor is one stopped while the new ffmpeg launched: the stop took its placeholder.
    session["process"] = None
    with transcode._transcode_lock:
        assert not adopt("resume", session.copy(), process, 0.0, starting=False)
    assert session["process"] is None
    # A starting session is registered with its first ffmpeg.
    with transcode._transcode_lock:
        assert adopt("new", _live(tmp_path, url="http://m"), process, 0.0, starting=True)
    assert env.sessions["new"]["process"] is process
    assert env.urls["http://m"] == "new"


# =============================================================================
# Startup recovery
# =============================================================================


def _vod_dir(root: pathlib.Path, name: str, info: object, *, segment: bool = True) -> pathlib.Path:
    directory = root / f"netv_transcode_{name}"
    directory.mkdir(parents=True)
    (directory / "session.json").write_text(info if isinstance(info, str) else json.dumps(info))
    if segment:
        (directory / "seg000.ts").write_bytes(b"x" * 2000)
    return directory


def test_recovery_removes_orphaned_dirs(env: _Env):
    env.root.mkdir()
    orphan = env.root / "netv_transcode_orphan"
    orphan.mkdir()
    (orphan / "seg000.ts").write_bytes(b"data")
    transcode.cleanup_and_recover_sessions()
    assert not orphan.exists()


def test_recovery_restores_valid_vod_session(env: _Env):
    _vod_dir(
        env.root,
        "vod123",
        {
            "session_id": "vod123",
            "url": "http://movie.mp4",
            "is_vod": True,
            "started": 5,
            "duration": 3600,
            "subtitle_indices": [2],
            "username": "alice",
            "plan": _PLAN.to_cache(),
        },
    )
    transcode.cleanup_and_recover_sessions()
    session = env.sessions["vod123"]
    assert env.urls == {"http://movie.mp4": "vod123"}
    assert isinstance(session["process"], transcode._DeadProcess)
    assert (session["started"], session.get("last_access")) == (5, _NOW)
    assert (session.get("duration"), session.get("subtitles")) == (3600, [2])
    assert (session.get("is_vod"), session.get("username")) == (True, "alice")
    assert session.get("vod_plan") == _PLAN


def test_recovery_removes_a_session_that_kept_no_plan(env: _Env):
    """Its later ffmpegs could not encode as its first did."""
    directory = _vod_dir(env.root, "old", {"session_id": "old", "url": "http://m", "is_vod": True})
    transcode.cleanup_and_recover_sessions()
    assert not directory.exists()
    assert not env.sessions


@pytest.mark.parametrize(
    "info",
    [
        {"session_id": "s", "url": "http://m", "is_vod": False, "plan": _PLAN.to_cache()},
        {"session_id": "s", "is_vod": True, "plan": _PLAN.to_cache()},
    ],
)
def test_recovery_removes_a_session_that_is_no_movie_or_names_no_url(
    env: _Env,
    info: dict[str, object],
):
    directory = _vod_dir(env.root, "s", info)
    transcode.cleanup_and_recover_sessions()
    assert not directory.exists()
    assert not env.sessions


def test_recovery_removes_expired_vod_session(env: _Env):
    directory = _vod_dir(
        env.root,
        "expired",
        {"session_id": "expired", "url": "http://old.mp4", "is_vod": True},
    )
    os.utime(directory, (_NOW - 61, _NOW - 61))
    cache.save_server_settings({**cache.load_server_settings(), "vod_transcode_cache_mins": 1})
    transcode.cleanup_and_recover_sessions()
    assert not directory.exists()
    assert not env.sessions


def test_recovery_ignores_plain_files_and_dangling_links(env: _Env):
    env.root.mkdir()
    stray = env.root / "netv_transcode_file"
    stray.write_text("x")
    dangling = env.root / "netv_transcode_link"
    dangling.symlink_to(env.root / "missing")
    transcode.cleanup_and_recover_sessions()
    assert stray.exists()
    assert dangling.is_symlink()
    assert not env.sessions


def test_recovery_removes_session_without_segments(env: _Env):
    directory = _vod_dir(
        env.root,
        "empty",
        {"session_id": "e", "url": "http://m", "is_vod": True},
        segment=False,
    )
    transcode.cleanup_and_recover_sessions()
    assert not directory.exists()
    assert not env.sessions


def test_recovery_removes_corrupt_session_json(env: _Env):
    directory = _vod_dir(env.root, "bad", "{not json")
    transcode.cleanup_and_recover_sessions()
    assert not directory.exists()


@pytest.mark.parametrize(
    "existing_seek,new_seek,winner",
    [(0, 5, "new"), (5, 0, "old"), (0, 0, "new")],
)
def test_recovery_prefers_seeked_or_newer_duplicate(
    env: _Env,
    tmp_path: pathlib.Path,
    existing_seek: int,
    new_seek: int,
    winner: str,
):
    env.sessions["old"] = transcode.TranscodeSession(
        seek_offset=existing_seek,
        last_access=0,
        dir=str(tmp_path),
        process=None,
        started=_NOW,
        url="http://stream.test/live",
    )
    env.urls["http://m"] = "old"
    _vod_dir(
        env.root,
        "new",
        {
            "session_id": "new",
            "url": "http://m",
            "is_vod": True,
            "seek_offset": new_seek,
            "plan": _PLAN.to_cache(),
        },
    )
    transcode.cleanup_and_recover_sessions()
    assert "new" in env.sessions
    assert env.urls["http://m"] == winner


def test_a_recovered_session_resumes_with_every_probe_fact(env: _Env, tmp_path: pathlib.Path):
    """HDR tone-mapping, the HLS demuxer, copied LC surround: all ride on the probe."""
    media = MediaInfo(
        video_codec="hevc",
        audio_codec="aac",
        pix_fmt="yuv420p10le",
        audio_channels=6,
        audio_sample_rate=48_000,
        audio_profile="LC",
        audio_index=2,
        width=3840,
        height=2160,
        is_10bit=True,
        is_hdr=True,
        is_hls=True,
        duration=99,
    )
    directory = env.root / "netv_transcode_p"
    directory.mkdir(parents=True)
    (directory / "seg000.ts").write_bytes(b"x" * 2000)
    session = _live(directory, url="http://m")
    session.update(is_vod=True, vod_plan=_PLAN, started=_NOW)
    transcode._write_session_info("p", session, media)
    transcode.cleanup_and_recover_sessions()
    assert probe.probe_media("http://m", source_id="") == (media, [])


def test_recovery_restores_probe_cache(env: _Env):
    info = {
        "session_id": "p",
        "url": "http://m",
        "is_vod": True,
        "duration": 99,
        "series_id": "s:7",
        "episode_id": 8,
        "subtitles": [{"index": 2, "lang": "eng"}, 3],
        "plan": _PLAN.to_cache(),
        "probe": {
            "video_codec": "hevc",
            "duration": 99,
            "width": 3840,
            "height": 2160,
            "interlaced": True,
            "subtitles": [{"index": 2, "lang": "eng"}],
            "audio_tracks": [
                {
                    "index": 1,
                    "lang": "eng",
                    "codec": "ac3",
                    "channels": 6,
                    "sample_rate": 48_000,
                    "profile": "",
                    "default": True,
                },
            ],
        },
    }
    _vod_dir(env.root, "p", info)
    transcode.cleanup_and_recover_sessions()
    media, subs = probe.probe_media("http://m", "s:7", 8, source_id="")
    assert media is not None
    assert (media.video_codec, media.height, media.duration, media.interlaced) == (
        "hevc",
        2160,
        99,
        True,
    )
    assert subs == [SubtitleStream(index=2, lang="eng", name="")]
    assert [t.lang for t in media.audio_tracks] == ["eng"]
    assert probe.probe_media("http://m", source_id="") == (media, subs)
    assert env.run.calls == []


# =============================================================================
# Playlist and caption helpers
# =============================================================================


def test_calc_hls_duration_sums_the_playlist(tmp_path: pathlib.Path):
    playlist_path = tmp_path / "stream.m3u8"
    assert transcode._calc_hls_duration(playlist_path) == 0.0
    playlist_path.write_text("#EXTM3U\n#EXTINF:3.5,\nseg0.ts\n#EXTINF:3.0,\nseg1.ts\n")
    assert transcode._calc_hls_duration(playlist_path) == 6.5


class TestBuildSubtitleTracks:
    """Tests for _build_subtitle_tracks."""

    def test_builds_track_list(self):
        sub_info: list[transcode.StoredSubtitle | int] = [
            {"index": 2, "lang": "eng", "name": "English"},
            {"index": 3, "lang": "jpn", "name": "Japanese"},
        ]
        assert transcode._build_subtitle_tracks("session-123", sub_info) == [
            {
                "url": "/subs/session-123/sub0.vtt",
                "lang": "eng",
                "label": "English",
                "default": True,
            },
            {
                "url": "/subs/session-123/sub1.vtt",
                "lang": "jpn",
                "label": "Japanese",
                "default": False,
            },
        ]

    def test_empty_sub_info(self):
        assert transcode._build_subtitle_tracks("s", []) == []
        assert transcode._build_subtitle_tracks("s", None) == []

    def test_non_dict_sub_info(self):
        """Returns empty list for old format (indices only)."""
        assert transcode._build_subtitle_tracks("s", [2, 3]) == []


class TestCaptionMasterPlaylist:
    def test_links_native_hls_subtitle_renditions(self):
        result = transcode._caption_master_playlist(
            [
                {"lang": "eng", "name": "English"},
                {"lang": "spa", "name": 'Español "CC"'},
                {"lang": "", "name": "  "},
            ],
            "1080p",
        )
        assert result == (
            "#EXTM3U\n#EXT-X-VERSION:3\n"
            '#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="captions",NAME="English",LANGUAGE="eng",'
            'DEFAULT=NO,AUTOSELECT=YES,FORCED=NO,URI="sub0.m3u8"\n'
            '#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="captions",NAME="Español \'CC\'",'
            'LANGUAGE="spa",DEFAULT=NO,AUTOSELECT=YES,FORCED=NO,URI="sub1.m3u8"\n'
            '#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="captions",NAME="",LANGUAGE="und",'
            'DEFAULT=NO,AUTOSELECT=YES,FORCED=NO,URI="sub2.m3u8"\n'
            '#EXT-X-STREAM-INF:BANDWIDTH=9440000,SUBTITLES="captions"\nstream.m3u8\n'
        )

    def test_names_unnamed_tracks_and_disambiguates_duplicates(self):
        result = transcode._caption_master_playlist(
            [
                {"lang": "eng", "name": "English"},
                {"lang": "eng", "name": "English"},
                {"lang": "eng", "name": ""},
            ],
            "720p",
        )
        assert 'NAME="English",' in result
        assert 'NAME="English 2",' in result
        assert 'NAME="Captions 3",' in result


class TestWebvttTimestampMap:
    def test_derives_the_clock_origin_from_a_later_video_segment(self, tmp_path: pathlib.Path):
        (tmp_path / "stream.m3u8").write_text(
            "#EXTM3U\n#EXTINF:4.0,\nseg000.ts\n#EXTINF:4.0,\nseg001.ts\n",
        )
        (tmp_path / "seg000.ts").touch()
        (tmp_path / "seg001.ts").write_bytes(video_packet(14.08))
        assert transcode._caption_timestamp_origin(str(tmp_path)) == pytest.approx(10.08)

    def test_maps_webvtt_to_the_mpeg_ts_clock(self):
        mapped = transcode.add_webvtt_timestamp_map(
            "WEBVTT\n\n00:01.000 --> 00:03.000\nCaption\n",
            10.08,
        )
        assert mapped == (
            "WEBVTT\nX-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:907200\n"
            "\n00:01.000 --> 00:03.000\nCaption\n"
        )
        crlf = transcode.add_webvtt_timestamp_map("WEBVTT\r\n\r\nWEBVTT\r\n", 1)
        assert crlf == "WEBVTT\r\nX-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:90000\r\n\r\nWEBVTT\r\n"

    def test_wraps_the_timestamp_at_33_bits(self):
        mapped = transcode.add_webvtt_timestamp_map("WEBVTT\n", (1 << 33) / 90_000 + 1)
        assert "MPEGTS:90000\n" in mapped

    def test_preserves_existing_mapping_and_non_webvtt_content(self):
        mapped = "WEBVTT\r\nX-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:90000\r\n"
        assert transcode.add_webvtt_timestamp_map(mapped, 10.08) == mapped
        assert transcode.add_webvtt_timestamp_map("not WebVTT", 10.08) == "not WebVTT"
        assert transcode.add_webvtt_timestamp_map("WEBVTT\n", None) == "WEBVTT\n"


def test_caption_timestamp_origin_paths(env: _Env, tmp_path: pathlib.Path):
    assert transcode.get_caption_timestamp_origin("missing") is None
    env.sessions["cached"] = _live(tmp_path)
    env.sessions["cached"]["caption_timestamp_origin"] = 3
    assert transcode.get_caption_timestamp_origin("cached") == 3.0
    env.sessions["none"] = _live(tmp_path)
    assert transcode.get_caption_timestamp_origin("none") is None
    _media_playlist(tmp_path / "stream.m3u8", ["seg0.ts"], start_pts=4.5)
    assert transcode.get_caption_timestamp_origin("none") == 4.5
    assert env.sessions["none"].get("caption_timestamp_origin") == 4.5


def test_caption_timestamp_origin_none_when_session_stops_while_reading(
    env: _Env,
    tmp_path: pathlib.Path,
):
    # Opening a FIFO blocks the reader until a writer opens it: the session
    # is removed between the two locked sections of the lookup.
    (tmp_path / "stream.m3u8").write_text("#EXTINF:2,\nseg0.ts\n")
    fifo = tmp_path / "seg0.ts"
    os.mkfifo(fifo)
    env.sessions["gone"] = _live(tmp_path)
    results: list[float | None] = []
    reader = threading.Thread(
        target=lambda: results.append(transcode.get_caption_timestamp_origin("gone")),
    )
    reader.start()
    with fifo.open("wb") as writer:
        env.sessions.pop("gone")
        writer.write(video_packet(1.0))
    reader.join(timeout=5)
    assert results == [None]


def test_caption_timestamp_origin_skips_nested_names_and_counts_elapsed(tmp_path: pathlib.Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.ts").write_bytes(video_packet(99))
    (tmp_path / "seg0.ts").write_bytes(b"not mpeg-ts")
    (tmp_path / "stream.m3u8").write_text("#EXTINF:4,\nsub/x.ts\n#EXTINF:4,\nseg0.ts\n")
    assert transcode._caption_timestamp_origin(str(tmp_path)) is None
    (tmp_path / "seg1.ts").write_bytes(video_packet(10))
    with (tmp_path / "stream.m3u8").open("a") as playlist_file:
        playlist_file.write("#EXTINF:2,\nseg1.ts\n")
    assert transcode._caption_timestamp_origin(str(tmp_path)) == 6.0


# =============================================================================
# start_transcode routing
# =============================================================================


def _existing(
    env: _Env,
    tmp_path: pathlib.Path,
    url: str,
    *,
    username: str | None = None,
    last_access: float | None = None,
    audio_passthrough: bool = False,
    fast_start: bool = False,
) -> None:
    directory = tmp_path / "old"
    directory.mkdir()
    session = _live(directory, url=url)
    if username is not None:
        session["username"] = username
    if last_access is not None:
        session["last_access"] = last_access
    # Absent and False are distinct for these flags: set only what the case needs.
    if audio_passthrough:
        session["audio_passthrough"] = True
    if fast_start:
        session["fast_start"] = True
    env.sessions["old"] = session
    env.urls[url] = "old"


@pytest.mark.asyncio
async def test_start_rejects_bandwidth_saver_for_vod():
    with pytest.raises(HTTPException) as error:
        await transcode.start_transcode("http://m", "movie", bandwidth_saver=True)
    assert (error.value.status_code, error.value.detail) == (
        400,
        "Adaptive playback is only supported for live streams",
    )


@pytest.mark.asyncio
async def test_a_start_without_stream_limits_admits_every_stream(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    """Neither its user's streams nor its source's are limited unless asked."""
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": False})
    for username in ("alice", "bob"):
        (tmp_path / username).mkdir()
        env.sessions[username] = _live(tmp_path / username, url=f"http://{username}")
        env.sessions[username].update(username=username, source_id="src")
    held = {name: session["process"] for name, session in env.sessions.items()}
    result = await transcode.start_transcode(
        "http://movie",
        "movie",
        username="alice",
        source_id="src",
    )
    assert set(env.sessions) == {"alice", "bob", result["session_id"]}
    assert all(process is not None and process.returncode is None for process in held.values())


@pytest.mark.asyncio
async def test_a_series_started_without_its_name_records_none(env: _Env, tasks: BackgroundTasks):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_series": True})
    env.run.program("ffprobe", Program(stdout=_MOVIE_PROBE))
    await transcode.start_transcode("http://ep1", "series", series_id="s:3", episode_id=1)
    assert probe._series_probe_cache["s:3"].get("name") == ""


@pytest.mark.asyncio
async def test_a_start_waits_only_for_starts_of_its_own_url(env: _Env, tasks: BackgroundTasks):
    """Another URL's start, held up by its server, holds no other start back."""
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": False})
    answer = threading.Event()

    def slow_playlist() -> FakeResponse:
        answer.wait()
        return FakeResponse(b"#EXTM3U\n#EXTINF:6,\na0.ts\n")

    # HLS: a start opens its playlist, here held, and checks no server for byte ranges.
    env.web.routes["http://a.m3u8"] = slow_playlist
    first = asyncio.create_task(transcode.start_transcode("http://a.m3u8", "movie"))
    await until(lambda: "http://a.m3u8" in env.web.urls)
    try:
        await asyncio.wait_for(transcode.start_transcode("http://b.m3u8", "movie"), 5)
        assert not first.done()
    finally:
        answer.set()
    await first
    assert len(env.sessions) == 2


@pytest.mark.asyncio
async def test_start_enforces_stream_limits(env: _Env, tmp_path: pathlib.Path):
    env.sessions["bob"] = _live(tmp_path, url="http://other")
    env.sessions["bob"].update(username="bob", source_id="src")
    with pytest.raises(HTTPException) as error:
        await transcode.start_transcode(
            "http://live",
            username="alice",
            source_id="src",
            source_max_streams=1,
        )
    assert (error.value.status_code, error.value.detail) == (429, "Source at capacity (1 streams)")
    assert env.launcher.commands == []


@pytest.mark.asyncio
async def test_start_replaces_own_live_session_for_bandwidth_saver(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
):
    del tasks
    env.run.program("ffprobe", Program(stdout=probed_video_json()))
    _existing(env, tmp_path, "http://live", username="alice")
    old = env.sessions["old"]["process"]
    result = await transcode.start_transcode(
        "http://live",
        username="alice",
        bandwidth_saver=True,
    )
    sid = result["session_id"]
    assert set(env.sessions) == {sid}
    assert old is not None
    assert old.returncode == -15
    assert env.sessions[sid].get("bandwidth_saver") is True
    (worker,) = env.launcher.commands
    assert "min(ih\\,720)" in _option(worker, "-vf")
    assert len(upstreams.opened) == 1


@pytest.mark.asyncio
async def test_start_replaces_own_dolby_movie_for_an_aac_client_at_its_position(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": False})
    _existing(env, tmp_path, "http://movie", username="alice", audio_passthrough=True)
    env.sessions["old"]["seek_offset"] = 30
    result = await transcode.start_transcode(
        "http://movie",
        "movie",
        username="alice",
        position=30.0,
    )
    sid = result["session_id"]
    assert set(env.sessions) == {sid}
    assert env.sessions[sid].get("seek_offset") == 30
    assert env.sessions[sid].get("audio_passthrough") is False
    (command,) = env.launcher.commands
    assert _option(command, "-ss") == "30.0"


@pytest.mark.asyncio
async def test_start_replaces_own_movie_in_another_audio_language_at_its_position(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": False})
    _existing(env, tmp_path, "http://movie", username="alice")
    env.sessions["old"].update(seek_offset=30, audio_lang="fr", is_vod=True, vod_plan=_PLAN)
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode.start_transcode(
            "http://movie",
            "movie",
            username="alice",
            position=30.0,
        )
    sid = result["session_id"]
    assert set(env.sessions) == {sid}
    # A user who chose no language gets the track the file marks default.
    assert env.sessions[sid].get("audio_lang") == ""
    (command,) = env.launcher.commands
    assert _option(command, "-ss") == "30.0"
    assert "Restarting session old for audio language" in [r.getMessage() for r in caplog.records]


@pytest.mark.asyncio
async def test_start_reuses_own_movie_in_the_users_audio_language(
    env: _Env,
    tmp_path: pathlib.Path,
):
    _existing(env, tmp_path, "http://movie", username="alice")
    env.sessions["old"].update(audio_lang="", is_vod=True, vod_plan=_PLAN)
    result = await transcode.start_transcode("http://movie", "movie", username="alice")
    assert result["session_id"] == "old"
    assert env.launcher.commands == []


@pytest.mark.asyncio
async def test_start_replaces_own_plain_live_session_without_reusing_it(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    del tasks
    env.run.program("ffprobe", Program(stdout=probed_video_json()))
    _existing(env, tmp_path, "http://live", username="alice")
    env.sessions["old"]["audio_lang"] = "fr"
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode.start_transcode("http://live", username="alice")
    assert result["session_id"] != "old"
    assert len(upstreams.opened) == 1
    about_old = [m for m in (r.getMessage() for r in caplog.records) if m.endswith(" old")]
    assert about_old == ["Cleaning up invalid session old", "Stopped transcode session old"]


@pytest.mark.asyncio
async def test_live_plays_the_users_audio_language(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
):
    """A broadcast's second audio service, as a movie's second track."""
    del tasks, upstreams
    report = {
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "mpeg2video", "height": 1080},
            {"index": 1, "codec_type": "audio", "codec_name": "ac3", "tags": {"language": "eng"}},
            {"index": 2, "codec_type": "audio", "codec_name": "ac3", "tags": {"language": "spa"}},
        ],
    }
    env.run.program("ffprobe", Program(stdout=json.dumps(report)))
    cache.save_user_settings("alice", {**cache.load_user_settings("alice"), "audio_lang": "es"})
    await transcode.start_transcode("http://live", username="alice")
    worker = env.launcher.commands[0]
    assert worker[worker.index("0:v:0") + 2] == "0:2"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bandwidth_saver,audio_passthrough,fast_start,status,detail",
    [
        (True, False, False, 404, "Session not found"),
        (False, True, False, 409, "This stream is playing on another device."),
        (False, False, True, 404, "Session not found"),
    ],
)
async def test_start_refuses_other_users_session(
    env: _Env,
    tmp_path: pathlib.Path,
    bandwidth_saver: bool,
    audio_passthrough: bool,
    fast_start: bool,
    status: int,
    detail: str,
):
    _existing(
        env,
        tmp_path,
        "http://live",
        username="bob",
        audio_passthrough=audio_passthrough,
        fast_start=fast_start,
    )
    with pytest.raises(HTTPException) as error:
        await transcode.start_transcode(
            "http://live",
            username="alice",
            bandwidth_saver=bandwidth_saver,
        )
    assert (error.value.status_code, error.value.detail) == (status, detail)
    assert "old" in env.sessions
    assert env.launcher.commands == []


@pytest.mark.asyncio
async def test_start_rejoins_own_fast_start_session(env: _Env, tmp_path: pathlib.Path):
    _existing(
        env,
        tmp_path,
        "http://live",
        username="alice",
        last_access=_NOW - 1,
        fast_start=True,
    )
    result = await transcode.start_transcode("http://live", username="alice")
    assert result["playlist"] == "/transcode/old/low.m3u8"
    assert env.sessions["old"].get("last_access") == _NOW
    assert env.launcher.commands == []


@pytest.mark.asyncio
async def test_start_reuses_valid_session(
    env: _Env,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    _existing(env, tmp_path, "http://movie")
    env.sessions["old"]["is_vod"] = True
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode.start_transcode("http://movie", "movie")
    assert (result["session_id"], result["playlist"]) == ("old", "/transcode/old/stream.m3u8")
    assert env.launcher.commands == []
    assert [r.getMessage() for r in caplog.records] == [
        "Found valid existing VOD session old",
        "Reusing active session old",
    ]


@pytest.mark.asyncio
async def test_a_shared_vod_session_admits_only_those_it_was_handed_to(
    env: _Env,
    tmp_path: pathlib.Path,
):
    _existing(env, tmp_path, "http://movie", username="bob")
    env.sessions["old"]["is_vod"] = True
    assert transcode.user_session("old", "alice") is None
    result = await transcode.start_transcode("http://movie", "movie", username="alice")
    assert result["session_id"] == "old"
    assert [
        transcode.user_session(session_id, name) is not None
        for session_id, name in [("old", "alice"), ("old", "bob"), ("old", "eve"), ("gone", "bob")]
    ] == [True, True, False, False]


@pytest.mark.asyncio
async def test_start_replaces_an_expired_session(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    del tasks
    _existing(env, tmp_path, "http://movie", username="alice", last_access=_NOW - 60)
    env.sessions["old"]["is_vod"] = True
    old = env.sessions["old"]["process"]
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode.start_transcode("http://movie", "movie", username="alice")
    sid = result["session_id"]
    assert set(env.sessions) == {sid} != {"old"}
    assert env.urls == {"http://movie": sid}
    assert old is not None
    assert old.returncode == -15
    messages = [r.getMessage() for r in caplog.records]
    assert "Cleaning up invalid session old" in messages
    assert not any(message.startswith("Found valid") for message in messages)


@pytest.mark.asyncio
async def test_start_replaces_a_dead_session_even_when_just_accessed(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    """A recent heartbeat protects a session from casual stops, not from replacement."""
    del tasks
    _existing(env, tmp_path, "http://movie", username="alice", last_access=_NOW - 1)
    env.sessions["old"].update(process=FakeProcess(exited=True), is_vod=True, vod_plan=_PLAN)
    result = await transcode.start_transcode("http://movie", "movie", username="alice")
    sid = result["session_id"]
    assert set(env.sessions) == {sid}
    assert not (tmp_path / "old").exists()
    # A session without a recorded position starts from the beginning.
    assert "-ss" not in env.launcher.commands[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("probes", "bars", "calls"),
    # A session that cuts bars probes for the frame size its crop is cut from.
    [(True, "show", 2), (False, "show", 0), (False, "cut", 2)],
)
async def test_start_resumes_a_cached_vod_session(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    probes: bool,
    bars: cache.BarsMode,
    calls: int,
):
    """Settings changed since do not matter: it probes as its start decided."""
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": not probes})
    _existing(env, tmp_path, "http://movie")
    env.sessions["old"].update(
        process=FakeProcess(exited=True),
        is_vod=True,
        vod_plan=replace(_PLAN, probes=probes, encoding=replace(_SOFTWARE, bars=bars)),
        seek_offset=0,
    )
    (tmp_path / "old" / "seg000.ts").write_bytes(b"x" * 2000)
    result = await transcode.start_transcode("http://movie", "movie", position=9.0)
    assert result["session_id"] == "old"
    (command,) = env.launcher.commands
    assert _option(command, "-i") == "http://movie"
    assert _option(command, "-ss") == "9.0"
    # Ffprobe tries each URL twice.
    assert [call[-1] for call in env.run.calls] == ["http://movie"] * calls


@pytest.mark.asyncio
async def test_start_rotates_the_users_oldest_stream(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    del tasks
    env.sessions["older"] = _live(tmp_path, url="http://other")
    env.sessions["older"].update(username="alice", started=1)
    result = await transcode.start_transcode(
        "http://live",
        username="alice",
        user_max_streams=1,
    )
    assert set(env.sessions) == {result["session_id"]}


@pytest.mark.asyncio
async def test_start_cleans_up_unreusable_session(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    del tasks
    _existing(env, tmp_path, "http://movie")
    env.sessions["old"].update(process=FakeProcess(exited=True), is_vod=True, vod_plan=_PLAN)
    result = await transcode.start_transcode("http://movie", "movie")
    assert set(env.sessions) == {result["session_id"]}
    assert len(env.launcher.commands) == 1


@pytest.mark.asyncio
async def test_start_fast_live_without_dvr(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "live_dvr_mins": 0})
    result = await transcode.start_transcode("http://live")
    assert result.get("master_playlist") == f"/transcode/{result['session_id']}/master.m3u8"
    session = env.sessions[result["session_id"]]
    assert (session.get("username"), session.get("source_id")) == ("", "")
    (worker,) = env.launcher.commands
    assert _option(worker, "-i") == "pipe:0"
    assert "yadif" in _option(worker, "-vf")
    # The relay is the upstream's only reader; probes read its local sample.
    assert len(upstreams.opened) == 1
    assert env.run.calls
    assert all(call[-1].endswith("/probe.ts") for call in env.run.calls)


@pytest.mark.asyncio
async def test_start_retries_movie_with_a_stale_cached_probe(
    env: _Env,
    tasks: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    del tasks
    # The retry probes because it is a movie, not because series are probed.
    cache.save_server_settings({**cache.load_server_settings(), "probe_series": False})
    env.run.program("ffprobe", Program(stdout=_DOLBY_PROBE))
    stale = MediaInfo(video_codec="h264", audio_codec="aac", pix_fmt="yuv420p", height=720)
    probe.remember_probe("http://movie", stale)
    launcher = _relaunch(monkeypatch, [FakeProcess(exited=True, exit_code=1)])
    result = await transcode.start_transcode(
        "http://movie",
        "movie",
        username="alice",
        audio_passthrough=True,
    )
    assert env.sessions[result["session_id"]].get("audio_passthrough") is True
    assert len(launcher.commands) == 2
    assert probe.probe_media("http://movie", source_id="")[0] != stale


@pytest.mark.asyncio
async def test_start_does_not_retry_a_freshly_probed_movie(
    env: _Env,
    monkeypatch: pytest.MonkeyPatch,
):
    env.run.program("ffprobe", Program(stdout=_DOLBY_PROBE))
    launcher = _relaunch(monkeypatch, [FakeProcess(exited=True, exit_code=1)])
    with pytest.raises(HTTPException):
        await transcode.start_transcode("http://movie", "movie", username="alice")
    assert len(launcher.commands) == 1


@pytest.mark.asyncio
async def test_start_reprobes_an_episode_the_series_probe_misfits(
    env: _Env,
    tasks: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_series": True})
    env.run.program("ffprobe", Program(stdout=_DOLBY_PROBE))
    typical = MediaInfo(video_codec="h264", audio_codec="aac", pix_fmt="yuv420p", duration=1)
    probe.restore_probe_cache_entry("http://ep1", typical, [], "s:3", 1)
    probe._series_probe_cache["s:3"]["mru"] = 1
    launcher = _relaunch(monkeypatch, [FakeProcess(exited=True, exit_code=1)])
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await transcode.start_transcode(
            "http://ep4",
            "series",
            series_id="s:3",
            episode_id=4,
            username="alice",
            source_id="src",
        )
    assert "Transcode failed on a cached probe, re-probing and retrying" in [
        r.getMessage() for r in caplog.records
    ]
    assert len(launcher.commands) == 2
    assert [call[-1] for call in env.run.calls if call[0] == "ffprobe"] == ["http://ep4"]
    series = probe._series_probe_cache["s:3"]
    # The misfit is recorded as its own episode; others keep the typical probe.
    assert series["episodes"][4][1] is not None
    assert series["episodes"][4][1].height == 720
    assert series.get("mru") == 1


@pytest.mark.asyncio
async def test_start_reprobes_a_stale_cached_episode(
    env: _Env,
    tasks: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_series": True})
    env.run.program("ffprobe", Program(stdout=_DOLBY_PROBE))
    media = MediaInfo(video_codec="h264", audio_codec="aac", pix_fmt="yuv420p", duration=1)
    probe.restore_probe_cache_entry("http://other", media, [], "s:3", 4)
    probe.restore_probe_cache_entry("http://other", media, [], "s:3", 5)
    launcher = _relaunch(monkeypatch, [FakeProcess(exited=True, exit_code=1)])
    result = await transcode.start_transcode(
        "http://ep",
        "series",
        series_id="s:3",
        episode_id=4,
        series_name="Show",
        username="alice",
        source_id="src",
        audio_passthrough=True,
    )
    sid = result["session_id"]
    assert set(env.sessions) == {sid}
    session = env.sessions[sid]
    assert (session.get("is_vod"), session.get("series_id"), session.get("episode_id")) == (
        True,
        "s:3",
        4,
    )
    assert (session.get("username"), session.get("source_id")) == ("alice", "src")
    # The retry probed afresh and found Dolby audio this client can decode.
    assert session.get("audio_passthrough") is True
    assert len(launcher.commands) == 2
    (series,) = probe.get_series_probe_cache_stats()
    assert series["name"] == "Show"
    assert sorted(episode["episode_id"] for episode in series["episodes"]) == [4, 5]


@pytest.mark.asyncio
@pytest.mark.parametrize("deinterlace", [False, True])
async def test_retry_keeps_the_requested_deinterlacing(
    env: _Env,
    tasks: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
    deinterlace: bool,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "transcode_hw": "software"})
    probe.restore_probe_cache_entry(
        "http://other",
        MediaInfo(video_codec="h264", audio_codec="aac", pix_fmt="yuv420p"),
        [],
        "s:3",
        1,
    )
    launcher = _relaunch(monkeypatch, [FakeProcess(exited=True, exit_code=1)])
    result = await transcode.start_transcode(
        "http://ep",
        "series",
        series_id="s:3",
        deinterlace_fallback=deinterlace,
    )
    assert env.sessions[result["session_id"]].get("series_id") == "s:3"
    first, retried = launcher.commands
    assert ("yadif" in _option(first, "-vf"), "yadif" in _option(retried, "-vf")) == (
        deinterlace,
        deinterlace,
    )


@pytest.mark.asyncio
async def test_failed_movie_start_is_not_retried(
    env: _Env,
    tasks: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    del tasks
    launcher = _relaunch(monkeypatch, [FakeProcess(exited=True, exit_code=1)])
    with pytest.raises(HTTPException) as error:
        await transcode.start_transcode("http://movie", "movie")
    assert error.value.status_code == 500
    assert len(launcher.commands) == 1
    assert not env.sessions


def _save_max_resolution(max_resolution: cache.MaxResolution, *, live_dvr_mins: int = 0) -> None:
    settings = cache.load_server_settings()
    settings["max_resolution"] = max_resolution
    settings["live_dvr_mins"] = live_dvr_mins
    cache.save_server_settings(settings)


@pytest.mark.parametrize(
    "max_resolution,bandwidth_saver,resolution",
    [("1080p", False, "1080p"), ("4k", False, "4k"), ("4k", True, "720p"), ("480p", True, "480p")],
)
def test_live_resolution_caps_saver_at_720p_without_raising_480p(
    max_resolution: cache.MaxResolution,
    bandwidth_saver: bool,
    resolution: cache.MaxResolution,
):
    _save_max_resolution(max_resolution)
    settings = cache.load_server_settings()
    assert transcode._live_resolution(settings, bandwidth_saver=bandwidth_saver) == resolution


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "max_resolution,height,audio,passthrough,dvr_mins,remux",
    [
        ("4k", 2160, "aac", False, 1, True),
        ("1080p", 1440, "aac", False, 60, False),
        ("1080p", 2160, "aac", False, 60, False),
        ("1080p", 1080, "ac3", True, 60, True),
        ("1080p", 1080, "aac", False, 0, False),
    ],
)
async def test_dvr_start_copies_only_copyable_sources(
    env: _Env,
    fast_env: BackgroundTasks,
    max_resolution: cache.MaxResolution,
    height: int,
    audio: str,
    passthrough: bool,
    dvr_mins: int,
    remux: bool,
):
    del fast_env
    _save_max_resolution(max_resolution, live_dvr_mins=dvr_mins)
    source = {
        "streams": [
            {"codec_type": "video", "codec_name": "h264", "pix_fmt": "yuv420p", "height": height},
            {
                "codec_type": "audio",
                "codec_name": audio,
                "channels": 2,
                "sample_rate": "48000",
                "profile": "LC",
            },
        ],
    }
    env.run.program("ffprobe", Program(stdout=json.dumps(source)), when="-show_streams")
    await transcode.start_transcode("http://live", audio_passthrough=passthrough)
    (worker,) = env.launcher.commands
    assert _option(worker, "-i") == "pipe:0"
    assert ("-c" in worker and _option(worker, "-c") == "copy") is remux
    # Routing never probes the upstream URL.
    assert all(call[-1] != "http://live" for call in env.run.calls)


@pytest.mark.asyncio
async def test_start_passes_viewer_choices_to_fast_start(env: _Env, fast_env: BackgroundTasks):
    del fast_env
    _save_max_resolution("4k")
    env.run.program(
        "ffprobe",
        Program(
            stdout=json.dumps(
                {
                    "streams": [
                        {"codec_type": "video", "codec_name": "h264"},
                        {
                            "codec_type": "audio",
                            "codec_name": "eac3",
                            "channels": 6,
                            "sample_rate": "48000",
                        },
                    ],
                },
            ),
        ),
        when="-show_streams",
    )
    result = await transcode.start_transcode(
        "http://live",
        deinterlace_fallback=False,
        audio_passthrough=True,
        bandwidth_saver=True,
        username="alice",
        source_id="src",
    )
    session = env.sessions[result["session_id"]]
    assert (session.get("username"), session.get("source_id")) == ("alice", "src")
    # Its relay dials by its source's rule.
    assert transcode._is_fast_live(session)
    assert session["plan"].source_id == "src"
    assert session.get("bandwidth_saver") is True
    assert session.get("audio_passthrough") is True
    (encoder,) = env.launcher.commands
    assert "yadif" not in _option(encoder, "-vf")
    assert "min(ih\\,720)" in _option(encoder, "-vf")
    assert _option(encoder, "-c:a") == "copy"


@pytest.mark.asyncio
async def test_fast_start_gives_up_when_the_client_disconnects(
    env: _Env,
    fast_env: BackgroundTasks,
    upstreams: FakeUpstreams,
):
    del fast_env
    _save_max_resolution("4k")
    with pytest.raises(HTTPException) as error:
        await transcode.start_transcode("http://live", is_disconnected=_disconnected)
    assert (error.value.status_code, error.value.detail) == (499, "Playback request disconnected")
    (worker,) = env.launcher.processes
    assert worker.signals == ["TERM"]
    assert upstreams.opened[0].closed
    assert not env.sessions
    assert not list(env.root.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,upstream",
    [("http://live", "open"), ("http://gone", "<urlopen error no route to http://gone>")],
)
async def test_failed_fast_start_reports_the_worker_exit_and_the_upstream(
    env: _Env,
    fast_env: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    url: str,
    upstream: str,
):
    del fast_env
    _relaunch(monkeypatch, [FakeProcess(exited=True, exit_code=1)])
    with pytest.raises(HTTPException) as error:
        await transcode.start_transcode(url)
    assert (error.value.status_code, error.value.detail) == (
        500,
        "Fast-start stream failed to become ready",
    )
    [failure] = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert re.fullmatch(
        r"Fast-start session [0-9a-f-]{36} failed waiting for low\.m3u8 after 0\.00s "
        + re.escape(f"(exit=1, upstream={upstream})"),
        failure,
    )
    assert not env.sessions
    assert not list(env.root.iterdir())


@pytest.mark.asyncio
async def test_start_passes_the_request_to_the_transcoder(env: _Env, tasks: BackgroundTasks):
    del tasks
    result = await transcode.start_transcode(
        "http://ep",
        "series",
        series_id="s:3",
        episode_id=4,
        deinterlace_fallback=False,
        username="alice",
        source_id="src",
    )
    session = env.sessions[result["session_id"]]
    assert (session.get("series_id"), session.get("episode_id")) == ("s:3", 4)
    assert (session.get("username"), session.get("source_id")) == ("alice", "src")
    (command,) = env.launcher.commands
    # Unprobed video is deinterlaced unless the viewer turned it off.
    assert "yadif" not in _option(command, "-vf")


@pytest.mark.asyncio
async def test_start_passes_probe_choices_to_the_transcoder(env: _Env, tasks: BackgroundTasks):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_series": True})
    env.run.program("ffprobe", Program(stdout=_DOLBY_PROBE))
    result = await transcode.start_transcode(
        "http://ep",
        "series",
        series_id="s:3",
        episode_id=4,
        series_name="Show",
        audio_passthrough=True,
    )
    assert env.sessions[result["session_id"]].get("audio_passthrough") is True
    (series,) = probe.get_series_probe_cache_stats()
    assert series["name"] == "Show"


# =============================================================================
# _do_start_transcode decisions
# =============================================================================


def _session_id(command: list[str]) -> str:
    """The session id in the name of the output directory a command writes to."""
    return pathlib.Path(command[-1]).parent.name.removeprefix("netv_transcode_")[:36]


@pytest.mark.asyncio
async def test_do_start_records_the_probed_session(
    env: _Env,
    tasks: BackgroundTasks,
    caplog: pytest.LogCaptureFixture,
):
    del tasks
    cache.save_server_settings(
        {**cache.load_server_settings(), "probe_series": True, "max_resolution": "1080p"},
    )
    env.run.program("ffprobe", Program(stdout=_DOLBY_PROBE))
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode._do_start_transcode(
            "http://ep",
            "series",
            "s:3",
            4,
            0,
            "Show",
            True,
            "alice",
            "src",
            audio_passthrough=True,
        )
    sid = result["session_id"]
    assert uuid.UUID(sid).version == 4
    session = env.sessions[sid]
    directory = pathlib.Path(session["dir"])
    assert directory.parent == env.root
    assert directory.name.startswith(f"netv_transcode_{sid}_")
    subtitles: list[transcode.StoredSubtitle | int] = [
        {"index": 2, "lang": "eng", "name": "English"},
        {"index": 3, "lang": "spa", "name": "Spanish"},
    ]
    assert session == {
        "dir": str(directory),
        "process": env.launcher.processes[0],
        "started": _NOW,
        "url": "http://ep",
        "is_vod": True,
        "last_access": _NOW,
        "subtitles": subtitles,
        "duration": 1500,
        "seek_offset": 0,
        "series_id": "s:3",
        "episode_id": 4,
        "username": "alice",
        "source_id": "src",
        "audio_passthrough": True,
        "audio_lang": "",
        "vod_plan": transcode._VodPlan(
            encoding=transcode._vod_encoding(cache.load_server_settings()),
            probes=True,
            deinterlace_fallback=True,
        ),
        "caption_timestamp_origin": 10.0,
    }
    assert result == {
        "session_id": sid,
        "playlist": f"/transcode/{sid}/stream.m3u8",
        "subtitles": [
            {"url": f"/subs/{sid}/sub0.vtt", "lang": "eng", "label": "English", "default": True},
            {"url": f"/subs/{sid}/sub1.vtt", "lang": "spa", "label": "Spanish", "default": False},
        ],
        "duration": 1500,
        "seek_offset": 0,
        "transcoded_duration": 6.0,
        "seekable": True,
        "caption_playlist": f"/transcode/{sid}/captions.m3u8",
    }
    (command,) = env.launcher.commands
    assert _option(command, "-user_agent") == "TiviMate/4.7.0"
    assert "0:3" in command
    assert _option(command, "-c:a") == "copy"
    assert "BANDWIDTH=9440000," in (directory / "captions.m3u8").read_text()
    (series,) = probe.get_series_probe_cache_stats()
    assert (series["series_id"], series["name"]) == ("s:3", "Show")
    assert [episode["episode_id"] for episode in series["episodes"]] == [4]
    assert [r.getMessage() for r in caplog.records] == [
        "Probe: video=h264/yuv420p/720p/1.1Mbps/interlaced audio=ac3/6ch/48000Hz "
        "duration=1500s subs=subrip,subrip,hdmv_pgs_subtitle [extract:eng,spa]",
        f"Starting transcode session {sid}",
        f"Transcode ffmpeg for {sid} from 0.0s: {' '.join(command)}",
        f"Transcode ready: {directory / 'stream.m3u8'}",
    ]


@pytest.mark.asyncio
async def test_do_start_logs_a_sparse_probe(
    env: _Env,
    tasks: BackgroundTasks,
    caplog: pytest.LogCaptureFixture,
):
    del tasks
    sparse = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "hevc",
                "pix_fmt": "yuv420p10le",
                "height": 2160,
            },
            {"codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "44100"},
        ],
    }
    env.run.program("ffprobe", Program(stdout=json.dumps(sparse)))
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    # No bitrate, no format duration, and no subtitle streams.
    assert caplog.records[0].getMessage() == (
        "Probe: video=hevc/yuv420p10le/2160p/? audio=aac/2ch/44100Hz duration=0s subs=none"
    )


@pytest.mark.asyncio
async def test_do_start_defaults(env: _Env, tasks: BackgroundTasks):
    del tasks
    cache.save_server_settings(
        {**cache.load_server_settings(), "probe_movies": False, "transcode_hw": "software"},
    )
    result = await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    session = env.sessions[result["session_id"]]
    assert (session.get("username"), session.get("source_id")) == ("", "")
    assert (session.get("duration"), session.get("audio_passthrough")) == (0.0, False)
    (command,) = env.launcher.commands
    # Unprobed movies are deinterlaced, capped at 1080p, and encoded at high quality.
    assert "yadif" in _option(command, "-vf")
    assert "min(ih\\,1080)" in _option(command, "-vf")
    assert _option(command, "-crf") == "20"


@pytest.mark.asyncio
async def test_do_start_series_defaults_keep_dolby_from_aac_clients(
    env: _Env,
    tasks: BackgroundTasks,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_series": True})
    env.run.program("ffprobe", Program(stdout=_DOLBY_PROBE))
    result = await transcode._do_start_transcode("http://ep", "series", "s:9", None, 0)
    session = env.sessions[result["session_id"]]
    assert session.get("is_vod") is True
    assert session.get("audio_passthrough") is False
    (command,) = env.launcher.commands
    assert _option(command, "-c:a") == "aac"
    assert _option(command, "-hls_list_size") == "0"
    (series,) = probe.get_series_probe_cache_stats()
    assert (series["name"], [e["episode_id"] for e in series["episodes"]]) == ("", [0])


@pytest.mark.asyncio
async def test_do_start_applies_the_quality_setting(env: _Env, tasks: BackgroundTasks):
    del tasks
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "probe_movies": False,
            "quality": "low",
            "transcode_hw": "software",
        },
    )
    result = await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    assert env.run.calls == []
    assert env.sessions[result["session_id"]].get("is_vod") is True
    (command,) = env.launcher.commands
    assert _option(command, "-crf") == "32"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seek_offset,exit_code,waited,logged_exit",
    # Past the deadline, only a process still running holds the report back (1 s); one
    # that exited is reported as soon as its exit is seen, by the next poll at most.
    [(0, None, (31.0, 31.0), -1), (0.5, 0, (0.0, 0.2), -1), (42.0, 3, (0.0, 0.2), 3)],
)
async def test_failed_start_reports_the_last_stderr_lines(
    env: _Env,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    seek_offset: float,
    exit_code: int | None,
    waited: tuple[float, float],
    logged_exit: int,
):
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": False})
    stderr = [f"line{i}\n".encode() for i in range(11)]
    launcher = _relaunch(monkeypatch, [FakeProcess(exit_code=exit_code, stderr=stderr)])
    launcher.on_launch = None
    with (
        caplog.at_level(logging.DEBUG, logger="netv.ffmpeg.transcode"),
        pytest.raises(HTTPException) as error,
    ):
        await transcode._do_start_transcode("http://movie", "movie", None, None, seek_offset)
    assert (error.value.status_code, error.value.detail) == (
        500,
        "Transcode failed - check server logs for details",
    )
    least, most = waited
    assert least - 0.05 <= sum(env.clock.sleeps) <= most + 0.05
    (command,) = launcher.commands
    sid = _session_id(command)
    assert ("-ss" in command) is (seek_offset > 0)
    messages = [r.getMessage() for r in caplog.records]
    tail = "\n".join(f"line{i}" for i in range(1, 11))
    assert f"ffmpeg:{sid} failed (exit {logged_exit}): {tail}" in messages
    assert f"ffmpeg:{sid} line0" in messages
    assert not env.sessions
    # A failed ffmpeg's monitor may be the one removing the directory.
    await until(lambda: not list(env.root.iterdir()))


@pytest.mark.asyncio
async def test_do_start_needs_two_published_segments(
    env: _Env,
    tasks: BackgroundTasks,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": False})
    env.launcher.on_launch = lambda command: _media_playlist(
        pathlib.Path(command[-1]),
        ["seg000.ts"],
    )
    with pytest.raises(HTTPException) as error:
        await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    assert error.value.status_code == 500


@pytest.mark.asyncio
async def test_do_start_cancelled_while_waiting_releases_a_recent_session(
    env: _Env,
    tasks: BackgroundTasks,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": False})
    env.launcher.on_launch = None
    task = asyncio.create_task(
        transcode._do_start_transcode("http://movie", "movie", None, None, 0),
    )
    await until(lambda: env.sessions)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not env.sessions
    assert env.launcher.processes[0].signals == ["TERM"]
    assert not list(env.root.iterdir())


# =============================================================================
# Archives and transcode startup
# =============================================================================


@pytest.fixture
def archive(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> _Env:
    """An NVENC host with a 1080p AI Upscale engine and probing off."""
    del tasks
    env.root.mkdir()
    engines = tmp_path / "engines"
    engines.mkdir()
    (engines / "2x-nomosuni-compact_1080p_fp16.engine").write_bytes(b"engine")
    monkeypatch.setattr(commands, "_sr_engine_dir", str(engines))
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "transcode_hw": "nvenc+software",
            "max_resolution": "4k",
            "quality": "high",
            "sr_model": "upscale-model",
            "probe_movies": False,
            "probe_series": False,
        },
    )
    return env


@pytest.mark.asyncio
async def test_a_movie_is_upscaled_and_persisted(archive: _Env):
    url = "https://upstream.test/movie/1.mp4"
    result = await transcode.start_transcode(url, "movie")
    [command] = archive.launcher.commands
    video_filter = command[command.index("-vf") + 1]
    assert "dnn_processing=" in video_filter
    assert "2160" in video_filter
    assert command[command.index("-qp") + 1] == "20"
    session = archive.sessions[result["session_id"]]
    assert session["url"] == url
    assert (pathlib.Path(session["dir"]) / "session.json").exists()


@pytest.mark.asyncio
async def test_a_movie_s_session_is_found_by_the_url_its_player_asked_for(
    env: _Env,
    tasks: BackgroundTasks,
):
    """Its ffmpeg reads the master playlist's best variant; players ask for the master."""
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": False})
    master = "https://vod.test/movie/1.m3u8"
    env.web.routes[master] = lambda: FakeResponse(
        b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=2000000\n1_lo.m3u8\n"
        b"#EXT-X-STREAM-INF:BANDWIDTH=8000000\n1_hi.m3u8\n",
    )
    first = await transcode.start_transcode(master, "movie")
    second = await transcode.start_transcode(master, "movie")
    assert second["session_id"] == first["session_id"]
    (command,) = env.launcher.commands
    assert _option(command, "-i") == "https://vod.test/movie/1_hi.m3u8"
    assert env.urls == {master: first["session_id"]}


@pytest.mark.asyncio
async def test_fast_start_reads_the_best_variant_through_one_remuxer(
    env: _Env,
    fast_env: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    del fast_env
    # A home-network HLS source, so its remuxer may reach the home network.
    _save_sources({"id": "h", "name": "Home", "type": "m3u", "url": "http://192.168.1.50/l.m3u"})
    master = "http://192.168.1.50/live/1.m3u8"
    variant = "http://192.168.1.50/live/1_hi.m3u8"
    env.web.routes[master] = FakeResponse(
        b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=2000000\n1_lo.m3u8\n"
        b"#EXT-X-STREAM-INF:BANDWIDTH=8000000\n1_hi.m3u8\n",
    )
    remuxers = PopenRecorder()
    install_subprocess(monkeypatch, transcode, popen=remuxers)
    task = asyncio.create_task(transcode.start_transcode(master, "live", source_id="h"))
    await until(lambda: remuxers.started)
    (remuxer,) = remuxers.started
    try:
        remuxer.stdout.feed(ts_source())
        result = await task
        assert env.web.urls == [master]
        assert remuxer.args == fast_start.source_command(variant, cache.get_user_agent(), "h")
        assert remuxer.args[remuxer.args.index("-http_proxy") + 1] == proxy.egress().url(lan=True)
        assert remuxer.options == {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "env": proxy.ffmpeg_env(),
        }
        session = env.sessions[result["session_id"]]
        assert transcode._is_fast_live(session)
        # Each connection resolves anew: variant URLs carry tokens that expire.
        assert session["plan"].source_url == master
        # Reuse and casting match the URL the client asked for.
        assert session["url"] == master
        assert env.urls[master] == result["session_id"]
        await transcode.stop_session(result["session_id"], force=True)
        # Closing the relay stops the remuxer and its pipe.
        assert set(remuxer.signals) == {"KILL"}
        assert remuxer.stdout.closed
    finally:
        remuxer.stdout.close()


def test_direct_sources_open_once_with_a_burst_tolerant_timeout(
    env: _Env,
    upstreams: FakeUpstreams,
):
    """Panels send TS in ~10 s segment bursts; 30 s of silence ends the relay for the watchdog."""
    body = transcode._open_source("http://live", "agent/1", "s")
    assert body is upstreams.opened[0]
    (fetch,) = env.web.fetches
    assert (fetch.url, fetch.timeout, fetch.headers) == (
        "http://live",
        30,
        {"User-agent": "agent/1"},
    )
    # A provider's redirect cannot point the stream at this server or the home network.
    assert testing.dials_only_the_internet(fetch)


@pytest.mark.asyncio
async def test_a_tuner_a_home_lineup_lists_is_read_on_the_home_network(
    env: _Env,
    upstreams: FakeUpstreams,
    recording_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    tuner = "http://192.168.1.87:5004/auto/v5.1"

    def tuned() -> FakeUpstream:
        upstream = upstreams()
        upstream.feed(ts_source())
        return upstream

    env.web.routes[tuner] = tuned
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "sources": [
                {
                    "id": "t",
                    "name": "Tuner",
                    "type": "m3u",
                    "url": "http://192.168.1.24/lineup.m3u",
                },
            ],
        },
    )
    # A live session's relay, and a recording's, may dial the tuner.
    stream = _plan(tuner, source_id="t").relay()
    await stream.start()
    await until(lambda: upstreams.opened)
    await stream.close()
    _relaunch(monkeypatch, [], error=OSError("no ffmpeg"))
    with pytest.raises(OSError, match="no ffmpeg"):
        await transcode.record_live("alice", tuner, "t", str(recording_dir), 60)
    assert len(env.web.fetches) == 2
    for fetch in env.web.fetches:
        vets = testing.address_vets(fetch)
        assert vets and all(vet(ipaddress.ip_address("192.168.1.87")) for vet in vets)


@pytest.mark.asyncio
async def test_a_cancelled_movie_startup_releases_encoder(archive: _Env):
    archive.launcher.on_launch = None
    task = asyncio.create_task(transcode.start_transcode(_MOVIE_URL, "movie"))
    await until(lambda: archive.launcher.launches)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    [process] = archive.launcher.processes
    assert process.signals == ["TERM"]
    assert not archive.sessions
    assert not list(archive.root.iterdir())


@pytest.mark.asyncio
async def test_transcode_response_includes_native_caption_playlist(archive: _Env):
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "transcode_hw": "software",
            "max_resolution": "1080p",
            "probe_movies": True,
        },
    )
    archive.run.program("ffprobe", Program(stdout=_MOVIE_PROBE))
    result = await transcode.start_transcode(_MOVIE_URL, "movie")
    sid = result["session_id"]
    assert result.get("caption_playlist") == f"/transcode/{sid}/captions.m3u8"
    assert result["subtitles"] == [
        {"url": f"/subs/{sid}/sub0.vtt", "lang": "eng", "label": "English", "default": True},
    ]
    assert (result["duration"], result["seek_offset"]) == (120, 0)
    directory = pathlib.Path(archive.sessions[sid]["dir"])
    assert 'URI="sub0.m3u8"' in (directory / "captions.m3u8").read_text()
    placeholder = (directory / "sub0.m3u8").read_text()
    assert "#EXT-X-TARGETDURATION:3" in placeholder
    assert "#EXTINF" not in placeholder


# =============================================================================
# Progress, snapshots, responses
# =============================================================================


def test_adaptive_response_with_captions_and_generation(env: _Env, tmp_path: pathlib.Path):
    env.sessions["s"] = _live(tmp_path)
    env.sessions["s"].update(playlist_generation=3, closed_captions=True, playback_buffer_seconds=8)
    response = transcode._adaptive_session_response("s")
    assert response == {
        "session_id": "s",
        "playlist": "/transcode/s/low.m3u8?generation=3",
        "master_playlist": "/transcode/s/master.m3u8",
        "playback_buffer_seconds": 8.0,
        "subtitles": [],
        "duration": 0,
        "seek_offset": 0,
        "seekable": False,
        "caption_playlist": "/transcode/s/low-captions.m3u8?generation=3",
    }
    missing = transcode._adaptive_session_response("missing")
    assert missing["playlist"] == "/transcode/missing/low.m3u8"
    assert missing.get("playback_buffer_seconds") == 12.0
    assert "caption_playlist" not in missing


def test_get_existing_session_variants(env: _Env, tmp_path: pathlib.Path):
    assert transcode._get_existing_session("http://none") is None
    env.urls["http://dangling"] = "gone"
    assert transcode._get_existing_session("http://dangling") is None
    env.sessions["s"] = _live(tmp_path)
    env.sessions["s"]["seek_offset"] = 7
    env.urls["http://live"] = "s"
    existing = transcode._get_existing_session("http://live")
    assert existing is not None
    assert (existing.session_id, existing.is_valid) == ("s", True)
    assert existing.session == env.sessions["s"]
    assert existing.session is not env.sessions["s"]
    env.sessions["s"]["last_access"] = _NOW - 60
    existing = transcode._get_existing_session("http://live")
    assert existing is not None
    assert existing.is_valid is False


@pytest.mark.asyncio
async def test_start_plays_from_the_asked_position(
    env: _Env,
    tasks: BackgroundTasks,
):
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": False})
    movie = await transcode.start_transcode("http://movie", "movie", position=30.0)
    [movie_command] = env.launcher.commands
    assert _option(movie_command, "-ss") == "30.0"
    assert movie_command[-3:-1] == ["-start_number", "0"]
    assert movie["seek_offset"] == 30.0


@pytest.mark.asyncio
@pytest.mark.parametrize("probes", [True, False])
async def test_a_resume_encodes_as_its_start_decided_whatever_the_settings(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    probes: bool,
):
    """Its segments join the ones its start encoded."""
    del tasks
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "transcode_hw": "software",
            "probe_movies": not probes,
            "max_resolution": "1080p",
            "quality": "high",
        },
    )
    (tmp_path / "seg000.ts").write_bytes(b"x" * 2000)
    plan = transcode._VodPlan(
        encoding=transcode._VodEncoding(
            hw="nvenc+software",
            max_resolution="4k",
            quality="low",
            bars="show",
        ),
        probes=probes,
        deinterlace_fallback=True,
    )
    env.sessions["s"] = transcode.TranscodeSession(
        dir=str(tmp_path),
        process=FakeProcess(exited=True),
        url="http://ep",
        is_vod=True,
        vod_plan=plan,
        seek_offset=0,
        started=_NOW,
    )
    assert await transcode._reuse_vod_session("s", "http://ep", 3.0) is not None
    (command,) = env.launcher.commands
    assert command[command.index("-c:v") + 1] == "h264_nvenc"
    assert command[command.index("-qp") + 1] == "35"
    assert "min(ih\\,2160)" in command[command.index("-vf") + 1]
    assert [call[-1] for call in env.run.calls] == (["http://ep", "http://ep"] if probes else [])
    # Without probed facts it deinterlaces, as its start asked.
    assert "yadif" in _option(command, "-vf")


# =============================================================================
# Seek
# =============================================================================


@pytest.fixture
def seek_dir(env: _Env, tasks: BackgroundTasks, tmp_path: pathlib.Path) -> pathlib.Path:
    del tasks
    directory = tmp_path / "v"
    directory.mkdir()
    env.sessions["v"] = transcode.TranscodeSession(
        dir=str(directory),
        process=FakeProcess(exit_code=None),
        url="http://movie",
        is_vod=True,
        vod_plan=_PLAN,
        subtitles=[{"index": 2, "lang": "eng", "name": "English"}, 7],
        series_id=None,
        episode_id=None,
        last_access=_NOW,
        started=_NOW,
    )
    return directory


@pytest.mark.asyncio
async def test_seek_unknown_or_live_session_is_404(env: _Env, tmp_path: pathlib.Path):
    env.sessions["live"] = _live(tmp_path)
    for sid in ("missing", "live"):
        with pytest.raises(HTTPException) as error:
            await transcode.seek_transcode(sid, 10)
        assert (error.value.status_code, error.value.detail) == (
            404,
            "Session not found or not VOD",
        )


@pytest.mark.asyncio
async def test_a_seek_restarts_ffmpeg_where_an_earlier_run_s_segment_lies(
    env: _Env,
    seek_dir: pathlib.Path,
):
    """An earlier run's segments start where its keyframes fell, not at numbered times."""
    (seek_dir / "seg001.ts").write_bytes(b"x" * 2000)
    assert await transcode.seek_transcode("v", 4.0) == {"ok": True, "time": 4.0}
    (command,) = env.launcher.commands
    assert _option(command, "-ss") == "4.0"
    # Before the playlist: ffmpeg ignores options after its last output. Its numbers
    # follow every earlier one, so no player holds a segment of the name.
    assert command[-3:-1] == ["-start_number", "2"] and command[-1].endswith("stream.m3u8")
    assert not (seek_dir / "seg001.ts").exists()


def _listed(directory: pathlib.Path, count: int, *, duration: float = 4.0) -> None:
    """A VOD playlist of ``count`` segments of ``duration`` seconds, each written."""
    lines = ["#EXTM3U", "#EXT-X-MEDIA-SEQUENCE:0"]
    for number in range(count):
        (directory / f"seg{number:03d}.ts").write_bytes(b"x")
        lines += [f"#EXTINF:{duration},", f"seg{number:03d}.ts"]
    (directory / "stream.m3u8").write_text("\n".join(lines) + "\n")


def _served(session_id: str, number: int) -> int:
    return transcode.note_segment_served(session_id, f"seg{number:03d}.ts", keep_behind_sec=8)


def _kept(directory: pathlib.Path) -> list[str]:
    return sorted(p.name for p in directory.glob("seg*.ts"))


def test_segments_far_behind_playback_are_deleted(seek_dir: pathlib.Path):
    """By the playlist's durations: copied segments run 4 s, not the 3 s asked for."""
    _listed(seek_dir, 8)
    assert _served("v", 1) == 0
    # seg004 starts at 16 s: segments ending 8 s or more before it go.
    assert _served("v", 4) == 2
    assert _kept(seek_dir)[:2] == ["seg002.ts", "seg003.ts"]
    assert _served("v", 6) == 2
    assert _kept(seek_dir)[0] == "seg004.ts"
    # Playing back over evicted segments deletes nothing more.
    assert _served("v", 1) == 0
    assert _served("v", 6) == 0
    assert _served("v", 7) == 1


@pytest.mark.parametrize(("keep_behind_sec", "deleted"), [(8.0, 1), (8.5, 0)])
def test_a_segment_ending_the_kept_time_before_playback_goes(
    seek_dir: pathlib.Path,
    keep_behind_sec: float,
    deleted: int,
):
    """seg000 ends 8 s before seg003 starts."""
    _listed(seek_dir, 4)
    served = transcode.note_segment_served("v", "seg003.ts", keep_behind_sec=keep_behind_sec)
    assert served == deleted


def test_played_segments_are_kept_twenty_minutes_by_default(seek_dir: pathlib.Path):
    _listed(seek_dir, 302)
    assert transcode.note_segment_served("v", "seg300.ts") == 0
    assert transcode.note_segment_served("v", "seg301.ts") == 1


@pytest.mark.parametrize(
    ("is_vod", "fast_start", "evicted"),
    [(None, None, False), (True, None, True), (True, False, True), (False, False, False)],
)
def test_only_plain_vod_sessions_evict(
    env: _Env,
    seek_dir: pathlib.Path,
    is_vod: bool | None,
    fast_start: bool | None,
    evicted: bool,
):
    session = env.sessions["v"]
    session.pop("is_vod", None)
    if is_vod is not None:
        session["is_vod"] = is_vod
    if fast_start is not None:
        session["fast_start"] = fast_start
    _listed(seek_dir, 2)
    assert transcode.note_segment_served("v", "seg001.ts", keep_behind_sec=0) == int(evicted)


@pytest.mark.parametrize(
    "filename",
    ["stream.m3u8", "sub0_000001.vtt", "seg001.vtt", "missing", "seg009.ts", "seg001"],
)
def test_only_listed_vod_segments_count_as_served(seek_dir: pathlib.Path, filename: str):
    _listed(seek_dir, 2)
    assert transcode.note_segment_served("v", filename, keep_behind_sec=0) == 0
    assert (seek_dir / "seg000.ts").exists()


def test_a_session_without_a_playlist_evicts_nothing(seek_dir: pathlib.Path):
    (seek_dir / "seg000.ts").write_bytes(b"x")
    assert transcode.note_segment_served("v", "seg000.ts", keep_behind_sec=0) == 0


def test_served_segments_of_live_or_unknown_sessions_are_kept(
    env: _Env,
    seek_dir: pathlib.Path,
):
    _listed(seek_dir, 2)
    assert transcode.note_segment_served("missing", "seg001.ts", keep_behind_sec=0) == 0
    env.sessions["v"]["fast_start"] = True
    assert transcode.note_segment_served("v", "seg001.ts", keep_behind_sec=0) == 0
    env.sessions["v"]["fast_start"] = False
    env.sessions["v"]["is_vod"] = False
    assert transcode.note_segment_served("v", "seg001.ts", keep_behind_sec=0) == 0
    assert (seek_dir / "seg000.ts").exists()


@pytest.mark.asyncio
async def test_seek_restarts_ffmpeg_at_target(
    env: _Env,
    tasks: BackgroundTasks,
    seek_dir: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    old = env.sessions["v"]["process"]
    (seek_dir / "seg000.ts").write_bytes(b"x" * 2000)
    for name in ("seg003.ts", "seg005.ts", "sub0.vtt", "sub7.m3u8", "stream.m3u8"):
        (seek_dir / name).write_bytes(b"x")
    (seek_dir / "session.json").write_text(json.dumps({"seek_offset": 0}))
    # What the new ffmpeg finds when it starts.
    found: list[bool] = []

    def launched(command: list[str]) -> None:
        found.extend((seek_dir / name).exists() for name in ("seg000.ts", "sub7.m3u8"))
        _ffmpeg_output(command)

    env.launcher.on_launch = launched
    # The old timeline's caption origin no longer applies.
    env.sessions["v"]["caption_timestamp_origin"] = 99.0
    env.sessions["v"]["vod_plan"] = replace(_PLAN, probes=True)
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode.seek_transcode("v", 9.0)
    assert env.urls == {"http://movie": "v"}
    assert env.sessions["v"].get("seek_offset") == 9.0
    assert result == {"ok": True, "time": 9.0}
    assert old is not None
    assert old.returncode == -15
    (command,) = env.launcher.commands
    assert f"Seek ffmpeg for v from 9.0s: {' '.join(command)}" in caplog.messages
    assert f"Seek ready: {seek_dir / 'stream.m3u8'}" in caplog.messages
    # The old timeline's segments go; a stale caption playlist goes too.
    assert found == [False, False]
    i = command.index("-i")
    assert command[i - 2 : i + 2] == ["-ss", "9.0", "-i", "http://movie"]
    # Its detector's copy of the source video comes first; the playlist stays last.
    assert command[i + 2 : i + 6] == ["-map", "0:v:0", "-c:v", "copy"]
    assert command[command.index("-segment_list") + 1] == str(seek_dir / "source.m3u8")
    assert str(seek_dir / "src6_%06d.ts") in command
    delay = command.index("-max_delay")
    assert command[delay - 2 : delay] == ["-output_ts_offset", "-9.0"]
    # Before the playlist: ffmpeg ignores options after its last output.
    assert command[-3:-1] == ["-start_number", "6"] and command[-1].endswith("stream.m3u8")
    assert "0:2" in [command[n + 1] for n, arg in enumerate(command) if arg == "-map"]
    assert not (seek_dir / "seg005.ts").exists()
    assert not (seek_dir / "sub0.vtt").exists()
    assert "#EXT-X-TARGETDURATION:3" in (seek_dir / "sub0.m3u8").read_text()
    assert json.loads((seek_dir / "session.json").read_text())["seek_offset"] == 9.0
    assert env.sessions["v"]["process"] is env.launcher.processes[0]
    assert [call[-1] for call in env.run.calls] == ["http://movie", "http://movie"]
    assert env.sessions["v"].get("caption_timestamp_origin") == 10.0
    # Its monitor reports the new ffmpeg's failure under the session, which it ends.
    env.launcher.processes[0].kill()
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await _tasks(tasks, "_monitor_vod_ffmpeg")[0].run()
    assert "Seek ffmpeg exited with code -9 for session v" in caplog.messages
    assert "v" not in env.sessions


@pytest.mark.asyncio
async def test_seek_timeout_without_probe_tolerates_bad_session_json(
    env: _Env,
    seek_dir: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    env.sessions["v"].update(
        series_id="s:5",
        subtitles=[],
        vod_plan=replace(_PLAN, encoding=replace(_SOFTWARE, bars="show")),
    )
    (seek_dir / "session.json").write_text("{bad")
    env.launcher.on_launch = None
    with (
        caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"),
        pytest.raises(HTTPException) as error,
    ):
        await transcode.seek_transcode("v", 1.0)
    assert (error.value.status_code, error.value.detail) == (
        500,
        "Transcode failed - check server logs for details",
    )
    # The deadline, then a second each for the running ffmpeg's exit and last stderr.
    assert sum(env.clock.sleeps) == pytest.approx(32, abs=0.25)
    warning = caplog.messages[0]
    assert re.fullmatch(rf"Failed to update {seek_dir / 'session.json'}: (?!None$).+", warning)
    assert env.run.calls == []
    # A seek that published nothing ends its session.
    assert "v" not in env.sessions


@pytest.mark.asyncio
async def test_a_seek_waits_for_two_new_segments(env: _Env, seek_dir: pathlib.Path):
    # The new ffmpeg publishes one segment and no more.
    env.launcher.on_launch = lambda command: _media_playlist(
        seek_dir / "stream.m3u8",
        ["seg000.ts"],
    )
    with pytest.raises(HTTPException):
        await transcode.seek_transcode("v", 1.0, playlist_wait_timeout_sec=5.0)
    # The deadline, then a second each for the running ffmpeg's exit and last stderr.
    assert sum(env.clock.sleeps) == pytest.approx(7, abs=0.25)


@pytest.mark.asyncio
async def test_seek_kills_new_process_when_session_disappears(
    env: _Env,
    seek_dir: pathlib.Path,
):
    del seek_dir
    env.launcher.on_launch = lambda command: env.sessions.pop("v")
    with pytest.raises(HTTPException) as error:
        await transcode.seek_transcode("v", 1.0)
    assert (error.value.status_code, error.value.detail) == (404, "Session disappeared")
    assert env.launcher.processes[0].returncode == -15


@pytest.mark.asyncio
async def test_seek_caption_preparation_failure(env: _Env, seek_dir: pathlib.Path):
    seek_dir.chmod(0o555)
    with pytest.raises(HTTPException) as error:
        await transcode.seek_transcode("v", 1.0)
    # The session ended with it.
    assert not seek_dir.exists()
    assert (error.value.status_code, error.value.detail) == (
        500,
        "Could not start the transcoder",
    )
    assert env.launcher.commands == []
    assert "v" not in env.sessions


@pytest.mark.asyncio
async def test_a_seek_cancelled_mid_launch_ends_its_session(env: _Env, seek_dir: pathlib.Path):
    """Its old ffmpeg is already stopped, so nothing plays on."""
    launching, gate = asyncio.Event(), asyncio.Event()

    async def blocked(command: list[str]) -> None:
        del command
        launching.set()
        await gate.wait()

    env.launcher.on_launch = blocked
    seek = asyncio.create_task(transcode.seek_transcode("v", 9.0))
    await launching.wait()
    seek.cancel()
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await seek
    assert "v" not in env.sessions
    assert not seek_dir.exists()


def test_vod_encoding_reads_the_settings_with_their_defaults():
    settings = cache.load_server_settings()
    settings["transcode_hw"] = "software"
    settings["bars_vod"] = "show"
    encoding = transcode._vod_encoding(settings)
    assert encoding == transcode._VodEncoding(
        hw="software",
        max_resolution="1080p",
        quality="high",
        bars="show",
    )
    assert encoding.detects_bars is False
    settings.update(max_resolution="720p", quality="low", bars_vod="cut")
    chosen = transcode._vod_encoding(settings)
    assert (chosen.max_resolution, chosen.quality, chosen.detects_bars) == ("720p", "low", True)


def test_options_go_before_the_last_output():
    command = ["ffmpeg", "-i", "in", "-f", "hls", "out.m3u8"]
    assert transcode._before_output(command, "-x", "1") == [
        "ffmpeg",
        "-i",
        "in",
        "-f",
        "hls",
        "-x",
        "1",
        "out.m3u8",
    ]


def test_stored_subtitles_become_probed_streams():
    assert transcode._subtitle_streams(
        [{"index": 2}, 7, {"index": 3, "lang": "fr", "name": "French"}],
    ) == [
        SubtitleStream(index=2, lang="und", name="Unknown"),
        SubtitleStream(index=3, lang="fr", name="French"),
    ]


# A 4k Dolby movie with French audio first and English second.
_BILINGUAL = MediaInfo(
    video_codec="hevc",
    audio_codec="eac3",
    pix_fmt="yuv420p",
    width=3840,
    height=2160,
    audio_index=1,
    audio_tracks=(
        AudioTrack(index=1, lang="fre", codec="eac3", channels=6),
        AudioTrack(index=2, lang="eng", codec="eac3", channels=6),
    ),
)


def _maps(command: Sequence[str]) -> list[str]:
    return [value for flag, value in itertools.pairwise(command) if flag == "-map"]


def _encodes_as_asked(command: Sequence[str], *, crf: str, height: str) -> bool:
    """A VOD command at the asked quality and height, copying Dolby in English."""
    return (
        _option(command, "-crf") == crf
        and f"{height}" in _option(command, "-vf")
        and _option(command, "-user_agent") == "TiviMate/4.7.0"
        and _option(command, "-c:a") == "copy"
        and _option(command, "-hls_list_size") == "0"
        and "0:2" in _maps(command)
    )


@pytest.mark.asyncio
async def test_a_seek_encodes_as_the_session_asks(env: _Env, seek_dir: pathlib.Path):
    del seek_dir
    probe.remember_probe("http://movie", _BILINGUAL)
    cache.save_user_settings("alice", {**cache.load_user_settings("alice"), "audio_lang": "en"})
    env.sessions["v"].update(
        username="alice",
        audio_passthrough=True,
        subtitles=[],
        vod_plan=replace(_PLAN, probes=True),
    )
    await transcode.seek_transcode("v", 9.0)
    (command,) = env.launcher.commands
    assert _encodes_as_asked(command, crf="20", height="1080")


@pytest.mark.asyncio
async def test_a_seek_of_an_episode_uses_and_records_that_episode(
    env: _Env,
    seek_dir: pathlib.Path,
):
    _software()
    # Episode 2 plays its second audio track; the series' latest episode, its first.
    probe._series_probe_cache["s:5"] = {
        "name": "S",
        "mru": 1,
        "episodes": {
            1: (1.0, _letterboxed_movie(crop=None), list[SubtitleStream]()),
            2: (
                1.0,
                replace(_letterboxed_movie(crop=None), audio_index=3),
                list[SubtitleStream](),
            ),
        },
    }
    env.sessions["v"].update(
        series_id="s:5",
        episode_id=2,
        subtitles=[],
        vod_plan=replace(_PLAN, probes=True),
    )
    await transcode.seek_transcode("v", 9.0)
    assert env.run.calls == []
    (command,) = env.launcher.commands
    assert "0:3" in _maps(command)
    # The bars it found are recorded as that episode's.
    _found(env.sessions["v"], _SCOPE_PIXELS)
    await transcode.stop_session("v", force=True)
    _, episode, _ = probe._series_probe_cache["s:5"]["episodes"][2]
    assert episode is not None
    assert episode.crop == _SCOPE_CROP


@pytest.mark.asyncio
async def test_a_file_gone_while_seeking_does_not_fail_the_seek(
    env: _Env,
    seek_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Playback evicts old segments while a seek clears the newer ones."""
    del env
    real_glob = pathlib.Path.glob

    def glob(self: pathlib.Path, pattern: str) -> Iterator[pathlib.Path]:
        yield from real_glob(self, pattern)
        yield self / pattern.replace("*", "9")

    monkeypatch.setattr(pathlib.Path, "glob", glob)
    assert await transcode.seek_transcode("v", 9.0) == {"ok": True, "time": 9.0}
    del seek_dir


# =============================================================================
# Playback health
# =============================================================================


def test_feedback_decision_and_heartbeat(env: _Env, tmp_path: pathlib.Path):
    env.sessions["live"] = _fast_health_session(tmp_path, bandwidth_saver=False)
    env.sessions["live"].update(username="viewer", last_access=0, closed_captions=False)
    health = PlaybackHealth(buffer_seconds=0, waiting=True)
    decisions: list[transcode.HealthResponse] = []
    for now in range(0, 26, 2):
        env.clock.now = now
        decisions.append(transcode.report_playback_health("live", "viewer", health))
    assert decisions[-2] == {"bandwidth_saver": False, "playlist": "/transcode/live/low.m3u8"}
    assert decisions[-1] == {"bandwidth_saver": True}
    assert env.sessions["live"].get("last_access") == 24


def test_feedback_requires_owner_and_live_session(env: _Env, tmp_path: pathlib.Path):
    health = PlaybackHealth(buffer_seconds=0, waiting=True)
    env.sessions["vod"] = _live(tmp_path)
    env.sessions["vod"].update(username="viewer", is_vod=True, vod_plan=_PLAN)
    live_only = "Playback feedback is only supported for live streams"
    for session_id, username, status, detail in [
        ("missing", "viewer", 404, "Session not found"),
        ("vod", "other", 404, "Session not found"),
        ("vod", "viewer", 400, live_only),
    ]:
        with pytest.raises(HTTPException) as error:
            transcode.report_playback_health(session_id, username, health)
        assert (error.value.status_code, error.value.detail) == (status, detail)


def test_feedback_on_a_session_not_yet_measured(env: _Env, tmp_path: pathlib.Path):
    """No saver, captions, generation, or requirement recorded yet: none is assumed."""
    session = _fast_session(tmp_path)
    session["username"] = "u"
    session.pop("playlist_generation")
    env.sessions["live"] = session
    health = PlaybackHealth(buffer_seconds=10, waiting=False)
    assert transcode.report_playback_health("live", "u", health) == {
        "bandwidth_saver": False,
        "playlist": "/transcode/live/low.m3u8",
    }
    assert session.get("recovery_bitrate") == 0


def test_a_recovered_session_keeps_the_requirement_it_measured(
    env: _Env,
    tmp_path: pathlib.Path,
):
    """Its full-quality encoder's output, smaller than before, does not lower it."""
    encoder = FakeProcess(exit_code=None)
    session = _fast_health_session(tmp_path, bandwidth_saver=False, recovery_bitrate=9e6)
    session.update(process=encoder, closed_captions=False)
    env.sessions["f"] = session
    _low_playlist(tmp_path, 1250)
    transcode.report_playback_health("f", "u", PlaybackHealth(buffer_seconds=10, waiting=False))
    assert session.get("recovery_bitrate") == 9e6
    # Its policy still in saver, its encoder at full quality: measured from zero.
    session.pop("recovery_bitrate")
    session["playback_policy"] = PlaybackPolicy(bandwidth_saver=True)
    (tmp_path / "low.m3u8").unlink()
    transcode.report_playback_health("f", "u", PlaybackHealth(buffer_seconds=10, waiting=False))
    assert session.get("recovery_bitrate") == 0


def test_a_saver_session_without_a_requirement_never_recovers(
    env: _Env,
    tmp_path: pathlib.Path,
):
    """Nothing says what full quality needs, so no buffer proves it is sustainable."""
    session = _fast_health_session(tmp_path, bandwidth_saver=True)
    session.pop("recovery_bitrate")
    env.sessions["f"] = session
    good = PlaybackHealth(buffer_seconds=12, waiting=False, observed_bitrate=100_000)
    savers: list[bool] = []
    for now in range(0, 62, 2):
        env.clock.now = _NOW + now
        savers.append(transcode.report_playback_health("f", "u", good)["bandwidth_saver"])
    assert all(savers)


def test_feedback_remembers_the_full_quality_requirement(env: _Env, tmp_path: pathlib.Path):
    env.sessions["live"] = _fast_health_session(tmp_path, bandwidth_saver=False)
    env.sessions["live"]["closed_captions"] = False
    for required in (3e6, 2e6):
        health = PlaybackHealth(buffer_seconds=10, waiting=False, required_bitrate=required)
        assert transcode.report_playback_health("live", "u", health) == {
            "bandwidth_saver": False,
            "playlist": "/transcode/live/low.m3u8",
        }
    assert env.sessions["live"].get("recovery_bitrate") == 3e6
    env.sessions["live"]["bandwidth_saver"] = True
    health = PlaybackHealth(buffer_seconds=10, waiting=False, required_bitrate=9e6)
    transcode.report_playback_health("live", "u", health)
    assert env.sessions["live"].get("recovery_bitrate") == 3e6


def _low_playlist(directory: pathlib.Path, segment_bytes: int) -> None:
    """Two segments whose bitrate is segment_bytes * 8 / 0.002."""
    for name in ("low_0.ts", "low_1.ts"):
        (directory / name).write_bytes(b"x" * segment_bytes)
    (directory / "low.m3u8").write_text("#EXTINF:0.002,\nlow_0.ts\n#EXTINF:0.002,\nlow_1.ts\n")


def test_fast_start_health_learns_bitrate_from_live_encoder(env: _Env, tmp_path: pathlib.Path):
    encoder = FakeProcess(exit_code=None)
    env.sessions["f"] = _fast_health_session(tmp_path, bandwidth_saver=False, recovery_bitrate=1e6)
    env.sessions["f"].update(process=encoder, playlist_generation=2)
    health = PlaybackHealth(buffer_seconds=10, waiting=False, observed_bitrate=1e8)
    _low_playlist(tmp_path, 1250)
    assert transcode.report_playback_health("f", "u", health) == {
        "bandwidth_saver": False,
        "playlist": "/transcode/f/low.m3u8?generation=2",
        "caption_playlist": "/transcode/f/low-captions.m3u8?generation=2",
    }
    assert env.sessions["f"].get("recovery_bitrate") == 5e6
    encoder.returncode = 1
    _low_playlist(tmp_path, 2250)
    transcode.report_playback_health("f", "u", health)
    assert env.sessions["f"].get("recovery_bitrate") == 5e6


def _fast_health_session(
    tmp_path: pathlib.Path,
    *,
    bandwidth_saver: bool,
    recovery_bitrate: float = 0,
) -> transcode.FastLiveSession:
    """A captioned fast-start session owned by "u" whose worker has exited."""
    session = _fast_session(tmp_path, FakeProcess(exited=True))
    session.update(
        username="u",
        fast_start=True,
        bandwidth_saver=bandwidth_saver,
        playback_policy=PlaybackPolicy(bandwidth_saver=bandwidth_saver),
        closed_captions=True,
        recovery_bitrate=recovery_bitrate,
    )
    return session


def test_congestion_on_full_quality_session_omits_playlist_so_clients_retune(
    env: _Env,
    tmp_path: pathlib.Path,
):
    env.sessions["f"] = _fast_health_session(tmp_path, bandwidth_saver=False)
    stalled = PlaybackHealth(buffer_seconds=0, waiting=True)
    results: list[transcode.HealthResponse] = []
    for now in range(0, 26, 2):
        env.clock.now = _NOW + now
        results.append(transcode.report_playback_health("f", "u", stalled))
    assert results[0] == {
        "bandwidth_saver": False,
        "playlist": "/transcode/f/low.m3u8",
        "caption_playlist": "/transcode/f/low-captions.m3u8",
    }
    assert results[-1] == {"bandwidth_saver": True}


def test_recovery_on_saver_session_omits_playlist_so_clients_retune(
    env: _Env,
    tmp_path: pathlib.Path,
):
    env.sessions["f"] = _fast_health_session(tmp_path, bandwidth_saver=True, recovery_bitrate=1000)
    good = PlaybackHealth(buffer_seconds=12, waiting=False, observed_bitrate=100_000)
    results: list[transcode.HealthResponse] = []
    for now in range(0, 62, 2):
        env.clock.now = _NOW + now
        results.append(transcode.report_playback_health("f", "u", good))
    assert results[0] == {
        "bandwidth_saver": True,
        "playlist": "/transcode/f/low.m3u8",
        "caption_playlist": "/transcode/f/low-captions.m3u8",
    }
    assert results[-1] == {"bandwidth_saver": False}


# =============================================================================
# Fast-start startup
# =============================================================================


@pytest.fixture
def fast_env(env: _Env, tasks: BackgroundTasks) -> BackgroundTasks:
    """Software 4k fast start; ffprobe finds 1080p video with embedded captions."""
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "transcode_hw": "software",
            "max_resolution": "4k",
            "quality": "high",
        },
    )
    env.run.program("ffprobe", Program(stdout=probed_video_json()), when="-show_streams")
    env.run.program(
        "ffprobe",
        Program(stdout='{"frames": [{"side_data_list": [{"side_data_type": "Closed Captions"}]}]}'),
        when="frame=side_data_list",
    )
    return tasks


def _option(command: Sequence[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def _options(command: Sequence[str], flag: str) -> list[str]:
    """Each value ``flag`` takes in ``command``, one per output that sets it, in order."""
    return [command[n + 1] for n, arg in enumerate(command) if arg == flag]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bandwidth_saver,resolution,bitrate,height",
    [(False, "4k", "16000000", "2160"), (True, "720p", "4000000", "720")],
)
async def test_start_fast_live_runs_one_worker_fed_by_the_relay(
    env: _Env,
    fast_env: BackgroundTasks,
    upstreams: FakeUpstreams,
    bandwidth_saver: bool,
    resolution: cache.MaxResolution,
    bitrate: str,
    height: str,
    caplog: pytest.LogCaptureFixture,
):
    # What the session holds as its first worker launches, before anything is probed.
    at_launch: dict[str, object] = {}

    def launched(command: list[str]) -> None:
        [opening] = env.sessions.values()
        at_launch.update(opening)
        _ffmpeg_output(command)

    env.launcher.on_launch = launched
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode._start_fast_live(
            "http://live",
            "alice",
            "src",
            True,
            bandwidth_saver=bandwidth_saver,
        )
    sid = result["session_id"]
    session = env.sessions[sid]
    assert transcode._is_fast_live(session)
    assert pathlib.Path(session["dir"]).name.startswith(f"netv_transcode_{sid}_")
    assert {key: at_launch[key] for key in _OPENING} == {
        "last_access": _NOW,
        "is_vod": False,
        "playback_buffer_seconds": 12.0,
        "closed_captions": False,
        "audio_passthrough": False,
        "subtitles": [],
        "duration": 0,
        "seek_offset": 0,
    }
    assert session["playback_policy"].bandwidth_saver is bandwidth_saver
    assert session["plan"].bandwidth_saver is bandwidth_saver
    assert session["plan"].audio_passthrough is False
    watchdog = session.get("watchdog_task")
    assert isinstance(watchdog, FakeTask)
    assert isinstance(watchdog.coroutine, CoroutineType)
    assert inspect.getcoroutinelocals(watchdog.coroutine)["session_id"] == sid
    # No detector runs here, so the start waits out its cap for a verdict.
    assert caplog.messages[1:] == [
        f"Fast-start session {sid}: first byte after 0.00s, worker launched after 0.00s",
        f"Fast-start session {sid} ready at {resolution} after 2.05s with 12.0s playback buffer",
    ]
    (launch,) = env.launcher.launches
    worker = launch.command
    assert launch.options["stdin"] == asyncio.subprocess.PIPE
    assert _option(worker, "-i") == "pipe:0"
    assert _option(worker, "-b:v") == bitrate
    assert f"min(ih\\,{height})" in _option(worker, "-vf")
    assert "append_list" not in _option(worker, "-hls_flags")
    # The worker gets the stream from its keyframe: here, everything since the first byte.
    await launch.process.stdin.wait_for(len(ts_source()))
    assert bytes(launch.process.stdin.written) == ts_source()
    directory = pathlib.Path(session["dir"])
    assert (directory / "probe.ts").read_bytes() == ts_source()
    assert session["process"] is launch.process
    assert "subscription" in session
    audio_info = session.get("audio_info")
    assert audio_info is not None
    assert (audio_info.video_codec, audio_info.height) == ("mpeg2video", 1080)
    assert session.get("audio_passthrough") is False
    assert session.get("watchdog_task") is fast_env.tasks[-1]
    assert _coroutine_names(fast_env) == [
        "_monitor_process",
        "_launch_detector",
        "_watch_fast_live",
    ]
    assert session.get("closed_captions") is True
    # The session clock starts at the source's first timestamp, when its first byte arrived.
    assert (session.get("origin_pts"), session.get("origin_time")) == (10, _NOW)
    assert session.get("watchdog_stale_after") == 45.0
    assert session.get("playback_buffer_seconds") == 12.0
    assert session["plan"].resolution == resolution
    assert session.get("recovery_bitrate") == pytest.approx(22_000_000)
    assert (directory / "master.m3u8").read_text() == master_playlist(
        resolution,
        audio_bitrate=384_000,
    )
    assert (directory / "low-captions.m3u8").read_text() == (
        fast_start.closed_caption_master_playlist(resolution, audio_bitrate=384_000)
    )
    assert result.get("caption_playlist") == f"/transcode/{sid}/low-captions.m3u8"
    assert len(upstreams.opened) == 1


# A fast-start session's opening record: what readers find before its worker reports.
_OPENING = (
    "last_access",
    "is_vod",
    "playback_buffer_seconds",
    "closed_captions",
    "audio_passthrough",
    "subtitles",
    "duration",
    "seek_offset",
)


def _panel() -> str:
    """Configure an Xtream panel and an M3U list; return the panel's player_api URL."""
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "sources": [
                {
                    "id": "x",
                    "name": "Panel",
                    "type": "xtream",
                    "url": "https://panel",
                    "username": "u",
                    "password": "p",
                },
                {"id": "m", "name": "List", "type": "m3u", "url": "https://list"},
            ],
        },
    )
    return "https://panel/player_api.php?username=u&password=p"


def test_xtream_live_reads_mpegts_where_the_panel_allows_it(env: _Env):
    """Panels serve live as continuous MPEG-TS: no playlist round trips, no remuxer."""
    api = _panel()
    info = {"user_info": {"allowed_output_formats": ["m3u8", "ts"]}}
    env.web.routes[api] = lambda: FakeResponse(json.dumps(info).encode())
    hls = "https://panel/live/u/p/7.m3u8"
    assert transcode._relay_url(hls, "x") == "https://panel/live/u/p/7.ts"
    assert transcode._relay_url("https://panel/live/u/p/8.m3u8", "x").endswith("/8.ts")
    # The panel's formats are asked once per source.
    assert env.web.urls == [api]
    # A list's HLS URL is the only format it offers; other URLs are already TS.
    assert transcode._relay_url(hls, "m") == hls
    assert transcode._relay_url(hls, "gone") == hls
    assert transcode._relay_url("https://panel/live/u/p/7.ts", "x").endswith("/7.ts")
    assert env.web.urls == [api]


@pytest.mark.asyncio
async def test_a_panel_s_live_session_reads_its_mpegts_stream(
    env: _Env,
    fast_env: BackgroundTasks,
    upstreams: FakeUpstreams,
):
    del fast_env
    api = _panel()
    env.web.routes[api] = lambda: FakeResponse(
        json.dumps({"user_info": {"allowed_output_formats": ["ts"]}}).encode(),
    )

    def tuned() -> FakeUpstream:
        upstream = upstreams()
        upstream.feed(ts_source())
        return upstream

    env.web.routes["https://panel/live/u/p/7.ts"] = tuned
    result = await transcode._start_fast_live(
        "https://panel/live/u/p/7.m3u8",
        "alice",
        "x",
        False,
    )
    session = env.sessions[result["session_id"]]
    assert transcode._is_fast_live(session)
    assert session["plan"].source_url == "https://panel/live/u/p/7.ts"
    await transcode.stop_session(result["session_id"])


@pytest.mark.parametrize(
    "answer",
    [
        {"user_info": {"allowed_output_formats": ["m3u8"]}},
        {"user_info": {"allowed_output_formats": "ts"}},
        {"user_info": []},
        {},
    ],
)
def test_xtream_live_stays_hls_where_ts_is_not_offered(env: _Env, answer: object):
    api = _panel()
    env.web.routes[api] = lambda: FakeResponse(json.dumps(answer).encode())
    hls = "https://panel/live/u/p/7.m3u8"
    assert transcode._relay_url(hls, "x") == hls
    assert transcode._relay_url(hls, "x") == hls
    assert env.web.urls == [api]


def test_unreachable_panel_api_keeps_hls_and_asks_again(
    env: _Env,
    caplog: pytest.LogCaptureFixture,
):
    api = _panel()
    hls = "https://panel/live/u/p/7.m3u8"
    assert transcode._relay_url(hls, "x") == hls
    assert transcode._relay_url(hls, "x") == hls
    assert env.web.urls == [api, api]
    assert [record.getMessage() for record in caplog.records] == [
        "Xtream source x did not report its output formats",
    ] * 2


@pytest.mark.asyncio
async def test_sources_that_deliver_in_bursts_start_with_a_reserve_that_bridges_them(
    env: _Env,
    fast_env: BackgroundTasks,
    upstreams: FakeUpstreams,
):
    """A source that went silent for 10 s between bursts gets 10 s of output before playing."""
    del fast_env
    first = await transcode._start_fast_live("http://live", "alice", "src", False)
    session = env.sessions[first["session_id"]]
    assert transcode._is_fast_live(session)
    # Continuous so far: two 4 s segments suffice and clients hold the 12 s default.
    assert first.get("playback_buffer_seconds") == 12.0
    # A pattern: one silence alone could be a stall.
    for pts in (11, 21, 31):
        env.clock.advance(10)
        received = session["relay"].stats.bytes_received
        upstreams.opened[0].feed(video_packet(pts))
        # The relay keeps 30 s of history, so it may drop as much as it gains.
        await until(lambda before=received: session["relay"].stats.bytes_received > before)
    await transcode.stop_session(first["session_id"], force=True)
    # The next session on this source waits for output covering the gap.
    task = asyncio.create_task(
        transcode._start_fast_live(
            "http://live",
            "bob",
            "src",
            False,
            watchdog_stale_floor_sec=0.0,
        ),
    )
    await until(lambda: len(env.launcher.launches) == 2)
    directory = pathlib.Path(env.launcher.launches[1].command[-1]).parent
    for _ in range(20):
        await asyncio.sleep(0)
    assert not task.done()
    _media_playlist(directory / "low.m3u8", ["low_1.ts", "low_2.ts", "low_3.ts"], duration=4.0)
    second = await task
    assert second.get("playback_buffer_seconds") == 20.0
    # Without a floor, the watchdog allows the reserve and two seconds more.
    reserve, _ = fast_start.live_buffer_durations([10.0, 4.0, 4.0, 4.0])
    assert env.sessions[second["session_id"]].get("watchdog_stale_after") == reserve + 2
    await transcode.stop_session(second["session_id"], force=True)


@pytest.mark.asyncio
async def test_a_client_holding_its_own_lead_is_answered_at_the_first_segment(
    env: _Env,
    fast_env: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    """The web player waits for its own buffer, so one segment is enough to answer it."""
    del fast_env

    def first_segment(command: list[str]) -> None:
        _media_playlist(pathlib.Path(command[-1]), ["low_000000.ts"], duration=0.25)

    install_launcher(monkeypatch, ProcessLauncher(on_launch=first_segment), transcode)
    result = await transcode.start_transcode("http://live", min_segments=1)
    assert result["session_id"] in env.sessions
    await transcode.stop_session(result["session_id"], force=True)


@pytest.mark.asyncio
async def test_a_prestarted_live_session_waits_for_its_page(env: _Env, fast_env: BackgroundTasks):
    """The play page starts the stream while its scripts load; the page then joins it."""
    transcode.prestart_live(
        "http://live",
        username="alice",
        source_id="src",
        deinterlace_fallback=False,
        user_max_streams=0,
        source_max_streams=0,
    )
    assert _coroutine_names(fast_env) == ["_prestart"]
    await fast_env.tasks[0].run()
    [session_id] = env.sessions
    # Nobody watches yet: the prestart is not a viewer that would hold the stream.
    assert env.sessions[session_id].get("viewers") == {}

    page = await transcode.start_transcode(
        "http://live",
        username="alice",
        source_id="src",
        min_segments=1,
    )

    assert page["session_id"] == session_id
    session = env.sessions[session_id]
    assert transcode._is_fast_live(session)
    assert list(session["viewers"]) == [page.get("viewer_id")]
    assert len(env.launcher.launches) == 1
    await transcode.stop_session(session_id, force=True)


def _pretune(url: str, username: str = "alice") -> None:
    transcode.pretune_live(
        url,
        username=username,
        source_id="src",
        deinterlace_fallback=False,
        user_max_streams=0,
        source_max_streams=0,
    )


async def _run_new(tasks: BackgroundTasks, seen: int) -> int:
    """Run the background tasks spawned since ``seen``; return how many exist now."""
    for task in tasks.tasks[seen:]:
        await task.run()
    return len(tasks.tasks)


@pytest.mark.asyncio
async def test_a_pretuned_channel_is_joined_by_the_page_that_plays_it(
    env: _Env,
    fast_env: BackgroundTasks,
):
    _pretune("http://live")
    # A first pretune has nothing earlier to release.
    assert _coroutine_names(fast_env) == ["_prestart"]
    await _run_new(fast_env, 0)
    [session_id] = env.sessions
    page = await transcode.start_transcode(
        "http://live",
        username="alice",
        source_id="src",
        min_segments=1,
    )
    assert page["session_id"] == session_id
    assert len(env.launcher.launches) == 1
    # The page now watches it, so letting the guide go leaves it playing.
    await transcode.release_pretune("alice")
    assert session_id in env.sessions
    await transcode.stop_session(session_id, force=True)


@pytest.mark.asyncio
async def test_resting_on_another_channel_releases_the_last_pretune(
    env: _Env,
    fast_env: BackgroundTasks,
):
    _pretune("http://one")
    seen = await _run_new(fast_env, 0)
    [first] = env.sessions
    _pretune("http://two")
    await _run_new(fast_env, seen)
    # One tuner at a time per viewer: the first channel stopped once the second began.
    assert [env.sessions[s]["url"] for s in env.sessions] == ["http://two"]
    assert first not in env.sessions
    await transcode.release_pretune("alice")
    assert env.sessions == {}


def test_a_pretune_starts_the_channel_as_its_page_would(monkeypatch: pytest.MonkeyPatch):
    starts: list[tuple[str, dict[str, object]]] = []

    def prestart(url: str, **options: object) -> None:
        starts.append((url, options))

    monkeypatch.setattr(transcode, "prestart_live", prestart)
    transcode.pretune_live(
        "http://live",
        username="alice",
        source_id="src",
        deinterlace_fallback=True,
        user_max_streams=2,
        source_max_streams=3,
    )
    assert starts == [
        (
            "http://live",
            {
                "username": "alice",
                "source_id": "src",
                "deinterlace_fallback": True,
                "user_max_streams": 2,
                "source_max_streams": 3,
            },
        ),
    ]


@pytest.mark.asyncio
async def test_releasing_one_viewers_pretune_leaves_anothers(
    env: _Env,
    fast_env: BackgroundTasks,
):
    _pretune("http://one", "alice")
    _pretune("http://two", "bob")
    await _run_new(fast_env, 0)
    await transcode.release_pretune("alice")
    await transcode.release_pretune("carol")
    assert [env.sessions[s]["url"] for s in env.sessions] == ["http://two"]
    await transcode.release_pretune("bob")


class _Starts:
    """Stands in for ``start_transcode``, answering with ``response``."""

    def __init__(self, response: transcode.TranscodeResponse) -> None:
        self.response = response
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    async def __call__(self, *args: object, **kwargs: object) -> transcode.TranscodeResponse:
        self.calls.append((args, kwargs))
        return self.response


@pytest.mark.asyncio
async def test_a_prestart_asks_for_the_page_stream_answered_at_one_segment(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    session = _watched(env, tmp_path, {"prestart": _NOW, "page": _NOW})
    response: transcode.TranscodeResponse = {
        "session_id": "s",
        "playlist": "/transcode/s/low.m3u8",
        "subtitles": [],
        "duration": 0,
        "seek_offset": 0,
        "seekable": False,
        "viewer_id": "prestart",
    }
    starts = _Starts(response)
    monkeypatch.setattr(transcode, "start_transcode", starts)
    transcode.prestart_live(
        "http://live",
        username="alice",
        source_id="src",
        deinterlace_fallback=False,
        user_max_streams=2,
        source_max_streams=3,
    )
    await tasks.tasks[0].run()
    assert starts.calls == [
        (
            ("http://live", "live"),
            {
                "deinterlace_fallback": False,
                "username": "alice",
                "source_id": "src",
                "user_max_streams": 2,
                "source_max_streams": 3,
                "min_segments": 1,
            },
        ),
    ]
    # Its own viewer is released; the page keeps watching.
    assert session["viewers"] == {"page": _NOW}


@pytest.mark.asyncio
async def test_a_prestart_answered_without_a_viewer_releases_nothing(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    session = _watched(env, tmp_path, {"page": _NOW})
    response: transcode.TranscodeResponse = {
        "session_id": "s",
        "playlist": "/transcode/s/low.m3u8",
        "subtitles": [],
        "duration": 0,
        "seek_offset": 0,
        "seekable": False,
    }
    monkeypatch.setattr(transcode, "start_transcode", _Starts(response))
    transcode.prestart_live(
        "http://live",
        username="alice",
        source_id="src",
        deinterlace_fallback=True,
        user_max_streams=0,
        source_max_streams=0,
    )
    await tasks.tasks[0].run()
    assert env.sessions == {"s": session}
    assert session["viewers"] == {"page": _NOW}
    assert len(tasks.tasks) == 1


@pytest.mark.asyncio
async def test_a_prestart_stopped_while_starting_ends_quietly(
    tasks: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """A zap away stops its session; the start then finds it gone, which is no error."""

    async def stopped(*args: object, **kwargs: object) -> transcode.TranscodeResponse:
        del args, kwargs
        raise KeyError("s")

    monkeypatch.setattr(transcode, "start_transcode", stopped)
    transcode.prestart_live(
        "http://live",
        username="alice",
        source_id="src",
        deinterlace_fallback=False,
        user_max_streams=0,
        source_max_streams=0,
    )
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await tasks.tasks[0].run()
    assert caplog.messages == ["Live prestart ended before it started"]


@pytest.mark.asyncio
async def test_a_prestart_that_cannot_start_leaves_it_to_the_page(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    env.sessions["bob"] = _live(tmp_path)
    env.sessions["bob"].update(username="bob", source_id="src")
    transcode.prestart_live(
        "http://live",
        username="alice",
        source_id="src",
        deinterlace_fallback=False,
        user_max_streams=0,
        source_max_streams=1,
    )
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await tasks.tasks[0].run()
    assert set(env.sessions) == {"bob"}
    assert "Live prestart did not start: Source at capacity (1 streams)" in caplog.messages


@pytest.mark.asyncio
async def test_a_worker_launch_hands_its_session_to_its_tasks(
    env: _Env,
    fast_env: BackgroundTasks,
    caplog: pytest.LogCaptureFixture,
):
    """The detector starts with the worker, not with a player's first question."""
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await transcode._start_fast_live("http://live", "alice", "src", True)
    session_id = next(iter(env.sessions))
    session = env.sessions[session_id]
    assert transcode._is_fast_live(session)
    # The worker's monitor reports its exit under the session.
    [encoder] = env.launcher.processes
    encoder.terminate()
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await _tasks(fast_env, "_monitor_process")[0].run()
    assert f"Encoder exited for {session_id} (code -15): no stderr" in caplog.messages
    # The detector joins the session.
    _probe_1080(env)
    [detector_launch] = _tasks(fast_env, "_launch_detector")
    await detector_launch.run()
    assert env.launcher.commands[-1] == fast_start.detector_command()
    assert session.get("detector") is env.launcher.processes[-1]
    assert probe.has_cached_probe("http://live")
    assert (
        f"Fast-start session {session_id} probed from its keyframe in 0.00s and launched its"
        " encoder (embedded captions)" in caplog.messages
    )
    # A worker restarted on the same relay keeps its detector; it appends to its rendition.
    await transcode._launch_worker(session_id, session, fresh_relay=False, previous_segments=set())
    assert _coroutine_names(fast_env).count("_launch_detector") == 1
    assert "append_list" in _option(env.launcher.commands[-1], "-hls_flags")


@pytest.mark.asyncio
async def test_a_worker_launch_without_captions_says_nothing_of_them(
    env: _Env,
    tasks: BackgroundTasks,
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await transcode._start_fast_live("http://live", "alice", "src", True)
    session_id = next(iter(env.sessions))
    assert (
        f"Fast-start session {session_id} probed from its keyframe in 0.00s and launched its"
        " encoder" in caplog.messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("codec", "passthrough", "bitrate"),
    # Dolby copies at up to 640 kbps; AAC is re-encoded, so passthrough no longer applies.
    [("eac3", True, 640_000), ("aac", False, 384_000)],
)
async def test_a_worker_launch_records_the_audio_its_clients_get(
    env: _Env,
    tasks: BackgroundTasks,
    codec: str,
    passthrough: bool,
    bitrate: int,
):
    env.run.program(
        "ffprobe",
        Program(
            stdout='{"streams": [{"codec_type": "video", "codec_name": "h264", "height": 1080},'
            f' {{"codec_type": "audio", "codec_name": "{codec}", "channels": 6,'
            ' "sample_rate": "48000", "profile": "LC"}]}',
        ),
        when="-show_streams",
    )
    await transcode._start_fast_live("http://live", "alice", "src", True, audio_passthrough=True)
    session = next(iter(env.sessions.values()))
    assert session.get("audio_passthrough") is passthrough
    assert session.get("master_audio_bitrate") == bitrate


@pytest.mark.asyncio
async def test_a_fresh_relay_dates_its_stream_from_its_first_byte(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
):
    """Keyframes land on the source clock's whole seconds, offset by its first frame's."""

    def fractional() -> FakeUpstream:
        upstream = upstreams()
        upstream.feed(ts_source(10.25))
        return upstream

    env.web.routes["http://frac"] = fractional
    session = _fast_session(tmp_path, source_url="http://frac")
    env.sessions["f"] = session
    await _receiving(session)
    first_byte_at = session["relay"].stats.first_byte_at
    env.clock.now = _NOW + 5
    await transcode._launch_worker("f", session, fresh_relay=True, previous_segments=None)
    assert session.get("origin_time") == first_byte_at
    assert "0.250000" in _option(env.launcher.commands[-1], "-force_key_frames")
    assert "append_list" not in _option(env.launcher.commands[-1], "-hls_flags")


def test_a_worker_s_grid_starts_at_zero_without_a_frame_time():
    assert transcode._grid_offset(b"") == 0.0


def test_master_without_known_captions_declares_none(tmp_path: pathlib.Path):
    session = _fast_session(tmp_path)
    session["master_audio_bitrate"] = 0
    transcode._publish_fast_master(session)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["master.m3u8"]
    assert (tmp_path / "master.m3u8").read_text() == master_playlist("1080p")


# =============================================================================
# AI Upscale rendition
# =============================================================================


@pytest.fixture
def upscaler(
    fast_env: BackgroundTasks,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> BackgroundTasks:
    """An NVENC host at 4k with an AI Upscale engine for the 1080p source ffprobe finds."""
    engines = tmp_path / "engines"
    engines.mkdir()
    (engines / "2x-nomosuni-compact_1080p_fp16.engine").write_bytes(b"engine")
    monkeypatch.setattr(commands, "_sr_engine_dir", str(engines))
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "transcode_hw": "nvenc+software",
            "sr_model": "2x-nomosuni-compact",
        },
    )
    return fast_env


def _upgrade_task(background: BackgroundTasks) -> FakeTask:
    (task,) = [
        task
        for task, name in zip(background.tasks, _coroutine_names(background), strict=True)
        if name == "_upgrade_to_upscale"
    ]
    return task


def _upscales(command: Sequence[str]) -> bool:
    return "dnn_processing=" in _option(command, "-vf")


@pytest.mark.asyncio
async def test_startup_switches_to_the_ai_upscale_rendition_once_it_caught_up(
    env: _Env,
    upscaler: BackgroundTasks,
    caplog: pytest.LogCaptureFixture,
):
    """TensorRT loads slowly, so playback starts plain and moves to "up" at a new generation."""
    env.run.program(
        "ffprobe",
        Program(
            stdout='{"streams": [{"codec_type": "video", "codec_name": "h264", "width": 1280,'
            ' "height": 720, "pix_fmt": "yuv420p", "field_order": "progressive"}]}',
        ),
        when="-show_streams",
    )
    result = await transcode._start_fast_live("http://live", "alice", "src", True)
    session = env.sessions[result["session_id"]]
    assert transcode._is_fast_live(session)
    (plain,) = env.launcher.launches
    assert plain.command[-1].endswith("/low.m3u8")
    assert not _upscales(plain.command)
    # Started once served: before, a cut replaces the plain worker whole.
    assert _coroutine_names(upscaler) == [
        "_monitor_process",
        "_launch_detector",
        "_watch_fast_live",
        "_upgrade_to_upscale",
    ]
    plain_subscription = session.get("subscription")
    assert plain_subscription is not None
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await _upgrade_task(upscaler).run()
    _, up = env.launcher.launches
    assert up.command[-1].endswith("/up.m3u8")
    assert _option(up.command, "-hls_segment_filename").endswith("/up_%06d.ts")
    assert _upscales(up.command)
    # Built for the probed, progressive source, not the deinterlacing guess for none.
    assert "yadif" not in _option(up.command, "-vf")
    assert up.options["stdin"] == asyncio.subprocess.PIPE
    await up.process.stdin.wait_for(len(ts_source()))
    assert bytes(up.process.stdin.written) == ts_source()
    assert session["process"] is up.process
    assert session.get("subscription") is not plain_subscription
    assert session.get("rendition") == "up"
    assert session.get("playlist_generation") == 1
    assert transcode.playlist_file(session) == "up.m3u8"
    assert plain.process.signals == ["TERM"]
    await plain_subscription.wait_closed()
    assert plain.process.stdin.closed
    assert _coroutine_names(upscaler)[-1] == "_monitor_process"
    assert (
        f"Fast-start session {result['session_id']} switched to its AI Upscale rendition"
        in caplog.messages
    )
    # Clients keep reading low.m3u8: the plain rendition's final playlist, continued
    # by the first upscaled segment past its end.
    directory = pathlib.Path(session["dir"])
    low = (directory / "low.m3u8").read_text()
    assert session.get("splice_low") == low
    assert transcode.live_playlist(result["session_id"]) == low
    _media_playlist(
        directory / "up.m3u8",
        ["up_000009.ts", "up_000010.ts", "up_000011.ts"],
        duration=4.0,
    )
    assert transcode.live_playlist(result["session_id"]) == fast_start.splice_playlists(
        low,
        (directory / "up.m3u8").read_text(),
        2,
        list_size=commands.get_live_hls_list_size(1.0),
    )
    assert session.get("splice_point") == 2


@pytest.mark.asyncio
async def test_switch_waits_until_the_upscaled_rendition_catches_up(
    env: _Env,
    tmp_path: pathlib.Path,
):
    """The new playlist must reach the old one's end, and start no later than it."""
    _media_playlist(tmp_path / "low.m3u8", ["low_1.ts", "low_2.ts"], duration=2.0)
    _media_playlist(tmp_path / "up.m3u8", ["up_1.ts"], duration=2.0)
    running = FakeProcess(exit_code=None)
    directory = str(tmp_path)

    async def caught_up(
        process: FakeProcess,
        *,
        timeout_sec: float = 30.0,
        poll_interval_sec: float = 0.2,
    ) -> bool:
        return await transcode._caught_up(
            directory,
            "low.m3u8",
            "up.m3u8",
            process,
            timeout_sec=timeout_sec,
            poll_interval_sec=poll_interval_sec,
        )

    assert not await caught_up(FakeProcess(exited=True))
    assert not await caught_up(running, timeout_sec=1)
    assert set(env.clock.sleeps) == {0.2}
    assert 1 <= sum(env.clock.sleeps) < 1.2
    env.clock.sleeps.clear()
    waiting = asyncio.create_task(caught_up(running))
    await until(lambda: env.clock.sleeps)
    assert not waiting.done()
    _media_playlist(tmp_path / "up.m3u8", ["up_1.ts", "up_2.ts"], duration=2.0)
    assert await waiting
    # One that starts after the old one ends has skipped a stretch of the source.
    _media_playlist(tmp_path / "up.m3u8", ["up_1.ts"], duration=2.0, start_pts=14.5)
    assert not await caught_up(running, timeout_sec=0.1)
    # Starting exactly at the old end is a seamless continuation.
    _media_playlist(tmp_path / "up.m3u8", ["up_1.ts"], duration=2.0, start_pts=14)
    assert await caught_up(running)
    # A playlist without a dated segment has no end yet; nor does an empty old one.
    (tmp_path / "up.m3u8").write_text("#EXTM3U\n")
    assert not await caught_up(running, timeout_sec=0.1)
    _media_playlist(tmp_path / "up.m3u8", ["up_1.ts"], duration=2.0, start_pts=14)
    (tmp_path / "low.m3u8").write_text("#EXTM3U\n")
    assert not await caught_up(running, timeout_sec=0.1)
    env.clock.sleeps.clear()
    # Quarter-second polls land exactly on the 30 s deadline, which ends the wait.
    assert not await caught_up(running, poll_interval_sec=0.25)
    assert len(env.clock.sleeps) == 120


def test_live_playlist_continues_the_plain_rendition_across_the_switch(
    env: _Env,
    tmp_path: pathlib.Path,
):
    env.sessions["vod"] = _live(tmp_path)
    for session_id in ("missing", "vod"):
        assert transcode.live_playlist(session_id) is None
    session = _fast_session(tmp_path)
    env.sessions["f"] = session
    assert transcode.live_playlist("f") is None
    _media_playlist(tmp_path / "low.m3u8", ["low_1.ts", "low_2.ts"], duration=2.0)
    low = (tmp_path / "low.m3u8").read_text()
    assert transcode.live_playlist("f") == low
    # Until the upscaler cuts a segment past the plain list's end, clients keep the plain list.
    _media_playlist(tmp_path / "up.m3u8", ["up_1.ts"], duration=2.0, start_pts=13)
    session.update(output="up", splice_low=low)
    assert transcode.live_playlist("f") == low
    assert "splice_point" not in session
    _media_playlist(tmp_path / "up.m3u8", ["up_1.ts", "up_2.ts"], duration=2.0, start_pts=12)
    up = (tmp_path / "up.m3u8").read_text()
    list_size = commands.get_live_hls_list_size(1.0)
    assert transcode.live_playlist("f") == fast_start.splice_playlists(
        low,
        up,
        1,
        list_size=list_size,
    )
    assert session.get("splice_point") == 1
    # The splice point holds once found, even when it could no longer be found.
    (tmp_path / "up_2.ts").unlink()
    assert fast_start.splice_point(str(tmp_path), low, up) is None
    assert transcode.live_playlist("f") == fast_start.splice_playlists(
        low,
        up,
        1,
        list_size=list_size,
    )


# Its plain rendition ends at ``low_start`` + 4 s; the upscaler's first output, at 18 s.
async def _upscaling_session(
    env: _Env,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
    *,
    low_start: float = 10,
) -> tuple[transcode.FastLiveSession, bytes]:
    """A plain cut session whose relay holds two keyframes a quarter second off the grid."""
    second_keyframe = video_packet(11.25, keyframe=True) + video_packet(11.5) * 10
    stream = ts_source(10.25) + second_keyframe

    def buffered() -> FakeUpstream:
        upstream = upstreams()
        upstream.feed(stream)
        return upstream

    env.web.routes["http://buffered"] = buffered
    _probe_1080(env)
    plain = FakeProcess(exit_code=None)
    session = _fast_session(tmp_path, plain, source_url="http://buffered", bars="cut")
    env.sessions["live"] = session
    await session["relay"].start()
    await session["relay"].wait_for_bytes(len(stream))
    session["subscription"] = session["relay"].subscribe(plain.stdin)
    tracker = CropTracker(width=1920, height=1080)
    for pts in (0, 2):
        tracker.feed(Detection(x=0, y=140, w=1920, h=800, pts=pts))
    session["crop_tracker"] = tracker
    _media_playlist(tmp_path / "low.m3u8", ["low_1.ts", "low_2.ts"], start_pts=low_start)
    return session, pat_packet() + pmt_packet() + second_keyframe


@pytest.mark.asyncio
async def test_the_ai_upscale_switch_hands_the_session_its_worker(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    session, replay = await _upscaling_session(env, upstreams, tmp_path)
    session["playlist_generation"] = 7
    plain = session["process"]
    source = probe.probe_segment(str(tmp_path / "probe.ts"))
    await transcode._upgrade_to_upscale("live", session, source)
    [up] = env.launcher.launches
    # It starts at the relay's last keyframe, on that keyframe's quarter-second grid.
    await up.process.stdin.wait_for(len(replay))
    assert bytes(up.process.stdin.written) == replay
    assert "(t+0.250000)" in _option(up.command, "-force_key_frames")
    assert "append_list" not in _option(up.command, "-hls_flags")
    assert "crop=1920:800:0:140," in _option(up.command, "-vf")
    assert session["process"] is up.process
    assert up.process.signals == []
    assert isinstance(session.get("subscription"), Subscription)
    assert session.get("crop") == _SCOPE_CROP
    assert session.get("playlist_generation") == 8
    assert plain is not None
    assert plain.returncode == -15
    # Its monitor reports its exit under the session.
    up.process.terminate()
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await _tasks(tasks, "_monitor_process")[-1].run()
    assert caplog.messages == ["Upscale exited for live (code -15): no stderr"]


@pytest.mark.asyncio
async def test_an_ai_upscale_switch_starts_the_first_generation(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
):
    del tasks
    session, _ = await _upscaling_session(env, upstreams, tmp_path)
    session.pop("playlist_generation")
    await transcode._upgrade_to_upscale("live", session, None)
    assert session.get("playlist_generation") == 1


@pytest.mark.asyncio
async def test_an_ai_upscale_behind_the_plain_rendition_is_not_switched_to(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
):
    del tasks
    session, _ = await _upscaling_session(env, upstreams, tmp_path, low_start=100)
    plain = session["process"]
    await transcode._upgrade_to_upscale("live", session, None)
    assert session["process"] is plain
    [up] = env.launcher.processes
    assert up.signals == ["TERM"]


@pytest.mark.asyncio
async def test_failed_ai_upscale_keeps_the_plain_rendition(
    env: _Env,
    upscaler: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    plain_worker = FakeProcess(exit_code=None)
    launcher = _relaunch(monkeypatch, [plain_worker, FakeProcess(exited=True, exit_code=1)])
    result = await transcode._start_fast_live("http://live", "alice", "src", True)
    session = env.sessions[result["session_id"]]
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await _upgrade_task(upscaler).run()
    _, up = launcher.processes
    assert session["process"] is plain_worker
    assert "rendition" not in session
    assert session.get("playlist_generation") == 0
    assert transcode.playlist_file(session) == "low.m3u8"
    assert plain_worker.signals == []
    assert (
        f"Fast-start session {result['session_id']} keeps its plain rendition: AI Upscale failed"
        in caplog.messages
    )
    await until(lambda: up.stdin.closed)


@pytest.mark.asyncio
async def test_ai_upscale_stops_when_the_session_ends_first(
    env: _Env,
    upscaler: BackgroundTasks,
    caplog: pytest.LogCaptureFixture,
):
    launching, stopped = asyncio.Event(), asyncio.Event()

    async def upscaled_after_shutdown(command: list[str]) -> None:
        if not command[-1].endswith("/low.m3u8"):
            launching.set()
            await stopped.wait()
        _ffmpeg_output(command)

    env.launcher.on_launch = upscaled_after_shutdown
    result = await transcode._start_fast_live("http://live", "alice", "src", True)
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        upgrade = asyncio.create_task(_upgrade_task(upscaler).run())
        await launching.wait()
        # Shutdown drops the session but leaves its directory, so the worker catches up.
        await transcode.shutdown()
        stopped.set()
        await upgrade
    up = env.launcher.processes[1]
    assert up.signals == ["TERM"]
    assert up.stdin.closed
    assert (
        f"Fast-start session {result['session_id']} ended before AI Upscale caught up"
        in caplog.messages
    )


@pytest.mark.asyncio
async def test_ai_upscale_rejects_a_worker_without_stdin(
    upscaler: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    deaf = FakeProcess(exit_code=None)
    monkeypatch.setattr(deaf, "stdin", None)
    _relaunch(monkeypatch, [FakeProcess(exit_code=None), deaf])
    await transcode._start_fast_live("http://live", "alice", "src", True)
    with pytest.raises(ValueError, match=r"^Expected process\.stdin is not None\.$"):
        await _upgrade_task(upscaler).run()


@pytest.mark.asyncio
async def test_saver_session_never_upscales(env: _Env, upscaler: BackgroundTasks):
    await transcode._start_fast_live(
        "http://live",
        "alice",
        "src",
        True,
        bandwidth_saver=True,
    )
    (worker,) = env.launcher.commands
    assert not _upscales(worker)
    assert "_upgrade_to_upscale" not in _coroutine_names(upscaler)


@pytest.mark.asyncio
async def test_a_source_the_engine_cannot_enlarge_is_not_upscaled(
    env: _Env,
    upscaler: BackgroundTasks,
):
    """Judged by the probed source: a 4k channel already fills the 4k output."""
    env.run.program(
        "ffprobe",
        Program(
            stdout='{"streams": [{"codec_type": "video", "codec_name": "hevc", "width": 3840,'
            ' "height": 2160, "pix_fmt": "yuv420p", "field_order": "progressive"}]}',
        ),
        when="-show_streams",
    )
    await transcode._start_fast_live("http://live", "alice", "src", True)
    (worker,) = env.launcher.commands
    assert "_upgrade_to_upscale" not in _coroutine_names(upscaler)
    # A first worker numbers its segments from zero; only a restart continues a count.
    assert "-hls_start_number_source" not in worker


@pytest.mark.asyncio
async def test_restart_after_the_switch_relaunches_the_upscaled_rendition(
    env: _Env,
    upscaler: BackgroundTasks,
):
    result = await transcode._start_fast_live("http://live", "alice", "src", True)
    session = env.sessions[result["session_id"]]
    assert transcode._is_fast_live(session)
    await _upgrade_task(upscaler).run()
    directory = pathlib.Path(session["dir"])
    _media_playlist(directory / "up.m3u8", ["up_000001.ts"])
    up = session["process"]
    await transcode._restart_fast_pipeline(result["session_id"], session, "low output")
    restart = env.launcher.launches[-1]
    assert len(env.launcher.launches) == 3
    assert restart.command[-1].endswith("/up.m3u8")
    assert _upscales(restart.command)
    assert "append_list" in _option(restart.command, "-hls_flags")
    assert session["process"] is restart.process
    assert up is not None
    assert up.returncode == -15
    assert session.get("playlist_generation") == 2
    # Only a fresh start spawns the upgrade; the restart keeps "up".
    assert _coroutine_names(upscaler).count("_upgrade_to_upscale") == 1


@pytest.mark.asyncio
async def test_start_fast_live_launch_failure_releases_everything(
    env: _Env,
    fast_env: BackgroundTasks,
    upstreams: FakeUpstreams,
):
    del fast_env
    env.launcher.error = OSError("no ffmpeg")
    with pytest.raises(OSError, match="no ffmpeg"):
        await transcode._start_fast_live("http://live", "alice", "src", True)
    assert upstreams.opened[0].closed
    assert not env.sessions
    assert not env.urls
    assert not list(env.root.iterdir())


@pytest.mark.asyncio
async def test_start_fast_live_rejects_a_worker_without_stdin(
    env: _Env,
    fast_env: BackgroundTasks,
    upstreams: FakeUpstreams,
    monkeypatch: pytest.MonkeyPatch,
):
    del fast_env
    worker = FakeProcess(exit_code=None)
    monkeypatch.setattr(worker, "stdin", None)
    _relaunch(monkeypatch, [worker])
    with pytest.raises(ValueError, match=r"^Expected process\.stdin is not None\.$"):
        await transcode._start_fast_live("http://live", "alice", "src", True)
    assert worker.signals == ["TERM"]
    assert upstreams.opened[0].closed
    assert not env.sessions
    assert not list(env.root.iterdir())


@pytest.mark.asyncio
async def test_start_fast_live_aborts_when_the_session_stops_during_launch(
    env: _Env,
    fast_env: BackgroundTasks,
    upstreams: FakeUpstreams,
):
    del fast_env
    stopped: list[str] = []

    async def stop_during_launch(command: list[str]) -> None:
        del command
        stopped.extend(env.sessions)
        await transcode.stop_session(stopped[0], force=True)

    env.launcher.on_launch = stop_during_launch
    with pytest.raises(KeyError) as error:
        await transcode._start_fast_live("http://live", "alice", "src", True)
    assert error.value.args == (stopped[0],)
    (worker,) = env.launcher.processes
    assert worker.signals == ["TERM"]
    assert upstreams.opened[0].closed
    assert not env.sessions
    assert not list(env.root.iterdir())


def test_startup_rejects_a_replaced_session_with_its_identifier(
    env: _Env,
    tmp_path: pathlib.Path,
):
    session = _live(tmp_path)
    env.sessions["replaced"] = _live(tmp_path)
    with pytest.raises(KeyError) as error:
        transcode._require_current("replaced", session)
    assert error.value.args == ("replaced",)


# =============================================================================
# Concurrent fast-start requests for one URL
# =============================================================================


@pytest.fixture
def startups(env: _Env, tasks: BackgroundTasks) -> ProcessLauncher:
    """Each worker publishes only when the test releases it."""
    del tasks
    cache.save_server_settings(
        {**cache.load_server_settings(), "max_resolution": "1080p", "live_dvr_mins": 0},
    )
    env.run.program("ffprobe", Program(stdout=probed_video_json()))
    env.launcher.on_launch = None
    return env.launcher


def _start(user_max_streams: int = 0) -> asyncio.Task[transcode.TranscodeResponse]:
    return asyncio.create_task(
        transcode.start_transcode(
            "http://live",
            username="viewer",
            user_max_streams=user_max_streams,
        ),
    )


async def _yield_to_startups() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_second_request_waits_for_startup_then_reuses_it(
    startups: ProcessLauncher,
    upstreams: FakeUpstreams,
):
    first = _start()
    await until(lambda: startups.launches)
    second = _start()
    await _yield_to_startups()
    assert not second.done(), "An unfinished startup must not be handed to another request"
    _ffmpeg_output(startups.commands[0])
    first_result, second_result = await asyncio.gather(first, second)
    assert second_result["session_id"] == first_result["session_id"]
    assert len(upstreams.opened) == 1


@pytest.mark.asyncio
async def test_failed_startup_is_not_handed_to_a_waiting_request(
    env: _Env,
    startups: ProcessLauncher,
    upstreams: FakeUpstreams,
):
    first = _start()
    await until(lambda: startups.launches)
    second = _start()
    await _yield_to_startups()
    startups.processes[0].kill()
    await until(lambda: len(startups.launches) == 2)
    _ffmpeg_output(startups.commands[1])
    first_result, second_result = await asyncio.gather(first, second, return_exceptions=True)
    assert isinstance(first_result, HTTPException)
    assert first_result.status_code == 500
    assert isinstance(second_result, dict)
    assert set(env.sessions) == {second_result["session_id"]}
    assert [upstream.closed for upstream in upstreams.opened] == [True, False]


@pytest.mark.asyncio
async def test_concurrent_starts_open_one_upstream_within_stream_limits(
    env: _Env,
    startups: ProcessLauncher,
    upstreams: FakeUpstreams,
):
    requests = [_start(user_max_streams=1), _start(user_max_streams=1)]
    await until(lambda: startups.launches)
    _ffmpeg_output(startups.commands[0])
    results = await asyncio.gather(*requests)
    assert len(upstreams.opened) == 1
    assert {result["session_id"] for result in results} == set(env.sessions)
    assert not transcode._startup_guards


# =============================================================================
# Process helpers and monitors
# =============================================================================


def test_dead_process_signals_are_noops():
    process = transcode._DeadProcess()
    process.terminate()
    process.kill()
    assert process.returncode == -1
    assert asyncio.run(process.wait()) == -1


@pytest.mark.asyncio
async def test_shared_ffmpeg_launcher(env: _Env, monkeypatch: pytest.MonkeyPatch):
    cmd = ["ffmpeg", "-i", "https://provider/live.ts", "/tmp/stream.m3u8"]
    env.launcher.on_launch = None
    # A no_proxy variable would send matching hosts around the egress proxy.
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    assert await transcode._launch_ffmpeg(cmd) is env.launcher.processes[0]
    [launch] = env.launcher.launches
    assert launch.command == cmd
    assert launch.options == {
        "stdin": asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.DEVNULL,
        "stderr": asyncio.subprocess.PIPE,
        "env": proxy.ffmpeg_env(),
    }
    assert "no_proxy" not in proxy.ffmpeg_env()


@pytest.mark.asyncio
async def test_monitor_stderr_collects_lines(caplog: pytest.LogCaptureFixture):
    process = FakeProcess(stderr=[b"frame=1\n", b"Fatal error\n", b"Aborting now\n"])
    lines: list[str] = []
    done = asyncio.Event()
    with caplog.at_level(logging.DEBUG, logger="netv.ffmpeg.transcode"):
        await transcode._monitor_ffmpeg_stderr(_proc(process), "s", lines, done)
    assert lines == ["frame=1", "Fatal error", "Aborting now"]
    # Set only once stderr closed, so a reader of ``lines`` sees the last of them.
    assert done.is_set()
    assert [
        (r.levelno, r.getMessage()) for r in caplog.records if "ffmpeg:s" in r.getMessage()
    ] == [
        (logging.DEBUG, "ffmpeg:s frame=1"),
        (logging.WARNING, "ffmpeg:s Fatal error"),
        (logging.WARNING, "ffmpeg:s Aborting now"),
    ]
    process.stderr = None
    with pytest.raises(ValueError):
        await transcode._monitor_ffmpeg_stderr(_proc(process), "s")


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["Transcode", "Seek", "Resume"])
async def test_a_vod_ffmpeg_failing_at_once_ends_its_session(
    env: _Env,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    role: str,
):
    process = FakeProcess(exit_code=1)
    env.sessions["s"] = _live(tmp_path)
    env.sessions["s"]["process"] = process
    env.urls["http://live"] = "s"
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode._monitor_vod_ffmpeg(_proc(process), "s", role=role)
    assert caplog.messages == [f"{role} ffmpeg exited with code 1 for session s"]
    assert not env.sessions
    assert not env.urls
    assert not tmp_path.exists()


@pytest.mark.asyncio
async def test_a_vod_ffmpeg_that_finished_marks_its_session_finished(
    env: _Env,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """Stopped, ffmpeg also ends its playlist; only a clean exit reached the source's end."""
    process = FakeProcess(exit_code=0)
    env.sessions["s"] = _live(tmp_path)
    env.sessions["s"]["process"] = process
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode._monitor_vod_ffmpeg(_proc(process), "s", role="Seek")
    assert env.sessions["s"].get("finished") is True
    assert caplog.messages == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("elapsed", "ended"), [(9.9, True), (10.0, False)])
async def test_a_vod_ffmpeg_failing_later_leaves_its_session(
    env: _Env,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    elapsed: float,
    ended: bool,
):
    """Only a failure in its first ten seconds condemns the session."""
    process = FakeProcess(exit_code=None)
    env.sessions["s"] = _live(tmp_path)
    env.sessions["s"]["process"] = process
    monitor = asyncio.create_task(transcode._monitor_vod_ffmpeg(_proc(process), "s", role="Seek"))
    await asyncio.sleep(0)
    env.clock.now += elapsed
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        process.kill()
        await monitor
    assert "Seek ffmpeg exited with code -9 for session s" in caplog.messages
    assert ("Seek failed quickly, invalidating session s" in caplog.messages) is ended
    assert ("s" in env.sessions) is not ended
    assert "finished" not in env.sessions.get("s", {})


def test_a_session_s_source_defaults_to_none_known(tmp_path: pathlib.Path):
    session = _live(tmp_path)
    assert transcode._session_source(session) == ""
    session["source_id"] = "h"
    assert transcode._session_source(session) == "h"


@pytest.mark.asyncio
async def test_a_replaced_vod_ffmpeg_s_exit_is_not_the_session_s(
    env: _Env,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """A seek stops the resumed ffmpeg; its signal is no failure of the session."""
    env.sessions["s"] = _live(tmp_path)
    resumed = FakeProcess(exit_code=None)
    resumed.terminate()
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode._monitor_vod_ffmpeg(_proc(resumed), "s", role="Resume")
    assert caplog.messages == []
    assert set(env.sessions) == {"s"}
    assert tmp_path.exists()


@pytest.mark.asyncio
async def test_a_seek_right_after_a_resume_keeps_the_session(
    env: _Env,
    seek_dir: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """The resumed ffmpeg it stops is no longer the session's when its monitor wakes."""
    resumed = env.sessions["v"]["process"]
    assert isinstance(resumed, FakeProcess)
    monitor = asyncio.create_task(
        transcode._monitor_vod_ffmpeg(_proc(resumed), "v", role="Resume"),
    )
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode.seek_transcode("v", 9.0)
        await monitor
    assert resumed.returncode == -15
    assert "Resume ffmpeg exited with code -15 for session v" not in caplog.messages
    assert "v" in env.sessions
    assert seek_dir.exists()


@pytest.mark.asyncio
async def test_spawn_background_task_tracks_until_done():
    async def work() -> None:
        return None

    task = transcode._spawn_background_task(work())
    assert task in transcode._background_tasks
    await task
    await asyncio.sleep(0)
    assert task not in transcode._background_tasks


@pytest.mark.asyncio
async def test_wait_for_playlist_paths(env: _Env, tmp_path: pathlib.Path):
    playlist_path = tmp_path / "stream.m3u8"
    assert await transcode._wait_for_playlist(playlist_path, FakeProcess(exited=True)) is False
    playlist_path.write_text("#EXTINF:3,\nseg000.ts\n")
    assert (
        await transcode._wait_for_playlist(
            playlist_path,
            FakeProcess(exit_code=None),
            min_segments=2,
            timeout_sec=2,
        )
        is False
    )
    assert sum(env.clock.sleeps) == pytest.approx(2, abs=0.25)
    playlist_path.write_text("#EXTINF:3,\nseg000.ts\n#EXTINF:3,\nseg001.ts\n")
    (tmp_path / "seg000.ts").write_bytes(b"x" * 1000)
    (tmp_path / "seg001.ts").write_bytes(b"x")
    assert (
        await transcode._wait_for_playlist(
            playlist_path,
            FakeProcess(exit_code=None),
            min_segments=2,
            timeout_sec=1,
        )
        is False
    )
    (tmp_path / "seg000.ts").write_bytes(b"x" * 1001)
    assert (
        await transcode._wait_for_playlist(
            playlist_path,
            FakeProcess(exit_code=None),
            min_segments=2,
        )
        is True
    )


# =============================================================================
# Existing VOD sessions
# =============================================================================


@pytest.fixture
def vod_dir(env: _Env, tasks: BackgroundTasks, tmp_path: pathlib.Path) -> pathlib.Path:
    del tasks
    directory = tmp_path / "v"
    directory.mkdir()
    (directory / "seg000.ts").write_bytes(b"x" * 2000)
    (directory / "seg001.ts").write_bytes(b"x" * 2000)
    (directory / "stream.m3u8").write_text("#EXTINF:3.0,\nseg000.ts\n#EXTINF:3.0,\nseg001.ts\n")
    env.sessions["v"] = transcode.TranscodeSession(
        dir=str(directory),
        process=FakeProcess(exited=True),
        url="http://movie",
        is_vod=True,
        vod_plan=_PLAN,
        seek_offset=0,
        duration=100,
        started=_NOW,
    )
    return directory


@pytest.mark.asyncio
async def test_existing_vod_missing_session():
    assert (
        await transcode._reuse_vod_session(
            "missing",
            "http://m",
            0.0,
        )
        is None
    )


@pytest.mark.asyncio
async def test_existing_vod_active_session_waits_for_playlist(env: _Env, vod_dir: pathlib.Path):
    env.sessions["v"]["process"] = FakeProcess(exit_code=None)
    (vod_dir / "stream.m3u8").unlink()
    result = await transcode._reuse_vod_session(
        "v",
        "http://movie",
        0.0,
    )
    assert result is not None
    # Segments no playlist lists have no known length.
    assert result.get("transcoded_duration") == 0.0
    assert sum(env.clock.sleeps) == pytest.approx(15, abs=0.25)
    assert env.launcher.commands == []


@pytest.mark.asyncio
async def test_existing_vod_active_session_waits_on_the_given_sleep_for_one_segment(
    env: _Env,
    vod_dir: pathlib.Path,
):
    env.sessions["v"]["process"] = FakeProcess(exit_code=None)
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        await env.clock.async_sleep(seconds)

    (vod_dir / "stream.m3u8").write_text("#EXTINF:3.0,\nseg000.ts\n")
    assert await transcode._reuse_vod_session(
        "v",
        "http://movie",
        0.0,
        sleep=sleep,
    )
    assert slept == []
    (vod_dir / "stream.m3u8").unlink()
    assert await transcode._reuse_vod_session(
        "v",
        "http://movie",
        0.0,
        sleep=sleep,
    )
    assert sum(slept) == pytest.approx(15, abs=0.25)


@pytest.mark.asyncio
async def test_existing_vod_without_segments_is_released(env: _Env, vod_dir: pathlib.Path):
    for segment in vod_dir.glob("seg*.ts"):
        segment.unlink()
    # The URL the player asked for, besides the one the session plays.
    env.urls["http://movie"] = "v"
    env.urls["http://asked"] = "v"
    assert (
        await transcode._reuse_vod_session(
            "v",
            "http://asked",
            0.0,
        )
        is None
    )
    assert not env.sessions
    assert not env.urls
    assert env.launcher.commands == []


@pytest.mark.asyncio
@pytest.mark.parametrize("seek_offset", [30, 0.5])
@pytest.mark.parametrize(
    "playlist",
    # Stopped partway (a full disk left an empty playlist), or stopped, which ends the
    # playlist as finishing does.
    ["#EXTINF:3.0,\nseg000.ts\n", "", None, "#EXTINF:3.0,\nseg000.ts\n#EXT-X-ENDLIST\n"],
)
@pytest.mark.parametrize("position", [60.0, 29.0])
async def test_a_stopped_session_that_lacks_the_position_plays_on_from_it(
    env: _Env,
    vod_dir: pathlib.Path,
    playlist: str | None,
    seek_offset: float,
    position: float,
):
    if playlist is None:
        (vod_dir / "stream.m3u8").unlink()
    else:
        (vod_dir / "stream.m3u8").write_text(playlist)
    env.sessions["v"].update(seek_offset=seek_offset)
    env.urls["http://movie"] = "v"
    result = await transcode._reuse_vod_session("v", "http://movie", position)
    assert result is not None
    assert result["seek_offset"] == position
    (command,) = env.launcher.commands
    assert _option(command, "-ss") == str(position)
    assert env.urls == {"http://movie": "v"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("playlist", "seek_offset", "position", "cached"),
    [
        # It holds [30, 36): the six seconds its two segments list.
        ("#EXTINF:3.0,\nseg000.ts\n#EXTINF:3.0,\nseg001.ts\n", 30, 35.9, True),
        ("#EXTINF:3.0,\nseg000.ts\n#EXTINF:3.0,\nseg001.ts\n", 30, 36.0, False),
        ("#EXTINF:3.0,\nseg000.ts\n#EXTINF:3.0,\nseg001.ts\n", 30, 29.9, False),
        # One that lists nothing holds nothing.
        ("", 0, 0.0, False),
        # A session from before a seek offset was recorded starts at the beginning.
        ("#EXTINF:3.0,\nseg000.ts\n", None, 0.0, True),
    ],
)
async def test_a_finished_session_serves_what_it_holds(
    env: _Env,
    vod_dir: pathlib.Path,
    playlist: str,
    seek_offset: float | None,
    position: float,
    cached: bool,
):
    (vod_dir / "stream.m3u8").write_text(playlist)
    env.sessions["v"]["finished"] = True
    if seek_offset is None:
        del env.sessions["v"]["seek_offset"]
    else:
        env.sessions["v"]["seek_offset"] = seek_offset
    assert await transcode._reuse_vod_session("v", "http://movie", position) is not None
    assert (env.launcher.commands == []) is cached


@pytest.mark.asyncio
@pytest.mark.parametrize(("captioned", "seek_offset"), [(True, 30), (False, 0.5)])
async def test_existing_vod_with_seek_offset_returns_cache(
    env: _Env,
    vod_dir: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    captioned: bool,
    seek_offset: float,
):
    """A cached session links its caption master only when it has subtitle tracks."""
    (vod_dir / "captions.m3u8").write_text("#EXTM3U\n")
    subs: list[transcode.StoredSubtitle | int] = [
        {"index": 2, "lang": "eng", "name": "English"},
    ]
    env.sessions["v"].update(
        finished=True,
        seek_offset=seek_offset,
        last_access=0,
        subtitles=subs if captioned else [],
    )
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode._reuse_vod_session("v", "http://movie", seek_offset)
    assert f"Returning cached session v (seek_offset={seek_offset:.1f})" in caplog.messages
    expected: transcode.TranscodeResponse = {
        "session_id": "v",
        "playlist": "/transcode/v/stream.m3u8",
        "subtitles": [],
        "duration": 100,
        "seek_offset": seek_offset,
        "transcoded_duration": 6.0,
        "seekable": True,
    }
    if captioned:
        expected["subtitles"] = [
            {"url": "/subs/v/sub0.vtt", "lang": "eng", "label": "English", "default": True},
        ]
        expected["caption_playlist"] = "/transcode/v/captions.m3u8"
    assert result == expected
    assert env.sessions["v"].get("last_access") == _NOW
    assert env.clock.sleeps == []
    assert env.launcher.commands == []


@pytest.mark.asyncio
async def test_a_stopped_session_plays_on_from_the_asked_position(
    env: _Env,
    vod_dir: pathlib.Path,
):
    """As a seek does: its new segments are numbered after the old ones, which go."""
    result = await transcode._reuse_vod_session("v", "http://movie", 6.0)
    assert result is not None
    assert result["seek_offset"] == 6.0
    (command,) = env.launcher.commands
    i = command.index("-i")
    assert command[i - 2 : i + 2] == ["-ss", "6.0", "-i", "http://movie"]
    assert "append_list" not in _option(command, "-hls_flags")
    # Before the playlist: ffmpeg ignores options after its last output.
    assert command[-3:-1] == ["-start_number", "2"] and command[-1].endswith("stream.m3u8")
    assert env.sessions["v"]["process"] is env.launcher.processes[0]
    assert not (vod_dir / "seg000.ts").exists()


@pytest.mark.asyncio
async def test_a_stopped_session_holding_the_position_plays_its_cache_and_continues_it(
    env: _Env,
    vod_dir: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """Its segments play at once while the next ffmpeg seeks to where they end."""
    # A session seeked to 30 s; stopped, ffmpeg ended its playlist as if finished.
    env.sessions["v"]["seek_offset"] = 30.0
    (vod_dir / "stream.m3u8").write_text(
        "#EXTINF:3.0,\nseg000.ts\n#EXTINF:3.0,\nseg001.ts\n#EXT-X-ENDLIST\n",
    )
    # The new ffmpeg has not written yet: the cached segments are what plays.
    env.launcher.on_launch = None
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode._reuse_vod_session("v", "http://movie", 33.0)
    assert result is not None
    assert (result["seek_offset"], result.get("transcoded_duration")) == (30.0, 6.0)
    assert "Resuming session v from 36.0s" in caplog.messages
    (command,) = env.launcher.commands
    i = command.index("-i")
    assert command[i - 2 : i + 2] == ["-ss", "36.0", "-i", "http://movie"]
    # Ffmpeg appends after a discontinuity, numbering on from the cached segments.
    assert _option(command, "-hls_flags") == "independent_segments+append_list+discont_start"
    assert "-start_number" not in command
    assert (vod_dir / "seg001.ts").exists()
    assert "#EXTINF:3.0,\nseg001.ts" in (vod_dir / "stream.m3u8").read_text()
    assert env.sessions["v"].get("seek_offset") == 30.0
    assert env.sessions["v"]["process"] is env.launcher.processes[0]


@pytest.mark.asyncio
async def test_a_stopped_session_with_subtitles_continues_them_in_parts(
    env: _Env,
    vod_dir: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """ffmpeg cannot append to a subtitle file: it writes parts the server joins.

    Their cues are timed from the playlist's start, and their segments numbered on.
    """
    env.sessions["v"]["subtitles"] = [{"index": 2, "lang": "eng", "name": "English"}]
    for name in ("sub0.vtt", "sub0.m3u8", "sub0_000000.vtt", "sub0_000003.vtt"):
        (vod_dir / name).write_text("WEBVTT\n")
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        result = await transcode._reuse_vod_session("v", "http://movie", 3.0)
    assert result is not None
    assert result["seek_offset"] == 0
    assert "Resuming session v from 6.0s" in caplog.messages
    (command,) = env.launcher.commands
    assert _option(command, "-ss") == "6.0"
    assert "append_list" in _option(command, "-hls_flags")
    assert str(vod_dir / "sub0-2.vtt") in command
    assert str(vod_dir / "sub0-2.m3u8") in _options(command, "-segment_list")
    assert _option(command, "-segment_start_number") == "4"
    # Each subtitle output's cues shift to the playlist's time; the video's own offset last.
    assert _options(command, "-output_ts_offset") == ["6.0", "6.0", "-6.0"]
    # The earlier ffmpeg's subtitles stay: players already hold their cues.
    assert (vod_dir / "sub0.vtt").exists()


@pytest.mark.asyncio
async def test_a_resume_encodes_as_the_session_asks(
    env: _Env,
    tasks: BackgroundTasks,
    vod_dir: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """Subtitles too: ffmpeg extracts them again from where it plays."""
    probe.remember_probe("http://movie", _BILINGUAL)
    plan = transcode._VodPlan(
        encoding=transcode._VodEncoding(
            hw="software",
            max_resolution="720p",
            quality="low",
            bars="cut",
        ),
        probes=True,
        deinterlace_fallback=False,
    )
    env.sessions["v"].update(
        username="alice",
        audio_passthrough=True,
        vod_plan=plan,
        subtitles=[{"index": 4, "lang": "eng", "name": "English"}],
    )
    (vod_dir / "sub0.vtt").write_text("WEBVTT\n")
    env.urls["http://movie"] = "v"
    cache.save_user_settings("alice", {**cache.load_user_settings("alice"), "audio_lang": "en"})
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        assert await transcode._reuse_vod_session("v", "http://movie", 6.0)
    (command,) = env.launcher.commands
    assert _encodes_as_asked(command, crf="32", height="720")
    assert "0:4" in _maps(command)
    # Ffmpeg, run without -y, would refuse to overwrite it.
    assert not (vod_dir / "sub0.vtt").exists()
    assert "Resuming session v from 6.0s" in caplog.messages
    assert f"Resume ffmpeg for v from 6.0s: {' '.join(command)}" in caplog.messages
    # Its monitor drops the session when the resumed ffmpeg fails at once.
    [process] = env.launcher.processes
    process.kill()
    await _tasks(tasks, "_monitor_vod_ffmpeg")[0].run()
    assert "v" not in env.sessions
    assert "http://movie" not in env.urls


# A home-network HLS movie: its master names the variant ffmpeg reads.
_HOME_MOVIE = "http://192.168.1.50/movie/1.m3u8"
_HOME_VARIANT = "http://192.168.1.50/movie/1_hd.m3u8"


def _home_movie(env: _Env) -> None:
    _save_sources({"id": "h", "name": "Home", "type": "m3u", "url": "http://192.168.1.50/l.m3u"})
    env.web.routes[_HOME_MOVIE] = lambda: FakeResponse(
        b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=9\n1_hd.m3u8\n",
    )


def _read_home(env: _Env) -> bool:
    """Whether every fetch, probe and encoder reached the home movie by the home rule."""
    home = proxy.egress().url(lan=True)
    fetched = [fetch for fetch in env.web.fetches if fetch.url == _HOME_MOVIE]
    return (
        bool(fetched and env.run.calls and env.launcher.commands)
        and all(
            vet(ipaddress.ip_address("192.168.1.50"))
            for fetch in fetched
            for vet in testing.address_vets(fetch)
        )
        and all(
            command[-1] == _HOME_VARIANT and _option(command, "-http_proxy") == home
            for command in env.run.calls
        )
        and all(
            _option(command, "-i") == _HOME_VARIANT and _option(command, "-http_proxy") == home
            for command in env.launcher.commands
        )
    )


@pytest.mark.asyncio
async def test_a_vod_start_reads_its_source_by_that_source_s_rule(
    env: _Env,
    tasks: BackgroundTasks,
):
    del tasks
    _home_movie(env)
    env.run.program("ffprobe", Program(stdout=_DOLBY_PROBE))
    await transcode.start_transcode(_HOME_MOVIE, "movie", source_id="h")
    assert _read_home(env)


@pytest.mark.asyncio
async def test_a_seek_reads_its_source_by_that_source_s_rule(env: _Env, seek_dir: pathlib.Path):
    _home_movie(env)
    env.sessions["v"].update(url=_HOME_MOVIE, source_id="h", vod_plan=replace(_PLAN, probes=True))
    (seek_dir / "session.json").write_text(json.dumps({"seek_offset": 0}))
    await transcode.seek_transcode("v", 9.0)
    assert _read_home(env)


@pytest.mark.asyncio
async def test_a_resume_reads_its_source_by_that_source_s_rule(env: _Env, vod_dir: pathlib.Path):
    del vod_dir
    _home_movie(env)
    env.sessions["v"].update(url=_HOME_MOVIE, source_id="h", vod_plan=replace(_PLAN, probes=True))
    await transcode._reuse_vod_session("v", _HOME_MOVIE, 0.0)
    assert _read_home(env)


def test_a_vod_session_is_read_as_a_copy_just_accessed(env: _Env, tmp_path: pathlib.Path):
    env.sessions["v"] = transcode.TranscodeSession(
        dir=str(tmp_path),
        process=None,
        url="http://movie",
        is_vod=True,
        vod_plan=_PLAN,
        started=_NOW,
        last_access=0,
    )
    env.sessions["live"] = _live(tmp_path)
    copy = transcode._vod_session("v")
    assert copy == env.sessions["v"]
    assert copy is not env.sessions["v"]
    assert env.sessions["v"].get("last_access") == _NOW
    assert transcode._vod_session("live") is None
    assert transcode._vod_session("missing") is None


@pytest.mark.asyncio
async def test_a_resume_that_fails_hands_over_to_a_fresh_start(
    env: _Env,
    monkeypatch: pytest.MonkeyPatch,
    vod_dir: pathlib.Path,
):
    del vod_dir
    launcher = _relaunch(monkeypatch, [FakeProcess(exited=True, exit_code=1)])
    launcher.on_launch = None
    assert await transcode._reuse_vod_session("v", "http://movie", 0.0) is None
    assert "v" not in env.sessions


@pytest.mark.asyncio
async def test_existing_vod_resume_session_vanishes(env: _Env, vod_dir: pathlib.Path):
    del vod_dir
    env.launcher.on_launch = lambda command: env.sessions.pop("v")
    assert (
        await transcode._reuse_vod_session(
            "v",
            "http://movie",
            0.0,
        )
        is None
    )
    assert env.launcher.processes[0].returncode == -15


# =============================================================================
# _do_start_transcode
# =============================================================================


@pytest.fixture
def do_env(env: _Env, tasks: BackgroundTasks) -> None:
    del tasks
    cache.save_server_settings(
        {**cache.load_server_settings(), "max_resolution": "4k", "probe_movies": True},
    )
    env.run.program("ffprobe", Program(stdout=_MOVIE_PROBE))


@pytest.mark.asyncio
@pytest.mark.usefixtures("do_env")
async def test_do_start_vod_with_seek_offset_persists_probe(env: _Env):
    result = await transcode._do_start_transcode(
        "http://movie",
        "movie",
        "s:1",
        2,
        42.0,
        username="alice",
        source_id="src",
    )
    (command,) = env.launcher.commands
    i = command.index("-i")
    assert command[i - 2 : i + 2] == ["-ss", "42.0", "-i", "http://movie"]
    assert "min(ih\\,2160)" in _option(command, "-vf")
    assert "yadif" in _option(command, "-vf")
    assert _option(command, "-crf") == "20"
    session = env.sessions[result["session_id"]]
    assert env.urls == {"http://movie": result["session_id"]}
    assert (session.get("username"), session.get("source_id")) == ("alice", "src")
    assert (session.get("series_id"), session.get("episode_id")) == ("s:1", 2)
    assert (session.get("duration"), session.get("seek_offset")) == (120, 42.0)
    info = json.loads((pathlib.Path(session["dir"]) / "session.json").read_text())
    assert info == {
        "session_id": result["session_id"],
        "url": "http://movie",
        "is_vod": True,
        "started": _NOW,
        "subtitles": [{"index": 2, "lang": "eng", "name": "English"}],
        "duration": 120,
        "seek_offset": 42.0,
        "series_id": "s:1",
        "episode_id": 2,
        "username": "alice",
        "source_id": "src",
        "audio_passthrough": False,
        "audio_lang": "",
        "plan": {
            "hw": "software",
            "max_resolution": "4k",
            "quality": "high",
            "bars": "cut",
            "probes": True,
            "deinterlace_fallback": True,
        },
        "probe": {
            "time": _NOW,
            "video_codec": "h264",
            "audio_codec": "aac",
            "pix_fmt": "yuv420p",
            "audio_channels": 2,
            "audio_sample_rate": 48_000,
            "audio_profile": "",
            "audio_index": None,
            "subtitle_codecs": ["subrip"],
            "duration": 120,
            "width": 0,
            "height": 1080,
            "video_bitrate": 8_000_000,
            "interlaced": True,
            "is_10bit": False,
            "is_hdr": False,
            "is_hls": False,
            "display_aspect": 0.0,
            "shapes": [],
            "subtitles": [{"index": 2, "lang": "eng", "name": "English"}],
            "audio_tracks": [
                {
                    "index": 1,
                    "lang": "und",
                    "codec": "aac",
                    "channels": 2,
                    "sample_rate": 48_000,
                    "profile": "",
                    "default": False,
                },
            ],
        },
    }
    assert result.get("caption_playlist", "").endswith("/captions.m3u8")
    assert session.get("caption_timestamp_origin") == 10.0


@pytest.mark.asyncio
@pytest.mark.usefixtures("do_env")
async def test_do_start_plays_the_users_audio_language(env: _Env):
    report = json.loads(_MOVIE_PROBE)
    report["streams"].append(
        {
            "index": 3,
            "codec_type": "audio",
            "codec_name": "ac3",
            "channels": 6,
            "sample_rate": "48000",
            "tags": {"language": "fre"},
        },
    )
    env.run.program("ffprobe", Program(stdout=json.dumps(report)))
    cache.save_user_settings("alice", {**cache.load_user_settings("alice"), "audio_lang": "fr"})
    result = await transcode._do_start_transcode(
        "http://movie",
        "movie",
        None,
        None,
        0,
        username="alice",
    )
    session = env.sessions[result["session_id"]]
    info = json.loads((pathlib.Path(session["dir"]) / "session.json").read_text())
    assert (info["probe"]["audio_codec"], info["probe"]["audio_channels"]) == ("ac3", 6)


@pytest.mark.asyncio
@pytest.mark.usefixtures("do_env")
async def test_do_start_launch_failure_removes_output(env: _Env, monkeypatch: pytest.MonkeyPatch):
    _relaunch(monkeypatch, [], error=FileNotFoundError("ffmpeg"))
    with pytest.raises(HTTPException) as error:
        await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    assert (error.value.status_code, error.value.detail) == (500, "Could not start the transcoder")
    assert not list(env.root.iterdir())
    assert not env.sessions


@pytest.mark.asyncio
@pytest.mark.usefixtures("do_env")
async def test_do_start_cancelled_mid_launch_removes_output(env: _Env):
    gate = asyncio.Event()

    async def blocked(command: list[str]) -> None:
        del command
        await gate.wait()

    env.launcher.on_launch = blocked
    task = asyncio.create_task(
        transcode._do_start_transcode("http://movie", "movie", None, None, 0),
    )
    while not env.root.exists() or not list(env.root.iterdir()):
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not list(env.root.iterdir())
    assert not env.sessions
    assert env.launcher.processes[0].returncode == -15


@pytest.mark.asyncio
@pytest.mark.usefixtures("do_env")
async def test_do_start_reports_failed_startup(
    env: _Env,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    launcher = _relaunch(monkeypatch, [FakeProcess(exit_code=1)])
    launcher.on_launch = None
    with (
        caplog.at_level(logging.ERROR, logger="netv.ffmpeg.transcode"),
        pytest.raises(HTTPException) as error,
    ):
        await transcode._do_start_transcode("http://movie", "movie", None, None, 42.0)
    assert error.value.status_code == 500
    assert "failed (exit 1): unknown" in caplog.text
    # A resumed start waits out the longer seek deadline, then up to 1 s for stderr
    # to close: its reader is held here, so it never does.
    assert sum(env.clock.sleeps) == pytest.approx(41.0, abs=0.05)
    assert not env.sessions
    assert not list(env.root.iterdir())


@pytest.mark.asyncio
async def test_do_start_that_cannot_write_its_files_leaves_none(
    env: _Env,
    tasks: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    del tasks

    def full(*args: object) -> None:
        raise OSError(28, "No space left on device", args)

    monkeypatch.setattr(transcode, "_write_caption_master", full)
    with pytest.raises(HTTPException) as error:
        await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    assert (error.value.status_code, error.value.detail) == (500, "Could not start the transcoder")
    assert env.launcher.commands == []
    assert not env.sessions
    assert not list(env.root.iterdir())


def test_only_a_vod_session_has_a_plan(env: _Env, tmp_path: pathlib.Path):
    del env
    with pytest.raises(KeyError, match="vod_plan"):
        transcode._vod_plan(_live(tmp_path))


# =============================================================================
# Fast-start recovery helpers
# =============================================================================


def test_playlist_marker_and_segments(tmp_path: pathlib.Path):
    path = tmp_path / "low.m3u8"
    assert transcode._playlist_marker(path) is None
    assert transcode._listed_segments(path) == []
    path.write_text("#EXTM3U\n\nlow_1.ts\n../escape.ts\n#EXTINF:2,\nlow_2.ts\n")
    stat = path.stat()
    assert transcode._playlist_marker(path) == (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    assert transcode._listed_segments(path) == ["low_1.ts", "low_2.ts"]


def test_prepare_encoder_restart():
    command = ["ffmpeg", "-i", "x", "out.m3u8"]
    assert transcode._prepare_encoder_restart(command, {"a.ts"}) is command
    numbered = ["ffmpeg", "-hls_start_number_source", "x", "out.m3u8"]
    assert transcode._prepare_encoder_restart(numbered, set()) is numbered
    assert transcode._prepare_encoder_restart(command, set()) == [
        "ffmpeg",
        "-i",
        "x",
        "-hls_start_number_source",
        "epoch_us",
        "out.m3u8",
    ]
    assert command == ["ffmpeg", "-i", "x", "out.m3u8"]


@pytest.mark.asyncio
async def test_wait_for_fresh_fast_playlist(env: _Env, tmp_path: pathlib.Path):
    path = tmp_path / "low.m3u8"
    _media_playlist(path, ["low_1.ts", "low_2.ts"])
    marker = transcode._playlist_marker(path)
    directory = str(tmp_path)
    running = FakeProcess(exit_code=None)
    wait = transcode._wait_for_fresh_fast_playlist
    assert not await wait(directory, "low.m3u8", FakeProcess(exited=True), None)
    assert env.clock.sleeps == []
    # The playlist has not changed since the old worker published it.
    assert not await wait(directory, "low.m3u8", running, marker, timeout_sec=2)
    assert set(env.clock.sleeps) == {0.05}
    assert 2 <= sum(env.clock.sleeps) < 2.1
    assert not await wait(directory, "low.m3u8", running, None, minimum_segments=3, timeout_sec=1)
    # Only segments the old worker did not publish count.
    assert not await wait(
        directory,
        "low.m3u8",
        running,
        None,
        previous_segments={"low_1.ts"},
        timeout_sec=1,
    )
    env.clock.sleeps.clear()
    assert await wait(directory, "low.m3u8", running, None, previous_segments={"old.ts"})
    assert await wait(directory, "low.m3u8", running, None, is_disconnected=_connected)
    assert env.clock.sleeps == []
    with pytest.raises(HTTPException) as error:
        await wait(directory, "low.m3u8", running, None, is_disconnected=_disconnected)
    assert error.value.status_code == 499


@pytest.mark.asyncio
async def test_fresh_playlist_waits_for_two_new_segments(tmp_path: pathlib.Path):
    playlist(tmp_path, "low")
    path = tmp_path / "low.m3u8"
    marker = transcode._playlist_marker(path)
    previous_segments = set(transcode._listed_segments(path))

    def publish_segment(number: int) -> None:
        filename = f"low_{number}.ts"
        (tmp_path / filename).write_bytes(video_packet(20 + number * 2) * 10)
        with path.open("a") as playlist_file:
            playlist_file.write(f"#EXTINF:2,\n{filename}\n")

    waiter = asyncio.create_task(
        transcode._wait_for_fresh_fast_playlist(
            str(tmp_path),
            "low.m3u8",
            FakeProcess(exit_code=None),
            marker,
            previous_segments=previous_segments,
        ),
    )
    publish_segment(3)
    await _yield_to_startups()
    assert not waiter.done(), "One new segment must not satisfy the restart"
    publish_segment(4)
    assert await waiter


@pytest.mark.asyncio
async def test_worker_sample_starts_at_the_first_keyframe(upstreams: FakeUpstreams):
    """Bytes before the first keyframe cannot decode; the probe and worker never see them."""
    stream = _plan(_TUNER).relay()
    await stream.start()
    await until(lambda: upstreams.opened)
    sample = asyncio.create_task(transcode._wait_for_keyframe(stream))
    upstreams.opened[0].feed(pat_packet() + pmt_packet() + video_packet(9) * 5)
    await until(lambda: stream.stats.bytes_received)
    await _yield_to_startups()
    assert not sample.done()
    upstreams.opened[0].feed(ts_source())
    assert await sample == ts_source()
    await stream.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", [False, True])
async def test_a_source_without_keyframe_marks_is_used_whole(
    upstreams: FakeUpstreams,
    ends: bool,
):
    """Without random-access marks, the sample is everything: at the cap, or when upstream ends."""
    unmarked = video_packet(10) * 10
    stream = _plan(_TUNER).relay()
    await stream.start()
    await until(lambda: upstreams.opened)
    sample = asyncio.create_task(
        transcode._wait_for_keyframe(stream, max_bytes=len(unmarked) * (2 if ends else 1)),
    )
    upstreams.opened[0].feed(unmarked)
    if ends:
        upstreams.opened[0].end()
    assert await sample == unmarked
    await stream.close()


@pytest.mark.asyncio
async def test_terminate_process_simple_paths():
    dead = FakeProcess(exited=True)
    await transcode._terminate_process(dead)
    assert (dead.returncode, dead.signals) == (0, [])
    await transcode._terminate_process(None)
    vanished = FakeProcess(exit_code=None, reaped=True)
    await transcode._terminate_process(vanished)
    assert vanished.returncode is None
    graceful = FakeProcess(exit_code=None)
    await transcode._terminate_process(graceful)
    assert (graceful.returncode, graceful.signals) == (-15, ["TERM"])


@pytest.mark.asyncio
async def test_terminate_process_escalates_after_timeout(env: _Env):
    process = FakeProcess(exit_code=None, ignores_terminate=True)
    await transcode._terminate_process(process)
    assert (process.returncode, process.signals) == (-9, ["TERM", "KILL"])
    assert env.clock.sleeps == [5]


@pytest.mark.asyncio
async def test_terminate_process_escalates_when_cancelled():
    process = FakeProcess(exit_code=None, ignores_terminate=True)
    task = asyncio.create_task(transcode._terminate_process(process))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (process.returncode, process.signals) == (-9, ["TERM", "KILL"])


@pytest.mark.asyncio
async def test_launch_ffmpeg_terminates_a_process_launched_after_cancellation(env: _Env):
    gate = asyncio.Event()

    async def blocked(command: list[str]) -> None:
        del command
        await gate.wait()

    env.launcher.on_launch = blocked
    task = asyncio.create_task(transcode._launch_ffmpeg(["ffmpeg"]))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    (late,) = env.launcher.processes
    assert late.returncode == -15


@pytest.mark.asyncio
async def test_a_bar_detector_s_exit_is_logged(
    env: _Env,
    tasks: BackgroundTasks,
    caplog: pytest.LogCaptureFixture,
    tmp_path: pathlib.Path,
):
    """The session plays on without it, so only the log shows cropping stopped.

    Its log shares stdout with its detections; the lines that are neither explain it.
    """
    session = _fast_health_session(tmp_path, bandwidth_saver=False)
    session["crop_tracker"] = tracker = CropTracker(width=1920, height=1080)
    # Eleven lines of its own, one not UTF-8: the warning keeps the last ten, readably.
    # Its filters' lines are detections, not its log, wherever they fall.
    said = [
        *[f"line {i}\n".encode() for i in range(8)],
        b"pipe:0: bad \xff byte\n",
        b"pipe:0: End of file\n",
        b"Conversion failed!\n",
        b"[Parsed_showinfo_0 @ 0x1] n:0 sar:1/1 s:1920x1080\n",
    ]
    detector = _proc(FakeProcess(exit_code=0, stdout=said + _detector_output(_FULL_PIXELS)))
    session["detector"] = detector
    env.sessions["live"] = session
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode._follow_detections("live", session, detector, tracker)
        # A replaced detector exits quietly.
        replaced = _proc(FakeProcess(exit_code=0))
        await transcode._follow_detections("live", session, replaced, tracker)
        for task in _tasks(tasks, "_report_detector_exit"):
            await task.run()
    kept = [f"line {i}" for i in range(1, 8)]
    assert caplog.messages == [
        "Bar detector exited for live (code 0): "
        + " | ".join(
            [*kept, "pipe:0: bad \ufffd byte", "pipe:0: End of file", "Conversion failed!"],
        ),
    ]


@pytest.mark.asyncio
async def test_monitor_process(
    env: _Env,
    caplog: pytest.LogCaptureFixture,
    tmp_path: pathlib.Path,
):
    # Eleven lines, one not UTF-8: the warning keeps the last ten, readably.
    stderr = [f"line {i}\n".encode() for i in range(9)] + [b"bad \xff byte\n", b"failed\n"]
    process = FakeProcess(stderr=stderr, exit_code=1)
    quiet = FakeProcess(exit_code=3)
    for sid, worker in (("f", process), ("g", quiet)):
        env.sessions[sid] = transcode.TranscodeSession(
            process=worker,
            dir=str(tmp_path),
            started=_NOW,
            url="http://stream.test/live",
        )
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode._monitor_process(_proc(process), "encoder", "f")
        await transcode._monitor_process(_proc(quiet), "remux", "g")
        # A replaced worker, or one whose session ended, exits quietly.
        await transcode._monitor_process(_proc(FakeProcess(exit_code=1)), "encoder", "f")
        await transcode._monitor_process(_proc(FakeProcess(exit_code=1)), "encoder", "x")
    warnings = [r.getMessage() for r in caplog.records]
    assert warnings == [
        "Encoder exited for f (code 1): "
        + " | ".join([f"line {i}" for i in range(1, 9)] + ["bad \ufffd byte", "failed"]),
        "Remux exited for g (code 3): no stderr",
    ]
    process.stderr = None
    with pytest.raises(ValueError, match=r"^Expected process\.stderr is not None\.$"):
        await transcode._monitor_process(_proc(process), "encoder", "f")


def test_log_watchdog_delay_rate_limited(caplog: pytest.LogCaptureFixture, tmp_path: pathlib.Path):
    session = _live(tmp_path)
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        transcode._log_watchdog_delay("f", session, "pipeline", 100)
        transcode._log_watchdog_delay("f", session, "pipeline", 129.9)
        transcode._log_watchdog_delay("f", session, "pipeline", 130)
    assert [r.getMessage() for r in caplog.records] == [
        "Live watchdog f is delaying pipeline recovery because its restart budget is cooling down",
    ] * 2
    assert session.get("pipeline_restart_log_at") == 130


@pytest.mark.asyncio
async def test_restart_clock_dates_old_segments_then_follows_the_new_relay(
    env: _Env,
    tmp_path: pathlib.Path,
):
    (tmp_path / "low_1.ts").write_bytes(video_packet(5002) * 10)
    session = _fast_session(tmp_path)
    session.update(origin_pts=5000.0, origin_time=100.0)
    env.sessions["f"] = session
    # Before the first worker publishes, there is nothing to date.
    await transcode._restart_session_clock("f", session, 1.5, 200.0)
    assert "segment_dates" not in session
    assert (session.get("origin_pts"), session.get("origin_time")) == (1.5, 200.0)
    (tmp_path / "low.m3u8").write_text("#EXTINF:2,\nlow_1.ts\n")
    session.update(origin_pts=5000.0, origin_time=100.0)
    await transcode._restart_session_clock("f", session, None, 300.0)
    assert session.get("segment_dates") == {"low_1.ts": 102.0}
    assert (session.get("origin_pts"), session.get("origin_time")) == (None, 300.0)
    env.sessions.clear()
    with pytest.raises(KeyError):
        await transcode._restart_session_clock("f", session, 7.0, 400.0)
    assert (session.get("origin_pts"), session.get("origin_time")) == (None, 300.0)


def test_dated_fast_playlist_needs_a_known_clock(env: _Env, tmp_path: pathlib.Path):
    assert transcode.dated_fast_playlist("missing", "#EXTM3U\n") == "#EXTM3U\n"
    env.sessions["f"] = _fast_session(tmp_path)
    assert transcode.dated_fast_playlist("f", "#EXTM3U\n") == "#EXTM3U\n"
    env.sessions["f"]["origin_pts"] = None
    assert transcode.dated_fast_playlist("f", "#EXTM3U\n") == "#EXTM3U\n"
    env.sessions["f"]["origin_pts"] = 1.0
    with pytest.raises(KeyError, match="origin_time"):
        transcode.dated_fast_playlist("f", "#EXTM3U\n")


def _published_low(directory: pathlib.Path) -> None:
    """The old worker's rendition: one segment, dated by the old clock at 102."""
    (directory / "low_1.ts").write_bytes(video_packet(5002) * 10)
    (directory / "low.m3u8").write_text("#EXTINF:2,\nlow_1.ts\n")


@pytest.mark.asyncio
async def test_a_restart_after_a_cut_continues_the_cut_s_playlist(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    """The worker it replaces wrote low1.m3u8, which clients are served."""
    del tasks
    env.run.program("ffprobe", Program(stdout=probed_video_json()))
    (tmp_path / "low1_1.ts").write_bytes(video_packet(5002) * 10)
    (tmp_path / "low1.m3u8").write_text("#EXTINF:2,\nlow1_1.ts\n")
    session = _fast_session(tmp_path, FakeProcess(exit_code=None))
    session["output"] = "low1"
    env.sessions["f"] = session
    await _receiving(session)
    await transcode._restart_fast_pipeline("f", session, "low output")
    (launch,) = env.launcher.launches
    assert launch.command[-1] == str(tmp_path / "low1.m3u8")
    assert "append_list" in _option(launch.command, "-hls_flags")


@pytest.mark.asyncio
async def test_restart_pipeline_skips_replaced_session(env: _Env, tmp_path: pathlib.Path):
    session = _fast_session(tmp_path)
    await transcode._restart_fast_pipeline("f", session, "input")
    assert "watchdog_recovering" not in session
    assert env.launcher.commands == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage,generation",
    [("input", 0), ("input", 7), ("low output", 0)],
)
async def test_restart_pipeline_success(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    stage: str,
    generation: int,
):
    """A stalled input reconnects the relay and restarts the clock; a stalled worker only restarts."""
    env.run.program("ffprobe", Program(stdout=probed_video_json()))
    _published_low(tmp_path)
    old = FakeProcess(exit_code=None)
    recovery, permitted = LiveRecoveryPolicy(failures={"input": _NOW - 5}).permit_restart(
        "pipeline",
        _NOW,
    )
    assert permitted
    session = _fast_session(tmp_path, old, live_recovery=recovery)
    session.update(playlist_generation=generation, origin_pts=5000.0, origin_time=100.0)
    env.sessions["f"] = session
    first = session["relay"]
    await _receiving(session)
    session["subscription"] = first.subscribe(old.stdin)
    env.clock.now = _NOW + 30
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode._restart_fast_pipeline("f", session, stage)
    (launch,) = env.launcher.launches
    # The replacement appends to the rendition after a discontinuity.
    assert "append_list" in _option(launch.command, "-hls_flags")
    assert "-hls_start_number_source" not in launch.command
    await launch.process.stdin.wait_for(len(ts_source()))
    assert bytes(launch.process.stdin.written) == ts_source()
    assert old.signals == ["TERM"]
    assert old.stdin.closed
    assert session["process"] is launch.process
    assert session.get("playlist_generation") == generation + 1
    assert dict(session["live_recovery"].failures) == {}
    assert session["live_recovery"].pending == frozenset()
    assert "watchdog_recovering" not in session
    # A reconnected relay ended its old detector's input; it gets a new one.
    assert _coroutine_names(tasks) == ["_monitor_process"] + (
        ["_launch_detector"] if stage == "input" else []
    )
    assert [r.getMessage() for r in caplog.records] == [
        f"Live watchdog f recovered pipeline generation {generation + 1} after {stage} stalled",
    ]
    reconnect = stage == "input"
    assert (session["relay"] is not first, first.finished) == (reconnect, reconnect)
    assert [upstream.closed for upstream in upstreams.opened] == (
        [True, False] if reconnect else [False]
    )
    # A new connection may bring a new source clock; listed segments keep their dates.
    assert (session.get("origin_pts"), session.get("origin_time")) == (
        (10, _NOW + 30) if reconnect else (5000.0, 100.0)
    )
    assert session.get("segment_dates") == ({"low_1.ts": 102.0} if reconnect else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [True, False])
async def test_restart_pipeline_failure_discards_the_replacement(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    silent: bool,
):
    """A replacement that never publishes, or never launches, leaves the stall for the next try."""
    del tasks
    _published_low(tmp_path)
    recovery, _ = LiveRecoveryPolicy(failures={"low": _NOW - 5}).permit_restart("pipeline", _NOW)
    session = _fast_session(tmp_path, FakeProcess(exit_code=None), live_recovery=recovery)
    session["playlist_generation"] = 5
    env.sessions["f"] = session
    await _receiving(session)
    env.launcher.on_launch = None
    env.launcher.error = None if silent else OSError("no ffmpeg")
    with caplog.at_level(logging.ERROR, logger="netv.ffmpeg.transcode"):
        await transcode._restart_fast_pipeline("f", session, "low output")
    assert "failed to recover the pipeline after low output stalled" in caplog.text
    assert isinstance(session["process"], transcode._DeadProcess)
    assert [p.signals for p in env.launcher.processes] == ([["TERM"]] if silent else [])
    assert session.get("playlist_generation") == 5
    # The stall stays on record and the budget frees for the next attempt.
    assert dict(session["live_recovery"].failures) == {"low": _NOW - 5}
    assert session["live_recovery"].pending == frozenset()
    assert "watchdog_recovering" not in session


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["input", "low output"])
async def test_restart_pipeline_stops_when_the_session_ends(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    stage: str,
):
    del tasks
    _published_low(tmp_path)
    session = _fast_session(tmp_path, FakeProcess(exit_code=None))
    env.sessions["f"] = session
    await _receiving(session)

    async def stop_during_launch(command: list[str]) -> None:
        del command
        await transcode.stop_session("f", force=True)

    env.launcher.on_launch = stop_during_launch
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await transcode._restart_fast_pipeline("f", session, stage)
    (replacement,) = env.launcher.processes
    assert replacement.signals == ["TERM"]
    assert "Live watchdog f stopped recovering: the session ended" in caplog.messages
    assert all(upstream.closed for upstream in upstreams.opened)
    assert not env.sessions
    # The ended session's state is left as the stop found it.
    assert session.get("playlist_generation") == 0
    assert session.get("watchdog_recovering") == stage


# =============================================================================
# Watchdog
# =============================================================================


def _aged_playlist(directory: pathlib.Path, name: str, *, segments: int, mtime: float) -> None:
    lines = ["#EXTM3U"]
    for i in range(segments):
        (directory / f"{name}_{i}.ts").write_bytes(video_packet(10 + 2 * i) * 10)
        lines += ["#EXTINF:2,", f"{name}_{i}.ts"]
    path = directory / f"{name}.m3u8"
    path.write_text("\n".join(lines) + "\n")
    os.utime(path, (mtime, mtime))


def _process(alive: bool | None) -> FakeProcess | None:
    if alive is None:
        return None
    return FakeProcess(exit_code=None) if alive else FakeProcess(exited=True)


async def _relay_last_heard(
    session: transcode.FastLiveSession,
    clock: FakeClock,
    at: float,
) -> None:
    """Start the session's relay with its upstream's first bytes arriving at time ``at``."""
    clock.now = at
    await _receiving(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_after", [None, 47.5])
@pytest.mark.parametrize(
    "input_state,low_alive,input_age,low_age",
    [
        ("receiving", True, 5, 5),
        ("receiving", True, 60, 5),
        ("receiving", True, 5, 60),
        ("receiving", True, 30, 30),
        ("receiving", True, 10.5, 9.5),
        ("receiving", True, 10, 5),
        ("ended", True, 5, 5),
        ("receiving", False, 5, 5),
        ("silent", None, 5, 5),
    ],
)
async def test_watchdog_checks_live_media_and_persists_each_observation(
    env: _Env,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stale_after: float | None,
    input_state: str,
    low_alive: bool | None,
    input_age: float,
    low_age: float,
):
    """The input is ready while the relay hears from upstream; the output needs two segments."""
    now = 123.5
    install_clock(monkeypatch, env.clock, fast_start)
    _aged_playlist(tmp_path, "low", segments=2, mtime=now - low_age)
    session = _fast_session(
        tmp_path,
        _process(low_alive),
        source_url=_TUNER if input_state == "silent" else "http://live",
    )
    if stale_after is not None:
        session["watchdog_stale_after"] = stale_after
    env.sessions["media-check"] = session
    if input_state == "silent":
        await session["relay"].start()
        await until(lambda: upstreams.opened)
    else:
        await _relay_last_heard(session, env.clock, now - input_age)
    if input_state == "ended":
        upstreams.opened[0].end()
        await session["relay"].wait_finished()
    env.clock.now = now

    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode._check_fast_live_session("media-check", session)

    max_age = 10 if stale_after is None else stale_after
    ready = {
        "input": input_state == "receiving" and input_age <= max_age,
        "low": bool(low_alive) and low_age <= max_age,
    }
    recovery = session["live_recovery"]
    assert dict(recovery.failures) == {stage: now for stage, ok in ready.items() if not ok}
    assert dict(recovery.attempts) == {}
    assert recovery.pending == frozenset()
    assert env.launcher.launches == []
    assert env.sessions == {"media-check": session}
    assert not caplog.records


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_stalled,low_stalled,attempts,pending,action",
    [
        (True, False, (), False, "restart"),
        (False, True, (), False, "restart"),
        (True, True, (), False, "restart"),
        (True, False, (281.5, 291.5, 306.5), True, "pending"),
        (False, True, (281.5, 291.5, 306.5), False, "stop"),
        (True, False, (281.5, 291.5, 306.5), False, "stop"),
        (False, True, (320.5,), False, "delay"),
    ],
)
async def test_watchdog_dispatches_recovery_with_updated_policy(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    input_stalled: bool,
    low_stalled: bool,
    attempts: tuple[float, ...],
    pending: bool,
    action: str,
):
    del tasks
    now = 321.5
    # The replacement worker dies at once, so a permitted restart fails fast.
    launcher = _relaunch(monkeypatch, [FakeProcess(exited=True, exit_code=1)])
    stalled = {"input": input_stalled, "low": low_stalled}
    session = _fast_session(
        tmp_path,
        live_recovery=LiveRecoveryPolicy(
            failures={stage: now - 10 for stage, value in stalled.items() if value},
            attempts={"pipeline": attempts} if attempts else {},
            pending=frozenset({"pipeline"}) if pending else frozenset(),
        ),
    )
    # A just-polled session survives an unforced stop.
    session["last_access"] = now
    env.sessions["dispatch-check"] = session
    env.urls["http://live"] = "dispatch-check"
    # Upstream went quiet 100 s ago and no worker runs: both stages look stalled.
    await _relay_last_heard(session, env.clock, now - 100)
    env.clock.now = now

    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode._check_fast_live_session("dispatch-check", session)

    stage = "input" if input_stalled else "low output"
    recovery = session["live_recovery"]
    assert dict(recovery.failures) == {
        "input": now - 10 if input_stalled else now,
        "low": now - 10 if low_stalled else now,
    }
    warnings = [
        record.getMessage() for record in caplog.records if record.levelno == logging.WARNING
    ]
    messages = [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.levelno >= logging.ERROR
    ]
    if action == "restart":
        (command,) = launcher.commands
        assert _option(command, "-i") == "pipe:0"
        # Only a stalled input reconnects upstream.
        assert len(upstreams.opened) == (2 if input_stalled else 1)
        assert dict(recovery.attempts) == {"pipeline": (now,)}
        assert recovery.pending == frozenset()
        assert messages == [
            (
                logging.ERROR,
                f"Live watchdog dispatch-check failed to recover the pipeline after {stage} "
                "stalled",
            ),
        ]
    else:
        assert launcher.launches == []
        assert dict(recovery.attempts) == {"pipeline": attempts}
    if action == "pending":
        assert recovery.pending == frozenset({"pipeline"})
    if action == "stop":
        # Without a pipeline, polling clients would otherwise keep reusing it.
        assert not env.sessions
        assert transcode._get_existing_session("http://live") is None
        assert not env.urls
        assert upstreams.opened[0].closed
        assert not tmp_path.exists()
        assert messages == [
            (
                logging.ERROR,
                f"Live watchdog dispatch-check stopped the session: {stage} stalled "
                "and its restart budget is spent",
            ),
        ]
    else:
        assert env.sessions == {"dispatch-check": session}
    if action in {"pending", "delay"}:
        assert not messages
    if action == "delay":
        assert warnings == [
            "Live watchdog dispatch-check is delaying pipeline recovery because its "
            "restart budget is cooling down",
        ]
    assert session.get("pipeline_restart_log_at") == (now if action == "delay" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failures,input_ready,stage",
    [
        ({"input": _NOW - 5}, False, "input"),
        ({"input": _NOW - 5, "low": _NOW - 5}, True, "low output"),
    ],
)
async def test_check_restarts_stalled_pipeline(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    failures: dict[str, float],
    input_ready: bool,
    stage: str,
):
    del tasks
    session = _fast_session(tmp_path, live_recovery=LiveRecoveryPolicy(failures=failures))
    env.sessions["f"] = session
    await _relay_last_heard(session, env.clock, _NOW if input_ready else _NOW - 100)
    env.clock.now = _NOW
    env.launcher.on_launch = None
    with caplog.at_level(logging.ERROR, logger="netv.ffmpeg.transcode"):
        await transcode._check_fast_live_session("f", session)
    assert f"failed to recover the pipeline after {stage} stalled" in caplog.text
    (command,) = env.launcher.commands
    assert _option(command, "-i") == "pipe:0"
    # An upstream heard from recently clears its stall record.
    assert ("input" in session["live_recovery"].failures) is not input_ready


@pytest.mark.asyncio
async def test_watchdog_logs_errors_and_propagates_cancel(
    env: _Env,
    tasks: BackgroundTasks,
    caplog: pytest.LogCaptureFixture,
    tmp_path: pathlib.Path,
):
    del tasks
    session = _fast_session(tmp_path, live_recovery=LiveRecoveryPolicy(failures={"low": _NOW - 5}))
    env.sessions["f"] = session
    await _receiving(session)
    launched: list[list[str]] = []
    release = asyncio.Event()

    async def launch(command: list[str]) -> None:
        launched.append(command)
        if len(launched) == 1:
            raise RuntimeError("boom")
        await release.wait()

    env.launcher.on_launch = launch
    with caplog.at_level(logging.ERROR, logger="netv.ffmpeg.transcode"):
        watchdog = asyncio.create_task(
            transcode._watch_fast_live("f", watchdog_interval_sec=6),
        )
        await until(lambda: len(launched) == 2)
        watchdog.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await watchdog
    assert "failed while checking pipeline health" in caplog.text
    (late,) = env.launcher.processes
    assert late.signals == ["TERM"]
    assert session["live_recovery"].pending == frozenset()
    assert "watchdog_recovering" not in session


@pytest.mark.asyncio
async def test_watchdog_skips_idle_session_and_exits_when_removed(
    env: _Env,
    tmp_path: pathlib.Path,
):
    policy = LiveRecoveryPolicy()
    session = _fast_session(tmp_path, live_recovery=policy)
    session["last_access"] = _NOW - 30.5
    env.sessions["f"] = session
    task = asyncio.create_task(transcode._watch_fast_live("f", watchdog_interval_sec=0))
    for _ in range(3):
        await asyncio.sleep(0)
    env.sessions.clear()
    await asyncio.wait_for(task, timeout=1)
    assert session["live_recovery"] is policy
    assert env.launcher.commands == []


@pytest.mark.asyncio
async def test_watchdog_missing_recovery_names_the_required_field(tmp_path: pathlib.Path):
    session = transcode.TranscodeSession(dir=str(tmp_path), process=None, started=0, url="x")
    with pytest.raises(KeyError) as error:
        await transcode._check_fast_live_session("missing-policy", session)
    assert error.value.args == ("live_recovery",)


# =============================================================================
# Live recovery across watchdog checks
# =============================================================================


@dataclass(frozen=True, kw_only=True, slots=True)
class _Recovery:
    session: transcode.FastLiveSession
    launcher: ProcessLauncher
    clock: FakeClock
    upstreams: FakeUpstreams
    low: FakeProcess


@pytest_asyncio.fixture
async def recovery(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> _Recovery:
    """A running fast-start session, its first bytes at time 0; replacements publish on launch."""
    del tasks
    env.run.program("ffprobe", Program(stdout=probed_video_json()))
    install_clock(monkeypatch, env.clock, fast_start)
    playlist(tmp_path, "low")
    low = FakeProcess(exit_code=None)
    session = _fast_session(tmp_path, low)
    session.update(username="viewer", watchdog_stale_after=45)
    env.sessions["recover"] = session
    env.clock.now = 0
    await _receiving(session)
    session["subscription"] = session["relay"].subscribe(low.stdin)
    return _Recovery(
        session=session,
        launcher=env.launcher,
        clock=env.clock,
        upstreams=upstreams,
        low=low,
    )


async def _deliver(recovery: _Recovery, now: float) -> None:
    """Have the session's current upstream deliver a packet at ``now``."""
    recovery.clock.now = now
    stream = recovery.session["relay"]
    received = stream.stats.bytes_received
    recovery.upstreams.opened[-1].feed(video_packet(now))
    await until(lambda: stream.stats.bytes_received > received)


async def _check(recovery: _Recovery, now: float, fresh: dict[str, bool]) -> None:
    """Deliver input or republish low output, fresh or 100 s stale, then check at ``now``."""
    if fresh["input"]:
        await _deliver(recovery, now)
    recovery.clock.now = now
    directory = pathlib.Path(recovery.session["dir"])
    playlist(directory, "low")
    mtime = now if fresh["low"] else now - 100
    os.utime(directory / "low.m3u8", (mtime, mtime))
    await transcode._check_fast_live_session("recover", recovery.session)


@pytest.mark.asyncio
async def test_input_stall_restarts_pipeline_once(
    recovery: _Recovery,
    caplog: pytest.LogCaptureFixture,
):
    fresh = {"input": False, "low": True}
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await _check(recovery, 1000, fresh)
        assert recovery.launcher.launches == []
        await _check(recovery, 1002, fresh)
        assert len(recovery.launcher.launches) == 1
        # The reconnected relay delivers again, so the input is no longer stalled.
        await _check(recovery, 1004, fresh)
    assert len(recovery.launcher.launches) == 1
    assert recovery.low.signals == ["TERM"]
    assert [upstream.closed for upstream in recovery.upstreams.opened] == [True, False]
    assert recovery.session.get("playlist_generation") == 1
    assert [r.getMessage() for r in caplog.records if r.name == "netv.ffmpeg.transcode"] == [
        "Live watchdog recover recovered pipeline generation 1 after input stalled",
    ]


@pytest.mark.asyncio
async def test_short_publication_gap_does_not_restart(recovery: _Recovery):
    await _check(recovery, 1000, {"input": True, "low": False})
    await _check(recovery, 1002, {"input": True, "low": True})
    assert recovery.launcher.launches == []
    assert recovery.session["process"] is recovery.low
    assert dict(recovery.session["live_recovery"].failures) == {}


@pytest.mark.asyncio
async def test_running_pipeline_tolerates_thirty_second_publication_gap(recovery: _Recovery):
    await _deliver(recovery, 70)
    os.utime(pathlib.Path(recovery.session["dir"]) / "low.m3u8", (70, 70))
    recovery.clock.now = 100
    await transcode._check_fast_live_session("recover", recovery.session)
    assert recovery.launcher.launches == []
    assert dict(recovery.session["live_recovery"].failures) == {}


# =============================================================================
# Letterbox
# =============================================================================


_SCOPE_PIXELS = (0, 140, 1920, 800)
_SCOPE_CROP = CropBox(top=round(140 / 1080, 4), height=round(800 / 1080, 4))
_FULL_PIXELS = (0, 0, 1920, 1080)
_PILLAR_PIXELS = (240, 0, 1440, 1080)


def _found(session: transcode.TranscodeSession, *crops: tuple[int, int, int, int]) -> None:
    """Give ``session`` a 1080p tracker that approved each of ``crops`` in turn."""
    tracker = CropTracker(width=1920, height=1080)
    for index, (x, y, w, h) in enumerate(crop for crop in crops for _ in range(3)):
        tracker.feed(Detection(x=x, y=y, w=w, h=h, pts=index))
    session["crop_tracker"] = tracker


def _letterboxed_movie(crop: CropBox | None = SCOPE, *, video_codec: str = "hevc") -> MediaInfo:
    return MediaInfo(
        video_codec=video_codec,
        audio_codec="aac",
        pix_fmt="yuv420p",
        width=1920,
        height=1080,
        shapes=() if crop is None else (crop,),
    )


def _cached_crop(url: str) -> CropBox | None:
    info, _ = probe.probe_media(url, source_id="")
    assert info is not None
    return info.crop


def _software(*, probe_movies: bool = True, bars_vod: cache.BarsMode = "cut") -> None:
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "transcode_hw": "software",
            "max_resolution": "1080p",
            "probe_movies": probe_movies,
            "bars_vod": bars_vod,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bars", "cut", "detects"),
    [("cut", True, True), ("show", False, False)],
)
async def test_a_movie_s_bars_follow_the_setting(
    env: _Env,
    tasks: BackgroundTasks,
    bars: cache.BarsMode,
    cut: bool,
    detects: bool,
):
    _software(bars_vod=bars)
    probe.remember_probe("http://movie", _letterboxed_movie())
    result = await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    session = env.sessions[result["session_id"]]
    assert ("crop" in session) is cut
    (command,) = env.launcher.commands
    assert ("crop=" in _option(command, "-vf")) is cut
    assert ("_launch_detector" in _coroutine_names(tasks)) is detects


@pytest.mark.asyncio
@pytest.mark.parametrize("maximum", ["1080p", "720p"])
async def test_a_copyable_movie_is_re_encoded_to_cut_its_bars(
    env: _Env,
    tasks: BackgroundTasks,
    maximum: cache.MaxResolution,
):
    """A copy would keep them."""
    del tasks
    _software()
    cache.save_server_settings({**cache.load_server_settings(), "max_resolution": maximum})
    probe.remember_probe("http://movie", _letterboxed_movie(video_codec="h264"))
    result = await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    assert env.sessions[result["session_id"]].get("crop") == SCOPE
    (command,) = env.launcher.commands
    assert _options(command, "-c:v") == ["copy", "libx264"]


@pytest.mark.asyncio
async def test_a_copied_movie_follows_its_bars(env: _Env, tasks: BackgroundTasks):
    """Its frames are never decoded by its ffmpeg; its detector reads its source's."""
    _software()
    probe.remember_probe("http://movie", _letterboxed_movie(crop=None, video_codec="h264"))
    await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    (command,) = env.launcher.commands
    assert _options(command, "-c:v") == ["copy", "copy"]
    assert _coroutine_names(tasks).count("_launch_detector") == 1


@pytest.mark.asyncio
async def test_a_movie_shown_whole_seeks_and_resumes_without_looking_for_bars(
    env: _Env,
    tasks: BackgroundTasks,
    seek_dir: pathlib.Path,
    tmp_path: pathlib.Path,
):
    del seek_dir
    shown = replace(_PLAN, encoding=replace(_SOFTWARE, bars="show"))
    env.sessions["v"]["vod_plan"] = shown
    probe.remember_probe("http://movie", _letterboxed_movie(crop=None))
    await transcode.seek_transcode("v", 9.0)
    resumed = tmp_path / "s"
    resumed.mkdir()
    (resumed / "seg000.ts").write_bytes(b"x" * 2000)
    env.sessions["s"] = transcode.TranscodeSession(
        dir=str(resumed),
        process=FakeProcess(exited=True),
        url="http://movie",
        is_vod=True,
        vod_plan=shown,
        started=_NOW,
    )
    assert await transcode._reuse_vod_session("s", "http://movie", 0.0) is not None
    assert len(env.launcher.commands) == 2
    assert "_launch_detector" not in _coroutine_names(tasks)


@pytest.mark.asyncio
async def test_a_channel_shown_whole_runs_no_bar_detector(
    env: _Env,
    fast_env: BackgroundTasks,
):
    cache.save_server_settings({**cache.load_server_settings(), "bars_live": "show"})
    await transcode._start_fast_live("http://live", "alice", "src", True)
    [session] = env.sessions.values()
    assert transcode._is_fast_live(session)
    assert session["plan"].bars == "show"
    assert "_launch_detector" not in _coroutine_names(fast_env)


@pytest.mark.asyncio
async def test_a_movie_with_known_bars_starts_without_them(env: _Env, tasks: BackgroundTasks):
    del tasks
    _software()
    probe.remember_probe("http://movie", _letterboxed_movie())
    result = await transcode._do_start_transcode("http://movie", "movie", None, None, 0)
    session = env.sessions[result["session_id"]]
    assert session.get("crop") == SCOPE
    (command,) = env.launcher.commands
    assert _option(command, "-vf").startswith("fps=source_fps,crop=1920:800:0:140,")
    stored = json.loads((pathlib.Path(session["dir"]) / "session.json").read_text())
    assert stored["crop"] == SCOPE.to_cache()
    assert stored["probe"]["width"] == 1920


@pytest.mark.asyncio
@pytest.mark.parametrize("session_crop", [None, SCOPE])
async def test_a_seek_keeps_the_session_s_crop(
    env: _Env,
    seek_dir: pathlib.Path,
    session_crop: CropBox | None,
):
    del seek_dir
    _software()
    probe.remember_probe("http://movie", _letterboxed_movie(crop=None))
    if session_crop is not None:
        env.sessions["v"]["crop"] = session_crop
    await transcode.seek_transcode("v", 9.0)
    (command,) = env.launcher.commands
    # New segments match the ones the session already encoded.
    assert ("crop=" in _option(command, "-vf")) is (session_crop is not None)


@pytest.mark.asyncio
async def test_a_seek_keeps_the_session_s_one_detector(
    env: _Env,
    tasks: BackgroundTasks,
    seek_dir: pathlib.Path,
):
    """It follows the session's segments, whichever of its ffmpegs writes them."""
    del seek_dir
    _software()
    env.sessions["v"]["detector"] = _proc(FakeProcess(exit_code=None))
    await transcode.seek_transcode("v", 9.0)
    assert "_launch_detector" not in _coroutine_names(tasks)
    # One that exited is replaced.
    env.sessions["v"]["detector"] = _proc(FakeProcess(exited=True))
    await transcode.seek_transcode("v", 30.0)
    [launch] = _tasks(tasks, "_launch_detector")
    _probe_1080(env)
    await launch.run()
    assert env.sessions["v"].get("detector") is env.launcher.processes[-1]


@pytest.mark.asyncio
async def test_a_cropped_session_stays_cropped_whatever_the_settings_became(
    env: _Env,
    seek_dir: pathlib.Path,
):
    """A source now copyable, or probing now off, must not change the frame size."""
    _software(probe_movies=False)
    probe.remember_probe("http://movie", _letterboxed_movie(video_codec="h264"))
    env.sessions["v"]["crop"] = SCOPE
    await transcode.seek_transcode("v", 9.0)
    (command,) = env.launcher.commands
    # The detector's copy of the source first, then the session's own output.
    assert _options(command, "-c:v") == ["copy", "libx264"]
    assert _option(command, "-vf").startswith("fps=source_fps,crop=1920:800:0:140,")


@pytest.mark.asyncio
@pytest.mark.parametrize("session_crop", [None, SCOPE])
async def test_a_resume_keeps_the_session_s_crop_and_follows_its_bars(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    session_crop: CropBox | None,
):
    _software()
    probe.remember_probe("http://ep", _letterboxed_movie(crop=None))
    (tmp_path / "seg000.ts").write_bytes(b"x" * 2000)
    env.sessions["s"] = transcode.TranscodeSession(
        dir=str(tmp_path),
        process=FakeProcess(exited=True),
        url="http://ep",
        is_vod=True,
        vod_plan=_PLAN,
        started=_NOW,
    )
    if session_crop is not None:
        env.sessions["s"]["crop"] = session_crop
    assert await transcode._reuse_vod_session("s", "http://ep", 0.0) is not None
    (command,) = env.launcher.commands
    # Appended segments continue the playlist, so they keep its frame size.
    assert ("crop=" in _option(command, "-vf")) is (session_crop is not None)
    assert _coroutine_names(tasks).count("_launch_detector") == 1


@pytest.mark.parametrize(
    ("url", "session_crop", "crops", "recorded"),
    [
        ("http://vod", None, [_SCOPE_PIXELS], _SCOPE_CROP),
        # Found in the source's frames, whatever crop the session cuts.
        ("http://vod", CropBox(top=0.1, height=0.8), [_SCOPE_PIXELS], _SCOPE_CROP),
        # A shape that changed keeps every picture any shape showed.
        ("http://vod", None, [_SCOPE_PIXELS, _PILLAR_PIXELS], CropBox()),
        ("http://vod", None, [], None),
        (ARCHIVE_URL, None, [_SCOPE_PIXELS], None),
    ],
)
def test_stopping_a_movie_records_the_bars_found(
    env: _Env,
    tmp_path: pathlib.Path,
    url: str,
    session_crop: CropBox | None,
    crops: list[tuple[int, int, int, int]],
    recorded: CropBox | None,
):
    probe.remember_probe(url, _letterboxed_movie(crop=None))
    env.sessions["s"] = transcode.TranscodeSession(
        process=FakeProcess(exit_code=None),
        dir=str(tmp_path),
        url=url,
        is_vod=True,
        vod_plan=_PLAN,
        started=_NOW,
    )
    if session_crop is not None:
        env.sessions["s"]["crop"] = session_crop
    _found(env.sessions["s"], *crops)
    asyncio.run(transcode.stop_session("s", force=True))
    assert _cached_crop(url) == recorded


def test_a_movie_without_a_detector_records_no_bars(env: _Env, tmp_path: pathlib.Path):
    probe.remember_probe("http://vod", _letterboxed_movie(crop=None))
    env.sessions["s"] = transcode.TranscodeSession(
        process=FakeProcess(exit_code=None),
        dir=str(tmp_path),
        url="http://vod",
        is_vod=True,
        vod_plan=_PLAN,
        started=_NOW,
    )
    asyncio.run(transcode.stop_session("s", force=True))
    assert _cached_crop("http://vod") is None


@pytest.mark.asyncio
async def test_shutdown_records_each_movie_s_bars(env: _Env, tmp_path: pathlib.Path):
    probe.remember_probe("http://vod", _letterboxed_movie(crop=None))
    env.sessions["s"] = transcode.TranscodeSession(
        process=FakeProcess(exit_code=None),
        dir=str(tmp_path),
        url="http://vod",
        is_vod=True,
        vod_plan=_PLAN,
        started=_NOW,
    )
    _found(env.sessions["s"], _SCOPE_PIXELS)
    await transcode.shutdown()
    assert _cached_crop("http://vod") == _SCOPE_CROP


def test_stopping_a_channel_records_its_shapes(env: _Env, tmp_path: pathlib.Path):
    """Its next session crops them as soon as two keyframes agree."""
    probe.remember_probe("http://live", _letterboxed_movie(crop=None))
    env.sessions["s"] = _live(tmp_path)
    _found(env.sessions["s"], _SCOPE_PIXELS, _PILLAR_PIXELS)
    asyncio.run(transcode.stop_session("s", force=True))
    assert probe.learned_shapes("http://live") == (_SCOPE_CROP, CropBox(left=0.125, width=0.75))


@pytest.mark.asyncio
async def test_a_cut_channel_s_shapes_are_its_source_s(env: _Env, tmp_path: pathlib.Path):
    """Its detector reads the relay, whose frames its worker's cut never touched."""
    probe.remember_probe("http://live", _letterboxed_movie(crop=None))
    session = _fast_session(tmp_path)
    session["crop"] = _SCOPE_CROP
    env.sessions["live"] = session
    _found(session, _SCOPE_PIXELS)
    await transcode.stop_session("live", force=True)
    assert probe.learned_shapes("http://live") == (_SCOPE_CROP,)


@pytest.mark.asyncio
@pytest.mark.parametrize("encoder_crop", [None, CropBox(top=0.1, height=0.8)])
async def test_a_detector_starts_from_the_shapes_earlier_sessions_learned(
    env: _Env,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    encoder_crop: CropBox | None,
):
    """Its dark scenes' uneven bars return the shape at once, as a known shape's do.

    A movie's detector reads its source's frames, whatever crop its encoder cuts.
    """
    session = _vod(tmp_path, env)
    session["username"] = "u"
    if encoder_crop is not None:
        session["crop"] = encoder_crop
    _media_playlist(tmp_path / "source.m3u8", ["src0_000000.ts"])
    probe.remember_probe("http://vod", _letterboxed_movie(crop=None))
    probe.remember_shapes("http://vod", [_SCOPE_CROP])
    _probe_1080(env)
    # 100 rows more bar below than above.
    uneven = (0, 140, 1920, 700)
    _relaunch(monkeypatch, [FakeProcess(exit_code=None, stdout=_detector_output(uneven, uneven))])
    await transcode._launch_detector("m", session)
    await until(lambda: _picture(session) == _SCOPE_CROP)
    await transcode.stop_session("m", force=True)


def _picture(session: transcode.TranscodeSession) -> CropBox | None:
    """The picture the session's detections settled on; None before its detector runs."""
    tracker = session.get("crop_tracker")
    return None if tracker is None else tracker.picture


# ``sizes``, when given, are each keyframe's frame size, as its showinfo line says.
def _detector_output(
    *crops: tuple[int, int, int, int],
    start: float = 0,
    sizes: Sequence[tuple[int, int]] = (),
) -> list[bytes]:
    """What a detector prints for one keyframe a second, from ``start``, with these crops."""
    lines: list[bytes] = []
    for index, (x, y, w, h) in enumerate(crops):
        pts = start + index
        if sizes:
            width, height = sizes[index]
            lines.append(
                f"[Parsed_showinfo_0 @ 0x1] n:{index} pts_time:{pts} sar:1/1 "
                f"s:{width}x{height} iskey:1\n".encode(),
            )
        lines.append(f"frame:{index}    pts:{pts * 90_000}  pts_time:{pts}\n".encode())
        for key, value in (("x", x), ("y", y), ("w", w), ("h", h), ("limit", 0.094118)):
            lines.append(f"lavfi.cropdetect.{key}={value}\n".encode())
    return lines


def _probe_1080(env: _Env) -> None:
    """ffprobe finds a 1920x1080 frame in the detector's replay."""
    env.run.program(
        "ffprobe",
        Program(
            stdout='{"streams": [{"codec_type": "video", "codec_name": "h264",'
            ' "width": 1920, "height": 1080}]}',
        ),
        when="-show_streams",
    )


@pytest.mark.asyncio
async def test_a_live_session_s_picture_follows_its_detector(
    env: _Env,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """A shape that held is found by a detector beside the worker; renditions share it."""
    session = _fast_health_session(tmp_path, bandwidth_saver=False)
    env.sessions["live"] = session
    assert _picture(session) is None
    _probe_1080(env)
    detector = FakeProcess(exit_code=None, stdout=_detector_output(*[_SCOPE_PIXELS] * 3))
    launcher = _relaunch(monkeypatch, [detector])
    await transcode._launch_detector("live", session)
    # The detector sizes its crops by probing its own replay, not the worker's sample.
    assert env.run.calls[-1][-1] == str(tmp_path / "detector.ts")
    assert launcher.commands == [fast_start.detector_command()]
    await until(lambda: _picture(session) == _SCOPE_CROP)
    await transcode.stop_session("live", force=True)
    assert detector.returncode is not None


async def _cut_session(
    env: _Env,
    tmp_path: pathlib.Path,
    *,
    bars: cache.BarsMode = "cut",
) -> transcode.FastLiveSession:
    """A running cut-mode 1080p session whose plain playlist ends at 14 s, its source's."""
    _probe_1080(env)
    _media_playlist(tmp_path / "low.m3u8", ["low_1.ts"], duration=4.0)
    old = FakeProcess(exit_code=None)
    session = _fast_session(tmp_path, old, bars=bars)
    session["username"] = "u"
    env.sessions["live"] = session
    await _receiving(session)
    session["subscription"] = session["relay"].subscribe(old.stdin)
    session["crop_tracker"] = CropTracker(width=1920, height=1080)
    session["audio_info"] = MediaInfo(
        video_codec="h264",
        audio_codec="aac",
        pix_fmt="yuv420p",
        width=1920,
        height=1080,
    )
    return session


async def _detect(
    session: transcode.FastLiveSession,
    *crops: tuple[int, int, int, int],
    start: float = 0,
) -> None:
    """Follow a detector that prints ``crops``, one keyframe a second from ``start``."""
    detector = FakeProcess(exit_code=None, stdout=_detector_output(*crops, start=start))
    tracker = session.get("crop_tracker")
    assert tracker is not None
    await transcode._follow_detections("live", session, _proc(detector), tracker)


@pytest.mark.asyncio
async def test_a_cut_channel_re_encodes_whenever_its_picture_changes(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """Its workers cut the picture: every client, a TV's cast included, gets no bars.

    A new worker runs beside the old one until its playlist overlaps the old one's end;
    clients then continue from exactly there, at a new frame size.
    """
    session = await _cut_session(env, tmp_path)
    old = session["process"]
    served = transcode.live_playlist("live")
    await _detect(session, *[_SCOPE_PIXELS] * 3)
    # One re-encode, however many detections arrive while it runs.
    [recut] = _tasks(tasks, "_recut")
    assert session["live_recovery"].pending == {"pipeline"}
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await recut.run()
    [launch] = env.launcher.launches
    assert launch.command[-1] == str(tmp_path / "low1.m3u8")
    assert "crop=1920:800:0:140," in _option(launch.command, "-vf")
    assert "append_list" not in _option(launch.command, "-hls_flags")
    assert old is not None
    assert old.returncode == -15
    assert session["process"] is launch.process
    assert isinstance(session.get("subscription"), Subscription)
    assert session.get("output") == "low1"
    assert session.get("retired") == ["low"]
    assert session.get("splice_low") == served
    assert session.get("playlist_generation") == 1
    assert session.get("crop") == _SCOPE_CROP
    assert session["live_recovery"].pending == frozenset()
    assert f"Fast-start session live cut its picture to {_SCOPE_CROP}" in caplog.messages
    # Where the switch's seconds went: none, on a clock that only sleeps move.
    assert (
        "Fast-start session live encoder low1 published after 0.0s, overlapped after 0.0s more"
        in caplog.messages
    )
    # Bars seen again are left alone; the whole frame returning is re-encoded whole.
    await _detect(session, *[_SCOPE_PIXELS] * 2, start=3)
    assert len(_tasks(tasks, "_recut")) == 1
    session["splice_point"] = 0
    # A viewer holds this much uncut picture, which it plays before the cut.
    session["username"] = "u"
    health = PlaybackHealth(buffer_seconds=12.5, waiting=False, observed_bitrate=0)
    transcode.report_playback_health("live", "u", health)
    await _detect(session, *[_FULL_PIXELS] * 2, start=5)
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await _tasks(tasks, "_recut")[-1].run()
    assert env.launcher.commands[-1][-1] == str(tmp_path / "low2.m3u8")
    assert "crop=" not in _option(env.launcher.commands[-1], "-vf")
    assert "crop" not in session
    assert "splice_point" not in session
    assert session.get("retired") == ["low", "low1"]
    assert session.get("playlist_generation") == 2
    assert (
        "Fast-start session live cut its picture to the whole frame;"
        " a viewer last had 12.5s buffered before it" in caplog.messages
    )


@pytest.mark.asyncio
async def test_a_picture_found_before_the_session_is_served_replaces_its_worker(
    env: _Env,
    fast_env: BackgroundTasks,
):
    """No client holds a segment yet, so none need play bars until a splice.

    The cut worker encodes from the plain worker's keyframe and its playlist replaces the
    plain one whole; the start answers once it is ready, though the plain one was first.
    """
    env.launcher.on_launch = None
    start = asyncio.create_task(transcode._start_fast_live("http://live", "alice", "src", True))
    await until(lambda: any("subscription" in session for session in env.sessions.values()))
    [(session_id, session)] = env.sessions.items()
    assert transcode._is_fast_live(session)
    plain = session["process"]
    tracker = CropTracker(width=1920, height=1080)
    session["crop_tracker"] = tracker
    detector = FakeProcess(exit_code=None, stdout=_detector_output(*[_SCOPE_PIXELS] * 3))
    await transcode._follow_detections(session_id, session, _proc(detector), tracker)
    recut = asyncio.create_task(_tasks(fast_env, "_recut")[0].run())
    await until(lambda: len(env.launcher.launches) == 2)
    _, cut = env.launcher.launches
    assert "crop=1920:800:0:140," in _option(cut.command, "-vf")
    await cut.process.stdin.wait_for(len(ts_source()))
    assert bytes(cut.process.stdin.written) == ts_source()
    # The plain worker is ready first; the start waits for the cut one.
    _ffmpeg_output(env.launcher.commands[0])
    for _ in range(20):
        await asyncio.sleep(0)
    assert not start.done()
    _media_playlist(
        pathlib.Path(cut.command[-1]),
        ["low1_000000.ts", "low1_000001.ts"],
        duration=4.0,
    )
    await recut
    result = await start
    assert result["session_id"] == session_id
    assert session["process"] is cut.process
    assert plain is not None
    assert plain.returncode == -15
    assert session.get("output") == "low1"
    assert "splice_low" not in session
    assert "opening" not in session
    directory = pathlib.Path(session["dir"])
    assert transcode.live_playlist(session_id) == (directory / "low1.m3u8").read_text()
    await transcode.stop_session(session_id, force=True)


def test_a_new_worker_takes_a_name_no_worker_of_the_session_wrote_or_holds(tmp_path: pathlib.Path):
    """A worker not yet publishing has no playlist on disk, but its name is taken."""
    session = _fast_session(tmp_path)
    assert transcode._new_output(session, "low") == "low1"
    session.update(output="low2", retired=["low1"])
    assert transcode._new_output(session, "low") == "low"
    session["retired"] = ["low", "low1"]
    (tmp_path / "low3.m3u8").write_text("")
    assert transcode._new_output(session, "low") == "low4"
    assert transcode._new_output(session, "up") == "up"


# A verdict cap no test's loop passes reach: what releases a start is then the verdict.
_LONG_CAP = 60.0


# With ``monkeypatch``, the start waits up to ``_LONG_CAP`` for a verdict.
async def _starting(
    env: _Env,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> tuple[asyncio.Task[transcode.TranscodeResponse], str]:
    """A live start under way whose first worker published; and its session's id."""
    if monkeypatch is not None:
        servable = functools.partial(transcode._wait_until_servable, verdict_wait_sec=_LONG_CAP)
        monkeypatch.setattr(transcode, "_wait_until_servable", servable)
    start = asyncio.create_task(transcode._start_fast_live("http://live", "alice", "src", True))
    await until(lambda: any("subscription" in session for session in env.sessions.values()))
    [session_id] = env.sessions
    return start, session_id


# The first alone is no verdict: one changes once two detections agree.
async def _verdict(
    env: _Env,
    session_id: str,
    pixels: tuple[int, int, int, int],
) -> transcode.FastLiveSession:
    """The detector's first keyframes, ``pixels`` of a 1920x1080 frame, reach the session."""
    session = env.sessions[session_id]
    assert transcode._is_fast_live(session)
    tracker = CropTracker(width=1920, height=1080)
    session["crop_tracker"] = tracker
    first = FakeProcess(exit_code=None, stdout=_detector_output(pixels))
    await transcode._follow_detections(session_id, session, _proc(first), tracker)
    judged = session.get("judged")
    assert judged is not None
    assert not judged.is_set()
    detector = FakeProcess(exit_code=None, stdout=_detector_output(pixels, start=1))
    await transcode._follow_detections(session_id, session, _proc(detector), tracker)
    return session


@pytest.mark.asyncio
async def test_a_cut_channel_starts_once_its_detector_judged_the_first_keyframe(
    env: _Env,
    fast_env: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    """Bars judged even a moment after the first worker is ready are never served."""
    start, session_id = await _starting(env, monkeypatch)
    for _ in range(10):
        await asyncio.sleep(0)
    assert not start.done()
    session = await _verdict(env, session_id, _SCOPE_PIXELS)
    # The cut is under way; the start still waits for it.
    [recut] = _tasks(fast_env, "_recut")
    for _ in range(10):
        await asyncio.sleep(0)
    assert not start.done()
    await recut.run()
    result = await start
    # Released by the verdict and the cut, not by the cap.
    assert env.clock.now - _NOW < _LONG_CAP
    assert result["session_id"] == session_id
    assert session.get("output") == "low1"
    assert "crop=1920:800:0:140," in _option(env.launcher.commands[-1], "-vf")
    assert (
        transcode.live_playlist(session_id)
        == (pathlib.Path(session["dir"]) / "low1.m3u8").read_text()
    )
    await transcode.stop_session(session_id, force=True)


@pytest.mark.asyncio
async def test_a_channel_judged_whole_starts_at_once_uncut(
    env: _Env,
    fast_env: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    start, session_id = await _starting(env, monkeypatch)
    session = await _verdict(env, session_id, _FULL_PIXELS)
    result = await start
    # Released by the verdict, not by the cap.
    assert env.clock.now - _NOW < _LONG_CAP
    assert result["session_id"] == session_id
    assert _tasks(fast_env, "_recut") == []
    assert session.get("output", "low") == "low"
    assert len(env.launcher.launches) == 1
    await transcode.stop_session(session_id, force=True)


@pytest.mark.asyncio
async def test_a_detector_slower_than_its_cap_does_not_hold_the_start(
    env: _Env,
    fast_env: BackgroundTasks,
):
    """One probing for a frame size sent late takes up to its ten-second give-up."""
    del fast_env
    start, session_id = await _starting(env)
    waiting_since = env.clock.now
    result = await start
    assert result["session_id"] == session_id
    assert 2.0 <= env.clock.now - waiting_since < 2.1
    await transcode.stop_session(session_id, force=True)


@pytest.mark.asyncio
async def test_a_channel_showing_its_bars_starts_without_waiting_for_a_verdict(
    env: _Env,
    fast_env: BackgroundTasks,
):
    del fast_env
    cache.save_server_settings({**cache.load_server_settings(), "bars_live": "show"})
    began = env.clock.now
    result = await transcode._start_fast_live("http://live", "alice", "src", True)
    assert env.clock.now - began < 0.05
    await transcode.stop_session(result["session_id"], force=True)


@pytest.mark.asyncio
async def test_a_start_is_served_by_the_worker_that_replaced_the_first(
    env: _Env,
    tmp_path: pathlib.Path,
):
    """A cut that stopped the first worker before it was ready serves the start instead."""
    first = FakeProcess(exit_code=None)
    session = _fast_session(tmp_path, first)
    env.sessions["live"] = session

    async def servable() -> transcode.ManagedProcess | None:
        return await transcode._wait_until_servable(
            "live",
            session,
            minimum_segments=2,
            minimum_seconds=6.0,
            is_disconnected=None,
        )

    waiting = asyncio.create_task(servable())
    await until(lambda: env.clock.sleeps)
    cut = FakeProcess(exit_code=None)
    session.update(process=cut, output="low1")
    await transcode._terminate_process(first)
    # Two segments are not the six seconds that bridge this source's bursts.
    _media_playlist(tmp_path / "low1.m3u8", ["low1_0.ts", "low1_1.ts"], duration=2.0)
    for _ in range(20):
        await asyncio.sleep(0)
    assert not waiting.done()
    _media_playlist(tmp_path / "low1.m3u8", ["low1_0.ts", "low1_1.ts", "low1_2.ts"], duration=2.0)
    assert await waiting is None
    # A ready worker waits while a cut of it is under way.
    held, _ = session["live_recovery"].hold("pipeline")
    session["live_recovery"] = held
    env.clock.sleeps.clear()
    waiting = asyncio.create_task(servable())
    await until(lambda: len(env.clock.sleeps) > 2)
    assert not waiting.done()
    session["live_recovery"] = held.finish_restart("pipeline")
    assert await waiting is None
    assert set(env.clock.sleeps) == {0.05}
    # A worker that exits unreplaced fails the start, and is the one reported.
    exited = FakeProcess(exited=True)
    session["process"] = exited
    assert await servable() is exited
    session["process"] = None
    with pytest.raises(ValueError, match=r"^Expected process is not None\.$"):
        await servable()


@pytest.mark.asyncio
async def test_a_verdict_is_awaited_from_the_worker_s_readiness_until_the_cap(
    env: _Env,
    tmp_path: pathlib.Path,
):
    session = _fast_session(tmp_path, FakeProcess(exit_code=None))
    env.sessions["live"] = session
    session["judged"] = judged = asyncio.Event()
    _media_playlist(tmp_path / "low.m3u8", ["low_0.ts", "low_1.ts"], duration=2.0)

    async def servable() -> transcode.ManagedProcess | None:
        return await transcode._wait_until_servable(
            "live",
            session,
            minimum_segments=2,
            minimum_seconds=0.0,
            is_disconnected=None,
            verdict_wait_sec=2.0,
            poll_interval_sec=0.5,
        )

    # Polls land exactly on the cap, which ends the wait.
    began = env.clock.now
    assert await servable() is None
    assert env.clock.now - began == 2.0
    # A verdict already given waits for nothing.
    judged.set()
    began = env.clock.now
    assert await servable() is None
    assert env.clock.now == began


def test_a_stopped_worker_s_segments_go_once_no_longer_served(
    env: _Env,
    tmp_path: pathlib.Path,
):
    """They are kept while the live window, rewind included, still lists them."""
    # Without DVR the live window is 30 one-second segments.
    cache.save_server_settings({**cache.load_server_settings(), "live_dvr_mins": 0})
    session = _fast_session(tmp_path)
    env.sessions["live"] = session
    _media_playlist(tmp_path / "low.m3u8", ["low_000000.ts", "low_000001.ts"])
    served = (tmp_path / "low.m3u8").read_text()
    # A running upscaler's segments are not served yet, and stay.
    _media_playlist(tmp_path / "up.m3u8", ["up_000000.ts"], start_pts=12)
    (tmp_path / "detector.ts").write_bytes(b"x")
    session.update(output="low1", retired=["low"], splice_low=served, splice_point=0)

    def cut_worker_published(count: int) -> list[str]:
        names = [f"low1_{i:06d}.ts" for i in range(count)]
        _media_playlist(tmp_path / "low1.m3u8", names, start_pts=12)
        transcode._drop_unserved_segments("live", session)
        return sorted(p.name for p in tmp_path.glob("*.ts") if not p.name.startswith("low1"))

    # The watchdog's every check drops those no longer listed.
    _media_playlist(tmp_path / "low1.m3u8", ["low1_000000.ts"], start_pts=12)
    (tmp_path / "low_000099.ts").write_bytes(b"x")
    asyncio.run(transcode._check_fast_live_session("live", session))
    assert not (tmp_path / "low_000099.ts").exists()
    assert (tmp_path / "low_000001.ts").exists()
    # The window holds the old worker's last segment beside 29 new ones.
    assert cut_worker_published(29) == ["detector.ts", "low_000001.ts", "up_000000.ts"]
    assert session.get("retired") == ["low"]
    # Once it passes the old worker's last segment, the worker's files are gone.
    assert cut_worker_published(30) == ["detector.ts", "up_000000.ts"]
    assert session.get("retired") == []
    # The playlist stays, so no later worker takes its name.
    assert (tmp_path / "low.m3u8").exists()
    # An ended session is left alone.
    del env.sessions["live"]
    session["retired"] = ["low"]
    (tmp_path / "low_000002.ts").write_bytes(b"x")
    transcode._drop_unserved_segments("live", session)
    assert (tmp_path / "low_000002.ts").exists()


def test_each_stopped_worker_is_forgotten_once_none_of_its_segments_is_served(
    env: _Env,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    session = _fast_session(tmp_path)
    env.sessions["live"] = session
    # The session never stopped a worker yet.
    _media_playlist(tmp_path / "low.m3u8", ["low_000000.ts"])
    transcode._drop_unserved_segments("live", session)
    assert session.get("retired") == []
    # Two stopped workers: only the later one's segment is still listed.
    _media_playlist(tmp_path / "low1.m3u8", ["low1_000000.ts"])
    _media_playlist(tmp_path / "low2.m3u8", ["low2_000000.ts"], start_pts=12)
    served = (tmp_path / "low1.m3u8").read_text()
    session.update(output="low2", retired=["low", "low1"], splice_low=served)
    # A segment can vanish under it, as when the session stops meanwhile.
    real_glob = pathlib.Path.glob

    def glob(self: pathlib.Path, pattern: str) -> Iterator[pathlib.Path]:
        yield from real_glob(self, pattern)
        yield self / pattern.replace("*", "gone")

    monkeypatch.setattr(pathlib.Path, "glob", glob)
    transcode._drop_unserved_segments("live", session)
    assert session.get("retired") == ["low1"]
    assert not (tmp_path / "low_000000.ts").exists()
    assert (tmp_path / "low1_000000.ts").exists()


@pytest.mark.asyncio
async def test_detections_after_the_session_ended_change_nothing(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    session = await _cut_session(env, tmp_path)
    del env.sessions["live"]
    await _detect(session, *[_SCOPE_PIXELS] * 3)
    assert _tasks(tasks, "_recut") == []
    assert session["live_recovery"].pending == frozenset()


@pytest.mark.asyncio
async def test_a_cut_is_measured_in_the_frame_the_detector_found(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    """A worker's sample can lack an H.264 channel's frame size, sent seconds later."""
    session = await _cut_session(env, tmp_path)
    session["audio_info"] = MediaInfo(video_codec="h264", audio_codec="", pix_fmt="")
    session["crop_tracker"] = CropTracker(width=1280, height=720)
    await _detect(session, *[(0, 92, 1280, 536)] * 3)
    await _tasks(tasks, "_recut")[0].run()
    assert "crop=1280:536:0:92," in _option(env.launcher.commands[-1], "-vf")


@pytest.mark.asyncio
async def test_an_unprobed_sample_is_not_cut(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    session = await _cut_session(env, tmp_path)
    session.pop("audio_info")
    await _detect(session, *[_SCOPE_PIXELS] * 3)
    await _tasks(tasks, "_recut")[0].run()
    assert "crop=" not in _option(env.launcher.commands[-1], "-vf")
    assert "crop" not in session


@pytest.mark.asyncio
async def test_only_a_cut_channel_re_encodes_for_its_bars(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    session = await _cut_session(env, tmp_path, bars="show")
    await _detect(session, *[_SCOPE_PIXELS] * 3)
    assert _tasks(tasks, "_recut") == []


@pytest.mark.asyncio
async def test_a_cut_waits_for_a_watchdog_restart_which_cuts_the_new_picture(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    session = await _cut_session(env, tmp_path)
    recovery, permitted = session["live_recovery"].permit_restart("pipeline", _NOW)
    assert permitted
    session["live_recovery"] = recovery
    await _detect(session, *[_SCOPE_PIXELS] * 3)
    assert _tasks(tasks, "_recut") == []
    session["live_recovery"] = recovery.finish_restart("pipeline")
    await transcode._restart_fast_pipeline("live", session, "low output")
    assert "crop=1920:800:0:140," in _option(env.launcher.commands[-1], "-vf")
    assert session.get("crop") == _SCOPE_CROP
    # The detector's next keyframe finds the worker already cut.
    await _detect(session, _SCOPE_PIXELS, start=3)
    assert _tasks(tasks, "_recut") == []


@pytest.mark.asyncio
async def test_a_cut_that_cannot_launch_keeps_the_uncut_worker(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    session = await _cut_session(env, tmp_path)
    old = session["process"]
    await _detect(session, *[_SCOPE_PIXELS] * 3)
    env.launcher.error = OSError("no ffmpeg")
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await _tasks(tasks, "_recut")[0].run()
    assert session["process"] is old
    assert session["live_recovery"].pending == frozenset()
    assert "Fast-start session live could not cut its picture: no ffmpeg" in caplog.messages


@pytest.mark.asyncio
async def test_a_cut_worker_that_never_reaches_the_old_end_is_dropped(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """Switching to it would skip the source between the two."""
    session = await _cut_session(env, tmp_path)
    old = session["process"]
    await _detect(session, *[_SCOPE_PIXELS] * 3)
    env.launcher.on_launch = lambda command: _media_playlist(
        tmp_path / "low1.m3u8",
        ["low1_000000.ts", "low1_000001.ts"],
        start_pts=20,
    )
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await _tasks(tasks, "_recut")[0].run()
    assert (
        "Fast-start session live could not cut its picture: its worker fell behind"
        in caplog.messages
    )
    [replacement] = env.launcher.processes
    assert replacement.signals == ["TERM"]
    assert session["process"] is old
    assert "crop" not in session


@pytest.mark.asyncio
async def test_a_cut_of_an_ended_session_does_nothing(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    session = await _cut_session(env, tmp_path)
    old = session["process"]
    await _detect(session, *[_SCOPE_PIXELS] * 3)

    def replaced(command: list[str]) -> None:
        _ffmpeg_output(command)
        del env.sessions["live"]

    env.launcher.on_launch = replaced
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await _tasks(tasks, "_recut")[0].run()
    [worker] = env.launcher.processes
    assert worker.signals == ["TERM"]
    assert session["process"] is old
    assert "cut its picture" not in caplog.text
    # The ended session's state is left as its end found it.
    assert session["live_recovery"].pending == {"pipeline"}


@pytest.mark.asyncio
async def test_a_reconnected_relay_s_detector_keeps_the_picture_found(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Starting from the whole frame again would re-encode a cut channel twice."""
    del tasks
    session = await _cut_session(env, tmp_path)
    tracker = session.get("crop_tracker")
    assert tracker is not None
    tracker.feed(Detection(x=0, y=140, w=1920, h=800, pts=0))
    tracker.feed(Detection(x=0, y=140, w=1920, h=800, pts=2))
    _probe_1080(env)
    _relaunch(monkeypatch, [FakeProcess(exit_code=None)])
    await transcode._launch_detector("live", session)
    assert session.get("crop_tracker") is tracker
    # A frame of another size gets a tracker of its own.
    smaller = CropTracker(width=1280, height=720)
    session["crop_tracker"] = smaller
    _relaunch(monkeypatch, [FakeProcess(exit_code=None)])
    await transcode._launch_detector("live", session)
    replaced = session.get("crop_tracker")
    assert replaced is not None
    assert replaced is not smaller
    assert replaced.size == (1920, 1080)


@pytest.mark.asyncio
async def test_an_upscale_worker_cuts_the_session_s_picture(
    env: _Env,
    tmp_path: pathlib.Path,
):
    session = await _cut_session(env, tmp_path)
    tracker = session.get("crop_tracker")
    assert tracker is not None
    for pts in (0, 2):
        tracker.feed(Detection(x=0, y=140, w=1920, h=800, pts=pts))
    launched: list[list[str]] = []

    def launch(command: list[str]) -> None:
        launched.append(command)
        raise OSError("stop here")

    env.launcher.on_launch = launch
    source = probe.probe_segment(str(tmp_path / "probe.ts"))
    with pytest.raises(OSError, match="stop here"):
        await transcode._upgrade_to_upscale("live", session, source)
    [command] = launched
    assert "crop=1920:800:0:140," in _option(command, "-vf")


@pytest.mark.asyncio
async def test_a_detector_reads_the_relay_from_its_earliest_keyframe(
    env: _Env,
    tasks: BackgroundTasks,
    upstreams: FakeUpstreams,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """The seconds a shape must hold before it is cropped are often already buffered."""
    stream = ts_source(10) + video_packet(11, keyframe=True) + video_packet(11) * 10

    def buffered() -> FakeUpstream:
        upstream = upstreams()
        upstream.feed(stream)
        return upstream

    env.web.routes["http://buffered"] = buffered
    session = _fast_session(tmp_path, source_url="http://buffered")
    env.sessions["live"] = session
    await session["relay"].start()
    await session["relay"].wait_for_bytes(len(stream))
    _probe_1080(env)
    await transcode._launch_detector("live", session)
    [launch] = env.launcher.launches
    assert launch.options["stdin"] == asyncio.subprocess.PIPE
    assert launch.options["stdout"] == asyncio.subprocess.PIPE
    # Its log joins its detections: showinfo gives each crop's frame size.
    assert launch.options["stderr"] == asyncio.subprocess.STDOUT
    detector = launch.process
    await detector.stdin.wait_for(len(stream))
    assert bytes(detector.stdin.written) == stream
    assert isinstance(session.get("detector_subscription"), Subscription)
    # Following it reports its exit under the session.
    detector.terminate()
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await _tasks(tasks, "_follow_detections")[0].run()
        await _tasks(tasks, "_report_detector_exit")[0].run()
    assert caplog.messages == ["Bar detector exited for live (code -15): no output"]


@pytest.mark.asyncio
async def test_a_detector_needs_its_pipes(
    env: _Env,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    deaf = FakeProcess(exit_code=None)
    monkeypatch.setattr(deaf, "stdin", None)
    _relaunch(monkeypatch, [deaf])
    session = _fast_health_session(tmp_path, bandwidth_saver=False)
    env.sessions["live"] = session
    _probe_1080(env)
    with pytest.raises(ValueError, match=r"^Expected process\.stdin is not None\.$"):
        await transcode._launch_detector("live", session)
    with pytest.raises(ValueError, match=r"^Expected process\.stdin is not None\.$"):
        await transcode._feed_segments("live", session, _proc(deaf))
    mute = FakeProcess(exit_code=None)
    mute.stdout = None
    with pytest.raises(ValueError, match=r"^Expected process\.stdout is not None\.$"):
        await transcode._follow_detections(
            "live",
            session,
            _proc(mute),
            CropTracker(width=1920, height=1080),
        )


@pytest.mark.asyncio
async def test_a_detector_measures_in_the_frame_as_it_is_shown(
    env: _Env,
    tmp_path: pathlib.Path,
):
    """A PAL channel shown 4:3: its 16:9 letterbox is 72 rows deep, not 85."""
    session = _fast_health_session(tmp_path, bandwidth_saver=False)
    env.sessions["live"] = session
    env.run.program(
        "ffprobe",
        Program(
            stdout='{"streams": [{"codec_type": "video", "codec_name": "mpeg2video",'
            ' "width": 720, "height": 576, "display_aspect_ratio": "4:3"}]}',
        ),
        when="-show_streams",
    )
    await transcode._launch_detector("live", session)
    tracker = session.get("crop_tracker")
    assert tracker is not None
    # A dark lower picture: only the 16:9 letterbox of the 4:3 frame explains its bars.
    for pts in (0, 1):
        tracker.feed(Detection(x=0, y=72, w=720, h=384, pts=pts))
    assert tracker.picture == CropBox(top=0.125, height=0.75)
    await transcode.stop_session("live", force=True)


@pytest.mark.asyncio
async def test_a_detector_of_a_session_already_removed_starts_nothing(
    env: _Env,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """A start that failed removes its directory; its detector's launch then ends quietly."""
    session = _fast_health_session(tmp_path / "gone", bandwidth_saver=False)
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await transcode._launch_detector("live", session)
    assert env.launcher.launches == []
    assert caplog.messages == []


@pytest.mark.asyncio
async def test_a_detector_launched_as_its_session_stops_is_stopped(
    env: _Env,
    tmp_path: pathlib.Path,
):
    session = _fast_health_session(tmp_path, bandwidth_saver=False)
    env.sessions["live"] = session
    _probe_1080(env)
    env.launcher.on_launch = lambda _: env.sessions.pop("live")
    await transcode._launch_detector("live", session)
    assert env.launcher.processes[0].returncode is not None
    assert "crop_tracker" not in session


@pytest.mark.asyncio
async def test_a_detector_waits_for_the_stream_to_show_its_frame_size(
    env: _Env,
    tmp_path: pathlib.Path,
):
    """Some H.264 channels send their parameter sets seconds into the stream."""
    session = _fast_health_session(tmp_path, bandwidth_saver=False)
    env.sessions["live"] = session
    env.run.program("ffprobe", Program(stdout=probed_video_json()), when="-show_streams")
    launch = asyncio.create_task(transcode._launch_detector("live", session))
    while not env.clock.sleeps:
        await asyncio.sleep(0)
    assert env.launcher.commands == []
    _probe_1080(env)
    await launch
    assert env.clock.sleeps == [1.0]
    assert env.launcher.commands == [fast_start.detector_command()]
    await transcode.stop_session("live", force=True)


@pytest.mark.asyncio
async def test_a_stream_of_unknown_frame_size_gets_no_detector(
    env: _Env,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """Shapes are judged in the frame's pixels."""
    session = _fast_health_session(tmp_path, bandwidth_saver=False)
    env.sessions["live"] = session
    for report in ('{"streams": []}', probed_video_json()):
        env.run.program("ffprobe", Program(stdout=report), when="-show_streams")
        await transcode._launch_detector("live", session, size_attempts=3)
    assert env.launcher.commands == []
    assert env.clock.sleeps == [1.0] * 4
    # By default it tries for ten seconds.
    await transcode._launch_detector("live", session)
    assert env.clock.sleeps == [1.0] * 13
    assert caplog.messages.count("Session live finds no bars: no frame size was probed") == 3


def _vod(directory: pathlib.Path, env: _Env) -> transcode.TranscodeSession:
    session = _live(directory, url="http://vod")
    session["is_vod"] = True
    env.sessions["m"] = session
    return session


@pytest.mark.asyncio
async def test_a_movie_s_detector_reads_its_source_s_frames(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    """Its ffmpeg's own frames may be cut, and a cut frame hides a wider picture."""
    session = _vod(tmp_path, env)
    _media_playlist(tmp_path / "source.m3u8", ["src0_000000.ts", "src0_000001.ts"])
    _probe_1080(env)
    await transcode._launch_detector("m", session)
    # Its frame size is its first source segment's.
    assert env.run.calls[-1][-1] == str(tmp_path / "detector.ts")
    assert (tmp_path / "detector.ts").read_bytes() == (tmp_path / "src0_000000.ts").read_bytes()
    [launch] = env.launcher.launches
    assert launch.command == fast_start.detector_command()
    assert session.get("detector") is launch.process
    assert "detector_subscription" not in session
    tracker = session.get("crop_tracker")
    assert tracker is not None
    assert tracker.size == (1920, 1080)
    assert _coroutine_names(tasks) == ["_follow_detections", "_feed_segments"]
    # It is fed its session's source segments.
    first, second = ((tmp_path / f"src0_00000{n}.ts").read_bytes() for n in (0, 1))
    feeding = asyncio.create_task(_tasks(tasks, "_feed_segments")[0].run())
    detector = launch.process
    await detector.stdin.wait_for(len(first) + len(second))
    assert bytes(detector.stdin.written) == first + second
    del env.sessions["m"]
    await feeding


def test_a_detector_s_frame_size_waits_for_a_first_segment(env: _Env, tmp_path: pathlib.Path):
    del env
    assert transcode._first_segment(str(tmp_path)) == b""
    # Listed, then deleted by a seek.
    (tmp_path / "source.m3u8").write_text("#EXTINF:3.0,\nsrc0_000000.ts\n")
    assert transcode._first_segment(str(tmp_path)) == b""


@pytest.mark.asyncio
async def test_a_detector_is_fed_each_source_segment_once(env: _Env, tmp_path: pathlib.Path):
    """Each is deleted once fed: nothing else reads them."""
    session = _vod(tmp_path, env)
    names = [f"src0_00000{n}.ts" for n in range(4)]
    playlist = tmp_path / "source.m3u8"
    _media_playlist(playlist, names)
    segments = {n: (tmp_path / n).read_bytes() for n in names}
    listed = playlist.read_text()
    playlist.write_text(listed.split(names[1])[0] + names[1] + "\n")
    detector = FakeProcess(exit_code=None)
    polls: list[float] = []

    async def poll(seconds: float) -> None:
        polls.append(seconds)
        if len(polls) == 1:
            playlist.write_text(listed)
            # A seek deleted a segment before it was fed.
            (tmp_path / names[2]).unlink()
        else:
            del env.sessions["m"]

    await transcode._feed_segments("m", session, _proc(detector), sleep=poll)
    fed = [names[0], names[1], names[3]]
    assert bytes(detector.stdin.written) == b"".join(segments[n] for n in fed)
    assert not any((tmp_path / n).exists() for n in names)
    assert detector.stdin.closed
    assert polls == [1.0, 1.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", ["exited", "broken"])
async def test_a_detector_that_ended_is_fed_no_more(
    env: _Env,
    tmp_path: pathlib.Path,
    ended: str,
):
    session = _vod(tmp_path, env)
    _media_playlist(tmp_path / "source.m3u8", ["src0_000000.ts"])
    detector = FakeProcess(exit_code=None, exited=ended == "exited")
    if ended == "broken":
        detector.stdin = FakeSink(error=BrokenPipeError())

    async def never(seconds: float) -> None:
        raise AssertionError(seconds)

    await transcode._feed_segments("m", session, _proc(detector), sleep=never)
    assert detector.stdin.written == b""
    assert detector.stdin.closed


def test_a_movie_gone_starts_no_detector(env: _Env, tasks: BackgroundTasks):
    del env
    transcode._detect_vod_bars("missing")
    assert tasks.tasks == []


def _cutting_movie(env: _Env, directory: pathlib.Path) -> transcode.TranscodeSession:
    """A cut movie playing its first six seconds, its ffmpeg still running."""
    probe.remember_probe("http://vod", _letterboxed_movie(crop=None))
    _media_playlist(directory / "stream.m3u8", ["seg000.ts", "seg001.ts"])
    session = _vod(directory, env)
    session.update(
        process=FakeProcess(exit_code=None),
        vod_plan=_PLAN,
        seek_offset=0,
        crop_tracker=CropTracker(width=1920, height=1080),
    )
    return session


async def _detect_movie(
    session: transcode.TranscodeSession,
    *crops: tuple[int, int, int, int],
    sizes: Sequence[tuple[int, int]] = (),
) -> None:
    detector = FakeProcess(exit_code=None, stdout=_detector_output(*crops, sizes=sizes))
    tracker = session.get("crop_tracker")
    assert tracker is not None
    await transcode._follow_detections("m", session, _proc(detector), tracker)


@pytest.mark.asyncio
async def test_a_movie_that_changes_frame_size_is_measured_in_its_new_frames(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    """Widow's Bay: a 1280x720 intro, then 1302x704 with 8 dark rows at the top.

    Read against the intro's 720 rows, those frames show a 16-row bar below that is not
    there, and the even pair would cut 8 rows of picture off the top.
    """
    session = _cutting_movie(env, tmp_path)
    session["crop_tracker"] = CropTracker(width=1280, height=720)
    intro, scene = (0, 0, 1280, 720), (0, 8, 1302, 696)
    await _detect_movie(
        session,
        intro,
        intro,
        scene,
        scene,
        scene,
        sizes=[(1280, 720)] * 2 + [(1302, 704)] * 3,
    )
    tracker = session.get("crop_tracker")
    assert tracker is not None
    assert tracker.size == (1302, 704)
    assert tracker.picture == CropBox()
    assert _tasks(tasks, "_recut_vod") == []


def test_a_new_frame_size_s_tracker_knows_the_frame_s_shown_shape(
    env: _Env,
    tmp_path: pathlib.Path,
):
    """A PAL frame shown 4:3 has its 16:9 letterbox 72 rows deep, not 85 (square pixels)."""
    del env
    session = _fast_health_session(tmp_path, bandwidth_saver=False)
    tracker = transcode._sized_tracker(session, 720, 576, 4 / 3)
    # A dark lower picture: only the 16:9 letterbox explains its bars.
    for pts in (0, 1):
        tracker.feed(Detection(x=0, y=72, w=720, h=384, pts=pts))
    assert tracker.picture == CropBox(top=0.125, height=0.75)


def test_a_new_frame_size_s_tracker_knows_the_episode_s_learned_shapes(
    env: _Env,
    tmp_path: pathlib.Path,
):
    del env
    session = _fast_health_session(tmp_path, bandwidth_saver=False)
    session.update(url="http://episode", series_id="s", episode_id=3)
    probe.restore_probe_cache_entry(
        "http://episode",
        _letterboxed_movie(crop=None),
        [],
        series_id="s",
        episode_id=3,
    )
    learned = CropBox(top=0.15, height=0.7)
    probe.remember_shapes("http://episode", [learned], series_id="s", episode_id=3)
    # The shape is the episode's own: the URL's newer probe, of another frame size, and
    # the series' latest episode know none.
    probe.remember_probe(
        "http://episode",
        replace(_letterboxed_movie(crop=None), width=1280, height=720),
    )
    probe.restore_probe_cache_entry(
        "http://other",
        _letterboxed_movie(crop=None),
        [],
        series_id="s",
        episode_id=4,
    )
    tracker = transcode._sized_tracker(session, 1920, 1080, 16 / 9)
    # A dark lower picture inside the episode's own 2.54:1 shape.
    for pts in (0, 1):
        tracker.feed(Detection(x=0, y=162, w=1920, h=700, pts=pts))
    assert tracker.picture == learned


@pytest.mark.asyncio
async def test_a_live_channel_that_changes_frame_size_is_measured_in_its_new_frames(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
):
    """An SD advertisement inside an HD channel is not read against the HD frame."""
    session = await _cut_session(env, tmp_path)
    tracker = session.get("crop_tracker")
    assert tracker is not None
    sd = (0, 0, 704, 480)
    detector = FakeProcess(
        exit_code=None,
        stdout=_detector_output(sd, sd, sd, sizes=[(704, 480)] * 3),
    )
    await transcode._follow_detections("live", session, _proc(detector), tracker)
    replaced = session.get("crop_tracker")
    assert replaced is not None
    assert replaced.size == (704, 480)
    assert replaced.picture == CropBox()
    assert _tasks(tasks, "_recut") == []


@pytest.mark.asyncio
async def test_a_channel_s_new_frames_are_read_at_the_shape_they_are_shown(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """PAL frames shown 4:3: a dark lower picture's bars are their 16:9 letterbox.

    The log names each new frame size once, and each picture change once.
    """
    del tasks
    session = await _cut_session(env, tmp_path)
    tracker = session.get("crop_tracker")
    assert tracker is not None
    lines: list[bytes] = []
    for pts in (0, 1, 2):
        lines.append(f"[Parsed_showinfo_0 @ 0x1] n:{pts} sar:16/15 s:720x576 iskey:1\n".encode())
        lines += _detector_output((0, 72, 720, 384), start=pts)
    detector = FakeProcess(exit_code=None, stdout=lines)
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await transcode._follow_detections("live", session, _proc(detector), tracker)
    pal = session.get("crop_tracker")
    assert pal is not None
    letterbox = CropBox(top=0.125, height=0.75)
    assert pal.picture == letterbox
    seen = Detection(x=0, y=72, w=720, h=384, pts=1.0, width=720, height=576, aspect=4 / 3)
    assert caplog.messages == [
        "Session live frames changed from 1920x1080 to 720x576",
        f"Session live detected {seen} at 1.0s: picture {letterbox}",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("detected", "recut"),
    [
        # Measured whole: a shape learned wrongly earlier is undone.
        ([_FULL_PIXELS] * 2, True),
        # A dark scene inside the learned shape tells nothing: the start's cut holds.
        ([(0, 200, 1920, 600)] * 2, False),
    ],
)
async def test_a_movie_started_at_a_learned_shape_follows_what_its_detector_measures(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    detected: list[tuple[int, int, int, int]],
    recut: bool,
):
    session = _cutting_movie(env, tmp_path)
    session["crop_tracker"] = CropTracker(width=1920, height=1080, shapes=[_SCOPE_CROP])
    session.update(crop=_SCOPE_CROP, picture=_SCOPE_CROP)
    await _detect_movie(session, *detected)
    assert bool(_tasks(tasks, "_recut_vod")) is recut


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", ["finished", "stopped", "untracked"])
async def test_a_recut_of_a_movie_that_ended_does_nothing(
    env: _Env,
    tmp_path: pathlib.Path,
    ended: str,
):
    session = _cutting_movie(env, tmp_path)
    if ended == "finished":
        session["finished"] = True
    elif ended == "stopped":
        session["process"] = transcode._DeadProcess()
    else:
        session.pop("crop_tracker")
    session["recutting"] = True
    await transcode._recut_vod("m", session)
    assert env.launcher.commands == []
    assert "recutting" not in session


@pytest.mark.asyncio
async def test_a_movie_started_at_a_learned_shape_records_it_as_its_picture(
    env: _Env,
    tasks: BackgroundTasks,
):
    """Its detector's first verdict is compared with what the start already cut."""
    del tasks
    cache.save_server_settings({**cache.load_server_settings(), "probe_movies": True})
    probe.remember_probe(_MOVIE_URL, _letterboxed_movie(crop=None))
    probe.remember_shapes(_MOVIE_URL, [_SCOPE_CROP])
    result = await transcode.start_transcode(_MOVIE_URL, "movie")
    session = env.sessions[result["session_id"]]
    assert (session.get("crop"), session.get("picture")) == (_SCOPE_CROP, _SCOPE_CROP)


@pytest.mark.asyncio
async def test_a_cut_movie_continues_its_playlist_at_each_new_picture(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    """Every segment a player may hold stays; the next ffmpeg cuts from where they end.

    The ffmpeg it replaces is killed: stopped, it would end the playlist, and a player
    reloading it then would stop.
    """
    session = _cutting_movie(env, tmp_path)
    old = session["process"]
    await _detect_movie(session, *[_SCOPE_PIXELS] * 3)
    # One re-cut, however many detections arrive while it runs.
    [recut] = _tasks(tasks, "_recut_vod")
    assert session.get("recutting") is True
    with caplog.at_level(logging.INFO, logger="netv.ffmpeg.transcode"):
        await recut.run()
    assert isinstance(old, FakeProcess)
    assert old.signals == ["KILL"]
    [command] = env.launcher.commands
    assert _option(command, "-ss") == "6.0"
    assert "append_list" in _option(command, "-hls_flags")
    assert "crop=1920:800:0:140," in _options(command, "-vf")[-1]
    assert (session.get("crop"), session.get("picture")) == (_SCOPE_CROP, _SCOPE_CROP)
    assert "recutting" not in session
    stored = json.loads((tmp_path / "session.json").read_text())
    assert stored["crop"] == _SCOPE_CROP.to_cache()
    assert f"VOD session m cut its picture to {_SCOPE_CROP} from 6.0s" in caplog.messages
    # Its picture widening to the whole frame is encoded whole again.
    await _detect_movie(session, *[_FULL_PIXELS] * 3)
    await _tasks(tasks, "_recut_vod")[-1].run()
    assert "crop=" not in _options(env.launcher.commands[-1], "-vf")[-1]
    assert "crop" not in session
    assert session.get("picture") == CropBox()


@pytest.mark.asyncio
async def test_a_movie_stopped_while_re_cut_keeps_no_new_ffmpeg(
    env: _Env,
    tasks: BackgroundTasks,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
):
    session = _cutting_movie(env, tmp_path)
    await _detect_movie(session, *[_SCOPE_PIXELS] * 3)
    env.launcher.on_launch = lambda _: env.sessions.pop("m")
    with caplog.at_level(logging.WARNING, logger="netv.ffmpeg.transcode"):
        await _tasks(tasks, "_recut_vod")[0].run()
    [process] = env.launcher.processes
    assert process.signals == ["TERM"]
    assert caplog.messages == ["VOD session m could not cut its picture: 404: Session disappeared"]
    assert "recutting" not in session


def test_recovery_restores_the_session_s_crop_and_frame_size(env: _Env):
    probe_facts = {
        "video_codec": "h264",
        "audio_codec": "aac",
        "pix_fmt": "yuv420p",
        "width": 1920,
        "height": 1080,
        "audio_tracks": list[str](),
    }
    _vod_dir(
        env.root,
        "vod1",
        {
            "session_id": "vod1",
            "url": "http://m.mp4",
            "is_vod": True,
            "crop": SCOPE.to_cache(),
            "probe": probe_facts,
            "plan": _PLAN.to_cache(),
        },
    )
    transcode.cleanup_and_recover_sessions()
    assert env.sessions["vod1"].get("crop") == SCOPE
    info, _ = probe.probe_media("http://m.mp4", source_id="")
    assert info is not None
    assert info.width == 1920


# =============================================================================
# Catch-up: a live channel from a past start
# =============================================================================

_ARCHIVE = "http://provider.test/timeshift/u/p/120/2026-12-03:16-15/7.ts"


@pytest.mark.asyncio
@pytest.mark.parametrize("asked_as", ["live", "movie"])
async def test_an_archive_plays_as_live_whatever_the_client_calls_it(
    env: _Env,
    fast_env: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
    asked_as: transcode.ContentType,
):
    """Apple clients ask for archives as movies; the URL decides."""
    del fast_env
    remuxers = PopenRecorder()
    install_subprocess(monkeypatch, transcode, popen=remuxers)
    task = asyncio.create_task(transcode.start_transcode(_ARCHIVE, asked_as))
    await until(lambda: remuxers.started)
    (remuxer,) = remuxers.started
    try:
        remuxer.stdout.feed(ts_source())
        result = await task
        assert transcode._is_fast_live(env.sessions[result["session_id"]])
        await transcode.stop_session(result["session_id"], force=True)
    finally:
        remuxer.stdout.close()


def test_a_recording_is_read_through_a_remuxer_paced_like_a_broadcast(
    env: _Env,
    monkeypatch: pytest.MonkeyPatch,
):
    del env
    remuxers = PopenRecorder()
    install_subprocess(monkeypatch, transcode, popen=remuxers)
    body = transcode._open_source(_ARCHIVE, "agent/1", "s", recording=True)
    (remuxer,) = remuxers.started
    try:
        assert remuxer.args == fast_start.source_command(
            _ARCHIVE,
            "agent/1",
            "s",
            recording_burst_sec=10,
        )
    finally:
        body.close()


@pytest.mark.asyncio
async def test_an_archive_is_a_recording(
    env: _Env,
    fast_env: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    del fast_env
    remuxers = PopenRecorder()
    install_subprocess(monkeypatch, transcode, popen=remuxers)
    task = asyncio.create_task(transcode.start_transcode(_ARCHIVE, "live"))
    await until(lambda: remuxers.started)
    (remuxer,) = remuxers.started
    try:
        remuxer.stdout.feed(ts_source())
        result = await task
        session = env.sessions[result["session_id"]]
        assert transcode._is_fast_live(session)
        assert session["plan"].recording
        await transcode.stop_session(result["session_id"], force=True)
    finally:
        remuxer.stdout.close()


@pytest.mark.parametrize(
    ("route", "seekable"),
    [
        (FakeResponse(b"\0", status=206), True),
        # The whole body for a byte range: ffmpeg's -ss cannot seek it.
        (FakeResponse(b"\0" * 64, status=200), False),
        # Unreachable: the movie's own start reports it, as before.
        (None, True),
    ],
)
def test_a_movie_seeks_when_its_server_serves_byte_ranges(
    env: _Env,
    route: FakeResponse | None,
    seekable: bool,
):
    if route is not None:
        env.web.routes[_MOVIE_URL] = route
    assert transcode._seekable(_MOVIE_URL, "s") is seekable
    (fetch,) = env.web.fetches
    assert fetch.timeout == 10
    assert fetch.headers == {"User-agent": cache.get_user_agent(), "Range": "bytes=0-0"}
    assert testing.dials_only_the_internet(fetch)


def test_a_home_server_s_movie_is_checked_on_the_home_network(env: _Env):
    _save_sources({"id": "h", "name": "Home", "type": "m3u", "url": "http://192.168.1.50/l.m3u"})
    movie = "http://192.168.1.50/movies/1.ts"
    env.web.routes[movie] = FakeResponse(b"\0", status=206)
    assert transcode._seekable(movie, "h")
    (fetch,) = env.web.fetches
    vets = testing.address_vets(fetch)
    assert vets and all(vet(ipaddress.ip_address("192.168.1.87")) for vet in vets)


@pytest.mark.asyncio
async def test_a_movie_that_cannot_seek_plays_as_a_recording_on_the_live_pipeline(
    env: _Env,
    fast_env: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
):
    """Reopened at a position, it would replay from its start; read once, as live is."""
    del fast_env
    env.web.routes[_MOVIE_URL] = FakeResponse(b"\0", status=200)
    remuxers = PopenRecorder()
    install_subprocess(monkeypatch, transcode, popen=remuxers)
    task = asyncio.create_task(transcode.start_transcode(_MOVIE_URL, "movie"))
    await until(lambda: remuxers.started)
    (remuxer,) = remuxers.started
    try:
        assert remuxer.args == fast_start.source_command(
            _MOVIE_URL,
            cache.get_user_agent(),
            "",
            recording_burst_sec=10,
        )
        remuxer.stdout.feed(ts_source())
        result = await task
        session = env.sessions[result["session_id"]]
        assert transcode._is_fast_live(session)
        assert session["plan"].recording
        # Its player offers no seek: one would reach no VOD session.
        assert result["seekable"] is False
        await transcode.stop_session(result["session_id"], force=True)
    finally:
        remuxer.stdout.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("bars_vod", "bars_live"), [("show", "cut"), ("cut", "show")])
async def test_a_movie_played_as_a_recording_cuts_as_movies_are_set_to(
    env: _Env,
    fast_env: BackgroundTasks,
    monkeypatch: pytest.MonkeyPatch,
    bars_vod: cache.BarsMode,
    bars_live: cache.BarsMode,
):
    del fast_env
    cache.save_server_settings(
        {**cache.load_server_settings(), "bars_vod": bars_vod, "bars_live": bars_live},
    )
    env.web.routes[_MOVIE_URL] = FakeResponse(b"\0", status=200)
    remuxers = PopenRecorder()
    install_subprocess(monkeypatch, transcode, popen=remuxers)
    task = asyncio.create_task(transcode.start_transcode(_MOVIE_URL, "movie"))
    await until(lambda: remuxers.started)
    (remuxer,) = remuxers.started
    try:
        remuxer.stdout.feed(ts_source())
        result = await task
        session = env.sessions[result["session_id"]]
        assert transcode._is_fast_live(session)
        assert session["plan"].bars == bars_vod
        await transcode.stop_session(result["session_id"], force=True)
    finally:
        remuxer.stdout.close()


@pytest.mark.asyncio
async def test_a_dropped_recording_is_not_reopened_from_its_start(recovery: _Recovery):
    """Its URL names its start: reconnecting would replay what was already shown."""
    recovery.session["plan"] = replace(recovery.session["plan"], recording=True)
    recovery.upstreams.opened[-1].fail(OSError("reset"))
    await recovery.session["relay"].wait_finished()
    await _check(recovery, 1000, {"input": False, "low": True})
    await _check(recovery, 1002, {"input": False, "low": True})
    assert recovery.launcher.launches == []
    assert len(recovery.upstreams.opened) == 1


@pytest.mark.asyncio
async def test_a_silent_recording_is_not_reopened_from_its_start(recovery: _Recovery):
    recovery.session["plan"] = replace(recovery.session["plan"], recording=True)
    await _check(recovery, 1000, {"input": False, "low": True})
    await _check(recovery, 1002, {"input": False, "low": True})
    assert recovery.launcher.launches == []
    assert len(recovery.upstreams.opened) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("recording", "learned"), [(False, True), (True, False)])
async def test_only_a_broadcast_teaches_its_host_s_burst_gap(
    recovery: _Recovery,
    recording: bool,
    learned: bool,
):
    """A recording is paced by its own remuxer: its gaps are not the host's."""
    session = recovery.session
    session["plan"] = replace(session["plan"], recording=recording)
    host = parse.urlsplit(session["plan"].source_url).netloc
    await _deliver(recovery, 1)
    await _deliver(recovery, 40)
    await transcode.stop_session("recover", force=True)
    assert (host in cache.relay_hints()["recurring_gaps"]) is learned


@pytest.mark.asyncio
async def test_a_recording_s_end_is_its_program_s_not_a_stall(recovery: _Recovery):
    recovery.session["plan"] = replace(recovery.session["plan"], recording=True)
    recovery.upstreams.opened[-1].end()
    await recovery.session["relay"].wait_finished()
    await _check(recovery, 1000, {"input": False, "low": False})
    await _check(recovery, 1002, {"input": False, "low": False})
    assert recovery.launcher.launches == []
    assert recovery.session["process"] is recovery.low


@pytest.mark.asyncio
async def test_a_live_channel_s_end_is_a_stall(recovery: _Recovery):
    assert not recovery.session["plan"].recording
    recovery.upstreams.opened[-1].end()
    await recovery.session["relay"].wait_finished()
    await _check(recovery, 1000, {"input": False, "low": True})
    await _check(recovery, 1002, {"input": False, "low": True})
    assert len(recovery.launcher.launches) == 1


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
