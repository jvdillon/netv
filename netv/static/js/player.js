// IPTV Player Module
// Requires: Hls.js, window.PLAYER_CONFIG

(() => {
  const cfg = window.PLAYER_CONFIG;
  const video = document.getElementById("video");
  const loading = document.getElementById("loading");
  const error = document.getElementById("error");
  const ccBtn = document.getElementById("toggle-cc");
  const settingsMenu = document.getElementById("settings-menu");

  function settingsItems() {
    return [...settingsMenu.querySelectorAll(".settings-item")].filter(
      (item) => !item.classList.contains("hidden"),
    );
  }

  function openSettings() {
    settingsMenu.classList.add("open");
    settingsItems()[0]?.focus();
  }

  function closeSettings() {
    settingsMenu.classList.remove("open");
    document.getElementById("settings-btn")?.focus();
  }

  // State
  let transcodeSessionId = null;
  let currentHls = null;
  let isTranscoding = false;
  let ccEnabled = cfg.captionsEnabled;
  let subtitlePollTimerId = null;
  let transcodedDuration = 0;
  let totalDuration = 0;
  let seekInProgress = false;
  let seekOffset = 0;
  let currentSubtitles = null;
  let activeTrackStates = null;
  let progressPollTimerId = null;
  // The picture's part of each frame ({left, top, width, height} fractions), or null.
  let pictureCrop = null;
  // The viewer's choice for this page: false shows the whole frame, bars included.
  let hideBars = true;
  let cropPollTimerId = null;
  let lastSavedPosition = 0;
  let savePositionTimeout = null;
  let autoMutedByPolicy = false;
  const transcodeSession = new window.NetvPlayback.TranscodeSession(
    cfg.isVod && !cfg.catchup,
  );
  let adaptiveSession = null;
  let adaptivePlayback = null;
  let transcodePlaylist = null;
  let programStart = cfg.programStart || 0;
  let programEnd = cfg.programEnd || 0;
  // Seconds into the archived stream still to skip once they're transcoded
  let pendingCatchupSeek = cfg.catchup ? cfg.catchupSeek || 0 : 0;
  let programRefreshInFlight = false;
  let programRetryAt = 0;
  let castController = null;
  // AirPlay needs Safari's native HLS player; hls.js disables remote playback.
  let nativeHls = false;
  let scrubPercent = null;
  let archiveNavigationInProgress = false;
  // Live streams ride out provider outages, giving up only after this long.
  const LIVE_GIVE_UP_MS = 120000;
  let liveOutageStart = 0;
  let liveReconnects = 0;
  let liveReconnectTimer = null;

  // ============================================================
  // Utilities
  // ============================================================

  function formatTime(seconds) {
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    const s = Math.floor(seconds % 60);
    if (h > 0)
      return `${h}:${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
    return `${m}:${s.toString().padStart(2, "0")}`;
  }

  function parseTime(str) {
    str = str.trim();
    if (!str) return 0;
    const parts = str.split(":").map(Number);
    if (parts.some(Number.isNaN)) return 0;
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    const n = parts[0];
    const duration = timelineDuration();
    if (duration >= 3600 && n * 3600 <= duration) return n * 3600;
    if (n * 60 <= duration) return n * 60;
    return n;
  }

  function parseVttTime(str) {
    const parts = str.split(":");
    if (parts.length === 3)
      return (
        parseFloat(parts[0]) * 3600 + parseFloat(parts[1]) * 60 + parseFloat(parts[2])
      );
    if (parts.length === 2) return parseFloat(parts[0]) * 60 + parseFloat(parts[1]);
    return 0;
  }

  function parseVttCues(vttText) {
    const cues = [];
    const lines = vttText.split("\n");
    let i = 0;
    while (i < lines.length && !lines[i].includes("-->")) i++;
    while (i < lines.length) {
      const line = lines[i];
      if (line.includes("-->")) {
        const [startStr, endStr] = line.split("-->").map((s) => s.trim().split(" ")[0]);
        const start = parseVttTime(startStr);
        const end = parseVttTime(endStr);
        i++;
        const textLines = [];
        while (i < lines.length && lines[i].trim() !== "") {
          textLines.push(lines[i]);
          i++;
        }
        if (textLines.length > 0) cues.push({ start, end, text: textLines.join("\n") });
      }
      i++;
    }
    return cues;
  }

  // ============================================================
  // UI Helpers
  // ============================================================

  function hideLoading() {
    loading.classList.add("hidden");
  }

  function showLoading() {
    loading.classList.remove("hidden");
  }

  function showError() {
    adaptivePlayback?.destroy();
    adaptivePlayback = null;
    hideLoading();
    error.classList.remove("hidden");
  }

  function isLiveStream() {
    return !cfg.isVod && !cfg.catchup && !cfg.handoffRecording;
  }

  function endLiveOutage() {
    if (!liveOutageStart) return;
    liveOutageStart = 0;
    liveReconnects = 0;
    hideLoading();
  }

  // Rebuild live playback with exponential backoff until the stream returns.
  function reconnectLive() {
    if (castController?.active) return;
    const now = Date.now();
    if (!liveOutageStart) liveOutageStart = now;
    if (now - liveOutageStart > LIVE_GIVE_UP_MS) {
      liveOutageStart = 0;
      liveReconnects = 0;
      showError();
      return;
    }
    const delay = Math.min(1000 * 2 ** liveReconnects++, 30000);
    console.warn(`[LIVE] Stream lost, reconnecting in ${delay / 1000}s`);
    showLoading();
    clearTimeout(liveReconnectTimer);
    liveReconnectTimer = setTimeout(() => {
      liveReconnectTimer = null;
      if (castController?.active) return;
      if (isTranscoding || cfg.transcodeMode !== "never") startTranscode();
      else playWithUrl(cfg.directUrl);
    }, delay);
  }

  function updateTranscodeCheck() {
    const check = document.getElementById("tc-check");
    if (check) check.textContent = isTranscoding ? "✓" : "";
  }

  function updateCcButton() {
    ccBtn.classList.toggle("active", ccEnabled);
  }

  function updatePlayIcon() {
    const playIcon = document.getElementById("play-icon");
    const pauseIcon = document.getElementById("pause-icon");
    if (playIcon && pauseIcon) {
      playIcon.classList.toggle("hidden", !video.paused);
      pauseIcon.classList.toggle("hidden", video.paused);
    }
  }

  function updateMuteIcon() {
    const volIcon = document.getElementById("vol-icon");
    const mutedIcon = document.getElementById("muted-icon");
    if (volIcon && mutedIcon) {
      volIcon.classList.toggle("hidden", video.muted);
      mutedIcon.classList.toggle("hidden", !video.muted);
    }
  }

  function updateFullscreenIcon() {
    const fsEnter = document.getElementById("fs-enter");
    const fsExit = document.getElementById("fs-exit");
    const isFs = !!document.fullscreenElement;
    if (fsEnter && fsExit) {
      fsEnter.classList.toggle("hidden", isFs);
      fsExit.classList.toggle("hidden", !isFs);
    }
  }

  function disableCcButton() {
    ccBtn.disabled = true;
    ccBtn.classList.remove("active");
  }

  function enableCcButton() {
    ccBtn.disabled = false;
    updateCcButton();
  }

  // ============================================================
  // HLS Configuration
  // ============================================================

  // Custom cueHandler for CEA-608 caption positioning
  // See: https://github.com/video-dev/hls.js/issues/654
  // hls.js creates each cue only when the following line begins, so a cue can
  // arrive after its time has mostly passed. Each caption shows the screen as
  // broadcast from its start, held up to CAPTION_HOLD_SEC past its end until
  // the next one replaces it. Waiting to fill a roll-up page delayed half the
  // lines by ~2 s, on top of the broadcaster's own live-captioning lag.
  const CAPTION_HOLD_SEC = 6;
  const shownCue = new WeakMap();
  const captionCue = (startTime, endTime, lines) => {
    const cue = new VTTCue(startTime, endTime, lines.join("\n"));
    cue.line = -2;
    cue.align = "center";
    return cue;
  };
  const customCueHandler = {
    newCue(track, startTime, endTime, captionScreen) {
      const lines = [];
      for (let r = 0; r < 15; r++) {
        const row = captionScreen.rows[r];
        let text = "";
        for (let c = 0; c < 32; c++) {
          text += row.chars[c]?.uchar || " ";
        }
        text = text.trim();
        if (text) lines.push(text);
      }
      if (lines.length === 0) return [];
      // Before its track exists hls.js caches cues (track is null); those
      // cannot be held or replaced, so they keep their broadcast timing.
      if (!track) return [captionCue(startTime, endTime, lines)];
      const prev = shownCue.get(track);
      if (prev && prev.startTime < startTime && prev.endTime > startTime) {
        prev.endTime = startTime;
      }
      const cue = captionCue(startTime, endTime + CAPTION_HOLD_SEC, lines);
      shownCue.set(track, cue);
      track.addCue(cue);
      return [cue];
    },
  };

  function createHlsConfig(options = {}) {
    const base = {
      enableWorker: true,
      lowLatencyMode: false,
      enableCEA708Captions: true,
      subtitleDisplay: ccEnabled,
      cueHandler: customCueHandler,
      manifestLoadingRetryDelay: 1000,
      levelLoadingRetryDelay: 1000,
      fragLoadingRetryDelay: 1000,
    };
    if (options.forSeek) {
      return {
        ...base,
        liveSyncDurationCount: 0,
        startPosition: 0,
        manifestLoadingMaxRetry: 30,
        levelLoadingMaxRetry: 30,
        fragLoadingMaxRetry: 30,
      };
    }
    return {
      ...base,
      liveSyncDurationCount: options.isVod ? 0 : 3,
      // A handoff recording is still growing; begin where it was left off.
      startPosition: cfg.handoffRecording
        ? cfg.catchupSeek || 0
        : options.isVod
          ? 0
          : -1,
    };
  }

  // ============================================================
  // Captions
  // ============================================================

  function applyCaptionStyles() {
    const s = cfg.ccStyle || {};
    const hexToRgba = (hex, opacity) => {
      if (hex === "transparent") return "transparent";
      const r = parseInt(hex.slice(1, 3), 16);
      const g = parseInt(hex.slice(3, 5), 16);
      const b = parseInt(hex.slice(5, 7), 16);
      return `rgba(${r},${g},${b},${opacity})`;
    };
    const color = hexToRgba(s.cc_color || "#ffffff", 1);
    const shadow = s.cc_shadow || "0 0 4px black, 0 0 4px black";
    const bg = hexToRgba(s.cc_bg || "#000000", s.cc_bg_opacity || 0.75);
    const size = s.cc_size || "1em";
    const font = s.cc_font || "inherit";
    let style = document.getElementById("cc-style");
    if (!style) {
      style = document.createElement("style");
      style.id = "cc-style";
      document.head.appendChild(style);
    }
    const sizeMultiplier = parseFloat(size) || 1;
    const infoSize = `${2.5 * sizeMultiplier}vh`;
    // The overlay draws captions; the browser's own drawing is kept only for its
    // native fullscreen (iOS), where the overlay cannot show.
    style.textContent = `
      video::cue {
        color: ${color} !important;
        text-shadow: ${shadow} !important;
        background-color: ${bg} !important;
        font-size: ${size} !important;
        font-family: ${font} !important;
      }
      video.overlay-captions::cue {
        color: transparent !important;
        text-shadow: none !important;
        background-color: transparent !important;
      }
      #caption-box .caption-line {
        color: ${color};
        text-shadow: ${shadow};
        background-color: ${bg};
        font-family: ${font};
      }
      #caption-overlay { font-size: calc(min(4.5vh, 3vw) * ${sizeMultiplier}); }
      #info-overlay { font-size: ${infoSize}; max-width: 50em; }
    `;
  }

  // The browser draws each caption cue as one block, so every roll-up line redrew the
  // whole block at once and the line being read leapt from the bottom row to the
  // top. The overlay draws them as a TV does: a new line rolls in at the bottom and
  // the lines above glide up one row.
  const captionOverlay = document.getElementById("caption-overlay");
  const captionBox = document.getElementById("caption-box");
  const CAPTION_LINE_EM = 1.35;
  const CAPTION_ROLL_MS = 250;
  let shownCaption = [];

  function showingCaptionLines() {
    const lines = [];
    for (const track of Array.from(video.textTracks)) {
      if (track.mode !== "showing" || !track.activeCues) continue;
      for (const cue of Array.from(track.activeCues)) {
        // Subtitles may carry WebVTT tags (<i>); the overlay shows their text.
        for (const line of cue.text.replace(/<[^>]*>/g, "").split("\n")) {
          if (line.trim()) lines.push(line);
        }
      }
    }
    return lines;
  }

  function renderCaptions() {
    const lines = showingCaptionLines();
    // Rolled up one row: the screen as shown, less its top line, plus a new one.
    const rolled =
      lines.length > 1 &&
      lines.length === shownCaption.length &&
      lines.slice(0, -1).every((line, i) => line === shownCaption[i + 1]);
    const drawn = rolled ? [shownCaption[0], ...lines] : lines;
    captionBox.replaceChildren(
      ...drawn.map((text) => {
        const line = document.createElement("div");
        line.className = "caption-line";
        line.textContent = text;
        return line;
      }),
    );
    captionOverlay.style.height = `${lines.length * CAPTION_LINE_EM}em`;
    captionOverlay.classList.toggle("hidden", lines.length === 0);
    captionBox.style.transition = "none";
    captionBox.style.transform = "translateY(0)";
    if (rolled) {
      // Start a frame later, so the browser draws the old position first.
      requestAnimationFrame(() => {
        captionBox.style.transition = `transform ${CAPTION_ROLL_MS}ms ease-out`;
        captionBox.style.transform = `translateY(-${CAPTION_LINE_EM}em)`;
      });
    }
    shownCaption = lines;
  }

  const watchedCaptionTracks = new WeakSet();
  function watchCaptionTrack(track) {
    if (watchedCaptionTracks.has(track)) return;
    watchedCaptionTracks.add(track);
    track.addEventListener("cuechange", renderCaptions);
  }
  video.classList.add("overlay-captions");
  // iOS plays fullscreen in its own player, which shows only the browser's captions.
  video.addEventListener("webkitbeginfullscreen", () => {
    video.classList.remove("overlay-captions");
  });
  video.addEventListener("webkitendfullscreen", () => {
    video.classList.add("overlay-captions");
  });

  // With no language chosen, follow the browser's: broadcasts often carry a second
  // language (CC3), and whichever caption channel arrives first would otherwise win.
  function captionLanguage() {
    return cfg.ccLang || (navigator.language || "en").slice(0, 2).toLowerCase();
  }

  function getPreferredSubtitleTrack(tracks) {
    const prefLang = captionLanguage();
    if (tracks.length === 0) return 0;
    // Handle CC1-CC4 (CEA-608 channels)
    if (/^cc[1-4]$/i.test(prefLang)) {
      const ccNum = prefLang.toUpperCase();
      const idx = tracks.findIndex((t) =>
        (t.name || t.label || "").toUpperCase().includes(ccNum),
      );
      if (idx >= 0) return idx;
      // Fallback: CC1 is usually index 0, CC2 is index 1, etc.
      const num = parseInt(prefLang.slice(2), 10) - 1;
      return num < tracks.length ? num : 0;
    }
    const langNames = {
      en: "english",
      es: "spanish",
      fr: "french",
      de: "german",
      it: "italian",
      pt: "portuguese",
      ja: "japanese",
      ko: "korean",
      zh: "chinese",
    };
    let idx = tracks.findIndex((t) => t.lang?.toLowerCase().startsWith(prefLang));
    if (idx >= 0) return idx;
    const prefName = langNames[prefLang];
    if (prefName) {
      idx = tracks.findIndex(
        (t) =>
          (t.name || t.label) && (t.name || t.label).toLowerCase().includes(prefName),
      );
      if (idx >= 0) return idx;
    }
    return 0;
  }

  function applyCaptionsSetting() {
    const tracks = Array.from(video.textTracks).filter(
      (t) => (t.kind === "subtitles" || t.kind === "captions") && t.mode !== "disabled",
    );
    if (!ccEnabled) {
      tracks.forEach((t) => {
        t.mode = "hidden";
      });
      return;
    }
    if (tracks.length === 0) return;
    const prefLang = captionLanguage();
    const langNames = {
      en: "english",
      es: "spanish",
      fr: "french",
      de: "german",
      it: "italian",
      pt: "portuguese",
      ja: "japanese",
      ko: "korean",
      zh: "chinese",
    };
    let preferredIdx = 0;
    if (prefLang) {
      const idx = tracks.findIndex((t) =>
        t.language?.toLowerCase().startsWith(prefLang),
      );
      if (idx >= 0) preferredIdx = idx;
      else {
        const prefName = langNames[prefLang];
        if (prefName) {
          const nameIdx = tracks.findIndex((t) =>
            t.label?.toLowerCase().includes(prefName),
          );
          if (nameIdx >= 0) preferredIdx = nameIdx;
        }
      }
    }
    tracks.forEach((t, i) => {
      const mode = i === preferredIdx ? "showing" : "hidden";
      if (t.mode !== mode) t.mode = mode;
    });
  }

  // Chrome can switch a newly added caption channel to showing on its own, so a
  // broadcast with CC1 and CC3 rendered both languages at once. One showing track
  // (the preferred one, or the viewer's pick) is left alone; with CC off it is a
  // pick from the browser's own caption menu, so CC turns on.
  video.textTracks.addEventListener("change", () => {
    renderCaptions();
    const showing = Array.from(video.textTracks).filter(
      (t) => (t.kind === "subtitles" || t.kind === "captions") && t.mode === "showing",
    );
    if (showing.length === 1 && !ccEnabled) {
      ccEnabled = true;
      updateCcButton();
    } else if (showing.length > 1) {
      applyCaptionsSetting();
    }
  });

  video.textTracks.addEventListener("addtrack", (e) => {
    if (e.track.kind === "captions" || e.track.kind === "subtitles") {
      watchCaptionTrack(e.track);
      applyCaptionsSetting();
      if (ccBtn.disabled) enableCcButton();
    }
  });

  function startSubtitlePolling(subtitles, prefIdx) {
    if (subtitlePollTimerId) {
      clearInterval(subtitlePollTimerId);
      clearTimeout(subtitlePollTimerId);
      subtitlePollTimerId = null;
    }
    if (activeTrackStates && activeTrackStates.length === subtitles.length) {
      for (const ts of activeTrackStates) {
        if (ts.track.mode === "disabled") ts.track.mode = "hidden";
        const cues = ts.track.cues;
        if (cues) while (cues.length > 0) ts.track.removeCue(cues[0]);
        ts.addedCues.clear();
        ts.retryCount = 0;
      }
    } else {
      for (let i = 0; i < video.textTracks.length; i++) {
        video.textTracks[i].mode = "disabled";
      }
      activeTrackStates = subtitles.map((sub) => ({
        url: sub.url,
        track: video.addTextTrack("subtitles", sub.label, sub.lang),
        addedCues: new Set(),
        retryCount: 0,
      }));
    }
    activeTrackStates.forEach((ts, i) => {
      ts.track.mode = ccEnabled && i === prefIdx ? "showing" : "hidden";
    });

    const poll = async () => {
      for (let i = 0; i < activeTrackStates.length; i++) {
        const ts = activeTrackStates[i];
        if (ts.retryCount > 120) continue;
        try {
          const resp = await fetch(`${ts.url}?t=${Date.now()}`);
          if (!resp.ok) {
            ts.retryCount++;
            continue;
          }
          const vtt = await resp.text();
          const cues = parseVttCues(vtt);
          for (const cue of cues) {
            const key = `${cue.start}-${cue.end}`;
            if (!ts.addedCues.has(key)) {
              try {
                ts.track.addCue(new VTTCue(cue.start, cue.end, cue.text));
                ts.addedCues.add(key);
              } catch {}
            }
          }
          ts.retryCount = 0;
        } catch {
          ts.retryCount++;
        }
      }
    };

    let pollCount = 0;
    const doPoll = async () => {
      await poll();
      pollCount++;
      subtitlePollTimerId =
        pollCount < 20 ? setTimeout(doPoll, 500) : setInterval(poll, 5000);
    };
    doPoll();
  }

  // ============================================================
  // Position Tracking
  // ============================================================

  function savePosition() {
    if (castController?.active) return;
    const actualTime = video.currentTime + seekOffset;
    if (!cfg.isVod || cfg.catchup || actualTime < 5) return;
    if (video.currentTime < 1 && seekOffset > 0) return;
    if (Math.abs(actualTime - lastSavedPosition) < 5) return;
    lastSavedPosition = actualTime;
    const data = JSON.stringify({
      ref: cfg.streamRef,
      position: actualTime,
      duration: totalDuration,
    });
    if (document.visibilityState === "hidden") {
      navigator.sendBeacon(
        "/api/watch-position",
        new Blob([data], { type: "application/json" }),
      );
    } else {
      fetch("/api/watch-position", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: data,
      });
    }
  }

  // Where a movie or episode resumes: this page's last saved position, else the server's.
  // An archive opens at its own start instead.
  function resumePosition() {
    if (!cfg.isVod || cfg.catchup) return 0;
    const saved = lastSavedPosition || cfg.serverResumePosition || 0;
    return saved > 5 ? saved : 0;
  }

  // A transcode starts where the player asked, so its playlist begins there; one shared
  // with another viewer plays where it is, and is sought to the position.
  function restorePosition() {
    const saved = resumePosition();
    if (!saved) return;
    if (!transcodeSessionId) {
      video.currentTime = saved;
      return;
    }
    if (saved >= seekOffset && saved <= seekOffset + transcodedDuration)
      video.currentTime = saved - seekOffset;
    else handleSeekToPosition(saved);
  }

  function setupPositionTracking() {
    if (!cfg.isVod) return;
    video.addEventListener("timeupdate", () => {
      if (savePositionTimeout) return;
      savePositionTimeout = setTimeout(() => {
        savePosition();
        savePositionTimeout = null;
      }, 10000);
    });
    video.addEventListener("pause", savePosition);
    video.addEventListener("ended", savePosition);
    video.addEventListener("ended", () => {
      if (autoNextEnabled && cfg.nextEpisodeUrl)
        window.location.href = cfg.nextEpisodeUrl;
    });
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") savePosition();
    });
  }

  // ============================================================
  // Live DVR Resume
  // ============================================================

  // MSE reports seekable as [0, duration] for live streams, so the
  // retained window must come from the active playlist's first
  // fragment. Native HLS (Safari) reports the real window in seekable.
  function liveWindowStart() {
    if (currentHls) {
      const levels = currentHls.levels || [];
      const level =
        levels[currentHls.currentLevel] || levels[currentHls.loadLevel] || levels[0];
      const fragments = level?.details?.fragments;
      if (fragments?.length && Number.isFinite(fragments[0].start)) {
        return fragments[0].start;
      }
      return null;
    }
    return video.seekable.length ? video.seekable.start(0) : null;
  }

  // Playback position of the live edge: what plays when fully caught up.
  function liveEdge() {
    if (currentHls) {
      return Number.isFinite(currentHls.liveSyncPosition)
        ? currentHls.liveSyncPosition
        : null;
    }
    return video.seekable.length ? video.seekable.end(video.seekable.length - 1) : null;
  }

  // The server keeps recording while paused, within the DVR retention
  // window (cfg.liveDvrMins). If the paused position has fallen out of
  // the window by resume time, continue at the oldest available
  // position instead of jumping to the live edge.
  function setupLiveDvrResume() {
    if (cfg.isVod || !cfg.liveDvrMins) return;

    let pausedDuringSession = false;
    video.addEventListener("pause", () => {
      pausedDuringSession = true;
    });
    video.addEventListener("play", () => {
      if (!pausedDuringSession) return;
      const start = liveWindowStart();
      if (start === null || video.currentTime >= start) return;
      video.currentTime = start + 0.1;
    });
  }

  // ============================================================
  // Live Program Timeline
  // ============================================================

  // Live progress spans the scheduled EPG program, not the DVR segment
  // window: elapsed and remaining come from the program's start and
  // stop times, so pausing or rewinding moves the position back through
  // the program instead of restarting a segment counter.
  function hasLiveProgram() {
    return !cfg.isVod && programEnd > programStart;
  }

  // Wall-clock time of the frame on screen. Live playback trails the
  // broadcast by however far the current position sits behind the live
  // edge, which is also how a paused picture keeps its place.
  function playbackWallClock() {
    const now = Date.now() / 1000;
    const edge = liveEdge();
    if (edge === null || !Number.isFinite(video.currentTime)) return now;
    return now - Math.max(0, edge - video.currentTime);
  }

  // Seek to a moment of the broadcast. Moments older than the DVR holds
  // come from the upstream archive when the channel keeps one.
  function seekToWallClock(target) {
    const edge = liveEdge();
    const start = liveWindowStart();
    const now = Date.now() / 1000;
    const oldestHeld = edge === null || start === null ? now : now - (edge - start);
    if (cfg.catchupDays > 0 && target < oldestHeld - 5 && target >= archiveStart()) {
      openArchiveAt(target);
      return;
    }
    if (edge === null) return;
    const oldest = start === null ? 0 : start + 0.1;
    const position = edge - (Date.now() / 1000 - target);
    video.currentTime = Math.min(Math.max(position, oldest), edge);
  }

  // ============================================================
  // Catchup (upstream archive)
  // ============================================================

  // Oldest moment the upstream archive still holds, with a minute of margin.
  function archiveStart() {
    return Date.now() / 1000 - cfg.catchupDays * 86400 + 60;
  }

  // Reopen the channel at a moment of the broadcast: the upstream serves
  // an archive from any minute, which is how catchup seeks outside what's
  // already transcoded (archives can't be byte-seeked).
  async function openArchiveAt(target) {
    if (archiveNavigationInProgress) return;
    archiveNavigationInProgress = true;
    video.pause();
    showLoading();
    try {
      // Release the upstream connection before the next page starts probing.
      await cleanupTranscode();
      const base = cfg.liveUrl;
      // A handoff recording's channel has no archive: anything past it is live.
      const live =
        target >= Date.now() / 1000 - 30 || (cfg.handoffRecording && !cfg.catchupDays);
      window.location.href = live
        ? base
        : `${base}?start=${Math.floor(Math.max(target, archiveStart()))}`;
    } catch (e) {
      archiveNavigationInProgress = false;
      console.error("[CATCHUP] Could not release the previous stream:", e);
      showError();
    }
  }

  function hasCatchupProgram() {
    return cfg.catchup && programEnd > programStart;
  }

  // Broadcast time of the frame on screen.
  function catchupClock() {
    return cfg.catchupStart + seekOffset + (video.currentTime || 0);
  }

  function seekCatchup(target) {
    pendingCatchupSeek = 0;
    const loadedEnd =
      cfg.catchupStart + seekOffset + Math.max(0, transcodedDuration - 2);
    // A handoff recording holds nothing before its start, so earlier seeks stop there.
    const loadedStart = cfg.handoffRecording
      ? -Infinity
      : cfg.catchupStart + seekOffset;
    if (target >= loadedStart && target <= loadedEnd) {
      video.currentTime = Math.max(0, target - cfg.catchupStart - seekOffset);
      return;
    }
    return openArchiveAt(target);
  }

  function skip(seconds) {
    if (hasLiveProgram()) seekToWallClock(playbackWallClock() + seconds);
    else if (hasCatchupProgram()) seekCatchup(catchupClock() + seconds);
    else video.currentTime += seconds;
  }

  function applyPendingCatchupSeek() {
    if (pendingCatchupSeek <= 0 || transcodedDuration < pendingCatchupSeek + 2) return;
    video.currentTime = pendingCatchupSeek - seekOffset;
    pendingCatchupSeek = 0;
  }

  function setupCatchup() {
    if (!cfg.catchup) return;
    document.getElementById("go-live-btn")?.addEventListener("click", (e) => {
      e.preventDefault();
      openArchiveAt(Date.now() / 1000);
    });
    // Carry on with whatever aired next, or rejoin live once caught up.
    video.addEventListener("ended", () =>
      openArchiveAt(Math.max(programEnd, catchupClock())),
    );
  }

  // ============================================================
  // Handoff (resume on another device)
  // ============================================================

  // Recordings are played directly, so how much is seekable comes from the
  // growing playlist rather than transcode progress.
  function recordingDuration() {
    const details =
      currentHls?.levels?.[currentHls.currentLevel]?.details ||
      currentHls?.levels?.[0]?.details;
    if (details && Number.isFinite(details.totalduration)) return details.totalduration;
    return video.seekable.length ? video.seekable.end(video.seekable.length - 1) : 0;
  }

  function setupHandoffRecording() {
    if (!cfg.handoffRecording) return;
    const update = () => {
      transcodedDuration = recordingDuration();
      applyPendingCatchupSeek();
    };
    for (const event of [
      "loadedmetadata",
      "durationchange",
      "progress",
      "timeupdate",
    ]) {
      video.addEventListener(event, update);
    }
  }

  // Broadcast moment on screen, including a catchup seek still waiting to apply.
  function handoffPosition() {
    if (!cfg.catchup) return playbackWallClock();
    return pendingCatchupSeek > 0
      ? cfg.catchupStart + pendingCatchupSeek
      : catchupClock();
  }

  function handoffReport() {
    return JSON.stringify({
      stream_id: cfg.streamId,
      position: handoffPosition(),
      handoff_id: cfg.handoffId || "",
    });
  }

  // Tell the server where this channel is playing, and when the page goes
  // away, so another device can offer to pick it up from the same moment.
  function setupHandoff() {
    if (cfg.streamType !== "live") return;
    let started = false;
    const report = () => {
      if (!started || castController?.active) return;
      fetch("/api/handoff/watch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: handoffReport(),
      }).catch(() => {});
    };
    video.addEventListener("playing", () => {
      if (started) return;
      started = true;
      report();
    });
    setInterval(report, 15000);
    window.addEventListener("pagehide", () => {
      if (!started || castController?.active) return;
      navigator.sendBeacon(
        "/api/handoff/stop",
        new Blob([handoffReport()], { type: "application/json" }),
      );
    });
  }

  // The guide only supplies the program that was on at page load, so
  // pull the next one once its stop time passes; a gap in the listings
  // is retried at a slow cadence.
  async function refreshProgram() {
    const now = Date.now() / 1000;
    if (programRefreshInFlight || !cfg.streamId || now < programRetryAt) return;
    programRefreshInFlight = true;
    programRetryAt = now + 30;
    try {
      const resp = await fetch(`/api/live/program/${encodeURIComponent(cfg.streamId)}`);
      if (!resp.ok) return;
      const data = await resp.json();
      if (!data.end || data.end <= Date.now() / 1000) return;
      programStart = data.start;
      programEnd = data.end;
      const title = document.getElementById("program-title");
      if (title) title.textContent = data.title ? ` \u2014 ${data.title}` : "";
      const desc = document.getElementById("program-desc");
      if (desc) {
        desc.textContent = data.desc || "";
        desc.classList.toggle("hidden", !data.desc);
      }
      updateProgress();
    } catch {
      // Keep the current listing and try again on a later tick.
    } finally {
      programRefreshInFlight = false;
    }
  }

  function setupLiveProgram() {
    if (cfg.isVod) return;
    const container = document.getElementById("progress-container");
    const startOver = document.getElementById("start-over-btn");
    startOver?.addEventListener("click", () => {
      openArchiveAt(programStart);
    });
    // Wall-clock driven, so the bar keeps up while paused or stalled.
    const tick = () => {
      // Channels the guide knows nothing about stay off the timeline.
      if (programEnd && Date.now() / 1000 >= programEnd) refreshProgram();
      container?.classList.toggle("hidden", !hasLiveProgram());
      if (hasLiveProgram()) updateProgress();
      // The upstream archive only reaches back catchupDays
      const archiveStart = Date.now() / 1000 - cfg.catchupDays * 86400;
      startOver?.classList.toggle(
        "hidden",
        !hasLiveProgram() || programStart < archiveStart,
      );
    };
    tick();
    setInterval(tick, 1000);
  }

  // ============================================================
  // Progress Bar
  // ============================================================

  function renderProgress(pct, currentText, rightText) {
    const played = document.getElementById("progress-played");
    const handle = document.getElementById("progress-handle");
    const timeCurrent = document.getElementById("time-current");
    const timeDuration = document.getElementById("time-duration");
    if (played) played.style.width = `${pct}%`;
    if (handle) handle.style.left = `${pct}%`;
    if (timeCurrent) timeCurrent.textContent = currentText;
    if (timeDuration) timeDuration.textContent = rightText;
    const slider = document.getElementById("progress-seek");
    if (slider) {
      if (scrubPercent === null) slider.value = pct;
      slider.setAttribute("aria-valuetext", currentText);
    }
  }

  function timelineDuration() {
    if (hasCatchupProgram() || hasLiveProgram()) return programEnd - programStart;
    const duration = totalDuration || video.duration || 0;
    return Number.isFinite(duration) ? duration : 0;
  }

  // Shade the part of the program the DVR can still seek to.
  function renderDvrWindow(length) {
    const buffered = document.getElementById("progress-buffered");
    if (!buffered) return;
    const edge = liveEdge();
    const start = liveWindowStart();
    const now = Date.now() / 1000;
    const live = Math.min(Math.max(now - programStart, 0), length);
    const oldest =
      edge === null || start === null
        ? live
        : Math.min(Math.max(now - (edge - start) - programStart, 0), length);
    buffered.style.left = `${(oldest / length) * 100}%`;
    buffered.style.width = `${((live - oldest) / length) * 100}%`;
  }

  // Shade the part of an archived program that's transcoded and seekable.
  function renderArchiveWindow(length) {
    const buffered = document.getElementById("progress-buffered");
    if (!buffered) return;
    const clamp = (t) => Math.min(Math.max(t - programStart, 0), length);
    const from = clamp(cfg.catchupStart + seekOffset);
    const to = clamp(cfg.catchupStart + seekOffset + transcodedDuration);
    buffered.style.left = `${(from / length) * 100}%`;
    buffered.style.width = `${((to - from) / length) * 100}%`;
  }

  function updateProgress() {
    if (scrubPercent !== null) {
      const length = timelineDuration();
      const elapsed = (length * scrubPercent) / 100;
      renderProgress(
        scrubPercent,
        formatTime(elapsed),
        hasCatchupProgram() || hasLiveProgram()
          ? `-${formatTime(length - elapsed)}`
          : formatTime(length),
      );
      return;
    }
    if (hasCatchupProgram()) {
      const length = programEnd - programStart;
      const elapsed = Math.min(Math.max(catchupClock() - programStart, 0), length);
      renderProgress(
        (elapsed / length) * 100,
        formatTime(elapsed),
        `-${formatTime(length - elapsed)}`,
      );
      renderArchiveWindow(length);
      return;
    }
    if (hasLiveProgram()) {
      const length = programEnd - programStart;
      const elapsed = Math.min(Math.max(playbackWallClock() - programStart, 0), length);
      renderProgress(
        (elapsed / length) * 100,
        formatTime(elapsed),
        `-${formatTime(length - elapsed)}`,
      );
      renderDvrWindow(length);
      return;
    }
    const duration = totalDuration || video.duration || 0;
    if (!duration) return;
    const currentTime = video.currentTime + seekOffset;
    renderProgress(
      (currentTime / duration) * 100,
      formatTime(currentTime),
      formatTime(duration),
    );
  }

  // ============================================================
  // Progress Polling
  // ============================================================

  function startProgressPolling() {
    if (progressPollTimerId) clearInterval(progressPollTimerId);
    const poll = async () => {
      if (!transcodeSessionId) return;
      try {
        const resp = await fetch(`/transcode/progress/${transcodeSessionId}`);
        if (resp.ok) {
          const data = await resp.json();
          transcodedDuration = data.duration || 0;
          applyPendingCatchupSeek();
        }
      } catch {}
    };
    poll();
    progressPollTimerId = setInterval(poll, 2000);
  }

  function stopProgressPolling() {
    if (progressPollTimerId) {
      clearInterval(progressPollTimerId);
      progressPollTimerId = null;
    }
  }

  // ============================================================
  // Black Bars
  // ============================================================

  // Sizes the video so only its picture shows, centered in the player: the bars
  // overflow the container, and the picture keeps its own shape. maxWidth lifts the
  // page's base cap of a video at its container's width, which would shrink a
  // pillarboxed frame back inside the player and shift its picture off center.
  function applyPictureCrop() {
    const crop = hideBars ? pictureCrop : null;
    document.getElementById("menu-bars")?.classList.toggle("hidden", !pictureCrop);
    const check = document.getElementById("bars-check");
    if (check) check.textContent = hideBars ? "✓" : "";
    if (!crop || !video.videoWidth || !video.videoHeight) {
      for (const name of ["position", "left", "top", "width", "height", "maxWidth"]) {
        video.style[name] = "";
      }
      return;
    }
    const box = video.parentElement.getBoundingClientRect();
    const aspect = (video.videoWidth * crop.width) / (video.videoHeight * crop.height);
    const shownWidth = Math.min(box.width, box.height * aspect);
    const shownHeight = shownWidth / aspect;
    const width = shownWidth / crop.width;
    const height = shownHeight / crop.height;
    Object.assign(video.style, {
      position: "absolute",
      maxWidth: "none",
      width: `${width}px`,
      height: `${height}px`,
      left: `${(box.width - shownWidth) / 2 - crop.left * width}px`,
      top: `${(box.height - shownHeight) / 2 - crop.top * height}px`,
    });
  }

  function setupPictureCrop() {
    window.addEventListener("resize", applyPictureCrop);
    for (const event of ["loadedmetadata", "resize"]) {
      video.addEventListener(event, applyPictureCrop);
    }
  }

  // The server learns where the bars are as the transcode decodes; poll until the
  // session ends. A null report means it has not seen enough yet.
  function startCropPolling() {
    stopCropPolling();
    const poll = async () => {
      if (!transcodeSessionId) return;
      // An answer is for the session and polling that asked; a restart replaces both.
      const asked = { session: transcodeSessionId, timer: cropPollTimerId };
      try {
        const resp = await fetch(`/transcode/crop/${asked.session}`);
        if (!resp.ok) return;
        const { crop } = await resp.json();
        if (transcodeSessionId !== asked.session || cropPollTimerId !== asked.timer)
          return;
        if (!crop) return;
        const full =
          crop.left === 0 && crop.top === 0 && crop.width === 1 && crop.height === 1;
        pictureCrop = full ? null : crop;
        applyPictureCrop();
      } catch {}
    };
    cropPollTimerId = setInterval(poll, 2000);
    poll();
  }

  function stopCropPolling() {
    if (cropPollTimerId) {
      clearInterval(cropPollTimerId);
      cropPollTimerId = null;
    }
    pictureCrop = null;
    applyPictureCrop();
  }

  // ============================================================
  // Transcode Management
  // ============================================================

  async function cleanupTranscode() {
    if (document.pictureInPictureElement === video && !castController?.active) return;
    adaptivePlayback?.destroy();
    adaptivePlayback = null;
    adaptiveSession = null;
    transcodePlaylist = null;
    stopProgressPolling();
    stopCropPolling();
    if (subtitlePollTimerId) {
      clearInterval(subtitlePollTimerId);
      subtitlePollTimerId = null;
    }
    if (currentHls) {
      currentHls.destroy();
      currentHls = null;
    }
    transcodedDuration = 0;
    totalDuration = 0;
    seekInProgress = false;
    seekOffset = 0;
    currentSubtitles = null;
    activeTrackStates = null;
    document.getElementById("menu-jump")?.classList.add("hidden");
    document.getElementById("seek-container").classList.add("hidden");
    await transcodeSession.stop();
    transcodeSessionId = null;
  }

  function cleanupTranscodeSync() {
    if (document.pictureInPictureElement === video || castController?.browserActive)
      return;
    adaptivePlayback?.destroy();
    adaptivePlayback = null;
    stopProgressPolling();
    stopCropPolling();
    if (subtitlePollTimerId) {
      clearInterval(subtitlePollTimerId);
      subtitlePollTimerId = null;
    }
    if (currentHls) {
      currentHls.destroy();
      currentHls = null;
    }
    transcodeSession.close();
    transcodeSessionId = null;
  }

  // A VOD transcode that stops mid-play (ffmpeg exited, or segments played long ago
  // were deleted) restarts at the current position; repeated failures give up.
  let vodRecoveries = [];
  function recoverVod() {
    const now = Date.now();
    vodRecoveries = vodRecoveries.filter((t) => now - t < 60000);
    if (!transcodeSessionId || vodRecoveries.length >= 2) {
      showError();
      return;
    }
    vodRecoveries.push(now);
    const position = seekOffset + (video.currentTime || 0);
    console.warn("[VOD] Stream stopped; restarting at", position);
    seekInProgress = false;
    handleSeekToPosition(position);
  }

  async function handleSeekToPosition(targetTime) {
    // Upstream archives can't be byte-seeked, so a server-side seek would
    // re-read the recording from its start; reopen the archive instead.
    if (cfg.catchup) {
      seekCatchup(cfg.catchupStart + targetTime);
      return true;
    }
    if (!transcodeSessionId || seekInProgress) return false;
    seekInProgress = true;
    showLoading();
    error.classList.add("hidden");
    video.pause();
    video.src = "";
    if (subtitlePollTimerId) {
      clearInterval(subtitlePollTimerId);
      clearTimeout(subtitlePollTimerId);
      subtitlePollTimerId = null;
    }
    if (currentHls) {
      currentHls.destroy();
      currentHls = null;
    }
    try {
      const resp = await fetch(
        `/transcode/seek/${transcodeSessionId}?time=${targetTime}`,
      );
      if (!resp.ok) throw new Error(`Seek failed: ${resp.status}`);
      transcodedDuration = 0;
      seekOffset = targetTime;
      if (nativeHls) {
        video.disableRemotePlayback = false;
        video.src = `/transcode/${transcodeSessionId}/stream.m3u8`;
        video.addEventListener(
          "loadedmetadata",
          () => {
            hideLoading();
            seekInProgress = false;
            savePosition();
            video.play().catch(() => {});
          },
          { once: true },
        );
        return true;
      }
      const hls = new Hls(createHlsConfig({ forSeek: true }));
      currentHls = hls;

      hls.on(Hls.Events.MANIFEST_PARSED, () => {
        hideLoading();
        error.classList.add("hidden");
        seekInProgress = false;
        savePosition();
        if (currentSubtitles && currentSubtitles.length > 0) {
          startSubtitlePolling(
            currentSubtitles,
            getPreferredSubtitleTrack(currentSubtitles),
          );
        }
        video.play().catch(() => {});
      });

      let recoveryAttempts = 0;
      hls.on(Hls.Events.ERROR, (_event, data) => {
        if (data.fatal) {
          recoveryAttempts++;
          if (recoveryAttempts <= 3 && data.type === Hls.ErrorTypes.NETWORK_ERROR) {
            hls.startLoad();
          } else if (
            recoveryAttempts <= 3 &&
            data.type === Hls.ErrorTypes.MEDIA_ERROR
          ) {
            hls.recoverMediaError();
          } else {
            console.error("[SEEK] HLS error:", data);
            recoverVod();
          }
        }
      });

      hls.loadSource(`/transcode/${transcodeSessionId}/stream.m3u8`);
      hls.attachMedia(video);
      return true;
    } catch (e) {
      console.error("[SEEK] Error:", e);
      seekInProgress = false;
      showError();
      return false;
    }
  }

  async function startTranscode(onError) {
    showLoading();
    try {
      await cleanupTranscode();
      if (castController?.active) return;
      // Archived programs are finite and seekable, so they play like a movie
      const contentType = cfg.catchup ? "movie" : cfg.streamType;
      let url =
        "/transcode/start?ref=" +
        encodeURIComponent(cfg.streamRef) +
        "&content_type=" +
        contentType;
      if (cfg.seriesId) url += `&series_id=${cfg.seriesId}`;
      if (cfg.episodeId) url += `&episode_id=${cfg.episodeId}`;
      if (cfg.seriesName) url += `&series_name=${encodeURIComponent(cfg.seriesName)}`;
      if (cfg.deinterlaceFallback !== undefined)
        url += `&deinterlace_fallback=${cfg.deinterlaceFallback ? "1" : "0"}`;
      if (cfg.sourceId) url += `&source_id=${encodeURIComponent(cfg.sourceId)}`;
      // This player holds live playback for its own lead (playWhenBuffered).
      if (!cfg.isVod) url += "&min_segments=1";
      const position = resumePosition();
      if (position) url += `&position=${position}`;
      const data = await transcodeSession.start(url);
      if (!data) return;
      transcodeSessionId = data.session_id;
      startCropPolling();
      transcodePlaylist = data.playlist;
      const playlistPath = new URL(data.playlist, window.location.href).pathname;
      adaptiveSession = !cfg.isVod && playlistPath.endsWith("/low.m3u8") ? data : null;
      isTranscoding = true;
      updateTranscodeCheck();
      totalDuration = data.duration || 0;
      seekOffset = data.seek_offset || 0;
      transcodedDuration = data.transcoded_duration || 0;
      currentSubtitles = data.subtitles || null;
      if (cfg.isVod) {
        document.getElementById("menu-jump")?.classList.remove("hidden");
        document.getElementById("progress-container")?.classList.remove("hidden");
        const duration = timelineDuration();
        if (duration > 0) {
          document.getElementById("seek-duration").textContent =
            `/ ${formatTime(duration)}`;
          document.getElementById("time-duration").textContent = formatTime(duration);
        }
        enableCcButton();
      }
      // The caption master declares the embedded CEA-608 channel, so the player
      // offers CC at load instead of waiting for the first decoded cue.
      playWithUrl(
        adaptiveSession?.caption_playlist || data.master_playlist || data.playlist,
        onError,
        data.subtitles,
      );
    } catch (e) {
      console.error("[TC] Error:", e);
      if (onError) onError();
      else if (isLiveStream()) reconnectLive();
      else showError();
    }
  }

  // ============================================================
  // Playback
  // ============================================================

  function playWithUrl(url, onError, subtitles) {
    showLoading();
    adaptivePlayback?.destroy();
    adaptivePlayback = null;
    const useHls =
      !nativeHls &&
      Hls.isSupported() &&
      (url.includes(".m3u8") || url.includes("/live/") || url.includes("/transcode"));
    if (!useHls) {
      video.disableRemotePlayback = false;
      // Native HLS without download telemetry stays on the safe initial rendition.
      video.src = adaptiveSession
        ? adaptiveSession.caption_playlist || adaptiveSession.playlist
        : url;
      if (adaptiveSession) startAdaptivePlayback(null);
      video.addEventListener(
        "loadedmetadata",
        () => {
          endLiveOutage();
          hideLoading();
          error.classList.add("hidden");
          if (video.textTracks.length === 0 && !adaptiveSession?.caption_playlist)
            disableCcButton();
          applyCaptionsSetting();
          restorePosition();
          if (transcodeSessionId && !adaptiveSession) startProgressPolling();
          startPlayback();
        },
        { once: true },
      );
      video.addEventListener(
        "error",
        () => {
          if (onError) onError();
          else if (isLiveStream()) reconnectLive();
          else showError();
        },
        { once: true },
      );
      return;
    }

    const adaptiveBufferSeconds = window.NetvPlayback.playbackBufferSeconds(
      adaptiveSession?.playback_buffer_seconds,
    );
    const hls = new Hls({
      ...createHlsConfig({ isVod: cfg.isVod }),
      ...(adaptiveSession
        ? {
            liveSyncDuration: adaptiveBufferSeconds,
            liveSyncDurationCount: undefined,
            maxBufferLength: Math.max(30, adaptiveBufferSeconds),
            // Request each next segment by blocking reload (?blocking=1 below) instead of
            // polling, so it arrives as soon as the server lists it.
            lowLatencyMode: true,
          }
        : {}),
    });
    const source =
      adaptiveSession &&
      (url === adaptiveSession.master_playlist ||
        url === adaptiveSession.caption_playlist)
        ? `${url}${url.includes("?") ? "&" : "?"}blocking=1`
        : url;
    currentHls = hls;
    let recoveryAttempts = 0;
    let hasLoaded = false;

    if (adaptiveSession) {
      // Older servers can supply low.m3u8 without a master; keep their session
      // alive but do not request upgrades that cannot be switched safely.
      startAdaptivePlayback(adaptiveSession.master_playlist ? hls : null);
    }

    // Timeout for initial load (Auto mode only)
    let loadTimeout = null;
    if (onError) {
      loadTimeout = setTimeout(() => {
        if (!hasLoaded) {
          console.log("[AUTO] Load timeout, triggering transcode");
          hls.destroy();
          currentHls = null;
          onError();
        }
      }, 10000);
    }

    // Check for missing audio (Auto mode only)
    if (onError) {
      let audioChecked = false;
      video.addEventListener("timeupdate", function checkAudio() {
        if (audioChecked || video.currentTime < 1) return;
        audioChecked = true;
        video.removeEventListener("timeupdate", checkAudio);
        let hasAudio = false;
        if (typeof video.webkitAudioDecodedByteCount !== "undefined") {
          hasAudio = video.webkitAudioDecodedByteCount > 0;
        } else if (typeof video.mozHasAudio !== "undefined") {
          hasAudio = video.mozHasAudio;
        } else if (video.audioTracks && video.audioTracks.length > 0) {
          hasAudio = true;
        }
        console.log(
          "[AUTO] Audio check: hasAudio=" +
            hasAudio +
            ", webkitAudioDecodedByteCount=" +
            video.webkitAudioDecodedByteCount,
        );
        if (!hasAudio) {
          console.log("[AUTO] No audio detected, triggering transcode");
          hls.destroy();
          currentHls = null;
          onError();
        }
      });
    }

    hls.on(Hls.Events.MANIFEST_PARSED, () => {
      if (loadTimeout) clearTimeout(loadTimeout);
      hideLoading();
      error.classList.add("hidden");
      hasLoaded = true;
      recoveryAttempts = 0;
      if (subtitles && subtitles.length > 0) {
        startSubtitlePolling(subtitles, getPreferredSubtitleTrack(subtitles));
      }
      if (ccEnabled && hls.subtitleTracks.length > 0) {
        hls.subtitleTrack = getPreferredSubtitleTrack(hls.subtitleTracks);
      }
      if (transcodeSessionId && !adaptiveSession) startProgressPolling();
      restorePosition();
      if (adaptiveSession) playWhenBuffered(hls);
      else startPlayback();
      setTimeout(() => {
        if (!hasCaptions()) disableCcButton();
      }, 1000);
    });

    // The server reports embedded (CEA-608) captions at startup, but hls.js creates
    // their track only when it decodes the first cue, which can be many seconds in.
    const hasCaptions = () =>
      !!adaptiveSession?.caption_playlist ||
      hls.subtitleTracks.length > 0 ||
      video.textTracks.length > 0;

    hls.on(Hls.Events.SUBTITLE_TRACKS_UPDATED, () => {
      if (hls.subtitleTracks.length > 0 && ccBtn.disabled) {
        enableCcButton();
        if (ccEnabled)
          hls.subtitleTrack = getPreferredSubtitleTrack(hls.subtitleTracks);
      } else if (!hasCaptions() && !ccBtn.disabled) {
        disableCcButton();
      }
    });

    hls.on(Hls.Events.FRAG_LOADED, () => {
      recoveryAttempts = 0;
      if (currentHls === hls) endLiveOutage();
    });

    hls.on(Hls.Events.ERROR, (_event, data) => {
      if (!data.fatal) return;
      const status = data.response?.code || 0;
      // A source refused before playing anything is not an outage.
      if (!hasLoaded && status >= 400 && status < 500) {
        if (loadTimeout) clearTimeout(loadTimeout);
        hls.destroy();
        currentHls = null;
        if (onError) onError();
        else showError();
        return;
      }
      if (isLiveStream()) {
        // hls.js has already retried loads; only a media error is worth one in-place fix.
        if (data.type === Hls.ErrorTypes.MEDIA_ERROR && recoveryAttempts++ === 0) {
          hls.recoverMediaError();
          return;
        }
        if (loadTimeout) clearTimeout(loadTimeout);
        hls.destroy();
        if (currentHls === hls) currentHls = null;
        if (onError) onError();
        else reconnectLive();
        return;
      }
      recoveryAttempts++;
      if (recoveryAttempts <= 3 && data.type === Hls.ErrorTypes.NETWORK_ERROR) {
        setTimeout(
          () => {
            if (currentHls === hls) hls.startLoad();
          },
          1000 * 2 ** recoveryAttempts,
        );
      } else if (recoveryAttempts <= 3 && data.type === Hls.ErrorTypes.MEDIA_ERROR) {
        hls.recoverMediaError();
      } else {
        hls.destroy();
        currentHls = null;
        if (!hasLoaded && onError) onError();
        else if (hasLoaded && isTranscoding && cfg.isVod) recoverVod();
        else showError();
      }
    });
    hls.loadSource(source);
    hls.attachMedia(video);
  }

  function startPlayback() {
    video.play().catch(() => {
      if (!video.muted) {
        autoMutedByPolicy = true;
        video.muted = true;
      }
      video.play();
    });
  }

  // A live session is produced in real time, so playing from its first fragment
  // drains the buffer and stalls while the next full segment is still being made.
  // Wait until the media buffer leads by a segment; the first frame shows meanwhile.
  // If the media buffer stays empty (audio and video that never overlap), start once
  // the playlist is well ahead and let hls.js skip the gap. With 1 s segments, a
  // 0.9 s lead stalled once in ten live loads; 1.2 s stalled in none of fifteen.
  function playWhenBuffered(hls, leadSeconds = 1.2, listedSeconds = 3) {
    const buffered = () => {
      const ranges = video.buffered;
      if (!ranges.length) return 0;
      // hls.js skips a gap only while playing; paused before the first fragment, it
      // loads nothing more. Moving into the buffer also shows the first frame.
      if (video.currentTime < ranges.start(0)) video.currentTime = ranges.start(0);
      return ranges.end(ranges.length - 1) - video.currentTime;
    };
    const listed = (details) =>
      details ? details.edge - Math.max(video.currentTime, details.fragmentStart) : 0;
    const start = () => {
      hls.off(Hls.Events.FRAG_BUFFERED, onBuffered);
      hls.off(Hls.Events.LEVEL_LOADED, onListed);
      startPlayback();
    };
    const onBuffered = () => {
      if (buffered() >= leadSeconds) start();
    };
    const onListed = (_event, data) => {
      if (listed(data.details) >= listedSeconds) start();
    };
    if (buffered() >= leadSeconds || listed(hls.levels[0]?.details) >= listedSeconds) {
      startPlayback();
      return;
    }
    hls.on(Hls.Events.FRAG_BUFFERED, onBuffered);
    hls.on(Hls.Events.LEVEL_LOADED, onListed);
  }

  function startAdaptivePlayback(hls) {
    adaptivePlayback = new window.NetvPlayback.AdaptiveLivePlayback({
      video,
      hls,
      sessionId: transcodeSessionId,
      viewerId: transcodeSession.viewerId,
      playlist: adaptiveSession.playlist,
    });
  }

  // ============================================================
  // Controls
  // ============================================================

  function setupKeyboardControls() {
    // In the player, arrows seek and set the volume (below), not move focus.
    window.netvNav.region(document.getElementById("player-container"), () => true);
    document.addEventListener("keydown", (e) => {
      if (castController?.active || document.getElementById("cast-dialog")?.open)
        return;
      // In the settings menu, arrows walk its items rather than seek or set volume.
      if (e.target.closest("#settings-menu")) {
        const items = settingsItems();
        const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
        if (step) items[items.indexOf(e.target) + step]?.focus();
        else if (e.key === "Enter" || e.key === " ") e.target.click();
        else if (e.key === "Escape") closeSettings();
        else return;
        e.preventDefault();
        return;
      }
      // In seek input: allow player hotkeys, block other non-time chars
      if (e.target.id === "seek-input") {
        const passthrough = ["j", "m", "f", " ", "k", "c", "i", "Escape"];
        if (
          !passthrough.includes(e.key) &&
          !/^[0-9:]$/.test(e.key) &&
          ![
            "Backspace",
            "Delete",
            "ArrowLeft",
            "ArrowRight",
            "Home",
            "End",
            "Tab",
            "Enter",
          ].includes(e.key)
        ) {
          e.preventDefault();
          return;
        }
        // Let passthrough keys fall through to main handler below
        if (!passthrough.includes(e.key)) return;
      }
      // Skip other input fields entirely
      else if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") {
        if (e.key === "Escape") e.target.blur();
        return;
      }
      switch (e.key) {
        case " ":
        case "k":
          if (e.target.tagName === "BUTTON" || e.target.tagName === "A") return;
          e.preventDefault();
          video.paused ? video.play() : video.pause();
          break;
        case "ArrowLeft":
          e.preventDefault();
          skip(-10);
          break;
        case "ArrowRight":
          e.preventDefault();
          skip(10);
          break;
        case "ArrowUp":
          e.preventDefault();
          video.volume = Math.min(1, video.volume + 0.1);
          break;
        case "ArrowDown":
          e.preventDefault();
          video.volume = Math.max(0, video.volume - 0.1);
          break;
        case "f":
          e.preventDefault();
          suppressShowControls = true;
          setTimeout(() => (suppressShowControls = false), 150);
          if (document.fullscreenElement) document.exitFullscreen();
          else document.getElementById("player-container").requestFullscreen();
          break;
        case "m":
          video.muted = !video.muted;
          updateMuteIcon();
          break;
        case "t":
          document.getElementById("menu-transcode")?.click();
          break;
        case "c":
          ccBtn.click();
          break;
        case "i":
          document.getElementById("info-btn")?.click();
          break;
        case "a":
          document.getElementById("cast-btn")?.click();
          break;
        case "x":
          document.getElementById("menu-restart")?.click();
          break;
        case "j":
          e.preventDefault();
          if (cfg.isVod) document.getElementById("jump-btn")?.click();
          break;
        case "n":
          document.getElementById("autonext-btn")?.click();
          break;
        case "p":
          document.getElementById("pip-btn")?.click();
          break;
        case "s":
          e.preventDefault();
          openSettings();
          break;
        case "h": {
          const container = document.getElementById("player-container");
          if (container.classList.contains("controls-visible")) {
            container.classList.remove("controls-visible");
            clearTimeout(activityTimeoutId);
            activityTimeoutId = null;
          } else {
            container.classList.add("controls-visible");
            clearTimeout(activityTimeoutId);
            activityTimeoutId = setTimeout(() => {
              if (!settingsMenu.classList.contains("open")) {
                container.classList.remove("controls-visible");
                activityTimeoutId = null;
              }
            }, 3000);
          }
          break;
        }
        case "Escape": {
          const seekContainer = document.getElementById("seek-container");
          const infoOverlay = document.getElementById("info-overlay");
          if (seekContainer && !seekContainer.classList.contains("hidden")) {
            seekContainer.classList.add("hidden");
          } else if (infoOverlay?.classList.contains("pinned")) {
            infoOverlay.classList.remove("pinned");
            document.getElementById("info-btn")?.classList.remove("active");
            saveSettings({ infoPinned: false });
          } else if (settingsMenu.classList.contains("open")) {
            settingsMenu.classList.remove("open");
          } else if (!document.fullscreenElement) {
            // Back only to a netv page: the tab's history may hold another site.
            const from = document.referrer ? new URL(document.referrer).origin : "";
            if (from === window.location.origin) history.back();
            else window.location.href = "/guide";
          }
          break;
        }
      }
    });
  }

  let activityTimeoutId = null;
  let autoNextEnabled = true;
  let suppressShowControls = false;

  // Persistent settings
  const STORAGE_KEY = "playerSettings";
  function loadSettings() {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_KEY)) || {};
    } catch {
      return {};
    }
  }
  function saveSettings(updates) {
    const settings = { ...loadSettings(), ...updates };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  }

  function setupActivityTracking() {
    const container = document.getElementById("player-container");
    const HIDE_DELAY = 3000;

    function showControls() {
      if (suppressShowControls) return;
      container.classList.add("controls-visible");
      clearTimeout(activityTimeoutId);
      activityTimeoutId = setTimeout(hideControls, HIDE_DELAY);
    }

    function hideControls() {
      if (scrubPercent !== null) return;
      if (settingsMenu.classList.contains("open")) return;
      if (
        document.getElementById("seek-container")?.classList.contains("hidden") ===
        false
      )
        return;
      container.classList.remove("controls-visible");
      activityTimeoutId = null;
    }

    container.addEventListener("mousemove", showControls);
    container.addEventListener("mouseenter", showControls);
    container.addEventListener("click", showControls);
    container.addEventListener("mouseleave", () => {
      clearTimeout(activityTimeoutId);
      activityTimeoutId = null;
      hideControls();
    });
    showControls();
  }

  function setupButtonHandlers() {
    const seekContainer = document.getElementById("seek-container");
    const seekInput = document.getElementById("seek-input");

    // Play/Pause button
    document.getElementById("play-btn")?.addEventListener("click", () => {
      video.paused ? video.play() : video.pause();
    });

    // Click video to toggle play/pause and show controls
    video.addEventListener("click", (e) => {
      if (e.target !== video) return;
      video.paused ? video.play() : video.pause();
      const container = document.getElementById("player-container");
      container.classList.add("controls-visible");
      clearTimeout(activityTimeoutId);
      activityTimeoutId = setTimeout(() => {
        if (
          scrubPercent === null &&
          !settingsMenu.classList.contains("open") &&
          seekContainer.classList.contains("hidden")
        ) {
          container.classList.remove("controls-visible");
          activityTimeoutId = null;
        }
      }, 3000);
    });

    // Mute button
    document.getElementById("mute-btn")?.addEventListener("click", () => {
      video.muted = !video.muted;
      updateMuteIcon();
      saveSettings({ muted: video.muted });
    });

    // Volume slider
    const volSlider = document.getElementById("volume-slider");
    volSlider?.addEventListener("input", () => {
      video.volume = parseFloat(volSlider.value);
      video.muted = false;
      updateMuteIcon();
      saveSettings({ volume: video.volume, muted: false });
    });
    video.addEventListener("volumechange", () => {
      if (volSlider) volSlider.value = video.muted ? 0 : video.volume;
    });

    // Jump button
    document.getElementById("jump-btn")?.addEventListener("click", (e) => {
      e.stopPropagation();
      seekContainer.classList.toggle("hidden");
      if (!seekContainer.classList.contains("hidden")) {
        // Show controls and prevent auto-hide while jump input is active
        document.getElementById("player-container").classList.add("controls-visible");
        clearTimeout(activityTimeoutId);
        activityTimeoutId = null;
        seekInput.value = "";
        seekInput.focus();
      }
    });

    // Auto-next button
    const autoNextBtn = document.getElementById("autonext-btn");
    autoNextBtn?.addEventListener("click", (e) => {
      e.stopPropagation();
      autoNextEnabled = !autoNextEnabled;
      autoNextBtn.classList.toggle("active", autoNextEnabled);
    });

    // Info button
    const infoOverlay = document.getElementById("info-overlay");
    const infoBtn = document.getElementById("info-btn");
    infoBtn?.addEventListener("click", (e) => {
      e.stopPropagation();
      const wasPinned = infoOverlay.classList.contains("pinned");
      infoOverlay.classList.toggle("pinned");
      infoBtn.classList.toggle("active", !wasPinned);
      saveSettings({ infoPinned: !wasPinned });
      if (wasPinned && !activityTimeoutId) {
        document
          .getElementById("player-container")
          .classList.remove("controls-visible");
      }
    });

    // CC button
    ccBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      ccEnabled = !ccEnabled;
      if (activeTrackStates && activeTrackStates.length > 0) {
        const prefIdx = getPreferredSubtitleTrack(
          activeTrackStates.map((ts) => ({
            lang: ts.track.language,
            label: ts.track.label,
          })),
        );
        activeTrackStates.forEach((ts, i) => {
          ts.track.mode = ccEnabled && i === prefIdx ? "showing" : "hidden";
        });
      } else {
        const tracks = Array.from(video.textTracks).filter(
          (t) =>
            (t.kind === "subtitles" || t.kind === "captions") && t.mode !== "disabled",
        );
        const prefIdx = getPreferredSubtitleTrack(
          tracks.map((t) => ({ lang: t.language, label: t.label })),
        );
        tracks.forEach((t, i) => {
          t.mode = ccEnabled && i === prefIdx ? "showing" : "hidden";
        });
      }
      if (currentHls) {
        currentHls.subtitleDisplay = ccEnabled;
        if (ccEnabled && currentHls.subtitleTracks?.length > 0) {
          currentHls.subtitleTrack = getPreferredSubtitleTrack(
            currentHls.subtitleTracks,
          );
        }
      }
      updateCcButton();
      saveSettings({ ccEnabled });
    });

    // PiP button
    const pipBtn = document.getElementById("pip-btn");
    if (pipBtn && document.pictureInPictureEnabled) {
      pipBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        try {
          if (document.pictureInPictureElement) {
            await document.exitPictureInPicture();
          } else {
            await video.requestPictureInPicture();
          }
        } catch (err) {
          console.error("[PiP] Error:", err);
        }
      });
    } else if (pipBtn) {
      pipBtn.style.display = "none";
    }

    // Settings menu toggle
    document.getElementById("settings-btn")?.addEventListener("click", (e) => {
      if (settingsMenu.classList.contains("open"))
        settingsMenu.classList.remove("open");
      // Opened by keyboard (no pointer, so no click count): focus goes into the menu.
      else if (e.detail === 0) openSettings();
      else settingsMenu.classList.add("open");
    });

    // Close settings menu when clicking outside
    document.addEventListener("click", (e) => {
      if (!e.target.closest("#settings-btn") && !e.target.closest("#settings-menu")) {
        settingsMenu.classList.remove("open");
      }
    });

    // CC Track selection
    let selectedCcTrackIdx = 0;
    const ccTracksMenuItem = document.getElementById("menu-cc-tracks");

    function getCcTracks() {
      const tracks = [];
      if (activeTrackStates?.length > 0) {
        activeTrackStates.forEach((ts, i) => {
          tracks.push({
            idx: i,
            label: ts.track.label || `Track ${i + 1}`,
            lang: ts.track.language,
          });
        });
      } else if (currentHls?.subtitleTracks?.length > 0) {
        currentHls.subtitleTracks.forEach((t, i) => {
          tracks.push({
            idx: i,
            label: t.name || `Track ${i + 1}`,
            lang: t.lang,
          });
        });
      } else {
        Array.from(video.textTracks)
          .filter((t) => t.kind === "subtitles" || t.kind === "captions")
          .forEach((t, i) => {
            tracks.push({
              idx: i,
              label: t.label || `Track ${i + 1}`,
              lang: t.language,
            });
          });
      }
      return tracks;
    }

    function selectCcTrack(idx) {
      ccEnabled = true;
      updateCcButton();
      if (activeTrackStates?.length > 0) {
        activeTrackStates.forEach((ts, i) => {
          ts.track.mode = i === idx ? "showing" : "hidden";
        });
      } else if (currentHls?.subtitleTracks?.length > 0) {
        currentHls.subtitleTrack = idx;
        currentHls.subtitleDisplay = true;
        // iOS: also set TextTrack.mode directly (HLS.js property change doesn't always trigger render)
        const tracks = Array.from(video.textTracks).filter(
          (t) => t.kind === "subtitles" || t.kind === "captions",
        );
        tracks.forEach((t, i) => {
          t.mode = i === idx ? "showing" : "hidden";
        });
      } else {
        const tracks = Array.from(video.textTracks).filter(
          (t) => t.kind === "subtitles" || t.kind === "captions",
        );
        tracks.forEach((t, i) => {
          t.mode = i === idx ? "showing" : "hidden";
        });
      }
    }

    function updateCcTracksLabel() {
      if (!ccTracksMenuItem) return;
      const tracks = getCcTracks();
      const label =
        tracks.length > 0 && tracks[selectedCcTrackIdx]
          ? `CC: ${tracks[selectedCcTrackIdx].label}`
          : "CC Track";
      ccTracksMenuItem.innerHTML = `<span class="settings-check"></span>${label}`;
    }

    ccTracksMenuItem?.addEventListener("click", () => {
      const tracks = getCcTracks();
      if (tracks.length === 0) return;
      selectedCcTrackIdx = (selectedCcTrackIdx + 1) % tracks.length;
      selectCcTrack(selectedCcTrackIdx);
      updateCcTracksLabel();
    });

    // Settings menu items
    document.getElementById("menu-transcode")?.addEventListener("click", async () => {
      settingsMenu.classList.remove("open");
      video.pause();
      video.src = "";
      error.classList.add("hidden");
      if (isTranscoding) {
        try {
          await cleanupTranscode();
          isTranscoding = false;
          updateTranscodeCheck();
          playWithUrl(cfg.directUrl);
        } catch (e) {
          console.error("[TC] Unable to stop transcode:", e);
          showError();
        }
      } else {
        await startTranscode();
      }
    });

    document.getElementById("menu-restart")?.addEventListener("click", async () => {
      settingsMenu.classList.remove("open");
      video.pause();
      video.src = "";
      error.classList.add("hidden");
      try {
        await fetch(`/transcode-clear?ref=${encodeURIComponent(cfg.streamRef)}`, {
          method: "DELETE",
        });
        await cleanupTranscode();
        isTranscoding = false;
        await startTranscode();
      } catch (e) {
        console.error("[X] Error:", e);
        showError();
      }
    });

    document.getElementById("menu-bars")?.addEventListener("click", () => {
      settingsMenu.classList.remove("open");
      hideBars = !hideBars;
      applyPictureCrop();
    });

    document.getElementById("menu-jump")?.addEventListener("click", () => {
      settingsMenu.classList.remove("open");
      seekContainer.classList.toggle("hidden");
      if (!seekContainer.classList.contains("hidden")) {
        // Show controls and prevent auto-hide while jump input is active
        document.getElementById("player-container").classList.add("controls-visible");
        clearTimeout(activityTimeoutId);
        activityTimeoutId = null;
        seekInput.value = "";
        seekInput.focus();
      }
    });

    document.getElementById("menu-url")?.addEventListener("click", () => {
      settingsMenu.classList.remove("open");
      // This server's link: it relays the stream, keeping the provider's account private.
      const link = new URL(cfg.directUrl, window.location.href).href;
      if (navigator.clipboard) {
        navigator.clipboard.writeText(link).catch(fallback);
      } else {
        fallback();
      }
      function fallback() {
        const ta = document.createElement("textarea");
        ta.value = link;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
    });

    document.getElementById("menu-external")?.addEventListener("click", () => {
      settingsMenu.classList.remove("open");
      video.pause();
      video.src = "";
      window.location.href = `/playlist.xspf?ref=${encodeURIComponent(cfg.streamRef)}`;
    });

    // Fullscreen button
    document.getElementById("fullscreen-btn")?.addEventListener("click", () => {
      if (document.fullscreenElement) document.exitFullscreen();
      else document.getElementById("player-container").requestFullscreen();
    });

    // Fullscreen change listener
    document.addEventListener("fullscreenchange", updateFullscreenIcon);

    // Video state listeners
    video.addEventListener("play", updatePlayIcon);
    video.addEventListener("pause", updatePlayIcon);
    video.addEventListener("volumechange", updateMuteIcon);

    // Prevent video element's native spacebar handling
    video.addEventListener("keydown", (e) => {
      if (e.key === " ") e.preventDefault();
    });

    // Mousewheel volume control
    document.getElementById("player-container")?.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        video.volume = Math.max(
          0,
          Math.min(1, video.volume + (e.deltaY < 0 ? 0.05 : -0.05)),
        );
        saveSettings({ volume: video.volume });
      },
      { passive: false },
    );

    // Progress bar
    const progressBar = document.getElementById("progress-bar");
    const progressSeek = document.getElementById("progress-seek");

    video.addEventListener("timeupdate", updateProgress);
    video.addEventListener("loadedmetadata", () => {
      if (cfg.isVod && !transcodeSessionId) {
        document.getElementById("progress-container")?.classList.remove("hidden");
        document.getElementById("menu-jump")?.classList.remove("hidden");
      }
      updateProgress();
    });

    async function seekToProgress(pct) {
      pct = Math.max(0, Math.min(pct, 1));
      // Live clicks land on a moment of the broadcast, not a file offset.
      if (hasLiveProgram()) {
        seekToWallClock(programStart + pct * (programEnd - programStart));
        updateProgress();
        return;
      }
      if (hasCatchupProgram()) {
        await seekCatchup(programStart + pct * (programEnd - programStart));
        updateProgress();
        return;
      }
      const duration = timelineDuration();
      if (!duration) return;
      const targetTime = pct * duration;
      if (transcodeSessionId) {
        const actualTranscodedEnd = seekOffset + transcodedDuration;
        if (targetTime >= seekOffset && targetTime <= actualTranscodedEnd + 10) {
          video.currentTime = targetTime - seekOffset;
        } else {
          await handleSeekToPosition(targetTime);
        }
      } else {
        video.currentTime = targetTime;
      }
    }

    progressBar?.addEventListener("click", async (e) => {
      const rect = progressBar.getBoundingClientRect();
      if (rect.width > 0) await seekToProgress((e.clientX - rect.left) / rect.width);
    });
    // The native range handles mouse, touch and keyboard dragging. Preview
    // while moving; open at most one archive request when the seek is committed.
    progressSeek?.addEventListener("click", (e) => e.stopPropagation());
    progressSeek?.addEventListener("input", () => {
      scrubPercent = Number(progressSeek.value);
      document.getElementById("player-container").classList.add("controls-visible");
      updateProgress();
    });
    progressSeek?.addEventListener("change", async () => {
      const pct = Number(progressSeek.value) / 100;
      scrubPercent = null;
      await seekToProgress(pct);
      updateProgress();
    });
    const cancelScrub = () => {
      scrubPercent = null;
      updateProgress();
    };
    progressSeek?.addEventListener("pointercancel", cancelScrub);
    progressSeek?.addEventListener("blur", cancelScrub);

    // Seek input handler - filter chars here (must be at input level to block typing)
    seekInput?.addEventListener("keydown", async (e) => {
      // Only allow: digits, colon, navigation keys, Enter
      // Hotkeys and other chars: preventDefault (hotkeys will still bubble to global handler)
      const typeable =
        /^[0-9:]$/.test(e.key) ||
        [
          "Backspace",
          "Delete",
          "ArrowLeft",
          "ArrowRight",
          "Home",
          "End",
          "Tab",
        ].includes(e.key);
      if (!typeable) e.preventDefault();
      if (e.key !== "Enter") return;
      e.preventDefault();
      const targetTime = parseTime(seekInput.value);
      if (targetTime < 0 || targetTime > timelineDuration()) {
        seekInput.classList.add("ring-2", "ring-red-500");
        setTimeout(() => seekInput.classList.remove("ring-2", "ring-red-500"), 500);
        return;
      }
      seekContainer.classList.add("hidden");
      if (cfg.catchup) {
        await seekCatchup(programStart + targetTime);
        updateProgress();
        return;
      }
      const actualTranscodedEnd = seekOffset + transcodedDuration;
      if (targetTime >= seekOffset && targetTime <= actualTranscodedEnd + 10) {
        video.currentTime = targetTime - seekOffset;
        return;
      }
      await handleSeekToPosition(targetTime);
    });
  }

  // ============================================================
  // Cast (Chromecast)
  // ============================================================

  function setupCast() {
    castController = window.NetvCast.setup({
      serverAddress: cfg.castHost,
      getMedia: async () => {
        const position = video.currentTime + seekOffset;
        if (!transcodeSessionId) {
          await startTranscode();
          if (!transcodeSessionId)
            throw new Error("Could not prepare an HLS stream for the TV.");
          if (cfg.isVod && position > 0) {
            if (!(await handleSeekToPosition(position)))
              throw new Error("Could not prepare the current movie position.");
          }
        }
        return {
          session_id: transcodeSessionId,
          title: cfg.mediaTitle,
          current_time: Math.max(0, position - seekOffset),
        };
      },
      getBrowserMedia: async () => {
        const position = video.currentTime + seekOffset;
        if (!transcodeSessionId) {
          await startTranscode();
          if (!transcodeSessionId)
            throw new Error("Could not prepare an HLS stream for the TV.");
          if (cfg.isVod && position > 0 && !(await handleSeekToPosition(position))) {
            throw new Error("Could not prepare the current movie position.");
          }
        }
        const playlist = adaptiveSession?.master_playlist || transcodePlaylist;
        return {
          url: new URL(playlist, window.location.origin).href,
          title: cfg.mediaTitle,
          isVod: cfg.isVod,
          current_time: Math.max(0, position - seekOffset),
        };
      },
      onBrowserStarted: async () => {
        video.pause();
        if (document.pictureInPictureElement === video) {
          await document
            .exitPictureInPicture()
            .catch((e) =>
              console.warn("[CAST] Could not close picture-in-picture:", e),
            );
        }
        adaptivePlayback?.destroy();
        adaptivePlayback = null;
        if (currentHls) {
          currentHls.destroy();
          currentHls = null;
        }
        stopProgressPolling();
        video.removeAttribute("src");
        video.load();
        hideLoading();
        error.classList.add("hidden");
      },
      onStarted: async (status) => {
        video.pause();
        if (document.pictureInPictureElement === video) {
          await document
            .exitPictureInPicture()
            .catch((e) =>
              console.warn("[CAST] Could not close picture-in-picture:", e),
            );
        }
        if (status.session_id === transcodeSessionId) transcodeSession.detach();
        await cleanupTranscode();
        video.removeAttribute("src");
        video.load();
        hideLoading();
        error.classList.add("hidden");
      },
    });
  }

  // ============================================================
  // AirPlay (Safari)
  // ============================================================

  function setupAirPlay() {
    const btn = document.getElementById("airplay-btn");
    const status = document.getElementById("airplay-status");
    if (
      !btn ||
      !window.WebKitPlaybackTargetAvailabilityEvent ||
      !video.webkitShowPlaybackTargetPicker
    )
      return;
    btn.classList.remove("hidden");
    let statusTimer = null;
    let preparing = false;

    function notify(text) {
      status.textContent = text;
      status.classList.remove("hidden");
      clearTimeout(statusTimer);
      statusTimer = setTimeout(() => status.classList.add("hidden"), 8000);
    }

    video.addEventListener("webkitcurrentplaybacktargetiswirelesschanged", () => {
      const wireless = !!video.webkitCurrentPlaybackTargetIsWireless;
      btn.classList.toggle("active", wireless);
      notify(wireless ? "Playing on AirPlay." : "AirPlay ended. Playing here.");
    });

    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (preparing) return;
      if (castController?.active)
        return notify("Stop casting to Chromecast before using AirPlay.");
      if (["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname)) {
        return notify(
          "Open neTV using its LAN address (not localhost) so the TV can reach it.",
        );
      }
      if (nativeHls && transcodeSessionId)
        return video.webkitShowPlaybackTargetPicker();
      if (transcodeSessionId) {
        // The picker needs this click's user gesture, so switch players synchronously.
        const position = cfg.isVod ? video.currentTime : 0;
        nativeHls = true;
        if (currentHls) {
          currentHls.destroy();
          currentHls = null;
        }
        playWithUrl(transcodePlaylist, null, currentSubtitles);
        if (position > 0) {
          video.addEventListener(
            "loadedmetadata",
            () => {
              video.currentTime = position;
            },
            { once: true },
          );
        }
        return video.webkitShowPlaybackTargetPicker();
      }
      // Direct playback must first move to a neTV HLS stream the TV can fetch.
      preparing = true;
      btn.disabled = true;
      notify("Preparing the stream for AirPlay...");
      try {
        const position = video.currentTime + seekOffset;
        nativeHls = true;
        await startTranscode();
        if (!transcodeSessionId) throw new Error("no transcode session");
        if (cfg.isVod && position > 0 && !(await handleSeekToPosition(position))) {
          throw new Error("could not restore position");
        }
        notify("AirPlay is ready. Tap AirPlay again to choose a TV.");
      } catch (err) {
        console.warn("[AIRPLAY]", err);
        notify("Could not prepare the stream for AirPlay.");
      } finally {
        preparing = false;
        btn.disabled = false;
      }
    });
  }

  // ============================================================
  // Initialization
  // ============================================================

  function init() {
    // Restore persistent settings
    const settings = loadSettings();
    if (settings.volume !== undefined) video.volume = settings.volume;
    if (settings.muted !== undefined) video.muted = settings.muted;
    if (settings.ccEnabled !== undefined) ccEnabled = settings.ccEnabled;

    applyCaptionStyles();
    setupPositionTracking();
    setupLiveDvrResume();
    setupLiveProgram();
    setupCatchup();
    setupHandoffRecording();
    setupHandoff();
    setupPictureCrop();
    setupKeyboardControls();
    setupButtonHandlers();
    setupActivityTracking();
    setupCast();
    setupAirPlay();
    updateTranscodeCheck();
    updateCcButton();
    updateMuteIcon();
    document.getElementById("volume-slider").value = video.muted ? 0 : video.volume;

    // Restore volume on first user interaction if auto-muted by browser policy
    function restoreVolumeOnInteraction() {
      if (autoMutedByPolicy) {
        video.muted = false;
        updateMuteIcon();
        autoMutedByPolicy = false;
      }
    }
    document.addEventListener("click", restoreVolumeOnInteraction, {
      once: true,
    });
    document.addEventListener("keydown", restoreVolumeOnInteraction, {
      once: true,
    });

    // Restore info pinned state
    if (settings.infoPinned) {
      document.getElementById("info-overlay")?.classList.add("pinned");
      document.getElementById("info-btn")?.classList.add("active");
    }

    window.addEventListener("beforeunload", cleanupTranscodeSync);
    window.addEventListener("pagehide", cleanupTranscodeSync);
    window.addEventListener("pageshow", (event) => {
      if (event.persisted && transcodeSession.closed && !castController?.active) {
        transcodeSession.reopen();
        if (isTranscoding) startTranscode();
        else playWithUrl(cfg.directUrl);
      }
    });

    // Do not open a second provider connection when returning to an active cast.
    castController.ready.then(() => {
      if (castController.active) return;
      if (cfg.transcodeMode === "always") {
        startTranscode();
      } else if (cfg.transcodeMode === "never") {
        playWithUrl(cfg.directUrl);
      } else {
        playWithUrl(cfg.directUrl, () => {
          error.classList.add("hidden");
          startTranscode();
        });
      }
    });
  }

  init();
})();
