# Crop box: what to check before calling a change done

The server cuts black bars out of the picture it encodes (`bars` mode `cut`); the
player crops nothing. A Chromecast plays the server's segments as they are, so every
check inspects the segments, not only the page.

Unit tests cover the tracker and the commands. They do not cover real streams,
players, or casting. Run this list by hand after any change to detection, tracking,
encoding, segmenting, or playlists.

## How to check one stream

Request it as a cast receiver does (`/transcode/start`, then the playlist and segments
with `curl`; no browser), then inspect the session's first and newest segments:

1. **Frame size:** `ffprobe -v error -select_streams v:0 -show_entries
   stream=width,height -of csv=p=0 SEGMENT`. With bars, it is smaller than the source
   on the barred axis.
2. **Bars left:** `ffmpeg -i SEGMENT -vf cropdetect=limit=24:round=2:reset=0 -f null -`.
   It must equal the whole encoded frame: `crop=1920:824:0:4` on a 1920x832 frame
   is 4 lines of bar left top and bottom, a failure.
3. **Cast:** fetch the master playlist a cast receiver gets; check what it lists.

## Kinds of stream

### Live TV

| Format | Check |
|---|---|
| HD letterbox (bars top and bottom) | cut within seconds of starting |
| HD pillarbox (bars left and right) | cut within seconds of starting |
| Full frame, no bars | source size kept; no false cut |
| Shape changes (movie, then ads) | follows each change; no flip-flop |
| Dark scene on a barred channel | no cut into picture |
| SD 4:3, non-square pixels (704x480) | right shape; proportions unchanged |
| SD windowbox (bars on all four sides) | all four bars cut |

Paths: first play; long play across shape changes; cast.

### VOD: movie

| Format | Check |
|---|---|
| With bars | cut after the first detection; start not slower |
| Without bars | source size kept |
| With subtitles | cut continues; subtitles stay in sync past the recut |
| Shape changes mid-movie (intro, flat/scope switch) | follows the change; report how long bars show |
| Video copied, not re-encoded | detection still runs; cut once re-encoded |
| Frame size changes mid-file (an intro at another size) | cut sized to the frames after the change; no picture cut |

Paths: first play; seek forward; seek back into cut segments (no mixed frame sizes
without a discontinuity); reopen (resume of a cached session); cast.

### VOD: series episode

| Format | Check |
|---|---|
| With bars | as a movie |
| Without bars | source size kept |

Paths: first play; the next episode; cast.

### Catch-up

Catch-up is live TV from a past start: as live TV, and it ends at the program's end.

Paths: first play; seek; play to the end; cast.

### Every kind, bars mode `show`

Source frame size kept everywhere.

## Latency to report

For any change to when a cut lands:

- time to the first segment (load time), before and after;
- seconds bars show after a start, and after a mid-stream change, per kind.
