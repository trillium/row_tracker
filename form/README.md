# Rowing form checker (`row form`)

An add-on to the `row` command: point a camera at the side of the rowing
machine, and it scores every stroke pass/fail on seven starter rules, using
single-camera pose estimation (MediaPipe). It runs on a recorded video or live
from a camera, prints a simple report, saves the session next to the row it
belongs to in `rows.txt`, and adds one line to the daily `row` report.

```
row form erg.mov              # score a recorded side-view video
row form live                 # score live from the camera; q (or Ctrl-C) stops
row form report               # print the latest saved session again
row form today                # one line on today's sessions
row form clip ROW 6:35 6:48   # a kept row with the room removed, the machine kept (Clips below)
row form voice ROW            # a kept row's video with its sound rebuilt (Voice below)
row form --help               # every option
```

## Setup

It needs [uv](https://docs.astral.sh/uv/) (`brew install uv`). The first run
creates `form/.venv` with MediaPipe, OpenCV, numpy, aiohttp, PyAV and rtmlib, and downloads the pose
model (about 30 MB for the heavy model used on videos, 9 MB for the full model
used live) to `~/.cache/rowform` (set `ROWFORM_MODEL_DIR` to keep it elsewhere).
The models Core ML runs are compiled once into `coreml/` beside them and reused by
later runs; the folder can be deleted while nothing is loading a model.
The camera hub's first re-score of a side view also downloads RTMPose
whole-body there (a 213 MB zip, checked against its published SHA-256, kept as
a 229 MB model).

## Recording

- Put the camera side-on to the rower, level with the seat, far enough back
  that the whole body, the handle and the footplate stay in frame through the
  whole stroke. The report warns when the camera looks angled.
- Only the rower in frame: the pose model follows one person.
- Even light, the rower's near side facing the camera, 30 frames a second or
  more. A phone on a tripod is enough.
- Row a few minutes at an easy rate. Rhythm is only judged at 24 strokes a
  minute or below, and consistency needs at least four strokes.

## Commands

`row form VIDEO` (short for `row form video VIDEO`) reads the video, scores
each complete stroke (catch, finish, next catch) and prints a grid of the
seven rules for every stroke, then each rule's tally and its most common miss.

| Option | |
| --- | --- |
| `--start S`, `--end S` | score only part of the video (seconds) |
| `--crop x,y,w,h` | score only this part of the frame (pixels) |
| `--annotate out.mp4` | also write the video with the tracked body, angles and each stroke's verdict drawn on it |
| `--side left\|right` | the body side facing the camera (detected by default) |
| `--detail` | print every measured angle and time for every stroke |
| `--json` | print the session as JSON instead |
| `--at 2026-12-13T07:30:00-08:00` | when the rowing happened (default: the file's creation time), to link the logged row |
| `--no-save` | do not save the session |
| `--model lite\|full\|heavy` | pose model (default heavy: slower, steadiest) |

`row form live` reads the camera (`--camera 0` by default; `--camera 1` for
another one, or a stream address such as a phone camera app's
`rtsp://...` URL). It shows the video with the tracked body and prints one line
as each stroke finishes; when you stop it, it prints the whole report and saves
the session. `--seconds N` stops on its own, `--no-window` runs without the
video window. macOS asks once for camera access for your terminal app.

`row form track FILE.pose.csv` re-scores a saved pose track without the camera
model, for example after changing a threshold.

`row form report [SESSION.json]` prints a saved session again (the latest by
default); `row form today [--day YYYY-MM-DD]` prints the day's summary line.

## The `row` report

When a form session was saved on the day being reported, `row` adds a line
under its stats:

```
Form: 3/12 strokes passed every rule · weakest: drive order 5/12
```

The weakest rule is the one the smallest share of strokes passed, among the
rules judged on at least half of them.

The line is read with the system `python3` from the saved session files, so
the report never waits on MediaPipe. Form results are never sent to Slack.

## Sessions are private

Each session is saved as `form/sessions/<time>-<source>.json`, with the pose
track beside it as `.pose.csv`. They measure a person's body, so the folder is
ignored by git and stays on this computer; the repository is public. The hub shows a row's worst strokes only
to a coach holding a private link (Coach page section). The
session links to the nearest row logged in `rows.txt` on the same day.

## The rules

All numbers live in `Thresholds` in `rowform/rules.py`. Where a rule says
"about", the knee angle may be up to 5 degrees short, roughly what a single
camera's knee estimate is good to.

| # | Rule | How it is measured |
| --- | --- | --- |
| 1 | Catch: shins within 10° of vertical, torso 20-30° forward, elbows > 160° | at the catch, the frame where the handle is closest to the feet |
| 2 | Drive order: knees reach about 150° before the torso swings back; elbows straight until the knees pass about 160° | the knee angle when the torso leaves its most forward angle of the drive for good (by more than 3°), and when the elbows bend below 160° for good |
| 3 | Finish: knees > 170°, torso 20-30° behind vertical, wrists between the belly button and the lower ribs | at the finish, the frame where the handle is farthest from the feet; the wrist's height along the hip-to-shoulder line, 0.25-0.70 of the way up |
| 4 | Recovery order: arms straighten, then the torso tips forward, before the knees bend more than about 20° | the time after the finish of each event; the torso counts as tipped once it is 10° forward |
| 5 | Rhythm: recovery 1.5-2.5 times the drive, at easy rates | on a joined row, the PM5's own times wherever it timed the stroke (Joining a row with the PM5 below); else the camera's: drive is catch to finish, recovery finish to next catch. The check's name says which: `PM5 recovery / drive` or `camera recovery / drive`. Not judged above 24 strokes a minute, by the camera's catch-to-catch rate, nor on a stroke the rower rested after, whose recovery runs across the rest: the PM5 counted the next stroke more than 5 s later or, where the PM5 does not say, the camera's recovery ran over 4 s (`rest_recovery_s`) |
| 6 | Handle path: wrist height within a few cm during the drive | the spread of the wrist's height over the middle 80% of the drive, between its 10th and 90th percentiles, within 5 cm |
| 7 | Consistency: stroke length and catch/finish angles barely vary (Cerne et al. 2013) | each stroke against the session's median: length within 5%, catch and finish knee and torso angles within 5° |

A rule whose body part could not be seen (the rower left the frame or was
hidden for over half a drive or recovery) is shown as `-`, not judged, rather
than failed. A pose model puts every joint somewhere, also one the picture does
not show: feet below its edge land beside the hips, and a hand past it stays at
the edge. So a knee, shin or elbow angle and the wrist's height are read only
where the picture shows the whole limb for most of the half second around: each
joint scored 0.3 or more and farther than 2% of the picture from its edge. When
the legs were out of the picture for most of a row the report says so; rules
1-4 and 7 then show `-`.

## Posture

Beside the rules, each stroke records posture measures. The hinge, the neck
and the back's curve come from the side view (`rowform.posture`), at the catch,
at the finish, and their extremes over the stroke. Head tilt is the stroke's
median, not a catch or a finish (`rowform.headtilt`). They are measures, not
verdicts: no rule passes or fails on them.

| Measure | What it is | Sign |
| --- | --- | --- |
| Torso hinge | the hip-to-shoulder line's angle from vertical | + toward the feet, - leaning back |
| Neck | the shoulder-to-ear line's angle from the hip-to-shoulder line | + head forward of the torso's line, - back |
| Back curve | the angle between straight lines along the lower and upper half of the back's outline | + rounded, - arched, 0 flat |
| Head tilt | the near-ear-to-nose line's angle below level, each stroke's median, shown as the difference from this row's own running median | + nose below the ear; the difference + lower than this row |

The back's outline is read from MediaPipe's body mask: at nine points
along the hip-to-shoulder line, the edge of the body straight behind it. On the
side view, which RTMPose reads, the hub's re-score runs MediaPipe's `heavy`
model on each picture as well, for its mask alone, and RTMPose's points place
the back on it; a picture where MediaPipe finds nobody, or puts the body
elsewhere so that its mask misses RTMPose's hip-to-shoulder line, has no
outline. A
point is left out where the edge runs off the picture or lies next to an arm
(at the finish the elbows pass behind the back, so the upper back's outline is
often hidden there and the finish's back curve reads `-`; the catch and the
recovery show the whole back). Each body has its own resting curve, so the change between strokes, or from the finish to the catch, says
more than the number itself. `row form video` and the side view's re-score read the
mask; the live views leave it off to keep the model fast, so a stroke's back curve
comes only from the re-score. The camera hub reads the back's curve live another
way, from both cameras in 3D, to warn of a rounded catch (Live back curve under
Camera hub below). The report prints the session's medians; `--detail` adds each
stroke's.

Head tilt is read from the live RTMPose points (`rowform.headtilt`): the 45-degree camera when it is filming, and the side camera only when that one is not. The nose and the nearer ear must each score 0.3 or more. Nothing is shown until about 20 strokes have set this row's level, because the angle itself moved 10 to 14 degrees between rows (a cap, the chin or where the laptop stood), so it is never compared with a fixed angle. On the Dec 23, 2026 row in a ball cap, the hub's saved 45-degree track read 15 degrees lower than its running level from 4:55 to 5:00 PM (18 on the strongest RTMPose model, against the earlier 20-degree reading from that row's usual level); the lighter live model reads the usual level about 2 degrees higher, as ROT-51's live-model comparison showed. It is a measure: no warning, and it does not read a turn to the left or the right. Each stroke's tilt and that difference are kept with the stroke's posture in the joined session.

The camera hub reads the neck again after the row with RTMPose whole-body
(`rowform.head`, [rtmlib](https://github.com/Tau-J/rtmlib), Apache-2.0), whose
head points hold steadier than the body models': on side-camera pictures of
real strokes with a cap painted on, MediaPipe's head tilt moved a median 11-13°
a stroke and RTMPose's 3-4°; on the Navy video's strokes, the RTMPose body
model that reads the side view's track moved the catch's neck 2-3.5° under a
painted cap and 5.5-7° in dimmed pictures, the whole-body model under 1° and
0-3.5°. RTMPose also puts the ear point on the ear, where MediaPipe puts it
ahead of the ear on the cheek, so on the Navy video's strokes MediaPipe reads
the neck 6-14° further forward. The whole-body model takes about a third of a
second a picture on the hub's computer, so it reads at most three a stroke: the
catch, the finish, and the picture where the track's neck reads most forward,
whose reading becomes the stroke's most forward neck. Its box around the body
comes from the track's points of the same picture. Strokes read this way carry
`"neck_from": "rtmpose"` in their posture; `row form video` and `row form
track` keep their track's neck, and the live views show none.

## How it works

1. `rowform.pose` runs MediaPipe's pose landmarker on each frame and keeps 19
   landmarks, and the back's outline where the body mask is read
   (`rowform.track`, saved as `.pose.csv`; tracks saved before the ears and
   the outline were kept read with them missing).
2. `rowform.kinematics` picks the side facing the camera and computes knee and
   elbow angles, torso and shin angles from vertical, and the handle (wrist)
   position: its distance from the feet, which stay in one place, in centimetres.
   The rower's own torso is the ruler, taken as 48 cm from shoulder to hip and
   measured in pixels over the minute around each frame.
3. `rowform.strokes` splits the session into strokes at the handle's turning
   points (a turn counts once the handle has come back 30 cm). A drive shorter
   than 65 cm is not a stroke, so a drink between pieces is not counted.
   Where the pose model scores the hands as guesses for seconds on end (the
   rower has left, or the picture misses them), there are no strokes and no
   centimetres.
4. `rowform.rules` scores each stroke; `rowform.report` prints it;
   `rowform.session` saves it and links the logged row; `rowform.daily` makes
   the `row` report line.

## Limits

One camera sees the body flat: angles are best when the camera is square to
the rower's side, and the hand on the far side is a guess. Strokes and
centimetres need the hands, shoulders and hips in the picture, not the feet; the
knee and shin angles do need the feet, and are not read without them. Centimetres
assume a rower about 168 cm tall: one 10 cm taller reads about 6% short. The
stroke during which the camera is moved is lost. The thresholds are
common coaching targets, not lab standards. With two cameras neither has to be
square (see The side view from two cameras below).
Later options: foot force plates, a load cell on the handle (S-type
cell and HX711), or Open Rowing Monitor for the flywheel.

## Clips (`row form clip`)

A silent video of a stretch of a kept row's front-left camera with the room removed: you, the handle, the chain
and the machine stay. It runs on the hub's computer, where the kept rows are, at the lowest priority, and writes
into `sessions/clips/`, which git ignores like the rest of the sessions. It posts nothing.

```
row form clip 20261222T201936 6:35 6:48                 # seconds (395.4), M:SS into the video, or a clock time (20:26:12)
row form clip 20261222T201936 20:26:12 20:26:25 --fill blur --room-too
```

| Option | |
| --- | --- |
| `--fill black\|blur\|PICTURE` | what replaces the room: black (default), the blurred room, or a still picture you choose |
| `--room-too` | also write the removed room alone, with everything kept cut out in black |

`ROW` is the row's stamp (either camera's) or its kept front-left video. It needs that video in
`sessions/video/`, its pose track (the teacher track from `row form reread` when there is one) and a machine
outline for the camera's placement (below). A clip takes a few minutes: the matting model takes about two thirds
of a second a picture on m1studio1.

How a picture is put together:

- **Room.** The per-pixel median of one picture a second from five minutes either side of the clip, with you
  (MediaPipe's selfie segmenter and the pose) and the chain masked out. No empty-room capture is needed.
- **You.** [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) (ResNet-50), with 3 s of
  warm-up. Its code and weights are GPL-3.0, so the weights are downloaded at the first run into the model cache
  and checked against a pinned SHA-256, never kept in this repository.
- **Room check.** Matting that matches the room average is dropped, except the body's solid core and the pose's
  thighs and shins at nine tenths of their width.
- **Handle, chain, machine.** A bar between the wrists; the straight line from the handle that differs most from
  the room; the traced outline.

**Machine outline.** Traced once per camera placement and kept in `sessions/machine/`. A still corner of the room
says whether a row was filmed from that placement, a nudged camera included (up to 120 px); the outline then
follows one fixed part of the machine, the anchor, which can move by a different amount than the corner. A row
filmed from a new placement needs a new outline:

```
row form clip-outline ROW 6:35 --picture trace.png      # the moment's picture, to trace on
row form clip-outline ROW 6:35 outline.json             # keep the traced outline
```

`outline.json` is `{"parts": [{"name": "rail", "kind": "fixed", "poly": [[x, y], ...]}, ...]}` in that picture's
pixels. A `fixed` part shows whatever the camera sees there; the `seat` part (the path it slides along) only
where it differs from the room. `"anchor"` names the fixed part to follow (default: the last one listed; pick one
you never cover, such as the rear stand). `"still": [x0, y0, x1, y1]` names the corner when the default, top
right, is not one you never enter.

## Coach review (`row form review`)

After a row is joined and its videos kept, the hub starts `row form review` for it (its own process, `nice 20`
and in macOS's background band, waiting while any camera films) and it writes `sessions/<row>-hub-review.json`,
`rowform-review/1`. Per counted stroke: its number and hub time; the ten checks' verdicts (`checks`, with the
failed keys in `failed`; the 3D hip hinge is shown but not counted); `back_at_catch`, the back's bend at the
catch in degrees, positive rounded, from the live 3D reading (`source` `live3d`) where the back watch was
steady (`rowform.backwatch`) within 0.35 s of the catch, else the side re-score's mask curve (`mask`), rounded
there when 8 degrees over the row's median catch; hinge and neck at the catch and finish; the PM5's split
and rate (from the bridge's `~/.pm5-bridge/rowing.db`, read-only; null where it is not there), drive and
recovery times, drive length, peak and average force and force-curve flags; and `video`, its seconds and
picture numbers in each kept video (the front camera read at the row's learned offset). `fault` is the failed
checks plus one for a rounded catch, and `worst` names the 12 strokes with the most (faulty ones only,
ties by stroke number).

The hub's `--review` picks what else is made, into `sessions/clips/review/` (git-ignored, excluded from Time
Machine, never copied off the computer):

| `--review` | makes |
| --- | --- |
| `video` (default) | `<row>-sNNN-<view>.mp4` for each worst stroke and each kept view: 3 seconds, H.264, 720p, from a quarter second before the catch |
| `skeleton` | `<row>-sNNN-skeleton.json` (`rowform-skeleton/1`): both views' 2D points, the live spine's points and, where `sessions/rig-calibration.json` is the row's rig, the 3D body, all at 30 a second |
| `none` | no review |

A row is reviewed once its joined session has no review, it was joined after `sessions/.review-since` (written at
the first hub start with reviews; older rows are reviewed by hand) and none of its streams is still in
`.spool`. `row form review ROW [--footage video|skeleton|none]` rebuilds one row by hand, keeping clips
already cut. The skeleton's 3D body uses the rig file as the latest placed row left it, so an older row's may
stand a little off if the cameras moved since.

## Coach page (`row form coach`)

The hub serves a coach's page at `/coach/<link>` on its tailnet HTTPS port and on 127.0.0.1:8767, in the back
page's dark look. It lists the reviewed rows filmed since the link was made, newest first; for the picked row,
its 12 worst strokes ranked by fault with the failed checks named; for the picked stroke, the two clips side by
side (`--review video`) or stick figures with the back line and the 3D body (`--review skeleton`), the checks,
the PM5 numbers beside the row's median, and a note box. Notes append to `sessions/coach/notes.jsonl`. On day 14
after a link's first visit the page asks the coach once, until answered, whether they would use it with their
athletes and what they would pay a month; the answer goes to `sessions/coach/asks.jsonl`.

```
row form coach link NAME     # a new link: 128-bit random token, 30 days; the URL is shown once
row form coach revoke NAME   # ends it
row form coach list          # names, states and dates (no tokens: only their hashes are kept)
```

Links live in `sessions/coach/links.json` (mode 600, SHA-256 of each token). A new link for a name ends the
older one. An unknown, revoked or expired link answers 404, as does a row filmed before the link or a clip the
review does not name. Clips are sent with HTTP range requests, `Cache-Control: no-store` and no download control
on the page; a screen recording cannot be stopped. Pages carry `no-referrer` and `noindex`.

`/coach/you` (tailnet only: it answers 404 to a request carrying a proxy's forwarding headers, so a public proxy
must not pass it) shows the rower each note under its stroke, new ones marked. `row` adds `Coach: N new notes`
to the day's report until `/coach/you` is opened (`rowform/daily.py`, the marker is `sessions/coach/rower-seen.json`).
A public route to `/coach/<link>` is a later part.

## Voice (`row form voice`)

The cameras record no sound, but Talon and Handy on the MacBook keep what they heard through the same microphone.
This puts those recordings back under a kept row, each at the moment it was said. It runs only on m1studio1,
copies only audio and text there, never moves the video and posts nothing.

```
row form voice 20261223T153559                     # the side video with its sound
row form voice 20261223T153559 --view front45
row form voice 20261223T153559 --clip form/sessions/clips/NAME.mp4     # a `row form clip` video
row form voice 20261223T153559 --drop N5m0XsuT,handy-1798072865        # leave clips out
```

| Option | |
| --- | --- |
| `--view side\|front45` | which kept video (default side) |
| `--clip FILE` | a `row form clip` video instead of the whole row |
| `--drop IDS` | leave these clips out, by their ids in the clip list |
| `--no-gather` | mix what was already copied |
| `--gather-only` | only copy the recordings and read the clock, as the hub does |
| `--from HOST` | the computer that recorded (default `macbook`, over ssh on the tailnet) |

It writes into `sessions/voice/<row>/`, which git ignores: `NAME.voice.m4a` (48 kHz AAC), `NAME.voice.mp4` (the
video's pictures copied, with that sound) and `NAME.voice.json`, the clip list: each clip's id, source, file, hub
time, length, how it was placed and what was said. It holds dictation, so read it before sharing the video. The
video must be kept or exported first, which the hub does once nobody rows.

- **Gathering.** The hub copies a row's recordings every 10 minutes while it films and again 70 s after it ends,
  since Handy's log held 48 minutes when measured. It lists the row in `sessions/voice/<row>/` as filming starts,
  so the copy after the end comes however short the row and across restarts, and the next row beginning within
  those 70 s does not put it off; a restarted hub also copies 70 s after it starts. A copy that fails (the MacBook
  asleep) is tried again every 10 minutes for 7 days, and every `row form voice` copies what is new first. Taken:
  Talon's FLACs and command records and Handy's WAVs of the row and a minute either side; of Handy's `history.db`
  a backup cut to those WAVs, and of its log only the "recording stopped" lines.
- **Talon** clips start at their write time less the `total_ms` and `audio_ms` in their tags. The `timestamp_s`
  tag is another clock, seen 50 s off.
- **Handy** writes a WAV as recording stops and leaves pauses out of it. Its log gives the full length, so the
  clip starts at write time less that. The cut time goes back into the middle of the stretches that stay quiet for
  a second or more, or in front where there is none. A clip with no log line ends at its write time and is marked
  estimated. Where Handy and Talon overlap, Handy is heard. A Handy clip can be off by up to about half a second:
  where exactly it paused is not recorded.
- **Clocks.** Each copy reads the MacBook's clock against the hub's by round trips (the hub's own rule, above).
  The rowing checks it: the flywheel is faintly audible, and one offset for the whole row is fitted to the PM5's
  strokes over every stretch of sound of 5 s or more. It moves the sound only when there is no clock reading or
  the two differ by over 0.5 s, and only when 4 of 6 sound bands name it, both halves of the sound (alternate 30 s
  blocks) name it too and it beats chance. On the first real row tried the halves disagreed, so there the clock
  alone places the sound. The list says which.

## Camera hub (`row form hub`)

A service that takes the laptops' cameras as video, on m1studio1, the computer
that runs the PM5 bridge; each laptop keeps a web page open, which draws the pose
over its own video. It films only while the bridge's `/obs/ws` feed says the PM5 is
connected, and for 60 s after it drops. The hub and the bridge must run on the
same computer: the bridge stamps each stroke on its own clock, and the hub stamps
each frame on the same clock, so the two line up without an offset.

```
row form hub                 # run the hub (launchd keeps it running)
row form hub cert            # renew the tailnet certificate (a weekly launchd job)
row form hub rescore FILE    # re-score one stream by hand (the hub does this itself)
row form export TARGET       # copy a stream into an MP4 by hand (the hub does this itself)
row form keep TARGET         # copy a stream into a small checked HEVC MP4 by hand, leaving the spool
row form reread              # read kept rows again with the slow models (overnight; the launchd job runs it)
```

- **Pages.** Both laptops open the same link, `https://studio.hippo-tilapia.ts.net:8766/`
  (it opens `/camera`), and stand anywhere (The side view from two cameras below). The hub
  gives each laptop a place as its page joins, `side` or `front45`, and moves them by what
  they see (Which laptop is which, below); the page's title names its place and its
  `place` line where its camera stands. A link that still names a view
  (`/camera?view=side`, from before) opens the same page, which offers that view once as
  where its laptop stood. Each page asks for 1280x720 at 30 fps and sends H.264 (WebCodecs; JPEG where that is missing, a key frame
  each second, about 2.5 Mbps) over one WebSocket. A worker thread reads and
  sends the frames, so a background tab keeps capturing. `/camera?codec=jpeg`
  forces the JPEG path. `GET /api/status` shows each view's clock, frame rate,
  drops and capture delay, who reads its pose and how fast, and the load
  average, and where a pose's time goes: `frame_size` and `frame_bytes`
  (median), `transit_ms` (the page's stamp to the hub: on the arrival basis,
  the page's encoder plus the network), `capture_delay.encode_ms` (the page's
  own encoder time), and, while the hub's own model reads the view, under
  `live` that pose process's last two seconds: `model_fps`, `model_ms` (median
  and p95), `decode_ms`, `queue_ms` (waiting for the pose process),
  `pose_lag_ms` (the page's stamp to a finished pose), `detected` (the share of
  model runs that found a person), and `received` and `skipped` since the
  camera started. When the page changes, each open page reloads itself to it
  (at most once a minute), mid-row too: the hub reads `camera.html` every second
  (`PAGE_WATCH_S`) and tells the open pages its new version, and a page that
  reconnects after a restart compares the version the hub names. A page sends
  what it holds before it reloads; the reload itself leaves a short gap in that
  view (the camera starting again), in the same spool. It reloads only once the hub
  has stayed up 10 s since naming the version (`SETTLED_MS`): a reload caught by the
  restart that follows a pull would leave the tab on Chrome's error page, which a
  background tab never leaves. Each page also holds a browser lock, because Chrome
  can freeze a background tab that is not filming, and a frozen page misses the row's
  start and a restarted hub.
- **When Chrome has no WebSocket to give.** Chrome limits the WebSockets open across
  all its tabs, at a number it varies from about 255 up. Past it a new one waits, with
  no error, until others close: a page that lost its socket to a hub restart was once
  away for 25 minutes. After 3 s (`OPEN_MS`) the page gives up on the WebSocket and
  talks over plain requests instead (`POST /link`, `rowform/hub/link.py`), which Chrome
  counts apart: one post at a time, 10 a second while filming, each answer carrying
  what the hub has to say. `link` in `/api/status` says which a page is on,
  `websocket` or `requests`. It tries the WebSocket again at its next reconnect.
- **Restarting mid-row.** A new version can go live while someone rows
  (`launchctl kickstart -k`): the row is not split. On SIGTERM the hub ends each
  spool on a whole frame, notes its stream `interrupted` and closes the pages'
  sockets. A hub that starts within 60 s of the row's last frame (the gate's
  grace; a crash counts too) films on into the same spools and stroke log, and
  the row gets one re-score a view and one join at its end. Meanwhile each page
  keeps encoding and holds up to 30 s of frames, stamped as filmed, retries
  after 250 ms doubling to 2 s, and sends them once the hub can place its
  stamps: after the page's six opening pings, since the first answers of a hub still
  starting can be hundreds of ms late. The hub asks the bridge for the strokes it missed
  (`/obs/ws?strokes_after=<last logged>`, or from a gap in the reopened log; a
  bridge without that replay ignores it and those strokes are lost), logs each
  stroke once, and retries the bridge every second while filming. A row the hub
  was away from longer is re-scored and joined from what it has.
- **Clock.** A page pings the hub every 5 s and reports each round trip; the
  hub uses the offset from the ping with the smallest possible error (half its
  round trip, plus the drift two clocks can build up since) and puts every
  frame's stamp on its own clock, the hub computer's. While the network stalls
  and every ping is slow, the last quick one stays in use, so the stamps do not
  jump. A round trip over 1 s never sets the clock: a page that connects during a
  stall is filmed from its first quicker ping, and its frames until then count
  as `ignored_frames`. Each time a camera starts,
  the page decides once which stamp its frames carry: if the browser's frame timestamp
  reads as a small positive age on the page's clock, the camera's capture time;
  otherwise the time the page received the frame. `capture_delay` in
  `/api/status` gives that basis and the mean capture-to-stamp delay in ms (null
  on the arrival basis, where it is not measured).
- **Side view.** The hub reads it itself, live and in the re-score, with RTMPose
  (`rowform.rtmpose`: RTMPose-m through rtmlib, on the Mac's GPU through Core ML,
  about 10 ms a picture on m1studio1), and its page loads no model. On real rows
  MediaPipe loses the rower there: its `full` model found the body in under half
  the pictures of eight stretches of rowing and had it in the right place in about
  a fifth, because it scores the body under its own cut-off in that dim view, and
  at the finish the back runs off the picture's edge; the `heavy` model finds a
  body in nine pictures in ten, but in the wrong place at most finishes. RTMPose
  read 97 to 100% of them, 97% in the right place. RTMPose has no world
  coordinates, so this view's track leaves those columns empty. Its re-score
  also runs MediaPipe's `heavy` model on each picture, for the body mask the
  back's outline is read from (Posture above). Its published
  model is fetched once into the model cache and checked against a pinned
  SHA-256. `/api/status` shows `pose_source: hub` for this view.
- **Front-left view.** The hub reads it with RTMPose too, since the side view
  built from both cameras (below) is only as good as both readings: on a recorded
  row MediaPipe's front-left torso put the built one about 10° off at the catch.
- **A page that reads its own pose.** A view left out of `HUB_MODELS`
  (`rowform.hub.pipeline`) is read by its page instead: MediaPipe's `full` model in
  the page's own browser (MediaPipe Tasks for web in a worker, on the GPU through
  WebGL, or the CPU without it) draws the result over its video at once and sends
  the hub the 33 landmarks of each frame it read, stamped like the frame. The hub
  is that view's fallback: it reads it when the page sends no landmarks (an older
  page, `?pose=hub`, a browser whose model failed to load or stopped answering for
  5 s), when its first landmarks have not come 15 s after the cameras came on, or
  when they stop for 2 s while its frames keep coming. The hub serves the browser's
  files itself under `/pose/<version>/`: MediaPipe Tasks for web, fetched once from
  npm and checked against the integrity hash npm publishes, and the cached `.task`
  model.
- **Keeping up.** Whichever model the hub runs, it runs on the newest picture it
  has: when the model is slower than the camera, it decodes the pictures that piled
  up (from the last keyframe) and skips the model on all but the last, so the
  overlay lags by one model run, not by a queue. Any model loses a rower who leaves
  the picture or sits in the dark: keep the whole body, from the catch to the
  layback at the finish, in frame, and light it. The whole stream goes to the hub
  either way, and once the cameras go off a low-priority process re-scores it.
  Its model and the live one share the GPU, where nice does not reach, so the
  hub starts a re-score only while nobody rows; one that a row starts during
  stops reading pictures within a second while any `.spool/*.json` reads
  `recording`, and goes on once the row is over.
- **Pose rate and delay.** `/api/status` gives each view's `pose_source`
  (`browser` or `hub`), `pose` (landmark sets a second reaching the hub, and
  their median and 95th-percentile delay after capture, from whichever source),
  and `page_pose`, the page's own report of what it draws: the source, the
  GPU or CPU, poses a second, how late each is drawn after capture, and how long
  the browser's model takes per frame. The page shows the same on its `pose`
  line.
- **Repositioning hints.** From each live pose, whether the page's browser
  or the hub read it, the hub names the one change
  that would let that camera see what its checks need (`rowform.framing`), and
  the camera page draws it over the video: "No one in view", "The picture is
  black" (Black picture below), "Turn the camera left" or "right", "Tilt the camera up" or "down" (a body cut off at that edge
  of the picture), "Move the camera back" (cut off at both), "Move the camera
  closer" (the body under 40% of the picture each way). One stroke can move the
  body in and out of the picture, so a hint answers for the last 3 s together: it shows once 1 s of
  them asked for it and clears once under half a second did. Left and right are as the page
  shows the picture, unmirrored. The hub only reads the cameras while the PM5 is
  connected, so the hints show then.
- **Black picture.** A laptop with its lid shut, or its camera covered, still films:
  every picture black. On three rows of Dec 25-27, 2026 the side laptop filmed that way
  from start to end, and the page said "No one in view", as for an empty room. Each picture
  the hub's model reads is also checked for light (`rowform.framing.black`): its brightest 1%
  of pixels under 24 of 255 is black (those rows read 4 at most, a lamplit room over 200).
  After about 1 s of black pictures that camera's hint becomes "The picture is black: open
  this laptop's lid or uncover its camera", and the other camera's page says which laptop's
  picture is black, since nobody is looking at the shut one. Its live pose up the bridge feed
  carries `"picture": "black"` (Live pose on `/strokes` below), the hub logs it once, and
  `/api/status` has `black: true` for that view. It clears with the hint, about 2.5 s after the
  picture is lit again. The black frame a camera sends as it starts (under half a second) never
  shows. The hub cannot open a lid: it only says so while the row can still be filmed.
- **Live posture.** While the side camera stands square, its page also prints the
  torso's hinge of the newest picture (as in Posture above). It prints no neck: each stroke's
  neck is read after the row by RTMPose whole-body (Posture above), and the
  live model's head points can put it up to 12° elsewhere at a catch; and no
  flat back curve, which needs MediaPipe's body mask, read only in the re-score
  (the live back curve below is read in 3D instead).
- **Live back curve.** Once the hub has placed the two cameras (The side view
  from two cameras below), it reads the back's curve from both views in 3D,
  wherever the laptops stand, and warns when the back rounds at the catch
  (`rowform.hub.backlive`, `rowform.spine`, `rowform.backwatch`). Neither live
  pose model gives the spine, so a process of its own decodes both views' frames
  again and, at most 10 times a second (`BACK_HZ`), reads
  [SpinePose](https://github.com/dfki-av/spinepose) (`spinepose-m`, through
  rtmlib) on the newest side picture and the 45-degree picture within 17 ms of
  it, after the capture offset. SpinePose's 37 points are Halpe26's body points
  and nine along the spine and neck. Its weights are published under CC BY-NC
  4.0 (non-commercial use only), fetched once into the model cache and checked
  against a pinned SHA-256.
  - *Measure.* The hub lays both pictures' points into 3D through the placing
    (`rowform.tri.angles.triangulate_points`), leaving out a point either view
    scores under 0.3 or whose two lines of sight miss by more than a placing may
    miss by at its median (15 px). The bend is the angle between straight lines through the lower
    four and the upper four of the back's seven points (pelvis to the base of
    the neck), seen along the line between the hips and shoulders. It is read
    while at least two of each half's four points are, a hidden one between
    two read ones put on their line (on the kept rows of Dec 22-23, 2026 that
    read the back in 32% of moments, against 16% with all seven needed; the
    catches' readings change more from one to the next, 6.6 degrees at the
    median against 4.8): + rounded,
    - arched, 0 flat. An angle needs no scale, so the placing's own ruler, the
    rower's torso, serves. Until the cameras are placed there is no reading and
    no process: a picture from 45 degrees foreshortens the back. With the Navy
    stroke's SpinePose points filmed by two virtual laptops at 45 degrees, the
    bend through both came within 0.5 degrees of the square side picture's at
    the median and 2.4 at most; the one 45-degree picture alone read it up to 7
    degrees off.
  - *Catches.* The hands' distance from the feet along the line the pelvis
    slides on, with the strokes' own 30 cm turn and 65 cm drive (How it works
    below). A catch's reading is the median within 0.15 s of it.
  - *Trust.* A reading is trusted once six catches in a row have one, the
    median change from one catch to the next over them is 3 degrees or less,
    and the first such run's catches spread (median absolute deviation) 2
    degrees or less; that run's median becomes this rower's own flat. A catch
    is rounded at 8 degrees or three standard deviations over it, whichever is
    more, and the warning shows from the second rounded catch in a row, only
    while trusted. A catch with no reading starts the count again, and so do a
    new row and a hub restarted mid-row. These are starting values that no recording of a rounded catch
    on an erg has tuned. On public videos: a person bending to lift reads -5
    degrees with the back held flat and +17 rounded, and its flat stretch never
    reads steady enough to trust; the Navy instructor's catches read 7-16
    degrees and are trusted at the sixth with no warning, then not steady
    again as the video's demonstrated mistakes move the catch 3-4 degrees a
    stroke. A catch that never reads steady never warns; the record below
    holds what a real row reads, for setting these.
  - *Pose rate.* The process runs at a lower priority (nice 10) on the GPU
    through Core ML, about 21 ms a pair. On an 8-core Apple M2 fed the Navy video
    at 1280x720 and 30 fps, both views' RTMPose read 30.0 pictures a second in
    about 10 ms with it and without it, and 29.9-30.0 in 10-11 ms beside four
    busy processes, with it or without it; the back read 8-8.5 pairs a second.
  - *Status and record.* `/api/status` has `back`: whether there is a rig and a
    process, pairs read a second, `unseen` (pairs where a view found nobody),
    `model_ms`, `dropped` frames, any `error`, the reading `now` and the last
    `catch`'s judgement. Every reading (its points, in the rig's units) and
    every catch's judgement go to `sessions/<time>-hub-back.jsonl`, for tuning
    the trust rule on real rows; like the rest of `sessions/` it measures the
    rower's body and stays on the hub's computer. A hub stopped mid-row stops
    the process with it, and the next hub reads on into the same file.
- **Output.** `sessions/<time>-hub-<view>.pose.csv`, a normal pose track with
  extra header lines `view`, `clock` (the hub computer's name, such as
  `m1studio1`), `t0` (seconds since the epoch of `t = 0`), so a frame's
  absolute time is `t0 + t`, and `pose_source` (`browser`, `hub` or
  `browser+hub`) until the re-score replaces it. The encoded stream is
  spooled in `sessions/.spool/` and, with `--keep compressed` (the default, and
  what m1studio1's launchd job runs), re-encoded into `sessions/video/` after the
  row's re-score and join and then deleted (Video below). `--keep none` deletes it
  once the re-score succeeds and the camera's own pictures are copied into an MP4;
  `--keep week` keeps it 7 days, `--keep all` keeps it. A stream whose re-score, export
  or keep job failed, or that a restart interrupted, is kept and tried again when the
  hub next starts. All of it stays out of git, and the footage never leaves the
  hub's computer: `sessions/video` and `sessions/clips/review` are excluded from Time Machine
  (`tmutil addexclusion`, which the hub runs at each start).
  After the side view's re-score the hub keeps each stroke's posture, its
  neck read again by RTMPose (Posture above), in
  `<time>-hub-side.posture.json`, where the row's joined session takes it
  from (Joining a row with the PM5 below).
- **Back check.** The side view's re-score looks for moments a hand stayed on
  the lower back (`rowform.moments`): held 2 s, or 0.75 s when the back's curve
  in the 20 s before was 3° rounder than the row's usual. Each moment keeps a
  GIF (from 2 s before the hand arrived, at most 8 s, 360 px wide) cut from the
  stream before it is deleted, in `sessions/<time>-hub-side.moments.json` and
  `.moment-NN.gif`. The camera pages then link to
  `https://studio.hippo-tilapia.ts.net:8766/back`, which shows each moment's
  GIF and time in the row and asks whether the back hurt then; the yes or no
  answer is saved with the moment (`GET /api/moments`,
  `POST /api/moments/answer`). A hand on the back can as well be a shirt or
  an itch: a moment is a prompt to ask, never a diagnosis. No public recording
  of a hand on a lower back seen from the side was found to test the detector
  on, so its limits are starting values.
- **Network.** Plain HTTP on `127.0.0.1:8767` only. A browser only allows a
  camera on HTTPS or localhost, so the hub also serves HTTPS on port 8766 on
  the computer's tailnet address only, with a certificate from `tailscale cert`
  (`row form hub cert`, then renewed weekly). It never touches Tailscale Serve
  or Funnel. Without a certificate (or before the tailnet address is up after a login) the hub
  runs on loopback only, logs why, and tries the HTTPS port again every minute.
- **Live pose on `/strokes`.** The hub sends each view's newest live pose, from
  whichever model reads it (the page's browser or the hub's own), up its bridge
  feed socket: up to 17 points as shares of the picture, with the picture's size,
  at most 10 a second (`POSE_OUT_HZ`), never a picture. The bridge passes it only
  to the `/strokes` pages on the tailnet, which draw it as a stick figure per
  view, and keeps none of it. A slow link drops older poses instead of falling behind.
  The side view's pose also carries its `posture` (`{"hinge": -37.6, "back":
  {"deg": 9.4, "trusted": true, "warn": false}}`, the hinge as the camera page
  prints it, the back as Live back curve above reads it, or null), which the
  rowing page prints under the side figure. Once about 20 strokes have set this
  row's level, the pose of the camera that read the head (the 45-degree camera
  when it is filming, otherwise the side camera) also carries `head`
  (`{"tilt": 11.5, "diff": 19.8}`, the stroke's median angle below level and how
  far that sits from this row's own median; positive is the nose below the ear,
  and a positive difference is lower than this row). The rowing page prints
  that difference under the 45-degree figure, such as `head 20° lower`, and
  beside the hinge and the back under the 3D body where that figure stands
  alone on a phone. It is a measure, with no warning. A view whose picture is
  black (Black picture above) carries `"picture": "black"`, and the rowing page
  says so in its figure.
- **Live 3D body on `/strokes`.** At the same rate, while the cameras film, the hub
  pairs both views' last 3 s through the rig (`rowform.tri.angles.triangulate`) and
  sends the newest moment both saw as one body (`rowform.hub.body3d`):
  `{"type": "body3d", "state": "ok", "pts": {"left_knee": [f, l, u], ...}}`, metres in
  the rower's own axes as the rig found them (f along the rail toward the feet, l to the
  rower's left, u up), so the page draws it the same way however the laptops stand.
  Until the hub has placed the cameras from this row's rowing (or the room check let
  it keep the last row's rig), `state` is `learning`; with a rig but no moment both
  views saw, `unseen`; `pts` is then null. A laptop moved during a row is drawn from
  the old rig until the next placing, within a minute.
  With a live back reading (Live back curve above), an `ok` body also carries `back`,
  as in the side view's posture, and `spine`: the back reading's nine points within
  0.1 s of the body's moment, from the pelvis to the top of the neck, in the same
  axes (`body3d.to_rower`), which the page draws as the back's line.
- **Bridge feed.** The agent reads the bridge at the computer's own tailnet
  name (`--bridge ws://studio.hippo-tilapia.ts.net:8765/obs/ws`), not the
  `127.0.0.1:8765` default: on m1studio1 another local service listens on
  `127.0.0.1:8765`, and a connection to that address reaches it instead of the
  bridge, which listens on every address. When the bridge logs the hub's socket
  as falling behind, look at the bridge first: in the Dec 23 row the hub's
  socket and two plain readers beside it fell behind at the same moments by the
  same counts while the hub answered within half a second, because launchd ran
  the bridge throttled at priority 20 while phone checks loaded m1studio1. Its
  plist now sets `ProcessType` Interactive, and `row health` names a bridge job
  that runs without it.
- **Every stroke.** A socket that falls behind on the bridge drops its oldest
  status messages first and never a stroke message, and the bridge logs each
  drop (`pm5_sendq` in pm5-ha-bridge). Before that, the status messages of a
  backlog of PM5 frames pushed stroke messages out. The hub still keeps its
  stroke log whole, for a stroke missed some other way (`rowform/hub/gaps.py`):
  a stroke of the piece that comes after a gap, or the PM5's own count (which
  the status messages carry) running past the newest logged stroke when the PM5
  leaves the piece, makes the hub open the feed again at once, asking from the
  stroke before the first one missing. The cameras keep filming through it. The
  bridge keeps its piece's newest 30 stroke messages to send again; a stroke two
  asks do not bring, one older than that, or one of a piece the bridge has left
  is lost. The hub's log names each skipped, recovered and lost stroke with the
  reason, and at the row's end every stroke its log misses. A stroke sent again
  is added to the log when it comes, so its lines are in arrival order. When
  the cameras go off and on again inside one piece (a bridge feed stalled past
  the gate's 60 s grace), the second stroke log counts the piece on from the
  first one's newest stroke, so the strokes counted between the two are asked
  for or named too, and the strokes before them are left to the first log.
- **A row's first strokes.** The PM5 can count a piece's first strokes without
  the bridge ever making one of them. Its link to the PM5 often comes up while
  the rower is already rowing, during stroke 3 or 4. Or the link is up and the
  PM5's first count reaches the bridge at 0 m, where it makes no stroke
  (`observe` in pm5-ha-bridge's `pm5_db`): the piece then begins at stroke 2 or
  3 on the bridge, though its status messages carry the lower count once the
  distance rises. So the hub goes by its feed connection, not by those counts.
  The bridge sends a piece's strokes in order and drops none from an open
  socket, so on a connection that showed the PM5 before the bridge made a
  stroke of the piece (in no piece, at a count of 0, or at a count that then
  started over), the first stroke message is the first stroke the bridge made.
  The hub names the strokes below it as counted before the bridge's first
  stroke of the piece and never asks for them, so the feed does not open again
  on a normal row. On a connection that opened with the piece under way, as
  after a hub or bridge restart in a row's first strokes, the hub asks the
  bridge for every stroke below the first one it brought. A piece first read
  past stroke 4 or 30 s in, which the bridge itself scores as joined midway,
  has every stroke before its first logged one named as counted before the
  bridge or the hub joined it. The row's end line is a warning only when it
  names a stroke lost some other way.
- **tailscaled.** Every link above crosses tailscaled on m1studio1: the pages'
  frames, the agent's bridge feed (traffic to the computer's own tailnet
  address goes out through tailscaled and back in) and Caddy's copy of the
  feed. Its installer, `tailscaled install-system-daemon`, writes a launch
  daemon with no `ProcessType`, which launchd throttles to priority 20; with
  builds, simulators and VMs pushing the load past 500, frames then
  reached the hub seconds late, once up to 100 s. `sudo
  health/tailscaled-interactive.sh` sets `ProcessType` Interactive and reloads
  tailscaled (the tailnet drops for a few seconds, so run it between rows;
  `--undo` takes it back). Running the installer again, as a Tailscale upgrade
  does, removes the key; `row health` then says so on its tailnet line.
- **Video.** Each row's two streams become `sessions/video/<time>-hub-<view>.mp4` and
  `<time>-hub-<view>.timestamps.txt`, one line per picture of the MP4: its capture time on the
  hub's clock, in ms since the epoch, the stamp the tracks and the PM5's strokes are on. Line up
  the side and front-left videos, or a stroke, by those lines. The MP4 plays each picture as long
  after the one before as their stamps say; a stamp that steps back (recordings before the clock
  fix, by up to 7 s) puts its picture 1 ms after the one before, so the MP4's own clock can run
  behind the stamps, never the timestamps file. Pictures before the first keyframe, which no
  player can show, are left out of both.
  - **`--keep compressed`** (`rowform/hub/keep.py`): the camera's stream is about 18 MB a minute a
    camera, the kept copy about 1.8 (side) and 4.6 (front-left) at the same 1280x720 and pace. After a
    row's re-score and join the hub starts one `row form hub keep` process per view, one at a time,
    under `taskpolicy -b` and `nice -n 20`; it waits while any `.spool/*.json` reads `recording`
    (and stops to wait again, at least every 100 pictures of each pass, if a row starts). It decodes on VideoToolbox (the software decoder if that
    fails), encodes `hevc_videotoolbox` at constant quality 55 (`hvc1`, a keyframe at least
    every 10 s: the Mac's encoder adds some of its own while another program encodes video, which
    makes the copy a little larger and loses no picture; PyAV applies the quality only through the
    QSCALE flag and `global_quality`, never `q:v`), then decodes the copy: its picture count, every
    stamp and each picture's moment must be the spool's.
    Only then are `.mp4` and stamps renamed into place, the stream's meta (state `kept`, bytes,
    settings) moved beside them as `<name>.json` and the spool deleted. A copy that fails leaves the
    spool and meta, with `keep_error` in the meta; the next hub start tries again, and a restart
    mid-copy drops the `.part` files and copies it again. The hub still copies each stream into its
    raw MP4 right after the row (the export below), so a video is there within a minute;
    the keep job starts once that export is done and replaces the raw `<name>.mp4` and its stamps with
    the checked small copy, so a raw export of the same name does not survive it.
  - **Reading it.** `rowform.hub.video.pictures(path)` gives `(hub ms, BGR picture)` from a spool or
    a kept video (its stamps file gives the times), so `row form hub rescore sessions/video/<name>.json`
    re-scores a kept row with a newer model, and the posture and moments steps read it too.
    `row form keep TARGET [--out DIR]` copies a spool, its `.json` or a folder of them by hand and
    leaves them; it is how rows held outside the hub (Dec 21 and 22) join the archive.
  - **Free space.** Below 50 GB free the hub deletes kept videos, the oldest row first (their
    meta then says `video_deleted`), at start and before and after each copy. It never deletes a
    spool, track, posture, moments or joined session, and never the newest row's videos, so an old
    row loses its pictures and keeps its numbers. `/api/status` has a `video` block (kept rows,
    bytes and the oldest, streams waiting, failed copies with why, videos deleted for space and
    when, free and floor GB), and `row health`'s camera hub line names a failed copy, free space
    under the floor (broken only when no older kept video is left to delete) and videos deleted
    for space in the last week.
  - **The export (every `--keep`).** The hub runs `row form export` itself once a row is
    over, before its re-scores: one job at a time (the export, re-scores and the join take turns),
    under `taskpolicy -b` and `nice -n 20`, and never while the cameras film. A row that starts
    mid-export stops it, and the export starts again once that row is over. The camera's pictures
    are copied, never re-encoded (H.264, or motion JPEG from a JPEG page). `row form export` takes
    a stream's `.spool`, its `.json`, or a folder of them (the sessions folder means its `.spool`),
    and `--out DIR` writes elsewhere. The videos are kept; `--keep` deletes only the spool.
- **launchd.** `launchd/com.m1studio1.rowformhub.plist` (the hub, KeepAlive,
  `ProcessType` Interactive: without it launchd throttles a job and its child
  processes to a low priority, and on a busy computer the live pose model fell
  minutes behind) and
  `launchd/com.m1studio1.rowformhub-cert.plist` (weekly renewal): copy them to
  `~/Library/LaunchAgents/` and `launchctl bootstrap gui/$UID` each. The hub
  starts again at login, and m1studio1 logs in by itself after a restart. The agents run
  uv's Python 3.14, the interpreter the bridge runs on, in an environment of their
  own. The application firewall is off on m1studio1. Where it is on, as it was on
  the computer the hub first ran on, use an interpreter the firewall allows:
  otherwise the hub accepts connections on the HTTPS port and never answers.

## Joining a row with the PM5 (`rowform-session/2`)

```
row form join SIDE.pose.csv --front FRONT.pose.csv --pm5 ROW.strokes.jsonl   # what the hub does itself after a row
```

The hub keeps the bridge's `{"type": "stroke"}` messages of each row beside its tracks
(`sessions/<time>-hub-pm5.strokes.jsonl`) and, once the re-score is done, writes
`sessions/<time>-hub-joined.json`, which `row form report`, `row form today` and the `row`
report line read. One stroke in it holds the PM5's fields, the side view's seven verdicts and
posture (Posture above) and the front-left view's three verdicts, and the bridge's session id.
`row form join` does the same by hand from saved tracks, taking the posture kept beside the side
track where there is one.

A row whose views were filmed in several stretches, as a hub restart left one before it filmed on in
the same files, joins as one: name every stretch's track and every stroke log.

```
row form join SIDE1.pose.csv SIDE2.pose.csv --front FRONT1.pose.csv FRONT2.pose.csv --pm5 LOG1.strokes.jsonl LOG2.strokes.jsonl
```

Each view's stretches are laid end to end by hub time, each with the posture kept beside it, and a
stroke in two logs counts once. Stretches of one view that overlap in time, or were filmed at
different picture sizes, are refused. The session takes its name from the first stretch, so it
replaces a session joined from that stretch alone.

- **Capture offset.** Each camera keeps a fixed error of its own (encoder, network, which
  clock its stamps follow) that the page's pings cannot see. `rowform.join.offsets` lines up the
  same joints' motion in both views (position against the hip, in torso lengths; the median
  lag of the joints that match, within +-0.6 s) and takes that offset off the front-left view; the
  side view is the reference. Frames then pair when they are within 17 ms; the front checks read
  only paired frames. A view that cannot be lined up (too little shared motion, nobody seen) is not
  judged: its checks show `-`.
- **PM5 time.** Within one piece, `elapsed_s` plus the smallest `t - elapsed_s` over its run is a
  stroke's time on the hub's clock (the bridge's `t` carries Bluetooth delay that varies by stroke;
  the smallest has the least). A run is the strokes between rests: the PM5 stops its elapsed clock
  about 8 s into a rest, so a piece is cut wherever two strokes arrived more than 5 s apart
  (`REST_GAP_S`). Each side-camera stroke pairs with the PM5 stroke nearest by time,
  and the lag `PM5 - camera` is the median over the row, kept for the catch and for the finish. The
  PM5's mark may sit anywhere in the stroke: the event with the smaller lag decides the pairing, and
  nothing assumes which it is. Fewer than three pairs leaves the row unjoined.
- **Which strokes count.** Where the side view's strokes pair with the PM5's, only the paired ones
  are numbered, judged (rule 7's medians too) and counted, in the report and the `row` line. A camera
  stroke the PM5 never counted is a seat rolled without a pull, a pause or the camera being set up: the
  report lists those under "Left out and not judged" with their time, rate and length, the session
  keeps them in `camera_only`, and the `row` line says how many were left out. A row with no PM5
  strokes, or too few pairs to join, counts every camera stroke.
- **Rhythm from the PM5.** Rule 5 reads the PM5's own drive time, the time the flywheel speeds up, and the
  recovery after it, wherever the PM5 timed the stroke. A stroke message carries its own drive but the recovery
  *before* it, so the recovery comes from the PM5's next stroke. A stroke the PM5 counted the next of more than
  `REST_GAP_S` later is one the rower rested after: its recovery runs across the rest, and the next message's
  recovery is not the rest's (a median 1.8 s after the rests of four rows), so rule 5 does not judge it, and
  `--detail` says why, as `not judged (rested after it: the PM5 counted the next stroke 16.9 s later)`. A stroke with
  no next count in the log (the last of a row or a piece, a lost message) is judged on the camera's times, unless the
  camera's recovery ran over `rest_recovery_s`, which is a rest too; a row without the PM5 finds its rests that way
  alone. The report's rule 5 line says how many strokes each timed and how many it left for a rest, as `timed by the
  PM5 on 167; not judged on 46 the rower rested after`, and `--detail` names the times on each stroke's check. On four
  rows of Dec 22 and 23, 199 strokes were rested after (195 shown by the PM5, 4 by the camera); 191 of them had failed
  on the camera's recovery across the rest, a third of the rule's fails. The PM5's drive is about 0.3 s shorter than the camera's catch to finish, while
  the two recoveries agree: on four rows of Dec 22 and 23, the strokes the PM5 timed had a median ratio of 1.5 to
  1.8 by the PM5 and 1.15 to 1.3 by the camera, and rule 5 passed 534 of 1,108 easy strokes where on the camera's
  times alone it passed 256. The 1.5-2.5 range centres the coaches' 2:1, which names no start or end of the drive;
  Concept2's ErgData shows that ratio from these same PM5 times.
- **Front-left checks** (numbers in `Thresholds`): 8 the left and right knees reach half their drive range,
  and the left and right hands half their travel, within 8% of the drive's time of each other; 9 knee
  spread over foot spread stays 0.8-1.25; 10 the hands' height difference moves no more than 0.12 torso
  lengths in the drive. From 45° the near hand is larger and lower in the picture than the far one, so a level
  handle looks tilted and arms that move as one seem to move one after the other. Rules 8 and 10 therefore
  read each hand where its line of sight meets the upright plane it moves in (`rowform.tri.oneview`), and show
  `-` until it is known where the cameras stand. On the first real two-camera row (440 strokes, the handle
  square and level by eye) rule 8 passes 430 strokes and rule 10 434; read off the picture, as they first were,
  they failed 420 and 171. The 8% is tuned on that row: the pose model's own error puts the two sides up to 6% apart in
  19 strokes of 20. Rule 9's and rule 10's numbers are still starting points.
- **Knees in line needs a view across the rower.** Rule 9 compares how far apart the knees and the feet look. A camera
  within 40 degrees of square, on either side, hardly sees either gap, so it shows `-` from there.
- **Live verdicts.** About once a second the hub scores the strokes that just finished and, once
  each pairs with a PM5 stroke (after three have paired), sends `PUT /api/form/camera` to the
  bridge, one body per view: the side body when the stroke pairs and the PM5 has counted the next
  stroke, which brings its recovery or shows a rest after it (Rhythm from the PM5; 5 s after the
  stroke without one), the
  front-left body once that view's frames reach the stroke's finish (`--camera-url`, default the
  bridge's tailnet name; never `127.0.0.1:8765`, which is the voice server on m1studio1). A refused or failed PUT is logged and
  the hub carries on. `--no-verdicts` turns it off. The bridge keeps them in memory only.
- **Limits.** The strokes come from the side view; a row with no side track is not joined.

## The side view from two cameras (`rowform.tri`)

The laptops can stand wherever the rower wants them: in front, beside or behind, on the floor or on a table, near or
far, and with the two sides swapped. There is no setting for it. Two spots cannot work together, whatever the distance:
two that see the rower from nearly the same side (under 35 degrees apart) and two that face each other (over about 160).
The camera pages then say which way to move one of them, also while the side camera stands square: its own picture is
still judged then, but the checks that need both views are not.

A picture not taken from square is foreshortened: read as a side view it puts the torso 10 degrees and more off. So the
hub works out where the two cameras stand and builds the picture a camera square to
the rower would have taken, and the seven rules, the strokes and the centimetres read that.

**There is nothing to calibrate.** While a row is filmed, the hub finds the cameras from the rowing itself
(`rowform.tri.calibrate.place`): half a minute of strokes is enough, and it looks again every minute, so a laptop that
was moved is found where it now stands. The pages say "Working out where the laptops stand: keep rowing,
about half a minute." until then; the first strokes' live verdicts wait for it rather than being guessed. The
placing is kept (`sessions/rig-calibration.json`) with the look of each camera's room (`sessions/rig-reference.npz`,
feature points, not pictures), and the next row uses it from its first stroke if neither room has shifted since
(`rowform.tri.viewcheck`, 6 px at 1280 wide). The joined session places the cameras afresh from every five minutes of
the row.

How it works, and what it leans on:

- **The body is the ruler.** Both hands hold one handle, both feet stand on one plate and the seat runs on one level
  rail, so a rower's left and right joints share their place along the machine and their height (`rowform.tri.body`).
  The fit looks for the placing, focal lengths and clock lag under which every sighting of the shoulders, elbows,
  wrists, hips and knees in both pictures belongs to one such body, with an adult's breadths and limbs that keep their
  length. The rower's own torso sets the scale, as with one camera. A twist, or one hand leading the other, is taken for
  noise here; the front-left checks are the ones that look for it.
- **The search starts from the pictures.** Which way the rower faces in a picture, how wide the shoulders look in it and
  how long the torso is tell each camera's direction within about 25 degrees and its distance. From there, level and
  looking down, and from the usual spots, several fits race and the best one is kept.
- **The built view** (`rowform.tri.sideview`) asks all four sightings of each pair of joints at once, so an arm the
  body hides or a hand past one picture's edge is outvoted. Moments only one camera saw are left blank.
- **A square side camera still wins** (`rowform.tri.judge`). While it stands within 20 degrees of square, on either side, its own
  picture is judged exactly as with one camera, and the built view is only compared with it:
  `views.side.angles.built_view` in the joined session holds, per rule, how often both said the same, and per
  measure how far the built one was off. `views.side.angles.angles` says which was judged: `side camera`, `both
  cameras` or `not judged` (a turned camera whose place could not be worked out: its angles stay blank and a warning says
  why). `/api/status` has the same under `rig`.
- **Rule 11, the hip** (shoulder-hip-knee, at most 70 degrees at the catch and at least 100 at the finish), is judged
  wherever the cameras were placed. Its numbers are a starting point, like those of rules 8-10.
- **What a turned side camera cannot give:** each stroke's back curve, the neck and the back check's moments are read
  from the side picture's own outline and need it square. The live back curve (Camera hub above) is read from both
  cameras and holds at any angle.

On a simulated rower filmed from 47 pairs of spots, 1 to 3.2 m away and up to 1 m above the seat, both cameras were found
within 3 degrees. Filmed by two cameras at 45 degrees, with a pose model's errors added, the built torso and elbow
come within about 5 degrees, the knee within about 9 and the stroke's length within 6%. Keep the body in both pictures
from the hands to the feet: a joint that fewer than two of its four sightings show is left blank, and an angle or the
wrist's height is read only where its joints were there for most of the half second around, as in one camera's picture.
With the feet out of both pictures the leg checks show `-` and the rest is still judged. Laptops 1.1 and 1.3 m from the
rower could not fit a whole body at any tilt on two real rows; at 45 degrees about 1.8 m does.

`rowform.tri.angles.triangulate` gives each joint's point in space from the same placing.

**Which laptop is which** (`rowform.tri.roles`). Both laptops open the same link, and no two can stand in the same spot,
so what each one sees tells them apart. Each browser keeps an id for its laptop and the place the hub last gave it;
the first laptop to join takes the place it last had, else the free one, and a second page on the same laptop takes
its laptop's place. A third laptop waits until one of the two closes. Then, while a row is filmed:

- **A first guess, within about ten seconds.** Before the cameras can be placed, each picture alone says how far round
  its camera stands (how far apart the shoulders look beside the torso's length). If the laptop in the side place
  stands more than 25 degrees farther round than the other, they trade places, once a row.
- **The placing settles it.** Once the hub has placed both cameras, the side place goes to the one nearer square to
  the rower's side, on either side, when it is more than 10 degrees nearer.
- **Trading places mid-row** loses nothing: each stream so far is one laptop's, so its files go on under the other
  place's name, the placing and the clocks' lag are turned round to match, and each page is told its new place. A
  hub restarted after it films on into the right streams, and a restarted hub gives each laptop the place its page
  names.
- **Where each camera stands.** From the placing, each page's `place` line gives which way its camera faces in radians
  (and degrees: 0 is square to the rower's right side, -0.79 the front right, -2.36 the front left, 3.14 square to
  their left) and its z: how far in front of the camera the rower's hips are along its line of sight, in metres (the
  rower's torso sets the scale, as everywhere in the placing), with when it was placed. Between rows it shows the last saved placing.
  `/api/status` has the same under `rig.cameras` (`angle_rad`, `z_m`, `placed`), and `rig.swaps` counts this row's
  moves. A rig saved before the hips were kept gives no z until the next placing.

## The overnight re-read (`row form reread`)

```
row form reread [--models rtmpose-x,rtmw-x,vitpose-l] [--stride 2] [--row 20261222T201936]
```

The kept two-angle video of a row (Video above) holds more than the live models read. This job reads it again with
three slow models that cannot run live (`rowform.reread`): RTMPose-x (body, 384x288), RTMW-x (whole body, 384x288,
scores 0 to 6 divided by 6 to match the others) and ViTPose-L (COCO-17, ONNX from JunkyByte/easy_ViTPose, so no
heel or toe). Each is fetched once and checked against a pinned SHA-256. Time a picture on the loaded
m1studio1's GPU, where all three give the processor's own points: RTMW-x and RTMPose-x 22 to 37 ms and ViTPose-L about 47.
Core ML does not take ViTPose-L's file whole as published, so the first run writes a copy it does take beside it,
`vitpose-l-coco.gather1.onnx` (1.2 GB); `rowform/reread/readers.py` says what differs. Each pass logs how many pictures it
read and in how long.

- **What it writes.** For each kept row and camera, every model's own track in `sessions/teacher/`
  (`<name>.<model>.pose.csv`), their per-joint median beside the live track as `<name>.teacher.pose.csv`, and
  `sessions/<row>-hub-teacher.json` (`rowform-teacher/1`). A joint is the median of the models whose score is at least
  `rtmpose.MIN_SCORE` and is blank unless two are that sure. Every second picture is read (`--stride`).
- **The checks** (`rowform.reread.checks`), taken for the live track, each model and the median, in the JSON's
  `checks`, over the strokes that pair with one of the PM5's (the row's `*-hub-pm5.strokes.jsonl`, named for the row's
  own start, `row_ms` in the kept video's JSON, which can be minutes before the cameras'; a video kept before the hub
  noted `row_ms` takes the log within two minutes of its side camera's start): per camera, `length_ratio`, the median
  of the track's stroke length over the PM5's `drive_length_m`; `length_gap_cm`, the median gap between the two once
  that ratio is divided out; and `drive_spread_s`, the median distance of its drive time minus the PM5's
  `drive_time_s` from the row's own median of that. A constant bias therefore shows in the ratio, never in the
  gap. Every reading of a camera is measured
  on the arm the median track is surest of (`arm`). These are whole-row numbers, not to be held against a gap taken
  over a few minutes: the ratio itself changes along a row (0.86 to 0.91 over one row's two-minute stretches). The live track is the one beside the
  session, which the hub's re-score has replaced by then (`rescored=1` in its header). And `fit`, the
  two-camera fit from the body self-calibration (`rowform.tri.calibrate.place`): the median sighting's miss in px,
  how many moments it was fitted on, or why it could not be placed (under 30 s of rowing at this stride).
- **One job at a time, at the lowest normal priority, never while the hub films.** A lock in `sessions/teacher` keeps a second
  `reread` from starting (it says so and exits); the hub's `.spool/*.json` are read about once a second and the job
  waits while any says `recording`. The launchd job `launchd/com.m1studio1.rowformreread.plist` (every 30 minutes, nice
  20) starts it; it exits at once when no kept row is left. It is `Interactive` to launchd: in the background band a
  picture took about twice as long whenever a phone check ran on m1studio1.
- **Resuming.** A pass keeps a checkpoint (`<track>.part.jsonl`), so a restart, or a row that began, continues from
  its last picture. A row is done when its JSON names the same models and stride, every camera now kept and the PM5 log
  found now: the hub keeps a row's videos one after the other, so a row may be read from its side video first and
  finished from the other at a later start, and a record without the row's PM5 log is made again from its finished
  tracks. A failed row is logged and tried again.
- **The footage is only read** from `sessions/video` and never copied; nothing but joint tracks and numbers is
  written, all git-ignored with the rest of `sessions/`.

### Checked training labels

After a row's teacher tracks are written, `row form reread` makes 2D training labels from them (`rowform.labels`).
For each picture of one camera, the other camera's joints are read at the same instant, the two lines of sight are met
in space with the cameras placed from the rowing itself, and the point is put back into the picture.

- **What passes.** Both cameras sure of the joint; the met point within 5 px of what each of them read; and the joint's
  limbs as long as they usually are in that five-minute stretch (within 10%, or 3 cm where that is more). A limb that
  cannot be measured vouches for nothing.
- **Rows that cut off the feet.** Rows `20261222T201936` and `20261222T203505` (`FEET_CUT_OFF_ROWS`) get no knee, ankle, heel
  or toe label: the models guess them, and two guesses can agree.
- **What it writes.** `sessions/labels/<row>-hub-labels-<view>.json`, COCO keypoints in Halpe26 order (26 points; the
  eyes, head, neck, mid-hip and small toes are never labelled, `v` 0). Each image names its kept video, the picture's
  number in it and `hub_ms`, its time on the hub's clock; `file_name` is where a trainer that extracts the picture
  should put it. The box is the whole body as the teacher saw it.
- **The summary.** `sessions/<row>-hub-labels.json` (`rowform-labels/1`) says per camera how many pictures were read and
  labelled, how many joints the teacher was sure of, how many passed, why the rest did not (`left_out`) and how many of
  each joint passed. Delete it to have the next run make the labels again.
- No picture is written, and everything stays under `sessions/` on this computer.

## Tests

From the repository's top folder:

```
npm run test:form   # uv run --project form pytest form
```

The tests run on pose tracks read from a public-domain U.S. Navy rowing video
(`tests/fixtures/README.md`), so they need no camera or video. No public recording shows a
second camera, so the two-view tests make the second camera from the same real tracks. The hub's pipeline tests
run MediaPipe's full model on rendered H.264 pictures, and the side view's tests run
RTMPose on a still of the Navy video (each model downloads once).
