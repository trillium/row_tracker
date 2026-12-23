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
row form --help               # every option
```

## Setup

It needs [uv](https://docs.astral.sh/uv/) (`brew install uv`). The first run
creates `form/.venv` with MediaPipe, OpenCV, numpy, aiohttp, PyAV and rtmlib, and downloads the pose
model (about 30 MB for the heavy model used on videos, 9 MB for the full model
used live) to `~/.cache/rowform` (set `ROWFORM_MODEL_DIR` to keep it elsewhere).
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

The line is read with the system `python3` from the saved session files, so
the report never waits on MediaPipe. Form results are never sent to Slack.

## Sessions are private

Each session is saved as `form/sessions/<time>-<source>.json`, with the pose
track beside it as `.pose.csv`. They measure a person's body, so the folder is
ignored by git and stays on this computer; the repository is public. The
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
| 5 | Rhythm: recovery 1.5-2.5 times the drive, at easy rates | drive is catch to finish, recovery finish to next catch; not judged above 24 strokes a minute |
| 6 | Handle path: wrist height within a few cm during the drive | the spread of the wrist's height over the middle 80% of the drive, between its 10th and 90th percentiles, within 5 cm |
| 7 | Consistency: stroke length and catch/finish angles barely vary (Cerne et al. 2013) | each stroke against the session's median: length within 5%, catch and finish knee and torso angles within 5° |

A rule whose body part could not be seen (the rower left the frame or was
hidden for over half a drive or recovery) is shown as `-`, not judged, rather
than failed.

## Posture

Beside the rules, each stroke records three posture measures from the side
view (`rowform.posture`), at the catch, at the finish, and their extremes over
the stroke. They are measures, not verdicts: no rule passes or fails on them.

| Measure | What it is | Sign |
| --- | --- | --- |
| Torso hinge | the hip-to-shoulder line's angle from vertical | + toward the feet, - leaning back |
| Neck | the shoulder-to-ear line's angle from the hip-to-shoulder line | + head forward of the torso's line, - back |
| Back curve | the angle between straight lines along the lower and upper half of the back's outline | + rounded, - arched, 0 flat |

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
mask; the live views leave it off to keep the model fast, so live sessions have
no back curve. The report prints the session's medians; `--detail` adds each
stroke's.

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
knee and shin angles do need the feet, and are guesses without them. Centimetres
assume a rower about 168 cm tall: one 10 cm taller reads about 6% short. The
stroke during which the camera is moved is lost. The thresholds are
common coaching targets, not lab standards. With both cameras calibrated, the
knee, hip and elbow angles are true 3D (see Calibrated 3D angles below).
Later options: foot force plates, a load cell on the handle (S-type
cell and HX711), or Open Rowing Monitor for the flywheel.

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
```

- **Pages.** `https://studio.hippo-tilapia.ts.net:8766/camera?view=side` (the
  camera 90° to the rower's right) and `.../camera?view=front45` (about 45°
  front-left). Each page asks for 1280x720 at 30 fps and sends H.264 (WebCodecs; JPEG where that is missing, a key frame
  each second, about 2.5 Mbps) over one WebSocket. A worker thread reads and
  sends the frames, so a background tab keeps capturing. `/camera?view=side&codec=jpeg`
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
  (at most once a minute): the hub reads `camera.html` every second
  (`PAGE_WATCH_S`) and tells the open pages its new version, holding it while
  the cameras film, and a page that reconnects after a restart compares the
  version the hub names.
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
- **Pose.** Live, the 45-degree page runs MediaPipe's `full` model in its own
  browser (MediaPipe Tasks for web in a worker, on the GPU through WebGL, or the
  CPU without it), draws the result over its video at once, and sends the hub
  the 33 landmarks of each frame it read, stamped like the frame. The hub writes
  them as that view's live track and runs no model of its own for it. The hub's
  own `full` process is that view's fallback: it starts when the page sends no
  landmarks (an older page, `?pose=hub`, a browser whose model failed to load
  or stopped answering for 5 s), when its first landmarks have not come 15 s
  after the cameras came on, or when they stop for 2 s while its frames keep
  coming; it reads that view's frames from the next keyframe and
  sends its pose back to the page; while the page's own model still runs, the
  view goes back to it as soon as its landmarks come again. The hub's process
  runs the model on the newest picture it has: when the model is slower than
  the camera, it decodes the pictures that piled up (from the last keyframe)
  and skips the model on all but the last, so the overlay lags by one model
  run, not by a queue. With a core to itself on m1studio1 (Apple M1 Max)
  `full` takes about 18 ms a picture, so both views at 30 fps fit; the live track
  has gaps only when it cannot. A warning in the log, `Using NORM_RECT without
  IMAGE_DIMENSIONS is only supported for the square ROI`, is MediaPipe's own
  for any picture that is not square, and harmless. Either model loses a rower
  who leaves the picture or sits in the dark: keep the whole body, from the
  catch to the layback at the finish, in frame, and light it. The video still
  goes to the hub either way: once the cameras go off, a low-priority process
  re-scores the whole stream, with `heavy` for this view. The hub serves the browser's files
  itself under `/pose/<version>/`: MediaPipe Tasks for web, fetched once from
  npm and checked against the integrity hash npm publishes, and the cached
  `.task` model.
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
  the camera page draws it over the video: "No one in view", "Turn the camera
  left" or "right", "Tilt the camera up" or "down" (a body cut off at that edge
  of the picture), "Move the camera back" (cut off at both), "Move the camera
  closer" (the body under 40% of the picture each way), and on the side view
  "Turn the camera square to your side" (the shoulders turned towards the
  camera, so the back's outline is not side-on). A hint shows once it has held
  1 s and clears 1 s after the view is good. Left and right are as the page
  shows the picture, unmirrored. The hub only reads the cameras while the PM5 is
  connected, so the hints show then.
- **Live posture.** The side camera's page also prints the torso's hinge of
  the newest picture (as in Posture above). It prints no neck: each stroke's
  neck is read after the row by RTMPose whole-body (Posture above), and the
  live model's head points can put it up to 12° elsewhere at a catch; and no
  back curve, which needs MediaPipe's body mask, read only in the re-score.
- **Output.** `sessions/<time>-hub-<view>.pose.csv`, a normal pose track with
  extra header lines `view`, `clock` (the hub computer's name, such as
  `m1studio1`), `t0` (seconds since the epoch of `t = 0`), so a frame's
  absolute time is `t0 + t`, and `pose_source` (`browser`, `hub` or
  `browser+hub`) until the re-score replaces it. The encoded stream is
  spooled in `sessions/.spool/` and deleted once the re-score succeeds
  (`--keep none`, the default); `--keep week` keeps it 7 days, `--keep all`
  keeps it. A stream whose re-score failed, or that a restart interrupted, is
  kept and re-scored when the hub next starts. All of it stays out of git.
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
  The side view's pose also carries its `posture` (`{"hinge": -37.6}`, as the
  camera page prints it), which the rowing page prints under the side figure.
- **Bridge feed.** The agent reads the bridge at the computer's own tailnet
  name (`--bridge ws://studio.hippo-tilapia.ts.net:8765/obs/ws`), not the
  `127.0.0.1:8765` default: on m1studio1 another local service listens on
  `127.0.0.1:8765`, and a connection to that address reaches it instead of the
  bridge, which listens on every address.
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
- **Front-left checks** (numbers in `Thresholds`, starting points that no recording of the
  captain's own rowing has yet tuned): 8 left and right knees and elbows reach half their drive
  range within 0.08 s of each other; 9 knee spread over foot spread stays 0.8-1.25; 10 the wrists'
  height difference moves no more than 0.12 torso lengths in the drive.
- **Live verdicts.** About once a second the hub scores the strokes that just finished and, once
  each pairs with a PM5 stroke (after three have paired), sends `PUT /api/form/camera` to the
  bridge, one body per view: the side body when the stroke pairs, the front-left body once that
  view's frames reach the stroke's finish (`--camera-url`, default the bridge's tailnet name; never
  `127.0.0.1:8765`, which is the voice server on m1studio1). A refused or failed PUT is logged and
  the hub carries on. `--no-verdicts` turns it off. The bridge keeps them in memory only.
- **Limits.** The strokes come from the side view; a row with no side track is not joined. A hub
  restart mid-row leaves the row's tracks and strokes for `row form join`.

## Calibrated 3D angles (`row form board`, the camera pages' Calibrate button)

With both cameras calibrated from one printed board, the side view's knee and elbow rules read true 3D
angles in place of the flat ones, and rule 11 judges the hip. Strokes, lean, shin and centimetres still
come from the side picture alone: they need an up direction, which the board does not give.

```
row form board               # writes calibration/charuco-board-letter.png (committed; print it)
```

1. **Print** `form/calibration/charuco-board-letter.png` on Letter paper at 100% ("Actual size", not "Fit
   to page"), and check the bar on it measures 100 mm. Glue it flat on stiff card. The squares are 40 mm: the
   rig's distances are metres only if they really are.
2. **Calibrate.** With both camera pages open and no row being filmed, press *Calibrate both cameras* on
   either page. Both pages turn their cameras on and show a 30 s countdown with what each camera sees and how
   many moments both saw the board held still (6 are needed). Hold the board where the cameras converge, an arm's
   length from the rower's seat, with its squares toward the point between the two laptops; tilt it slowly and
   pause a second at each tilt. The cameras are about 135 degrees apart round the rower, so the board is seen
   at a steep angle by each: hold it close, since a square 2 m away is too few pixels to read at that angle.
   Rendered tests at 1.4 m find the board in every picture up to about 110 degrees apart and in half of them
   at 135; the first real run on m1studio1 shows what the real cameras do. A refusal says what to change.
   `POST /api/calibration` (or `curl -X POST .../api/calibration`) does the same without a page.
3. **Again after a laptop moves.** The hub keeps a picture of each camera's room from the calibration and
   compares the first keyframe of every row with it (`rowform.tri.viewcheck`; a pan, tilt or twist of
   6 px or more at 1280 wide counts). It also watches the two views' joints: after the rig's geometry, a pair of
   joints should lie on each other's epipolar line, and a median miss over 6 px marks a camera moved out of the
   line (`rig_drift_px`). Either one logs, shows on both pages as a yellow line, adds a warning to the joined
   row, puts a *Recalibrate cameras* flag first on each live side verdict on `/strokes`, and judges that row
   flat until the board is held up again.

The rig is `sessions/rig-calibration.json` (focal lengths, lens distortion, the second camera's rotation and
translation in metres, the board's fit in pixels) and the room pictures `sessions/rig-reference.npz` (feature
points and descriptors, not pictures). Both are git-ignored with the rest of `sessions/`. Calibration video is
decoded in memory and never saved. `row form join --rig FILE` uses another rig.

How the angles come out (`rowform.tri`): each camera's intrinsics from its own board pictures (square pixels
and a centred optical centre assumed, since half a minute of board tilts cannot pin those down); the second
camera's pose from the moments both saw the board held still (`cv2.stereoCalibrate`, intrinsics fixed). A joint
both views see (confidence 0.3 or more) is triangulated into the side camera's frame; one whose two rays
miss by over 12 px is dropped. The facing side's knee (hip-knee-ankle), hip (shoulder-hip-knee) and elbow
(shoulder-elbow-wrist) are angles between 3D segments, so no floor or up direction is needed. Each of the three
is taken in 3D only when at least half the frames have it, and the others stay flat with a note; with none the row
is judged flat and says why. Rule 11 (hip angle
at most 70 degrees at the catch and at least 100 at the finish) is a starting point, like rules 8-10.
`views.side.angles` in the joined session says `3d` or `flat` and why.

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
