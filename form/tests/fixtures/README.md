# Test fixtures

Pose tracks (`.pose.csv`, the format `row form` saves beside each session) read
by MediaPipe's heavy pose model from **"PFA Rowing Video"**, a U.S. Navy video
published on DVIDS (video 888121) as a work of the U.S. federal government, in
the public domain. A Navy instructor demonstrates the stroke from the side and
then four common mistakes.

| File | Video seconds | Crop (x,y,w,h) | What the video shows |
| --- | --- | --- | --- |
| `navy-demo-stroke.pose.csv` | 100-110.5 | none (1920x1080) | one slow teaching stroke |
| `navy-lunge.pose.csv` | 155-163.5 | 300,196,1320,728 | "lunging at the catch", 2 strokes |
| `navy-back-early.pose.csv` | 164-172.5 | 300,196,1320,728 | "opening the back early", 2 strokes |
| `navy-knees-early.pose.csv` | 183-191.5 | 300,196,1320,728 | "bending knees too early", 2 strokes |

The mistake clips play inside a frame of the video, hence the crop; a red X
drawn over the first second of each sometimes pulls the wrist landmarks off
the hands, so their handle-path readings are not used in the tests.

Each was read with the checker's own pose reader (`rowform.pose`, heavy
model, with the body mask for the back's outline) and written with
`rowform.track.write_csv`, as `row form VIDEO --start S --end E --crop ...`
saves it. Where a test expects a time or a verdict, it was read by eye from the
video frames, not taken from the checker's output.

`navy-feet-cut.pose.csv` is seconds 100-110.5 again, as a camera that misses the
rower's feet sees them: cropped to 330,33,1008,567, whose lower edge runs through
the hips, every second frame, and read by RTMPose (`rtmpose-m`, Halpe26 points). Its knees
and ankles are the model's guesses at what lies below the picture. RTMPose reads
no world coordinates, so those columns are empty.

`navy-ankles-cut.pose.csv` is seconds 164-172.5 ("opening the back early", two strokes at rowing speed) as a camera whose
picture ends at the ankles sees them: cropped to 300,196,1320,500, every second frame, read by RTMPose the same way. The
guessed ankles stray over the picture's lower edge and back within each stroke.

`navy-hands-cut.pose.csv` is seconds 100-110.5 read the same way, cropped to
330,540,960,540, whose upper edge runs below the hands: only the legs are in the
picture, and the hands, shoulders and elbows are the model's guesses.

`navy-browser-kp.jsonl` holds the first 30 landmark messages (`kp`) a camera
page sent the hub while Chrome played seconds 98-110 of the same video,
scaled to 1280x720, as its camera: one JSON message per line, as the page
sends it, read in the browser by MediaPipe Tasks for web 1.5.0 (the `full`
pose model, on the GPU). `t` is the page's own clock in milliseconds since the
epoch; `lm` holds MediaPipe's 33 landmarks as x, y (fractions of the frame), z
and visibility, `wl` their world x, y, z in metres.

`navy-finish.jpg` is the picture at second 104.8 of the same video, at the
finish, at half size (960x540): the frame `navy-demo-stroke` has at 4.8 s, so
that track's points, halved, are where its joints are. Cut 150 pixels off its
left side and the rower's back runs off the picture, as it does at the finish
on the rowing side camera; MediaPipe's `full` model then finds nobody.

`pm5-strokes.jsonl` holds ten `{"type": "stroke"}` messages the PM5 bridge sent on `/obs/ws`
during one real row (a piece, strokes 230-239): the PM5's own numbers, no body measurements. The
tests read their arrival delay (arrival time minus PM5 elapsed time) and give it to the PM5 side
of two-view rows made from the Navy tracks (`tests/rowfixtures.py`).

`pm5-rest-strokes.jsonl` holds ten more stroke records of another real row (strokes 796-805 of one
piece), read from the bridge's database in the same message shape, without force-curve flags. The rower
rested twice: 16.9 s before stroke 799 and 18.4 s before stroke 800, while the PM5's elapsed time ran on
only 8.1 and 8.2 s.

`hub-frame-stamps.json` holds capture stamps the camera hub gave real frames (hub clock, ms since
the epoch), read from the timestamps files of two recorded rows; no picture. `side-clock-moving`
is 60 side-camera frames from a row filmed before the hub kept its clock steady through slow
pings: the frames came every 33 ms while the stamps stepped back five times, by 2.2 to 4.9 s.
`front45-steady` is 30 front-left frames from a later row, two of them stamped alike. The export
tests (`test_hub_export.py`) give them to rendered pictures.

The repositioning-hint tests (`test_framing.py`) use short clips read with
the `full` model, the one the hub runs live, from the same Navy video and from
**"Trunk Flexion and Extension"** (DVIDS video 551847, public domain), where a
person stands facing the camera:

| File | Source, seconds | Crop (x,y,w,h) | What the picture shows |
| --- | --- | --- | --- |
| `framing-cut-left.pose.csv` | Navy 104-106 | 290,0,1630,1080 | the demonstration with its left 290 px cut: back and head run off the left edge |
| `framing-cut-right.pose.csv` | Navy 104-106 | 0,0,950,1080 | the same stroke cut at 950 px: the feet run off the right edge |
| `framing-far.pose.csv` | Navy 155-157 | none (1920x1080) | a mistake clip inside its frame: the rower fills about a third of the picture |
| `framing-front.pose.csv` | 551847, 3-5 | none (1024x576) | a person standing face-on to the camera |

The back-curve test uses **"59th MDW: Preventing Lower Back Pain"** (DVIDS
video 823833, public domain), read with the heavy model:

| File | Seconds | Crop | What the video shows |
| --- | --- | --- | --- |
| `lifting-flat-then-rounded.pose.csv` | 30-42 | none (1920x1080) | from the side, a person bent over to lift: the back held flat (about 31.5-35.5 s, "the spine is still neutral or flat"), then rounded (about 36.5-40.5 s, "Don't do this") |
| `lifting-rounded-38.5s.mask.png` | 38.5 | none | the body mask the heavy model gave with that read's picture at 38.5 s (white is the body), for reading the back's outline without the video |

`navy-rtmpose.json` holds what RTMPose whole-body (`rowform.head`, the
rtmw-dw-x-l 256x192 model) read at the pictures the hub's re-score asks it for
in `navy-demo-stroke` and `navy-lunge`: each stroke's catch, finish and most
forward neck by the track (`places`, as stroke index and place; strokes as
`rowform.strokes` splits these tracks). Per picture: its track time `t`, the
box around the track's landmarks it was given (pixels), and RTMPose's first 17
points (COCO's body points, x and y in pixels) with their scores.

`navy-spinepose.json` and `lifting-spinepose.json` hold what SpinePose
(`rowform.spine`, the spinepose-m 256x192 model, whose first 26 points are
Halpe26's and the rest run along the spine) read in the same videos'
pictures: every third picture (10 a second) of the four Navy clips, at
their seconds and crops above, and every second picture (12 a second) of
the lifting clip. Each picture was read in the box around the matching
track's landmarks, so the model reads the rower or lifter the track
follows and not the instructor standing behind. `points` names the points
kept (the back's chain from pelvis to the top of the neck, the nose,
shoulders, wrists, hips and ankles); per clip, `frames` holds each
picture's time in the track and its points as x, y in pixels of the
cropped picture and the model's score, or null where no box was found.
