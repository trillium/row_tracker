# row_tracker — Changelog

## 2027-01-01 — the hub serves a private coach review page

Files: form/rowform/coach/, form/rowform/hub/server.py, form/rowform/cli.py, form/rowform/daily.py,
form/tests/test_coach.py, form/README.md, AGENTS.md, CHANGELOG.md

`/coach/<link>` on the hub's tailnet HTTPS port and 127.0.0.1:8767 shows a coach the reviewed rows filmed since their
link was made, newest first: each row's 12 worst strokes ranked by fault with the failed checks named, the picked
stroke's two clips side by side (or stick figures and the 3D body with its back line, where the review kept
skeletons), its checks, its PM5 numbers beside the row's median and a note box. Notes append to
`sessions/coach/notes.jsonl`; `/coach/you` (tailnet only) shows the rower each one under its stroke and the `row`
report adds `Coach: N new notes` until it is opened. Fourteen days after a link's first visit the page asks the coach
once whether they would use it and what they would pay a month; answers go to `sessions/coach/asks.jsonl`.

`row form coach link NAME` makes a link of a 128-bit random token that expires after 30 days (only its hash is
kept), `row form coach revoke NAME` ends it, `row form coach list` shows them. Clips are sent with range requests and
`Cache-Control: no-store` and the page has no download control. AGENTS.md now says form data is shown only to a coach
through a private link. The public route to these pages is a later part.

## 2026-12-31 — the hub no longer asks the bridge for a first stroke it never made

Files: form/rowform/hub/gaps.py, form/rowform/hub/rowjoin.py, form/rowform/hub/server.py,
form/tests/test_hub_stroke_gaps.py, form/README.md, CHANGELOG.md

The Dec 24 change took the lowest PM5 count in the bridge's status messages before a piece's first stroke message
as the first stroke the bridge had. Seven real rows since then showed that wrong on three. The bridge makes no
stroke of a count it first reads at 0 m, yet its status messages carry that count once the distance rises. On the
Dec 26 and Dec 27 morning rows the link was up before the row, the feed carried a count of 1 and the piece began at
stroke 2 on the bridge; on Dec 25 it began at stroke 3 after a count of 2. Each time the hub opened the feed again
twice for a stroke the bridge never had, and the row's end line warned that the bridge did not send it again.

- The hub now goes by what its feed connection has shown. The bridge sends a piece's strokes in order and drops
  none from an open socket, so on a connection that showed the PM5 before the bridge made a stroke of the piece (in
  no piece, at a count of 0, or at a count that then started over), the first stroke message is the bridge's first
  stroke. The strokes below it are named at the row's end and never asked for: `misses 1 of the PM5's strokes: 1:
  counted by the PM5 before the bridge's first stroke of the piece`.
- The reason no longer says "before the bridge first read the piece": the link can be up for those strokes.
- On a connection that opened with the piece under way, as after a hub or bridge restart in a row's first strokes,
  the hub asks the bridge for every stroke below the first one it brought. Before, it asked only from the lowest
  count it had heard.
- Given up: a piece's first stroke whose message an open socket skipped is named, not asked for. The bridge has
  dropped no stroke message from an open socket since Dec 23 (`pm5_sendq`), and the counts cannot tell such a
  stroke from one the bridge never made.

Verified: the hub's stroke-gap tests, two of them new on the Dec 25 and Dec 27 rows' first strokes and failing on
the old rule, and the bridge's own recorder and feed server run against the hub's feed reader through a start
with the PM5's first count read at 0 m (before: two extra feed openings and a warning; after: none) and through
the Dec 22 row's late link.

## 2026-12-28 — the camera hub's re-score waits while a row films

Files: form/rowform/hub/server.py, form/rowform/hub/pipeline.py, form/rowform/hub/keep.py, form/rowform/reread/job.py,
form/tests/test_hub_export.py, form/tests/test_hub_pipeline.py, form/README.md, CHANGELOG.md

After a row the hub re-scores each camera's stream with RTMPose in a process at nice 10. Its model runs on Core ML's
GPU, as the live model does, and nice does not reach GPU work, yet the hub started a re-score as soon as a row ended
and let it run through the next one. On Dec 27, 2026 the afternoon row's re-score ran through the whole evening row.
The hub now starts a re-score only while nobody rows, as it already did for the export. A re-score that a row starts
during looks at the cameras once a second, as the overnight re-read does, and reads no picture while any stream reads
`recording`: not for the model, the neck re-read or the moments' clips. It goes on from the same picture once the
row is over. The wait the re-read used moved beside the video keep's in `rowform/hub/keep.py`, so all three share it.
A re-score paused by a row still holds the hub's one turn after it, so that row's exports wait for it to finish, as
they waited for a running one before.

## 2026-12-28 — a frozen install works under pnpm 12 as well as pnpm 9 and 10

Files: pnpm-workspace.yaml (new), AGENTS.md, CHANGELOG.md

pnpm 11 and later ignore the `pnpm` field in `package.json`, so they missed the `@types/react` and `@types/react-dom`
overrides: `pnpm install --frozen-lockfile` stopped with `ERR_PNPM_LOCKFILE_CONFIG_MISMATCH`, and a plain install
dropped both overrides from the lockfile and rewrote about 270 of its lines. The overrides now also sit in a new
`pnpm-workspace.yaml`, which pnpm 10.5.1 and later read. They stay in `package.json` too, since pnpm 9 and pnpm 10
before 10.5.1 read only that copy, and Vercel builds with pnpm 9 or 10. The file lists `packages: [.]` because pnpm 9
refuses a `pnpm-workspace.yaml` without one.

pnpm 11 and later also stopped the install with `ERR_PNPM_IGNORED_BUILDS`, since nothing ruled on the build scripts of
`sharp` and `unrs-resolver`. Both scripts only check for the prebuilt binary each package already installs, and pnpm 10
skips them by default, so `allowBuilds` in `pnpm-workspace.yaml` now denies both, which pnpm 10.34 reads as well.

A frozen install, build scripts included, now passes under pnpm 9.0, 9.15, 10.0, 10.5, 10.20, 10.34, 11.29, 12.9 and
12.31, each with `@types/react` and `@types/react-dom` 19.2.2, and `sharp` and `unrs-resolver` load in every one. A plain
install leaves the lockfile unchanged. pnpm 11 and later still warn that they ignore `pnpm.overrides` in
`package.json`; that copy is for the older versions. Nothing on the site changes.

## 2026-12-28 — the yearly recap page moved to the row site

Files: src/app/wrapped/ (removed), src/components/wrapped/ (removed), src/__tests__/wrappedStory.test.tsx (removed),
AGENTS.md, CHANGELOG.md

`/wrapped/<year>` is now served by pm5-ha-bridge on row.trilliumsmith.com, so the copy here is gone and its
addresses answer 404. `src/lib/wrapped` stays: the home page's link preview reads the year's numbers from it.

## 2026-12-28 — the home page's link preview takes the look of the end-of-row celebration

Files: src/app/opengraph-image.tsx, src/components/CelebrationCard.tsx, src/lib/preview.ts, src/lib/cardFonts.ts,
src/lib/wrapped/stats.ts, src/assets/fonts/, src/__tests__/homePreview.test.ts,
src/__tests__/fixtures/rows-2026-12-28.txt, AGENTS.md, CHANGELOG.md

A shared link to the home page unfurled into a black box with a green or red border and three lines of plain text.
The picture is now drawn as the end card of the year-goal celebration that pm5-ha-bridge's strokes page plays at the
end of a row: a gold ring with one tick per row of the year's goal, lit for each row so far, the year's rows as a gold
title, and the celebration's five numbers (km rowed, days rowed, day streak, most in a day, best row streak), with
confetti round the edges. Once the goal is reached, the trophy stands in the ring and the line under the title reads
"2026 goal complete"; until then the ring holds the year and that line says how many rows ahead of or behind pace the
year is. The numbers come from the yearly recap's walk of rows.txt, which now also keeps the best row streak (the
most rows in one streak, as `row`'s Highscores count them), and a test checks them against the bridge's own activity
report on a copy of the log. The picture is still a still PNG, drawn by next/og at build time; four weights of Inter
(SIL OFL) are bundled for the heavy numbers, since next/og ships only a regular weight.

## 2026-12-28 — a shared link to the home page shows its preview image

Files: src/app/layout.tsx, src/app/wrapped/[year]/page.tsx, CHANGELOG.md

A link to the home page unfurled in chat apps with no picture. Its `og:image` and `twitter:image` tags named the
Vercel project's production domain, which answers 503 and serves no site, because the root layout set no
`metadataBase` and Next falls back to that domain on Vercel. The root layout now sets `https://row-tracker.vercel.app`,
so both tags name `https://row-tracker.vercel.app/opengraph-image`, which serves the stats picture. The Wrapped pages
already set the same base on their own; they now take it from the root layout, and their tags are unchanged.

## 2026-12-28 — `npm run lint` loads its config and lints the site

Files: eslint.config.mjs, CHANGELOG.md

`npm run lint` stopped before linting anything. Its config imported `@eslint/eslintrc`, which `package.json` does not
declare, so a pnpm install that does not hoist it ended in `ERR_MODULE_NOT_FOUND`; where it was hoisted, `FlatCompat`
failed with "Converting circular structure to JSON", since `eslint-config-next` 16 ships flat configs. The config now
spreads `eslint-config-next/core-web-vitals` and `eslint-config-next/typescript` directly. It also ignores
`form/.venv/` and `coverage/`: the form checker's Python environment carries matplotlib's web backend scripts, which
failed lint with five errors, and `jest --coverage` writes report scripts. Lint now checks the 49 files of the site and
its config with no findings. Nothing on the site changes.

## 2026-12-27 — the activity map's tests check its 52-week window

Files: src/__tests__/activityMapHelpers.test.ts, src/lib/activityMapHelpers.ts, CHANGELOG.md

`npm test` failed on two `getYearDays` tests on every run. The tests passed a year (2025) to a function that takes a
date and returns the 52 Sunday-to-Saturday weeks ending with that date's week, so each read a window around January
1969. They now pass real rows from the log and check that window by hand-worked dates: for Tuesday, Sep 30, 2025, the
364 days from Sunday, Oct 6, 2024 to Saturday, Oct 4, 2025. The function's doc example named the wrong first and last
day and now matches. Nothing on the site changes.

## 2026-12-27 — both laptops open one link and find their own place

Files: form/README.md, form/rowform/hub/camera.html, form/rowform/hub/server.py, form/rowform/hub/pipeline.py,
form/rowform/hub/backlive.py, form/rowform/hub/home.html (removed), form/rowform/join/live.py,
form/rowform/tri/calibrate.py, form/rowform/tri/roles.py, form/tests/, CHANGELOG.md

Each laptop had to open its own link, one for the side view and one for the 45-degree view, or pick one on the hub's
first page. Both now open the same link, `https://studio.hippo-tilapia.ts.net:8766/`, and the hub works out which is
which from what each camera sees.

- **The side place goes to the laptop nearer square to the rower.** A first guess comes from each picture within about
  ten seconds of rowing, and the placing of both cameras settles it. Laptops in each other's places trade mid-row,
  and each stream still holds one laptop's pictures, also across a hub restart.
- **Each page says where its camera stands:** which way it faces in radians, and its z, how far in front of it the
  rower's hips are, in metres. `/api/status` has the same under `rig.cameras`.
- **A laptop keeps its place** through reloads and hub restarts; a third laptop waits for a free one.

The page that asked "Which view is this device?" is gone: the hub's address opens the camera page.

## 2026-12-27 — a black camera picture is named, not taken for an empty room

Files: form/README.md, form/rowform/framing.py, form/rowform/hub/pipeline.py, form/rowform/hub/server.py,
form/rowform/hub/camera.html, form/tests/, CHANGELOG.md

On three rows of Dec 25-27 the side laptop filmed a black picture from start to end, most likely with its lid shut,
and its page said "No one in view". The hub now checks each picture it reads for light. After about a second of black
pictures, that camera's page asks to open the lid or uncover the camera, and the other camera's page says which
laptop's picture is black. The pose sent up the bridge feed says `"picture": "black"`, for the strokes page to say
"black picture" once the bridge passes it on; `/api/status` has `black` per view. A dim room is not black, and the
black frame a camera sends as it starts never shows.

## 2026-12-27 — the home page counts only this year's rows

Files: src/lib/countRows.ts (was src/lib/countLines.ts), src/components/RowingStats.tsx, src/app/opengraph-image.tsx,
src/__tests__/countRows.test.ts, CHANGELOG.md

The home page and its link preview counted every line of `rows.txt` as this year's rows: all of 2025, the undated `??`
lines and one more for the file's last line break. On Dec 27, 2026 they showed 728 rows and 367 ahead. They now count
only the lines whose timestamp starts with this year, the same count as `row.sh` (361 rows on day 361 that morning,
even), so the ahead or behind line agrees with the Slack post. The year is read from each timestamp's text, so a late
Dec 31 row stays in its own year on a build machine running in UTC. Undated `??` lines belong to no year, as in
`row.sh`.

## 2026-12-27 — a yearly rowing recap

Files: src/app/wrapped/, src/components/wrapped/, src/lib/wrapped/, src/__tests__/, package.json, AGENTS.md, CHANGELOG.md

The site has a yearly recap at /wrapped/<year>: a short story of the year's rows with a card to share. It reads
rows.txt only and is built with the site, so it stays current after every row. The shared link shows the card.

## 2026-12-27 — row year's Best counts the streak still running

Files: row.sh, tests/streak_test.sh, tests/fixtures/rows-2025.txt, CHANGELOG.md

`row year`'s Best line shows the most days and the most rows of any streak in the year. It left out the rows of the
streak still running at the end of the walk, so a running streak with more rows than every ended one showed someone
else's rows. On the 2025 log from Aug 13 on, Best read 99d 12r; it now reads 99d 128r. The whole 2025 and 2026 logs
read the same as before (150d 150r and 137d 137r), since an ended streak holds the most rows there.

## 2026-12-27 — head tilt against this row's own level

Files: form/README.md, form/rowform/headtilt.py, form/rowform/hub/pipeline.py, form/rowform/hub/server.py,
form/rowform/join/session.py, form/rowform/report.py, form/tests/test_headtilt.py, CHANGELOG.md

The hub sends how far the head sits from this row's own usual, for the strokes page to print as "head 20° lower"
once the bridge accepts the new posture name. The angle is the near ear to the nose, below level, from the 45-degree
camera's live points (the side camera only when that one is not filming). Each stroke keeps the median, and the
difference from the running median of the strokes before it. Nothing is sent until about 20 strokes have set the
level: the angle moved 10 to 14 degrees between rows, so it is never a fixed angle. It is a measure, with no warning
and no left or right turn. Restart the bridge onto that acceptance before restarting the hub, or the bridge refuses
the pose.

## 2026-12-27 — a square side camera no longer hides which laptop to move

Files: form/README.md, form/rowform/hub/server.py, form/tests/test_hub_placing.py, CHANGELOG.md

When the two laptops stand where their views cannot be read together, the camera pages say which way to move one. With
the side camera square to the rower they said nothing, because its own picture is still judged there, while Left-right
timing and Level hands went without a verdict. They now say it then too, and take it back once a laptop has moved.

## 2026-12-24 — the two laptops can stand anywhere

Files: form/README.md, form/rowform/tri/calibrate.py, form/rowform/tri/judge.py, form/rowform/join/front.py,
form/rowform/hub/server.py, form/tests/, CHANGELOG.md

The hub found the two laptops only near the spots it assumed: one at the rower's right, from square to the front, and
one at the front left, both about as high as the rower. Elsewhere it refused, or settled on a wrong place.

- **Any spots will do.** In front, beside or behind the rower, on the floor or a table, near or far, or swapped. There is
  nothing to set. The search now starts from what each picture shows of the rower and races several starts.
- **Two spots that cannot work say so.** When both laptops see the rower from nearly the same side, or face each other,
  the camera pages say which way to move one, instead of "keep rowing" for good.
- **A side laptop a little behind square is read with the other one.** Its own picture was judged, 4 degrees off, because
  the shoulders look close together from there. Where the hub found it now decides alone.

- **Knees in line (rule 9) is not judged from nearly square.** Within 40 degrees of square the second camera cannot see
  how far apart the knees are, and failed a rower whose knees were in line on every stroke.

Finding the laptops for the first time takes about twice as long to work out as before; after that nothing changes.

## 2026-12-24 — two laptops that cut off the feet: a steady hint, no leg guesses, no row read backwards

Files: form/README.md, form/rowform/framing.py, form/rowform/kinematics.py, form/tests/, CHANGELOG.md

On the two rows of Dec 23 both laptops' pictures ended at the ankles, where the pose model guesses the feet.

- **The camera page's hint stays up through the stroke.** A hint had to hold for a full second, but the guessed ankles
  stray in and out of the picture within every stroke, so the side camera's page showed none for 51% and 97% of the
  rowing. A hint now answers for the last 3 seconds together.
- **The side view built from both laptops leaves the legs out.** The few guesses that strayed inside both pictures gave
  it knee and shin angles no leg can have. They now have to be there for most of half a second, as in one camera's picture.
- **That view is never read backwards.** Which way the rower faces was asked of the ankles, so a few guessed ones could
  turn a whole row round, its finishes read as catches. The built view is drawn with the feet to the right.

The last two only show once the side laptop is turned: a square one is judged from its own picture.

Verified: the form tests, and copies of the Dec 22 and 23 tracks read with the old and the new code. The hint now shows
for 97% and 94% of the rowing on the side camera's page, no leg angle is left in the stretches that had impossible ones,
and a stretch of a Dec 22 row the old code read backwards reads the right way round.

## 2026-12-24 — rhythm is not judged on a stroke the rower rested after

Files: form/README.md, form/rowform/rules.py, form/rowform/join/, form/rowform/report.py,
form/tests/, CHANGELOG.md

A stroke the rower rested after has no recovery to judge: the camera's runs from
its finish across the rest to the next catch, and the PM5's next message holds a
recovery that is not the rest's. Rule 5 judged such strokes on the camera's
times and failed them, a third of its fails on the Dec 22 and 23 rows.

- On a joined row and in the live verdicts, rule 5 does not judge a stroke whose
  next PM5 count came more than 5 s later. The report's `--detail` line says
  why, as `not judged (rested after it: the PM5 counted the next stroke 16.9 s
  later)`, and the joined report's rule 5 line says how many strokes it left,
  as `not judged on 46 the rower rested after`.
- Where the PM5 does not say (no next count in the log, a row without the PM5, a
  one-camera session), a camera recovery over 4 s (`rest_recovery_s`) is the
  rest. On four rows, no stroke the PM5 timed had a camera recovery over 3.3 s.
- Live, such a stroke's side verdict carries no rhythm flag.

Verified: the form tests, and the five kept rows joined again from copies of
their tracks with the old and the new code. On the four Dec 22 and 23 rows rule
5 left 199 strokes for a rest, 191 of which it had failed; it passes 527 of the
910 easy strokes it still judges, and every other verdict is the same. A live
replay of the Dec 23 short row sent no rhythm flag for its 9 rested strokes,
where the old code flagged 8, and its other 48 verdicts matched the end-of-row
join.

## 2026-12-24 — rhythm is judged on the PM5's own drive and recovery times

Files: form/README.md, form/rowform/rules.py, form/rowform/join/, form/rowform/report.py,
form/tests/, CHANGELOG.md

Rule 5 wants a recovery 1.5 to 2.5 times the drive. The camera times the drive
from the handle's nearest point to its farthest, about 0.3 s longer than the
drive the PM5 times (the flywheel speeding up), while the two recoveries agree,
so on every row the camera's ratio read low and failed strokes the PM5's times
put in range.

- On a joined row and in the live verdicts, rule 5 reads the PM5's drive of
  each stroke and the recovery after it wherever the PM5 timed the stroke, and
  the camera's times elsewhere. Whether a stroke is at an easy rate is still
  read from the camera's catch-to-catch rate.
- A stroke message carries its own drive but the recovery before it: on one
  827-stroke row, 824 messages hold the recovery the bridge's database keeps for
  the stroke before. So the recovery comes from the next stroke's message, and a
  stroke with no next count within 5 s (the last, the one before a rest, a lost
  message) is judged on the camera's times. The report's `--detail` line now
  calls that field "recovery before it".
- The live side verdict waits for the PM5's next count, about a second more,
  or 5 s without one.
- The check is named `PM5 recovery / drive` or `camera recovery / drive`, also
  in the bridge's flag note, and the joined report's rule 5 line says how many
  strokes each timed.

Verified: the form tests, and the five kept rows joined again from copies of
their tracks with the old and the new code. On the four Dec 22 and 23 rows rule
5 passed 534 of 1,108 easy strokes, against 256 before; every other rule's
verdicts are the same.

## 2026-12-24 — the hub copies a short row's recordings after it ends

Files: form/README.md, form/rowform/hub/server.py, form/rowform/voice/gather.py,
form/tests/, CHANGELOG.md

A row filmed for under 10 minutes never got its Talon and Handy recordings
copied: the copy after a row only revisited rows an earlier copy had listed,
and the first copy while filming comes 10 minutes in. A hub restarted early in
a row moved that first copy 10 minutes further on.

- The hub lists each row in `sessions/voice/<row>/` as its first recording
  starts, and on a restart that films on, so the copy 70 s after the row ends
  comes however short the row, and a failed one is tried again for 7 days.
- The next row beginning within those 70 s no longer puts that copy off by
  10 minutes, and a restarted hub's first copy comes 70 s after it starts,
  also when it films on a row.

Verified: the form tests, and a lab run of the hub with its real 70 s and
600 s timing and the real copy process: a 20 s row, and a row whose hub
restarted 10 s in, each got one copy 70 s after the cameras went off, a clock
reading and a complete copy; before the change neither got any.

## 2026-12-24 — the hub accounts for a row's first PM5 strokes

Files: form/, CHANGELOG.md

On the Dec 22 row the PM5 counted 466 strokes, but the bridge's link to it came
up during stroke 3, so the bridge holds strokes 3 to 466. The camera hub's log
said nothing about strokes 1 and 2.

- At the end of each row the hub's log names the strokes counted before the
  bridge first read the piece, with that reason: `misses 2 of the PM5's
  strokes: 1-2: counted by the PM5 before the bridge first read the piece`.
  The hub tells them from the PM5's count in the bridge's status messages and
  never asks the bridge for them, so a normal row opens no extra feed.
- A piece's first stroke that the feed skipped, which the hub's log did not
  notice before, is now asked for and comes again.
- A piece the bridge or the hub joined midway names every stroke before its
  first logged one.
- The row's end line is a warning only when a stroke was lost another way.

Verified: the hub's stroke-gap, resume, server, link, basics and live-join
tests, and the bridge's own recorder and feed server run against the hub's
feed reader through the Dec 22 row's start.

## 2026-12-24 — the hub names strokes counted between two stroke logs of one piece

Files: form/README.md, form/rowform/hub/gaps.py, form/rowform/hub/rowjoin.py,
form/rowform/hub/server.py, form/tests/test_hub_stroke_gaps.py, CHANGELOG.md

On a real row the PM5 bridge stalled for about two minutes, so the camera hub
turned its cameras off for one minute and on again inside the same piece. The
31 strokes the bridge counted between the two stroke logs were in neither, and
the hub's log said nothing about them. A stroke log whose first stroke belongs
to the piece the log before it ended on now counts that piece on from the
earlier log's newest stroke: the strokes between are asked for again, and each
one the bridge no longer keeps is named with the reason.

## 2026-12-23 — `row health` names a throttled bridge

Files: health/, AGENTS.md, form/README.md, CHANGELOG.md

In the Dec 23 row the bridge logged the camera hub's feed socket falling behind
again and again. Two plain readers opened beside the hub fell behind at the
same moments by the same counts, while the hub's own loop answered within half
a second: the cause was the bridge, not the hub. Its launchd plist had no
`ProcessType`, so launchd ran it throttled at priority 20, and while phone
checks loaded its computer its loop went up to 20 s at a time without a turn
and fell nearly 2 minutes behind the PM5. The bridge's plist (pm5-ha-bridge) now
sets `ProcessType` Interactive.

- `row health`'s bridge line reads the bridge job's launchd class and priority.
  A throttled job is a warning while the bridge still answers quickly, and part
  of the failure when its loop is stalling; a note gives the fix.

Verified: `npm run test:health`, and `row health` run on the bridge's computer
against a launch agent with no `ProcessType`, then again after the note's fix.

## 2026-12-23 — a row video's sound, rebuilt (`row form voice`)

Files: form/, row.sh, AGENTS.md, CHANGELOG.md

- `row form voice ROW` writes a kept row's video with its sound, rebuilt from the
  Talon and Handy recordings on the MacBook, with a list of the clips to review
  and `--drop`. It runs on m1studio1 and posts nothing.
- The camera hub copies a row's recordings while it films and after it ends.

## 2026-12-23 — `row form clip` runs when it starts at the lowest priority

Files: form/, CHANGELOG.md

Started at nice 20, the level the hub gives its own jobs, the command stopped
with a permission error: macOS refuses to add to a priority already at its end.
It now sets the lowest priority instead of adding to it.

## 2026-12-23 — the PM5 bridge keeps every stroke message

Files: form/README.md, form/rowform/hub/gaps.py, CHANGELOG.md

The PM5 bridge (pm5-ha-bridge, which has its own repository) no longer drops a
stroke message from a socket that falls behind: its status messages go first,
and every message it drops for a socket with no proxy header is in its log.
This was the cause of the strokes missing from the hub's Dec 22 log. The hub's
own check for missing strokes stays, for a stroke missed some other way; these
files now say so.

## 2026-12-23 — a room-removed clip of any kept row (`row form clip`)

Files: form/, row.sh, AGENTS.md, CHANGELOG.md

- `row form clip ROW START END` writes a silent video of the front-left camera
  with the room removed and the rower, handle, chain and machine kept, filled
  with black, a chosen picture or the blurred room; `--room-too` also writes
  the removed room alone. It goes to `sessions/clips/` and is never posted.
- The room average comes from the row itself, and matting that matches it is
  dropped, sparing the thighs and shins.
- `row form clip-outline` keeps a machine outline traced once per camera
  placement; a nudged camera is followed.
- The matting model (Robust Video Matting, GPL-3.0) is downloaded at the first
  run and checked against a pinned SHA-256.

## 2026-12-23 — every PM5 stroke in the hub's stroke log

Files: form/, CHANGELOG.md

On one 466-stroke row the PM5 bridge counted strokes 165 to 167, 341 and 347,
but their messages never reached the camera hub, so those strokes went
unjudged. The bridge's socket queue drops its oldest message when full, and a
backlog of PM5 frames can push a stroke message out.

- The hub notices a stroke missing from its log: a later stroke of the piece
  came first, or the PM5's count ran past the newest logged stroke when the PM5
  left the piece. It opens its bridge feed again at once and asks from the
  stroke before the first missing one, out of the newest 30 the bridge keeps.
  The cameras keep filming.
- A stroke two asks do not bring, one older than the bridge keeps, or one of a
  piece the bridge has left is logged as lost, with the reason. At the row's end
  the hub logs every stroke its log misses. A restarted hub asks for the gaps
  in the log it reopens.

Verified: `npm run test:form`, with new tests running the hub's real feed reader
against a bridge-shaped feed that sends again as the bridge does.

## 2026-12-23 — form rules judge only what the cameras show

Files: form/, CHANGELOG.md

No stroke of the first real two-camera row passed: eight rules failed most of
its 440 strokes. Checked against the row's video, five of them had judged
guesses at joints out of the picture, one the camera's angle, and two were right.

- The side picture ended above the feet and the hands left it at each catch.
  Knee, shin and elbow angles and wrist heights are now read only where the
  picture shows the whole limb, so rules 1-4 and 7 show `-` on such a row
  instead of failing, and the report says the legs were out of the picture.
- Left-right timing and level hands were measured in the front-left picture,
  where a rower who moves evenly looks uneven. The hands are now placed in
  metres from where the cameras stand, the arms are timed by the hands instead
  of the elbows, and the timing limit is 8% of the drive instead of 0.08 s.
- Handle path and rhythm are unchanged: the front-left camera and three larger
  pose models agree with what the side camera reads.

Verified: `npm run test:form`, and the row judged again from its saved tracks:
left-right timing fails 5 strokes (was 420) and level hands 5 (was 171).

## 2026-12-23 — each row's video as an MP4 (`row form export`)

Files: form/, CHANGELOG.md

The camera hub deleted each row's video after the re-score, and its spool
format played in nothing. Now every row's two camera streams become MP4s.

- `row form export SPOOL|JSON|DIR` copies a hub stream into
  `sessions/video/<name>.mp4` without re-encoding, each picture as far from
  the one before as its stamp says, and writes `<name>.timestamps.txt` beside
  it: one hub-clock capture time per picture, for lining up the side and
  front-left videos and the PM5's strokes. JPEG streams become motion JPEG.
- The hub runs that same command once a row is over, before its re-scores,
  one job at a time, at the lowest priority (`taskpolicy -b`, `nice -n 20`),
  and never while the cameras film: a row that starts mid-export stops it,
  and it starts again after. Retention deletes a spool only once its MP4 exists.

Verified: `npm run test:form`, with tests on rendered H.264 and JPEG streams
carrying real hub stamps (one stretch whose stamps step back by seconds).

## 2026-12-22 — tailscaled at the normal priority (`row health` tailnet line)

Files: health/, AGENTS.md, form/README.md, CHANGELOG.md

Every link of the rowing chain on the bridge's computer crosses tailscaled, and
its installer leaves it a launchd daemon throttled to priority 20. With other
work pushing the load past 500, camera frames reached the hub seconds late.

- `sudo health/tailscaled-interactive.sh` gives tailscaled's launch daemon
  `ProcessType` Interactive and reloads it (the tailnet drops for a few
  seconds, so run it between rows); `--undo` takes it back.
- `row health` has a tailnet line: tailscaled's launchd class and round trips
  through it beside the LAN address. It names a throttled tailscaled, and the
  fix, when a Tailscale upgrade rewrites the plist without the key.

Verified: `npm run test:health`, and two-camera-shaped streams through the
tailnet before and after the change at load 300 to 1,000.

## 2026-12-21 — chain health check (`row health`)

Files: health/, row.sh, package.json, AGENTS.md, CHANGELOG.md

Added `row health`, one command that checks each link of the live rowing chain
in the order a stroke travels and names the first broken one: the PM5's
Bluetooth link, the bridge (running, and its loop answering in under a second),
the bridge's database keeping up with the strokes it counts, the `/obs/ws` feed,
the public site's proxy serving that same feed, the row log's checkout, GitHub
and Slack sign-in, and the camera hub. It exits 1 when a link is broken;
`--json` prints the same verdicts for scripts. Every probe only reads.

Verified: `npm run test:health` (readings recorded from the live chain, each
test breaking one link), `npm run test:sh`, and runs against the live chain.

## 2026-12-13 — rowing form checker (`row form`)

Files: form/, row.sh, .gitignore, package.json, AGENTS.md, CHANGELOG.md

Added `row form`, a side-view form checker built on single-camera MediaPipe
pose. It finds each stroke (catch, finish, next catch) from the handle's travel
and scores it pass/fail on seven starter rules: catch position, drive order,
finish position, recovery order, rhythm, handle path and consistency.

- `row form VIDEO` scores a recording (`--annotate out.mp4` draws the tracked
  body and each verdict on the video); `row form live` scores a camera or a
  stream address as you row, one line per stroke, then the full report.
- Each session is saved in `form/sessions/` (git-ignored: body measurements
  stay local), linked to the nearest row in `rows.txt`; `row form report`
  prints it again.
- The `row` report adds a "Form:" line on days with a saved session. Nothing
  about form is sent to Slack.

Verified: `npm run test:form` (pose tracks from a public-domain Navy rowing
video), `npm run test:sh`; end-to-end runs on recorded clips and on a clip
streamed in real time to `row form live`. Usage: `form/README.md`.

## 2026-08-20 — session 7bac7085

Files: row.sh, tests/streak_test.sh
## 2026-08-04 — session 7ef9e136

Files: rows.txt, row.sh
## 2026-08-03 — session 7ef9e136

Files: rows.txt, row.sh
## 2026-07-21 — row pomodoro subcommand (task-nmc9, Part B)

Files: row.sh, CHANGELOG.md

Added a `pomodoro` subcommand to `row.sh` via a reserved-word dispatch at the
top of the script — `$1` is still treated as a row timestamp for every other
invocation, so the existing log-a-row / rows.txt / git-commit flow is unchanged.

`row pomodoro` READS the Talon Pomodoro timer's wall-clock state from
`~/.talon/pomodoro-state.json` (written by the Talon side, `pomodoro.py` —
Part A, Edgar) and prints the end time + remaining. It does not build a timer
and never writes the state file. Shared contract:
`{"active": bool, "end_iso": "...", "end_epoch": N, "paused": bool}`.

- Active → `🍅 Pomodoro active — ends <end_iso> (Nm SSs remaining)`
- Paused → `⏸️ Pomodoro paused — ends <end_iso> (... remaining when resumed)`
- Ended (epoch passed) → shows how long ago it ended
- No state file / `active:false` → friendly "No active pomodoro" message

Verified: all state branches render correctly against fixture files; existing
row-logging preserved (`--dry`, bare preview, and bad-timestamp rejection).

## 2026-07-04 — session 2bd84405

Files: row.sh
## 2026-06-14 — session a699f078

Files: row.sh

> AI summary pending — check ProjectDocs Handover in next session.
## 2026-05-22 — session 653b0c8f

Files: row.sh

> AI summary pending — check ProjectDocs Handover in next session.
## 2026-05-19 — session d1c76179

Files: rows.txt

> AI summary pending — check ProjectDocs Handover in next session.
## 2026-05-14 — session 6a4f9553

Files: row.sh

> AI summary pending — check ProjectDocs Handover in next session.
