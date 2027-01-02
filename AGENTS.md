# Project agent memory

This file is the project's committed home for project-intrinsic agent knowledge: build, test, release, architecture, and sharp-edge notes that should travel with the code.

- Add durable project-specific notes here as they are discovered through real work.
- Streak logic lives entirely in `row.sh` (not `src/`). The rest-day bank rule
  (`bank == rows - days`, no inheritance) is documented at the top of `row.sh`;
  every log walk (live stats, `post-slack`, 2-week view, `row year`) routes each
  calendar day through the single `_streak_step` function so they can never
  disagree. Never edit `rows.txt` — it is the real training log; copy it into
  fixtures instead.
- The yearly recap page lives in pm5-ha-bridge (`row.trilliumsmith.com/wrapped/<year>`), not here.
  `src/lib/wrapped` keeps the year's numbers for the home page's link preview; its streak walk
  ports row.sh's `_streak_step` and must change with it (as must pm5-ha-bridge's `pm5_wrapped.py`); its Jest test
  (`src/__tests__/wrappedStats.test.ts`) pins `row year`'s numbers on a copy of `rows.txt`.
  The home page's link preview (`src/app/opengraph-image.tsx`, `src/components/CelebrationCard.tsx`)
  draws pm5-ha-bridge's year-goal takeover (strokes.html) from the same walk; `src/__tests__/homePreview.test.ts`
  pins its numbers to the bridge's `pm5_activity.report`.
- `row.sh` layout: §0 paths/colors (once) → §1 streak core (`_streak_step`,
  `compute_streaks`, must stay in sync) → §2 helpers (date/count, `mark_field`,
  `year_pace`, `slack_text`/`slack_post`) → §5 `cmd_*` subcommands →
  §6 dispatch → §7 main log flow. Call `row --help` for subcommands.
- pnpm overrides live twice, in `pnpm-workspace.yaml` (pnpm 10.5.1 and later) and in `package.json`'s
  `pnpm.overrides` (pnpm 9, which Vercel may build with). Change both together; the yaml's header says why.
  pnpm 11 and later fail an install on a dependency build script that `allowBuilds` there does not rule on.
- Bash tests for the streak rule: `npm run test:sh` (runs `tests/streak_test.sh`).
  Jest (`npm test`) covers the `src/` web view only. `row.sh` needs macOS
  `date -j`; where a GNU `date` comes first on PATH, run tests with
  `PATH=/usr/bin:/bin:$PATH`.
- The form checker (`row form`) is a Python add-on in `form/`, run through uv;
  `form/README.md` covers usage, rules and layout. Its sessions
  (`form/sessions/`) measure a person's body: git-ignored, never committed or
  posted, and shown only to the rower and, through a private link (`row form coach link`), to a coach. `row form join` and the hub's end-of-row join (`form/rowform/join/`) write
  `rowform-session/2`: both camera views and the bridge's PM5 stroke messages per stroke;
  the hub's live verdicts go to the bridge's tailnet address, never `127.0.0.1:8765`. `row form hub` is the laptop camera hub (aiohttp, launchd on m1studio1
  beside the PM5 bridge, which it must share a computer and clock with; HTTPS by
  `tailscale cert`, never Tailscale Serve; its plist keeps `ProcessType`
  Interactive, since launchd throttles a job without one to priority 20): see
  the README's Camera hub section. Deploying mid-row is fine: a hub restart films on
  the same row and open camera pages reload to a new version (README, Restarting
  mid-row), so never hold a finished change back because someone is rowing. `--keep compressed` (hub default, m1studio1's plist) re-encodes each row's video small and checked
  into `form/sessions/video` (`rowform/hub/keep.py`, README's Video section) before deleting its spool; the
  free-space floor deletes only kept videos. Tests: `npm run test:form` (`uv run --project form pytest form`; the path makes form/pyproject.toml the pytest config), on real
  pose tracks in `form/tests/fixtures/`, no camera needed. Two cameras (`form/rowform/tri/`):
  the hub works out where the laptops stand from the rowing itself (no calibration step, by the rower's wish) and,
  unless the side camera is within 20 degrees of square, the rules read a side view built from both; rules must read
  `tri.judge`'s kinematics, never the side track's directly. The live back curve (`rowform.hub.backlive`) runs
  SpinePose, whose weights are CC BY-NC (non-commercial use only), in a process of its own at nice 10 beside the
  pose readers and only once the cameras are placed; `rowform.backwatch` decides when its catch reading is trusted
  enough to warn.
- `row form voice` (`form/rowform/voice/`, README's Voice section) rebuilds a kept row's sound from Talon and Handy
  recordings on the MacBook, on m1studio1 only; the hub copies them while a row films. `sessions/voice/` holds what
  was said: never commit or post it, and test fixtures carry no sound or dictation
  (only short Talon command names).
- `row health` (`health/chain.py`, stdlib Python 3.9) checks each link of the
  live chain (PM5 link, bridge, db writes, tailnet, /obs/ws, Caddy,
  row_tracker/Slack, camera hub) and names the first broken one; run it on the
  bridge's computer. Every link crosses tailscaled, which its installer leaves a
  throttled launchd daemon (priority 20) that held frames seconds late under
  load; `sudo health/tailscaled-interactive.sh` gives it ProcessType
  Interactive (the reload drops the tailnet a few seconds: between rows only).
  The bridge's own job needs the same class (pm5-ha-bridge's plist sets it):
  throttled, its loop fell nearly 2 minutes behind the PM5 and every feed socket,
  the hub's too, logged "fell behind"; the bridge line names that job's class.
  Its probes only read (Slack `auth.test`, `git ls-remote`, read-only db). Local
  settings such as `ROW_PUBLIC_URL` go in the git-ignored `.env.health`; the
  module docstring lists them. Tests: `npm run test:health`, on readings
  recorded from the live chain in `health/fixtures/`. Probe the bridge on its
  tailnet address: on the Studio, 127.0.0.1:8765 belongs to another program.
- `row form reread` (`form/rowform/reread/`) re-reads kept rows with RTMPose-x, RTMW-x and
  ViTPose-L into `sessions/teacher/` and a median `*.teacher.pose.csv`, then makes checked two-camera
  training labels from them (`form/rowform/labels/`, README's labels section); it runs only on m1studio1
  (launchd `com.m1studio1.rowformreread`), reads the kept video in place and writes only joints.
  Tests: `tests/test_labels.py`, `tests/test_reread.py` (fake models on the tririg rower; the real models are downloaded,
  1.2 GB for ViTPose-L, only on the computer that runs them).

- `row form clip` (`form/rowform/clip/`) makes a room-removed video of a kept row, on m1studio1 only (README's
  Clips section). The matting weights are GPL-3.0: downloaded and hash-checked at first run, never committed.

- `row form review` (`form/rowform/review/`, README's Coach review section) ranks a kept row's strokes by fault
  into `sessions/<row>-hub-review.json` and cuts clips of the 12 worst from `sessions/video` into
  `sessions/clips/review/`, on m1studio1 only; never commit or post them, or copy the footage to another computer.
  The hub serves them only to a coach (`form/rowform/coach/`, README's Coach page section): `/coach/<link>`, a
  30-day revocable link, no-store range requests, no download control. `/coach/you` is the rower's, tailnet-only.

## Maintaining this file

Keep this file for knowledge useful to almost every future agent session in this project.
Do not repeat what the codebase already shows; point to the authoritative file or command instead.
Prefer rewriting or pruning existing entries over appending new ones.
When updating this file, preserve this bar for all agents and keep entries concise.
