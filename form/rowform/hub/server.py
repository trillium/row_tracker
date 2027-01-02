"""The camera hub: pages send video, the hub stamps it, films it while the PM5 is connected."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import multiprocessing
import os
import re
import shutil
import signal
import ssl
import subprocess
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSCloseCode, WSMsgType, web

from .. import framing, moments
from ..headtilt import RowHead, with_head
from ..join.live import LiveJoin
from ..join.pm5 import PM5Stroke
from ..tri import viewcheck
from ..tri.calibrate import RIG_FILE, CalibrationError, Rig, SpotsError, place
from ..tri.judge import BOTH_CAMERAS, UNREAD
from ..tri import roles
from . import CAMERA_URL
from .backlive import BackLive
from .body3d import WINDOW_S as BODY_WINDOW_S, live_body
from .clock import ClockSync
from .export import start_export, unexported
from .link import MAX_POST_BYTES, PostLink, messages
from .keep import (FLOOR_BYTES, archive_status, clear_parts, enforce_floor, exclude_folder, exclude_from_backup, ready,
                   start_keep, to_keep)
from .gaps import FeedWatch
from .gate import BridgeWatcher, CaptureGate
from . import webpose
from .. import rtmpose, spine
from ..voice import gather as voice
from .pipeline import HUB_MODELS, Recording, page_landmarks, pending, preview_pose, start_rescore
from .protocol import H264_KEY, JPEG, VIEWS, ProtocolError, unpack
from .resume import Unfinished, unfinished
from ..coach.web import CoachPages
from ..review import clips as review_clips, job as review_job
from ..review.job import start_review
from .rowjoin import JoinJob, StrokeLog, earlier_piece, put_camera, run_join
from .spool import KEEP_CHOICES, Paths, apply_retention, stamp, write_meta
from .video import FrameDecoder

log = logging.getLogger("rowform.hub")

PAGE = Path(__file__).with_name("camera.html")
BACK_PAGE = Path(__file__).with_name("back.html")
GIF_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.moment-\d{2}\.gif$")
TLS_RETRY_S = 60.0
VOICE_EVERY_S = 600.0  # Handy's log held 48 minutes when it was measured
VOICE_AFTER_S = 70.0  # after a row: the recordings written up to a minute past it are wanted too
CERT_DIR = Path.home() / ".config" / "rowform" / "certs"
JITTER_LIMIT_MS = 5.0
# A page opens with this many pings and holds its frames until told its clock is set. The first ones to reach a hub
# that is still starting can be answered late and put the clock hundreds of ms off, so all of them are compared first.
OPENING_PINGS = 6
VERDICT_EVERY_S = 1.0
LIVE_WINDOW_S = 25.0  # how much of each track the live verdicts read: a few slow strokes
DRAIN_S = 0.02  # how often the live processes' poses are read: at most this much is added to the overlay's lag
# A page that says it reads the pose itself gets this long, from when it said so or the cameras came on,
# to send its first landmarks (loading the model in the browser), and is then read by the hub's own model
# whenever its landmarks stop for POSE_STALL_S while its frames keep coming.
POSE_LOAD_GRACE_S = 15.0
POSE_STALL_S = 2.0
PAGE_POSE_KEYS = ("source", "delegate", "per_second", "latency_ms", "latency_p95_ms", "infer_ms", "reason")
# How many poses a second each view sends up the bridge feed for its /strokes page: enough to follow a
# stroke, a third of what the camera pages draw, so the bridge and the pages it feeds do a third the work.
POSE_OUT_HZ = 10.0
VIEW_CHECK_TRIES = 5  # keyframes of a row tried for each camera's room check before it is left as "cannot tell"
# Where the two cameras stand is worked out from the rowing itself (rowform.tri.calibrate.place): from the last
# PLACE_WINDOW_S of both views, tried every PLACE_TRY_S until it is known and every PLACE_AGAIN_S after that, so a
# laptop moved mid-row is found again within about a minute.
PLACE_WINDOW_S = 60.0
PLACE_TRY_S = 10.0
PLACE_AGAIN_S = 60.0
CLOSE_S = 2.0  # how long a stopping hub waits for its pages to answer the close
PAGE_WATCH_S = 1.0  # how often the hub reads the camera page on disk, to tell open pages when it changed
VIDEO_STATUS_S = 10.0  # how long /api/status reuses its read of the kept videos
EXPORT_POLL_S = 1.0  # how often a waiting or running export looks whether a row has started


def page_version() -> str:
    """Names the camera page's current text; a page showing another version reloads itself."""
    return hashlib.sha256(PAGE.read_bytes()).hexdigest()[:12]


@dataclass
class Client:
    view: str
    ws: web.WebSocketResponse | PostLink
    page: str = ""  # the page's own id, and the number of this attempt of its to reach the hub
    attempt: int = 0
    device: str = ""  # the laptop's own id, which its browser keeps; empty from a page that names its view itself
    clock: ClockSync = field(default_factory=ClockSync)
    samples: int = 0  # round trips reported
    placed: bool = False  # told that its clock is set
    hello: dict = field(default_factory=dict)
    arrivals: deque = field(default_factory=lambda: deque(maxlen=300))
    transit_ms: deque = field(default_factory=lambda: deque(maxlen=150))  # page stamp to the hub, per frame
    frame_bytes: deque = field(default_factory=lambda: deque(maxlen=150))
    ignored: int = 0
    delay: dict = field(default_factory=dict)  # the page's own report of camera-to-stamp delay
    pose: str = "hub"  # who the page says reads its pose: "browser" (itself) or "hub"
    pose_since: float = field(default_factory=time.monotonic)
    last_kp: float | None = None  # when the page's last landmarks arrived
    shown_source: str | None = None  # the source the page was last told
    page_pose: dict = field(default_factory=dict)  # the page's own report of the pose it draws

    def fps(self, now: float) -> float:
        recent = [t for t in self.arrivals if now - t <= 5.0]
        return len(recent) / 5.0 if recent else 0.0


def _median(values) -> float | None:
    ordered = sorted(values)
    return round(ordered[len(ordered) // 2], 1) if ordered else None


class Hub:
    def __init__(self, sessions_dir: Path, keep: str = "none", gate: CaptureGate | None = None,
                 recording_factory=Recording, rescorer=start_rescore, camera_url: str | None = CAMERA_URL,
                 place_try_s: float = PLACE_TRY_S, placer: Executor | None = None, exporter=start_export, keeper=start_keep,
                 floor_bytes: int = FLOOR_BYTES, voice=None, review: str = "video", reviewer=start_review):
        if keep not in KEEP_CHOICES:
            raise ValueError(f"keep must be one of {KEEP_CHOICES}")
        self.sessions_dir, self.keep = Path(sessions_dir), keep
        self.gate = gate or CaptureGate()
        self._recording_factory, self._rescorer, self._exporter = recording_factory, rescorer, exporter
        self._keeper, self.floor_bytes = keeper, floor_bytes
        if review not in review_job.FOOTAGE:
            raise ValueError(f"review must be one of {review_job.FOOTAGE}")
        self.review, self._reviewer = review, reviewer
        self._review_wake = asyncio.Event()  # a row may be ready for its review: a start, or a keep job ended
        self.review_running: str | None = None
        self._review_since = 0.0
        self._voice = voice  # starts the copy of a row's recordings (rowform.voice.gather); None where there is no one to ask
        self.voice_every_s = VOICE_EVERY_S
        self._voice_due = time.monotonic() + VOICE_AFTER_S  # a row a restart found uncopied goes first
        # A copy that a row beginning must not put off: the one after a row, or the first after a start.
        self._voice_soon = self._voice_due
        self.clients: dict[str, Client] = {}
        self._links: dict[tuple[str, int], PostLink] = {}  # by page id and attempt
        self.recordings: dict[str, Recording] = {}
        # Where each live pose also goes, beside its own camera page: serve() points it at the
        # bridge feed, whose /strokes page draws the poses as stick figures.
        self.pose_out: Callable[[str, dict], object] | None = None
        self._pose_out_at: dict[str, float] = {}
        self.black_views: set[str] = set()  # the views whose picture is black now (Recording.black)
        self._rescore_queue: asyncio.Queue[Path | JoinJob] = asyncio.Queue()
        self._export_queue: asyncio.Queue[Path] = asyncio.Queue()
        self._keep_queue: asyncio.Queue[Path] = asyncio.Queue()
        self._keep_queued: set[Path] = set()  # in the queue or running, so a stream is never kept twice at once
        self._awaiting_join: set[Path] = set()  # re-scores whose row's join is queued: the join queues their keep
        self.keep_running: Path | None = None
        self._video_read: tuple[float, dict] | None = None
        # Re-scores, joins and exports take turns, so the computer runs one of them at a time. The keep job
        # runs beside them on purpose: it is its own background-band process and waits out any row itself.
        self._after_row = asyncio.Lock()
        self.export_poll_s = EXPORT_POLL_S
        self._tasks: list[asyncio.Task] = []
        self.page_watch_s = PAGE_WATCH_S
        self.camera_url = camera_url
        self.live = LiveJoin()
        self.head = RowHead()  # this row's head tilt; a new row replaces it (_begin_row)
        self._head_at: dict[str, int] = {}
        self._stroke_log: StrokeLog | None = None  # the PM5's strokes of the row being filmed
        self._feed = FeedWatch()  # what the bridge feed's connection has shown; it outlives each row's stroke log
        self._row_ms: float | None = None  # when the cameras came on for that row: what its streams share
        self.stopping = False
        self._http = None
        self.place_try_s = place_try_s
        self._placer = placer  # where the placing runs: a process of its own, so its arithmetic cannot delay a clock ping
        self.place_error: str | None = None  # why the latest try could not tell
        self.place_advice: str | None = None  # and what the rower can move about it, where the spots are to blame
        self.view_checks: dict[str, dict] = {}  # this row's room check per view: ViewShift.to_dict()
        self._check_tries: dict[str, int] = {}
        self._room: dict[str, viewcheck.Reference] = {}
        self._saved_rig: Rig | None = None  # an earlier row's, used only once the room checks say neither camera moved
        self._new_room: dict[str, viewcheck.Reference] | None = None  # the rooms of a rig just found, as they come in
        self._told_source: str | None = None  # what the pages were last told about whose view is judged
        self.back: BackLive | None = None  # the row's live back curve, from both views through the rig
        # Which place each laptop holds, by the id its browser keeps: both open the same page, and the hub gives each
        # a place as it joins and moves them when what they see says the side one stands farther round.
        self.places: dict[str, str] = {}
        self._guessed = False  # this row's first guess from each picture alone has moved the laptops already
        self.swaps = 0  # how often this row's laptops traded places

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        left = unfinished(self.sessions_dir, time.time() * 1000.0, self.gate.grace_s)
        if left.row_ms is not None:
            self._resume(left)
        filming = {stream.meta for stream in left.live}
        for meta_path in pending(self.sessions_dir):
            if meta_path not in filming:
                write_meta(Paths.from_meta(self.sessions_dir, meta_path), state="pending")
                self._rescore_queue.put_nowait(meta_path)
        for row_ms, metas in left.ended.items():  # behind their re-scores
            strokes = StrokeLog(self.sessions_dir, row_ms)
            self._queue_join(JoinJob(self.sessions_dir, metas, strokes=strokes.path if len(strokes) else None))
        for meta_path in unexported(self.sessions_dir):
            if meta_path not in filming:
                self._export_queue.put_nowait(meta_path)
        if self.keep == "compressed":
            # A copy cut short by the last stop is dropped and its stream copied again, once it is exported.
            for part in clear_parts(self.sessions_dir):
                log.info("dropped %s, a copy a restart cut short", part.name)
            if not exclude_from_backup(self.sessions_dir):
                log.warning("could not exclude %s from Time Machine", self.sessions_dir / "video")
            for path in enforce_floor(self.sessions_dir, self.floor_bytes):
                log.warning("free space was under the floor: deleted %s", path.name)
            for meta_path in to_keep(self.sessions_dir):
                if meta_path not in self._awaiting_join:
                    self._queue_keep(meta_path)
        if self.review != "none":
            if not exclude_folder(review_clips.review_dir(self.sessions_dir)):
                log.warning("could not exclude %s from Time Machine", review_clips.review_dir(self.sessions_dir))
            self._review_since = review_job.review_since(self.sessions_dir)
            self._review_wake.set()
        apply_retention(self.sessions_dir, self.keep)
        self._saved_rig = self._load_rig()  # what the pages show of where they stand until a row places them
        self._tasks = [asyncio.create_task(self._drain_loop()), asyncio.create_task(self._rescore_loop()),
                       asyncio.create_task(self._export_loop()), asyncio.create_task(self._keep_loop()), asyncio.create_task(self._page_loop()),
                       asyncio.create_task(self._verdict_loop()), asyncio.create_task(self._place_loop()),
                       asyncio.create_task(self._link_loop()), asyncio.create_task(self._body_loop()),
                       asyncio.create_task(self._review_loop())]
        if self._voice is not None:
            self._tasks.append(asyncio.create_task(self._voice_loop()))

    async def stop(self) -> None:
        """Leaves a row being filmed for the next hub to film on, and closes the pages' sockets so they hold
        their frames for it."""
        self.stopping = True
        for rec in self.recordings.values():
            try:
                rec.suspend()
            except Exception:  # the other view must still be left whole
                log.exception("could not suspend the %s recording", rec.view)
        self.recordings = {}
        if self.back is not None:
            self.back.suspend()
            self.back = None
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        closing = [asyncio.create_task(c.ws.close(code=WSCloseCode.SERVICE_RESTART)) for c in self.clients.values()]
        if closing:
            await asyncio.wait(closing, timeout=CLOSE_S)
        if self._http is not None:
            await self._http.close()
        if self._placer is not None:
            self._placer.shutdown(wait=False, cancel_futures=True)

    def _resume(self, left: Unfinished) -> None:
        """Films on the row the last hub was filming: the same spools, stroke log and live join."""
        self._begin_row(left.row_ms)
        for msg in self._stroke_log.messages():
            self.live.add_stroke(msg)
        for stream in left.live:
            self.recordings[stream.view] = self._new_recording(stream.view, stream.started_ms)
        self.gate.resume(left.age_s)
        log.info("filming on the row that was running %.1f s ago: %s, %d strokes logged", left.age_s,
                 ", ".join(self.recordings), len(self._stroke_log))

    def _begin_row(self, row_ms: float) -> None:
        self.view_checks, self._check_tries, self._new_room = {}, {}, None
        self._guessed, self.swaps = False, 0
        self.place_error = self.place_advice = None
        self._room, self._saved_rig = self._load_room(), self._load_rig()
        self.live = LiveJoin()
        self.head = RowHead()
        self._head_at = {}
        self._row_ms = row_ms
        self._stroke_log = StrokeLog(self.sessions_dir, row_ms, after=earlier_piece(self.sessions_dir, row_ms),
                                     feed=self._feed)
        self.back = BackLive(self.sessions_dir, row_ms)
        self._voice_due = time.monotonic() + self.voice_every_s

    async def on_gate(self, on: bool) -> None:
        log.info("cameras %s", "on" if on else "off")
        for client in self.clients.values():  # a new stretch of filming: each page's model gets its grace again
            client.pose_since, client.last_kp = time.monotonic(), None
        if on:
            self._begin_row(time.time() * 1000.0)  # before any await: a page's held frames can arrive during one
        await self._broadcast({"type": "capture", "on": on})
        if not on:
            await self.close_recordings()
        self._told_source = None
        await self._broadcast(self.rig_message())

    def feed_params(self) -> dict:
        """What the hub asks of the bridge's feed as a connection opens: the strokes of this row it has not logged."""
        self._feed.opened()
        return self._stroke_log.gaps.params() if self._stroke_log is not None else {}

    def wants_replay(self) -> bool:
        """Whether the bridge feed should open again now, to ask for strokes of this row it skipped."""
        return self._stroke_log is not None and self._stroke_log.gaps.wants_replay()

    def _queue_join(self, job: JoinJob) -> None:
        for meta_path in job.metas.values():  # noted on disk, so a restart before the join still joins the row
            write_meta(Paths.from_meta(self.sessions_dir, meta_path), join="waiting")
        self._awaiting_join.update(job.metas.values())
        self._rescore_queue.put_nowait(job)

    def on_stroke(self, msg: dict) -> None:
        """A stroke the bridge counted: kept for the row's join, and offered to the live verdicts."""
        if self._stroke_log is not None:
            self._stroke_log.add(msg)
        self.live.add_stroke(msg)
        stroke = PM5Stroke.from_message(msg)
        if stroke is not None:
            self._feed_head()
            self.head.stroke(stroke.t)

    def on_count(self, count: int | None) -> None:
        """The PM5's own stroke count, from the bridge's status messages: what the row's stroke log should reach."""
        self._feed.counted(count)
        if self._stroke_log is not None:
            self._stroke_log.gaps.counted(count)

    async def close_recordings(self) -> None:
        recs, self.recordings = list(self.recordings.values()), {}
        # Taken with the recordings, before any await: a PM5 that reconnects while a recording finishes
        # opens the next row's log, which this row must not clear.
        stroke_log, self._stroke_log = self._stroke_log, None
        back, self.back = self.back, None
        if self.black_views:  # the cameras are off, so no page should still say a picture is black
            self.black_views = set()
            await self._broadcast(self.pictures_message())
        # The row's last recordings, once those of the minute after it are written too.
        self._voice_due = self._voice_soon = time.monotonic() + VOICE_AFTER_S
        if stroke_log is not None:
            stroke_log.close()
        loop = asyncio.get_running_loop()
        if back is not None:
            await loop.run_in_executor(None, back.finish)
        job = JoinJob(self.sessions_dir, strokes=stroke_log.path if stroke_log and len(stroke_log) else None,
                      rig=self.live.rig)
        finished = []
        for rec in recs:  # one view failing to finish must not strand the other
            try:
                await loop.run_in_executor(None, rec.finish)
                finished.append(rec)
            except Exception:
                log.exception("could not finish the %s recording; its stream stays for the next start", rec.view)
        # The exports first: queued ahead of the re-scores, they take the first turn after the row, so both of
        # its videos are there within a minute and not after the re-scores. Kept compressed, the keep job
        # replaces that MP4 with its small checked copy after the join.
        for rec in finished:
            self._export_queue.put_nowait(rec.paths.meta)
        for rec in finished:
            self._rescore_queue.put_nowait(rec.paths.meta)
            job.metas[rec.view] = rec.paths.meta
        if job.metas:  # queued behind the re-scores, so the joined session reads the re-scored tracks
            self._queue_join(job)

    async def _voice_loop(self) -> None:
        """Every VOICE_EVERY_S while a row films, and once it is over, copies what was said during it from the
        computer that recorded it (rowform.voice). A row whose copy did not finish is asked for again."""
        while True:
            while (wait := min(self._voice_due, self._voice_soon) - time.monotonic()) > 0:
                await asyncio.sleep(min(wait, self.export_poll_s))
            now = time.monotonic()
            self._voice_due = now + self.voice_every_s
            if self._voice_soon <= now:
                self._voice_soon = math.inf
            try:
                rows = voice.unfinished(self.sessions_dir)
                if self._row_ms is not None and self._stroke_log is not None:
                    rows = [stamp(self._row_ms)] + [r for r in rows if r != stamp(self._row_ms)]
                for row in rows:
                    proc = self._voice(row, self.sessions_dir)
                    try:
                        while proc.poll() is None:
                            await asyncio.sleep(self.export_poll_s)
                    except asyncio.CancelledError:
                        proc.terminate()
                        raise
                    if proc.poll():
                        log.warning("could not copy row %s's recordings; tried again in %d min", row,
                                    self.voice_every_s // 60)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("copying the row's recordings could not start")

    # -- where the cameras stand ----------------------------------------------
    def _load_rig(self) -> Rig | None:
        try:
            return Rig.load(self.sessions_dir / RIG_FILE)
        except (ValueError, KeyError, OSError):
            log.exception("could not read the saved rig; this row finds the cameras for itself")
            return None

    def _load_room(self) -> dict[str, viewcheck.Reference]:
        try:
            return viewcheck.load_references(self.sessions_dir / viewcheck.REFERENCE_FILE)
        except (ValueError, KeyError, OSError):
            log.exception("could not read the room references; this row finds the cameras for itself")
            return {}

    async def _place_loop(self) -> None:
        """While a row is filmed, works out where the two cameras stand from the rowing itself."""
        loop = asyncio.get_running_loop()
        found_at, found_for = 0.0, None
        while True:
            await asyncio.sleep(self.place_try_s)
            live = self.live
            if not self.gate.on or (found_for is live and time.monotonic() - found_at < PLACE_AGAIN_S):
                continue
            tails = [self.recordings[v].tail(PLACE_WINDOW_S) if v in self.recordings else None for v in VIEWS]
            if any(t is None for t in tails):
                continue
            if self._placer is None:
                self._placer = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
            try:
                rig = await loop.run_in_executor(self._placer, place, *tails, live.rig)
            except CalibrationError as exc:
                self.place_error, said = str(exc), self.rig_message()
                self.place_advice = exc.advice if isinstance(exc, SpotsError) else None
                if self.rig_message() != said:
                    await self._broadcast(self.rig_message())
                if live.rig is None and not self._guessed and live is self.live:
                    await self._first_guess(tails)
                continue
            except BrokenProcessPool:
                log.error("the camera placing process died; a new one takes over")
                self._placer = None
                continue
            except Exception:
                log.exception("placing the cameras failed")
                continue
            if live is not self.live:  # the row ended while it was worked out
                continue
            live.use(rig, placed=True)
            found_at, found_for, said = time.monotonic(), live, self.rig_message()
            self.place_error = self.place_advice = None
            crossed = roles.rig_crossed(rig)
            if crossed:  # which tells each page its place too
                await self._swap_places(f"placed at {rig.facing_deg('side'):.0f} and {rig.facing_deg('front45'):.0f} "
                                        f"degrees, the side one farther round")
            if self.rig_message() != said:
                await self._broadcast(self.rig_message())
            rig = live.rig
            log.info("cameras placed: side %.0f deg, front-left %.0f deg from square; a joint misses by %.0f px",
                     rig.facing_deg("side"), rig.facing_deg("front45"), rig.miss_px)
            self._new_room = {}  # the next picture of each camera shows the room this rig belongs to
            if not crossed:
                await self._tell_places()

    async def _first_guess(self, tails: list) -> None:
        """Before the cameras can be placed: if each picture alone says the side laptop stands farther round than
        the other, they trade places now, so the row is read from the right one while the placing waits for strokes.
        Once a row, as one picture tells a camera's direction only roughly; the placing settles it."""
        try:
            swap = await asyncio.get_running_loop().run_in_executor(None, roles.guess_crossed, *tails)
        except Exception:
            log.exception("could not guess which laptop stands square")
            return
        if swap:
            self._guessed = True
            await self._swap_places("their pictures say the side one stands farther round")

    async def _keep_room(self, view: str, frame) -> None:
        """One camera's room for the rig just found; with both, the rig is saved for the next row to start from."""
        rooms, rig = self._new_room, self.live.rig
        loop = asyncio.get_running_loop()
        try:
            seen = await loop.run_in_executor(None, self._room_of, frame)
        except Exception:
            log.exception("could not read the room of the %s camera", view)
            return
        if seen is None or rooms is not self._new_room or rooms is None:
            return
        rooms[view] = seen
        if len(rooms) == len(VIEWS):
            self._new_room = None
            try:
                await loop.run_in_executor(None, self._save_rig, rig, rooms)
            except OSError:
                log.exception("could not save where the cameras stand; the next row finds them again")

    @staticmethod
    def _room_of(frame) -> viewcheck.Reference | None:
        decoded = FrameDecoder().decode(frame.kind, frame.capture_ms, frame.payload)
        return viewcheck.reference_from(decoded[0][1]) if decoded else None

    def _save_rig(self, rig: Rig, rooms: dict[str, viewcheck.Reference]) -> None:
        viewcheck.save_references(self.sessions_dir / viewcheck.REFERENCE_FILE, rooms)
        rig.save(self.sessions_dir / RIG_FILE)

    def _check_room(self, view: str, frame) -> dict | None:
        ref = self._room.get(view)
        if ref is None:
            return None
        decoded = FrameDecoder().decode(frame.kind, frame.capture_ms, frame.payload)
        return viewcheck.measure(ref, decoded[0][1]).to_dict() if decoded else None

    def _room_check_due(self, view: str, kind: int) -> bool:
        return kind in (H264_KEY, JPEG) and view in self._room and view not in self.view_checks \
            and self._check_tries.get(view, 0) < VIEW_CHECK_TRIES

    async def _run_room_check(self, view: str, frame) -> None:
        """A row's first picture of each camera against the room as it was when the saved rig was found. Only when
        neither camera has moved is that rig used from the first stroke; otherwise the row finds its own."""
        live = self.live
        try:
            result = await asyncio.get_running_loop().run_in_executor(None, self._check_room, view, frame)
        except Exception:
            log.exception("room check of the %s camera failed", view)
            return
        if live is not self.live:
            return
        if result is None or result["shift_px"] is None:  # nothing to tell from this picture: the next keyframe tries again
            if self._check_tries.get(view, 0) >= VIEW_CHECK_TRIES:
                # Recorded, so the log and /api/status say the check could not tell.
                self.view_checks[view] = {"shift_px": None, "inliers": 0, "moved": False}
                log.warning("%s camera: could not tell from %d pictures whether it moved since the last row",
                            view, VIEW_CHECK_TRIES)
            return
        self.view_checks[view] = result
        log.info("%s camera: the room is %.1f px from where it was (%d features)%s", view, result["shift_px"],
                 result["inliers"], ", so it was moved" if result["moved"] else "")
        stayed = [v for v in VIEWS if self.view_checks.get(v, {}).get("shift_px") is not None
                  and not self.view_checks[v]["moved"]]
        if len(stayed) == len(VIEWS) and live.rig is None and self._saved_rig is not None:
            live.use(self._saved_rig, placed=False)
            await self._tell_places()

    async def _broadcast(self, message: dict) -> None:
        for client in list(self.clients.values()):
            try:
                await client.ws.send_json(message)
            except ConnectionError:
                pass

    async def _drain_loop(self) -> None:
        while True:
            await asyncio.sleep(DRAIN_S)
            for rec in list(self.recordings.values()):
                rec.drain()
            if self.back is not None:
                self.back.set_geometry(self.live.rig, self.live.offset_s)
                self.back.drain()

    async def _page_loop(self) -> None:
        """Tells every open page when the camera page changes on disk, as a pull onto new code does, so each
        reloads to it without waiting for the hub to restart, mid-row too."""
        loop = asyncio.get_running_loop()
        told = None
        while True:
            try:
                version = await loop.run_in_executor(None, page_version)
            except OSError:  # a checkout can remove the file for a moment before writing it again
                version = None
            if version is not None and version != told:
                if told is not None:
                    log.info("the camera page changed to %s; telling the open pages to reload", version)
                    await self._broadcast({"type": "page", "version": version})
                told = version
            await asyncio.sleep(self.page_watch_s)

    async def _rescore_loop(self) -> None:
        """Each finished stream's re-score, and each row's join behind them, one at a time. A re-score starts only
        while nobody rows, and one a row starts during waits it out itself (rowform.hub.pipeline.rescore): its
        model and the live ones share the GPU, which its nice level does not reach."""
        loop = asyncio.get_running_loop()
        while True:
            meta_path = await self._rescore_queue.get()
            if not isinstance(meta_path, JoinJob):
                # Outside the lock, as the export waits: once the row is over, its exports may take the first turn.
                while self.rowing():
                    await asyncio.sleep(self.export_poll_s)
            async with self._after_row:
                if isinstance(meta_path, JoinJob):
                    try:
                        await loop.run_in_executor(None, run_join, meta_path)
                    except Exception:
                        log.exception("could not join the row; `row form join` can do it from the saved tracks")
                    for kept in meta_path.metas.values():  # the row is joined: its video is the last step
                        if kept.exists():
                            write_meta(Paths.from_meta(self.sessions_dir, kept), join="done")
                        self._awaiting_join.discard(kept)
                        self._queue_keep(kept)
                    self._review_wake.set()
                    continue
                try:
                    proc = self._rescorer(meta_path, self.sessions_dir, self.keep)
                    code = await loop.run_in_executor(None, proc.wait)
                    if code:
                        log.error("re-score of %s failed (exit %s); the live track and stream are kept",
                                  meta_path.name, code)
                    elif meta_path not in self._awaiting_join:  # a stream a restart found: no join follows it
                        self._queue_keep(meta_path)
                except Exception:
                    log.exception("re-score of %s could not start", meta_path.name)
            # The re-score may have found moments to ask about; the open pages point to them.
            await self._broadcast(self.moments_message())

    def rowing(self) -> bool:
        """The cameras are filming: the PM5 is connected (or was within the grace), or a recording is open."""
        return self.gate.on or bool(self.recordings)

    async def _export_loop(self) -> None:
        """Each finished stream copied into its MP4 (rowform.hub.export), one at a time and only while nobody
        rows: the rower asked that it never take from the cameras' stream while they row. An export a new row
        interrupts is stopped and starts again, first, once that row is over."""
        while True:
            waiting = [await self._export_queue.get()]
            while waiting:
                while self.rowing():
                    await asyncio.sleep(self.export_poll_s)
                async with self._after_row:
                    # Every export queued by the time this one runs goes in the same turn, so a row's two videos
                    # come before its re-scores.
                    while waiting and not self.rowing():
                        meta_path = waiting[0]
                        code = await self._export(meta_path)
                        if code is None:
                            log.info("a row started: the export of %s stops and starts again after it", meta_path.name)
                            break
                        waiting.pop(0)
                        if code:
                            log.error("export of %s failed (exit %s); its stream is kept", meta_path.name, code)
                        else:
                            # Retention waits for the export, so a stream the re-score left for it may go now.
                            apply_retention(self.sessions_dir, self.keep)
                            if meta_path not in self._awaiting_join:  # re-scored already: its copy follows
                                self._queue_keep(meta_path)
                        while not self._export_queue.empty():
                            waiting.append(self._export_queue.get_nowait())

    async def _export(self, meta_path: Path) -> int | None:
        """The export's exit status, or None when a row started before it finished."""
        try:
            proc = self._exporter(meta_path, self.sessions_dir)
        except Exception:
            log.exception("export of %s could not start", meta_path.name)
            return 1
        try:
            while (code := proc.poll()) is None:
                if self.rowing():
                    proc.terminate()
                    await asyncio.get_running_loop().run_in_executor(None, proc.wait)
                    return None
                await asyncio.sleep(self.export_poll_s)
        except asyncio.CancelledError:  # the hub stops: a restarted hub's export of this stream must not overlap it
            proc.terminate()
            raise
        return code

    def _queue_keep(self, meta_path: Path) -> None:
        """Queues a stream's keep job once it is re-scored and exported; only `--keep compressed` keeps."""
        if self.keep != "compressed" or meta_path in self._keep_queued or not ready(meta_path):
            return
        self._keep_queued.add(meta_path)
        self._keep_queue.put_nowait(meta_path)

    async def _keep_loop(self) -> None:
        """One keep job at a time, each its own background process (rowform.hub.keep). It waits for the cameras
        by itself, so the hub's loop only starts and watches it; a failure is in the stream's meta and the
        log, and the job is tried again at the next start."""
        loop = asyncio.get_running_loop()
        while True:
            meta_path = await self._keep_queue.get()
            self.keep_running = meta_path
            try:
                removed = await loop.run_in_executor(None, enforce_floor, self.sessions_dir, self.floor_bytes)
                for path in removed:
                    log.warning("free space was under the floor: deleted %s", path.name)
                proc = self._keeper(meta_path, self.sessions_dir)
                try:
                    while (code := proc.poll()) is None:
                        await asyncio.sleep(self.export_poll_s)
                except asyncio.CancelledError:  # the hub stops: the restart drops its .part and starts it again
                    proc.terminate()
                    raise
                if code:
                    log.error("keeping %s failed (exit %s); its stream is left as it was and tried again at the next "
                              "start", meta_path.name, code)
                else:
                    log.info("kept %s", meta_path.name)
                await loop.run_in_executor(None, enforce_floor, self.sessions_dir, self.floor_bytes)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("keeping %s could not start", meta_path.name)
            finally:
                self.keep_running = None
                self._keep_queued.discard(meta_path)
                self._video_read = None
                self._review_wake.set()

    async def _review_loop(self) -> None:
        """One review at a time, each its own background process (rowform.review.job). A row is due once it is
        joined and its videos are kept; the process waits for the cameras by itself, so this loop only starts and
        watches it. A failed review is tried again at the next start."""
        loop = asyncio.get_running_loop()
        failed: set[str] = set()
        while True:
            await self._review_wake.wait()
            self._review_wake.clear()
            if self.review == "none":
                continue
            try:
                todo = [r for r in review_job.due(self.sessions_dir, self._review_since, self.keep == "compressed")
                        if r not in failed]
            except OSError:
                log.exception("could not look for rows to review")
                continue
            for row in todo:
                self.review_running = row
                try:
                    footage = self.review if self.keep == "compressed" else "none"
                    proc = self._reviewer(self.sessions_dir, row, footage)
                    try:
                        while (code := proc.poll()) is None:
                            await asyncio.sleep(self.export_poll_s)
                    except asyncio.CancelledError:  # the hub stops: the restart reviews the row again
                        proc.terminate()
                        raise
                    if code:
                        failed.add(row)
                        log.error("the review of %s failed (exit %s); tried again at the next start", row, code)
                    else:
                        log.info("reviewed %s", row)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    failed.add(row)
                    log.exception("the review of %s could not start", row)
                finally:
                    self.review_running = None

    def video_status(self) -> dict:
        """The /api/status video block, read from disk at most every few seconds."""
        now = time.monotonic()
        if self._video_read is None or now - self._video_read[0] > VIDEO_STATUS_S:
            block = archive_status(self.sessions_dir, self.floor_bytes)
            self._video_read = (now, block)
        block = dict(self._video_read[1])
        block["running"] = self.keep_running.stem if self.keep_running else None
        return block

    def moments_message(self) -> dict:
        return {"type": "moments", "waiting": moments.waiting(self.sessions_dir)}

    async def _verdict_loop(self) -> None:
        """About once a second: score the strokes that just finished and send each its verdicts to the bridge."""
        import aiohttp

        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(VERDICT_EVERY_S)
            if not self.gate.on or self.camera_url is None:
                continue
            tails = {view: rec.tail(LIVE_WINDOW_S) for view, rec in self.recordings.items()}
            try:
                bodies = await loop.run_in_executor(None, self.live.poll, tails.get("side"), tails.get("front45"))
            except Exception:
                log.exception("live verdicts failed")
                continue
            if bodies and self._http is None:
                self._http = aiohttp.ClientSession()
            for body in bodies:
                await put_camera(self._http, self.camera_url, body)
            if self.live.source != self._told_source:
                self._told_source = self.live.source
                await self._broadcast(self.rig_message())

    async def _body_loop(self) -> None:
        """While the cameras film, POSE_OUT_HZ a second: the two views' newest moment as one 3D body, up the
        bridge feed beside the flat poses, for the /strokes page to draw (`body3d`)."""
        loop = asyncio.get_running_loop()
        failed = None  # the last failure logged: at ten a second, one that repeats is logged once
        while True:
            await asyncio.sleep(1 / POSE_OUT_HZ)
            if not self.gate.on or self.pose_out is None:
                continue
            # The tracks are read on this loop, which adds their frames; only the pairing runs off it.
            tails = [self.recordings[v].tail(BODY_WINDOW_S) if v in self.recordings else None for v in VIEWS]
            try:
                body = await loop.run_in_executor(None, live_body, self.live.rig, *tails, self.live.offset_s)
            except Exception as exc:
                if repr(exc) != failed:
                    log.exception("the live 3D body failed")
                failed = repr(exc)
                continue
            failed = None
            if body is not None:
                back = self.back
                curve = back.spine_at(body.t) if back is not None and body.t is not None else None
                self.pose_out("body3d", body.message(curve, back.now() if back is not None else None))

    # -- frames ------------------------------------------------------------
    def pose_source(self, client: Client, now: float | None = None) -> str:
        """Who reads this view's pose now: the page's own browser while it says so and its landmarks keep
        coming, otherwise the hub's model. A view in HUB_MODELS is the hub's whatever its page says."""
        now = time.monotonic() if now is None else now
        if client.pose != "browser" or client.view in HUB_MODELS:
            return "hub"
        if client.last_kp is not None and client.last_kp >= client.pose_since:
            return "browser" if now - client.last_kp < POSE_STALL_S else "hub"
        return "browser" if now - client.pose_since < POSE_LOAD_GRACE_S else "hub"

    def _tell_source(self, client: Client, source: str) -> None:
        if source != client.shown_source:
            client.shown_source = source
            log.info("%s pose is read by the %s", client.view, "page's browser" if source == "browser" else "hub")
            asyncio.ensure_future(client.ws.send_json({"type": "pose_source", "source": source}))

    def _recording_for(self, client: Client, hub_ms: float) -> Recording:
        rec = self.recordings.get(client.view)
        if rec is None:
            rec = self.recordings[client.view] = self._new_recording(client.view, hub_ms)
            if self._row_ms is not None:
                write_meta(rec.paths, row_ms=self._row_ms)
        return rec

    def _new_recording(self, view: str, started_ms: float) -> Recording:
        self._list_for_voice()
        loop = asyncio.get_running_loop()
        rec = None

        def on_pose(pose, when_ms, look=None):
            view = rec.view  # read at each pose: the laptops can trade places mid-row
            target = self.clients.get(view)
            if target is None or not target.clock.ready or self.pose_source(target) != "hub":
                return
            # Before the pose goes up the bridge feed, so the first pose after the picture turns black already says so.
            loop.call_soon_threadsafe(self._note_picture, view, look)
            # t: the frame's stamp back on the page's clock, so the page can time this pose itself.
            # lag_ms: from that stamp to now, both on the hub's clock.
            message = {"type": "pose", "pts": pose, "t": round(when_ms - target.clock.offset_ms, 1),
                       "lag_ms": round(time.time() * 1000.0 - when_ms, 1)}
            loop.call_soon_threadsafe(lambda: asyncio.ensure_future(target.ws.send_json(message)))
            w, h = target.hello.get("width"), target.hello.get("height")
            if isinstance(w, int) and isinstance(h, int):
                loop.call_soon_threadsafe(self._to_bridge, view, pose, w, h, look)
            loop.call_soon_threadsafe(self._send_look, target, look)

        rec = self._recording_factory(view, started_ms, self.sessions_dir, on_pose=on_pose)
        return rec

    def _list_for_voice(self) -> None:
        """Lists the row being filmed for the copy of its recordings, on disk so a restart keeps it: the copy
        after it ends finds it there, however short the row and whatever restarts came between."""
        if self._voice is None or self._row_ms is None:
            return
        try:
            voice.listed(self.sessions_dir, stamp(self._row_ms), self._row_ms)
        except OSError as exc:  # the row is filmed all the same; its copy is asked for by name while it films
            log.warning("could not list row %s for the copy of its recordings: %s", stamp(self._row_ms), exc)

    def _feed_head(self) -> None:
        """The pictures the preferred camera has scored since the last stroke, into this row's level.

        The 45-degree camera when it is filming, otherwise the side camera. A recording that keeps no
        frames (a stand-in) changes nothing."""
        view = "front45" if "front45" in self.recordings else ("side" if "side" in self.recordings else None)
        if view != self.head.source:
            self.head.use(view)
            self._head_at.clear()
        frames = getattr(self.recordings.get(view), "head_frames", None) if view else None
        if not frames:
            return
        at = self._head_at.get(view, 0)
        if at > len(frames):
            at = 0
        for t, tilt in frames[at:]:
            self.head.note(t, tilt)
        self._head_at[view] = len(frames)

    def _note_picture(self, view: str, look: dict | None) -> None:
        """Tells every page and the log when a camera's picture turns black or comes back. The camera's own page
        shows it as its hint, but a laptop with its lid shut shows nobody that page, so the other camera's page
        names it too, and so does /strokes through the pose message (_to_bridge)."""
        black = bool(look) and look.get("hint") == framing.BLACK
        if black == (view in self.black_views):
            return
        if black:
            self.black_views.add(view)
            log.warning("%s camera: its picture is black, so its laptop's lid is closed or its camera covered", view)
        else:
            self.black_views.discard(view)
            log.info("%s camera: its picture is no longer black", view)
        asyncio.ensure_future(self._broadcast(self.pictures_message()))

    def pictures_message(self) -> dict:
        return {"type": "pictures", "black": sorted(self.black_views)}

    def _to_bridge(self, view: str, pts: dict | None, width: int, height: int, look: dict | None = None) -> None:
        """A view's newest pose up the bridge feed, at most POSE_OUT_HZ a second, from whichever source reads it.
        The points are shares of the picture's width and height, so a drawing needs the picture's size
        to keep the body's proportions. The side view's also carries its posture (Recording.look), and a view
        whose picture is black says so."""
        now = time.monotonic()
        if self.pose_out is None or width <= 0 or height <= 0 or now - self._pose_out_at.get(view, -1e9) < 1 / POSE_OUT_HZ:
            return
        self._pose_out_at[view] = now
        message = {"type": "pose", "view": view, "w": width, "h": height, "pts": pts}
        if view in self.black_views:
            message["picture"] = "black"
        if look and "posture" in look:
            # A side camera turned from square sends no hinge (Recording.look), but the back is read from both.
            message["posture"] = {**(look["posture"] or {"hinge": None}),
                                  "back": self.back.now() if self.back is not None else None}
        self._feed_head()
        with_head(message, view, self.head.source, self.head.reading())
        self.pose_out(view, message)

    def accept_frame(self, client: Client, data: bytes) -> None:
        try:
            frame = unpack(data)
        except ProtocolError as exc:
            log.warning("%s sent a bad frame: %s", client.view, exc)
            client.ignored += 1
            return
        if self.stopping or not self.gate.on or not client.clock.ready:
            client.ignored += 1  # a late frame after "off", or one nobody can place in time yet
            return
        client.arrivals.append(time.monotonic())
        frame.capture_ms = client.clock.to_hub(frame.capture_ms)
        if self._room_check_due(client.view, frame.kind):
            self._check_tries[client.view] = self._check_tries.get(client.view, 0) + 1
            asyncio.ensure_future(self._run_room_check(client.view, frame))
        if self._new_room is not None and client.view not in self._new_room and frame.kind in (H264_KEY, JPEG):
            asyncio.ensure_future(self._keep_room(client.view, frame))
        client.transit_ms.append(time.time() * 1000.0 - frame.capture_ms)
        client.frame_bytes.append(len(frame.payload))
        source = self.pose_source(client)
        self._tell_source(client, source)
        self._recording_for(client, frame.capture_ms).feed(frame, live=source == "hub")
        if self.back is not None:
            self.back.feed(client.view, frame)

    def accept_landmarks(self, client: Client, data: dict) -> None:
        """One frame's landmarks from the page's own pose model, stamped like its frame. Not taken for a
        view the hub reads itself: a page opened before that was so may still send them."""
        if self.stopping or not self.gate.on or not client.clock.ready or client.view in HUB_MODELS:
            return
        width, height = int(data["w"]), int(data["h"])
        landmarks = page_landmarks(data["lm"], data.get("wl"), width, height)
        capture_ms = client.clock.to_hub(float(data["t"]))
        rec = self._recording_for(client, capture_ms)
        rec.add_pose(capture_ms, (height, width), landmarks)
        client.last_kp = time.monotonic()
        self._to_bridge(client.view, preview_pose(landmarks, (height, width)), width, height, rec.look)
        self._send_look(client, rec.look)

    @staticmethod
    def _send_look(client: Client, look: dict | None) -> None:
        """Tells a page what its newest pose says (Recording.look): its camera's hint, the side view's posture.
        Whichever model read the pose, the page draws these the same way."""
        if look is not None:
            asyncio.ensure_future(client.ws.send_json({"type": "look", **look}))

    # -- http --------------------------------------------------------------
    async def camera_page(self, request: web.Request) -> web.Response:
        """The one page both laptops open; the hub gives each its place. A `view` a link still names is where that
        laptop stood before, which the page offers the hub once."""
        view = request.query.get("view")
        if view is not None and view not in VIEWS:
            raise web.HTTPBadRequest(text=f"view must be one of: {', '.join(VIEWS)}")
        # The page does not know its place until the hub says, so it loads its own pose model only where neither
        # place has the hub read it.
        models = {HUB_MODELS.get(v, "") for v in ([view] if view else VIEWS)}
        body = PAGE.read_bytes()
        body = body.replace(b"__PAGE_VERSION__", page_version().encode())
        body = body.replace(b"__POSE_BASE__", f"/pose/{webpose.VERSION}/".encode())
        body = body.replace(b"__HUB_MODEL__", (models.pop() if len(models) == 1 else "").encode())
        return web.Response(body=body, content_type="text/html", headers={"Cache-Control": "no-store"})

    async def pose_asset(self, request: web.Request) -> web.StreamResponse:
        """The browser pose model's files; the path names the package version, so a page may keep them."""
        if request.match_info["version"] != webpose.VERSION:
            raise web.HTTPNotFound()
        found = await asyncio.get_running_loop().run_in_executor(None, webpose.asset, request.match_info["name"])
        if found is None:
            raise web.HTTPNotFound()
        path, content_type = found
        return web.FileResponse(path, headers={"Content-Type": content_type, "Cache-Control": "max-age=604800"})

    @staticmethod
    def _caller(request: web.Request) -> tuple[str | None, str, int, str]:
        """The view a page asks for (with a laptop's id, only where it last stood: None for no word), the page's id,
        the number of its attempt and the laptop's id; refuses another site's page."""
        view, device = request.query.get("view") or None, request.query.get("device", "")
        if view not in VIEWS and not (device and view is None):
            raise web.HTTPBadRequest(text="unknown view")
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.headers.get("Host"):
            raise web.HTTPForbidden(text="cross-site connection refused")
        attempt = request.query.get("attempt", "0")
        return view, request.query.get("page", ""), int(attempt) if attempt.isdecimal() else 0, device

    def place_for(self, device: str, last: str | None) -> str | None:
        """The place a laptop joins in: the one the hub gave it, else where its page says it last stood, else the
        free one; never one another laptop holds. None while two other laptops hold both."""
        mine = self.places.get(device) or last
        for view in sorted(VIEWS, key=lambda v: v != mine):
            holder = self.clients.get(view)
            if holder is None or holder.device == device:
                self.places[device] = view
                return view
        return None

    async def _join(self, view: str | None, ws: web.WebSocketResponse | PostLink, page: str, attempt: int,
                    device: str = "") -> Client | None:
        """A page is here: it takes its view from any page before it, and hears where things stand. None for an
        attempt the page gave up on, which can reach a busy hub after the one that took its place, and for a third
        laptop while two others hold both places. A page from before, which names its view and no laptop, takes that
        view as it always did."""
        if device:
            view = self.place_for(device, view)
            if view is None:
                await ws.close(message=b"both camera places are taken")
                return None
        client = Client(view, ws, page, attempt, device)
        previous = self.clients.get(view)
        same_page = previous is not None and page != "" and previous.page == page
        if same_page and previous.attempt > attempt:
            await ws.close()
            return None
        self.clients[view] = client
        if previous is not None:
            await previous.ws.close(message=b"" if same_page else b"another page took this view")
        await ws.send_json({"type": "capture", "on": self.gate.on})
        await ws.send_json({"type": "page", "version": page_version()})
        await ws.send_json(self.place_message(view))
        waiting = self.moments_message()
        if waiting["waiting"]:  # a new page shows no back-check link until told to
            await ws.send_json(waiting)
        if self.black_views:  # nor a black camera
            await ws.send_json(self.pictures_message())
        await ws.send_json(self.rig_message())
        return client

    def place_message(self, view: str) -> dict:
        """Tells a page its place and where its camera stands: which way it faces, in radians from square to the
        rower's right side, and its z, how far in front of it the rower's hips are. From this row's placing, or
        until then the last saved one, with when it was made; both null where neither is known."""
        rig = self.live.rig or self._saved_rig
        if rig is None:
            return {"type": "view", "view": view, "angle_rad": None, "z_m": None, "placed": None}
        z = rig.depth_m(view)
        return {"type": "view", "view": view, "angle_rad": round(math.radians(rig.facing_deg(view)), 3),
                "z_m": None if z is None else round(z, 2), "placed": rig.created}

    async def _tell_places(self) -> None:
        for client in list(self.clients.values()):
            try:
                await client.ws.send_json(self.place_message(client.view))
            except ConnectionError:
                pass

    async def _swap_places(self, why: str) -> None:
        """The laptop in the side place stands farther round than the other: they trade places. Each stream so far
        is one camera's all the same, so its files go on under the other view's name, the row's rig and lag are
        turned round to match, and each page hears its new place."""
        other = dict(zip(VIEWS, reversed(VIEWS)))
        recs = list(self.recordings.values())
        for rec in recs:  # both views' files can share a name but for the view: step aside first
            rec.park()
        for rec in recs:
            rec.rename(other[rec.view])
        self.recordings = {rec.view: rec for rec in recs}
        clients = list(self.clients.values())
        for client in clients:
            client.view = other[client.view]
        self.clients = {client.view: client for client in clients}
        self.places = {device: other[view] for device, view in self.places.items()}
        self.live.swap_views()
        if self.back is not None:
            self.back.swap_views()
        if self._new_room is not None:
            self._new_room = {other[v]: room for v, room in self._new_room.items()}
        # Each camera is checked again against the room of its new place, so a row whose laptops only traded
        # places since the last one still starts from that one's placing.
        self.view_checks, self._check_tries = {}, {}
        self._pose_out_at = {}
        # The row's head level is the 45-degree camera's own, and another laptop stands there now (rowform.headtilt).
        self.head.use(None)
        self._head_at.clear()
        self.black_views = {other[v] for v in self.black_views}
        self.swaps += 1
        log.info("the laptops traded places: %s", why)
        await self._tell_places()
        if self.black_views:
            await self._broadcast(self.pictures_message())

    def _leave(self, client: Client) -> None:
        if self.clients.get(client.view) is client:
            del self.clients[client.view]

    async def socket(self, request: web.Request) -> web.StreamResponse:
        view, page, attempt, device = self._caller(request)
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)
        client = await self._join(view, ws, page, attempt, device)
        if client is None:
            return ws
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    self.accept_frame(client, msg.data)
                elif msg.type == WSMsgType.TEXT:
                    await self._text(client, msg.data)
        finally:
            self._leave(client)
        return ws

    async def link(self, request: web.Request) -> web.Response:
        """One post of a page that talks over plain requests (rowform.hub.link)."""
        view, page, attempt, device = self._caller(request)
        key = (page, attempt)
        body = await request.read()
        link = self._links.get(key)
        if link is None:
            if self.stopping or not page or "open" not in request.query:
                raise web.HTTPGone(text="no such link; open a new one")  # this hub started after the page's last post
            link = self._links[key] = PostLink()
            link.client = await self._join(view, link, page, attempt, device)
            if link.client is None:
                del self._links[key]
                return web.json_response(link.answer())
        link.heard = time.monotonic()
        try:
            for binary, data in messages(body):
                if binary:
                    self.accept_frame(link.client, data)
                else:
                    await self._text(link.client, data.decode())
        except (ProtocolError, UnicodeDecodeError) as exc:
            log.warning("%s sent a bad post: %s", link.client.view if link.client else view, exc)
        if link.closed is not None:
            self._drop_link(key)
        return web.json_response(link.answer())

    def _drop_link(self, key: tuple[str, int]) -> None:
        self._leave(self._links.pop(key).client)

    async def _link_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            for key in [k for k, link in self._links.items() if link.client is not None and link.silent()]:
                self._drop_link(key)

    async def _text(self, client: Client, raw: str) -> None:
        try:
            data = json.loads(raw)
            kind = data["type"]
            if kind == "ping":
                await client.ws.send_json({"type": "pong", "c0": float(data["c0"]), "s": time.time() * 1000.0})
            elif kind == "sample":
                client.clock.add(float(data["c0"]), float(data["s"]), float(data["c1"]))
                client.samples += 1
                if client.clock.ready and client.samples >= OPENING_PINGS and not client.placed:
                    client.placed = True
                    await client.ws.send_json({"type": "clock"})
            elif kind == "kp":
                self.accept_landmarks(client, data)
            elif kind == "pose_source":
                if data["source"] in ("browser", "hub"):
                    if data["source"] != client.pose:
                        client.pose_since = time.monotonic()
                    client.pose = data["source"]
                    client.page_pose = {"source": data["source"], "reason": str(data.get("reason") or "")}
            elif kind == "posestats":
                client.page_pose = {k: data[k] for k in PAGE_POSE_KEYS if isinstance(data.get(k), (int, float, str))}
            elif kind == "delay":
                client.delay = {"ms": None if data["ms"] is None else float(data["ms"]), "basis": str(data["basis"])}
                if data.get("encode_ms") is not None:  # pages from before the encoder was timed leave it out
                    client.delay["encode_ms"] = float(data["encode_ms"])
            elif kind == "hello":
                client.hello = {k: data.get(k) for k in ("codec", "width", "height")}
                rec = self.recordings.get(client.view)
                if rec is not None:
                    rec.feed_reset()
                if self.back is not None:
                    self.back.feed_reset(client.view)
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("%s sent a bad message: %s", client.view, exc)

    def rig_message(self) -> dict:
        """What a page says about whose view is judged: which laptop to move where their two views cannot be read
        together, also while the side camera stands square, as the left-right checks need both; otherwise nothing while
        it does, that both are read together, or that where they stand is still being worked out."""
        if not self.gate.on:
            return {"type": "rig", "ready": True, "text": ""}
        if self.place_advice:
            return {"type": "rig", "ready": False, "text": self.place_advice}
        source = self.live.source
        return {"type": "rig", "ready": source != UNREAD, "text": {
            BOTH_CAMERAS: "Your side view is worked out from both laptops together.",
            UNREAD: "Working out where the laptops stand: keep rowing, about half a minute."}.get(source, "")}

    async def status(self, request: web.Request) -> web.Response:
        now = time.monotonic()
        views = {}
        for view in VIEWS:
            c, rec = self.clients.get(view), self.recordings.get(view)
            views[view] = {
                "connected": c is not None,
                "link": None if c is None else "requests" if isinstance(c.ws, PostLink) else "websocket",
                "clock_offset_ms": round(c.clock.offset_ms, 2) if c and c.clock.ready else None,
                "clock_rtt_ms": round(c.clock.rtt_ms, 2) if c and c.clock.ready else None,
                "clock_jitter_ms": round(c.clock.jitter_ms, 2) if c and c.clock.ready else None,
                "clock_ok": bool(c and c.clock.ready and c.clock.jitter_ms < JITTER_LIMIT_MS),
                "fps": round(c.fps(now), 1) if c else 0.0,
                "ignored_frames": c.ignored if c else 0,
                "capture_delay": c.delay if c else None,
                "codec": c.hello.get("codec") if c else None,
                "frame_size": f"{c.hello['width']}x{c.hello['height']}" if c and c.hello.get("width") else None,
                "frame_bytes": _median(c.frame_bytes) if c else None,
                "transit_ms": _median(c.transit_ms) if c else None,
                "recording": rec is not None,
                "black": view in self.black_views,  # its picture is black: its laptop's lid is closed or its camera covered
                "frames": rec.frames if rec else 0,
                "dropped_by_live_model": rec.dropped if rec else 0,
                "live_error": rec.live_error if rec else None,
                "live": rec.live_stats if rec else None,  # the hub's own model, when it reads this view
                "pose_source": self.pose_source(c) if c else None,
                # landmarks as they reach the hub, from whichever source: rate, and delay after capture
                "pose": rec.meter.reading() if rec else None,
                "page_pose": c.page_pose if c else None,
            }
        rig = self.live.rig
        return web.json_response({"capture": self.gate.on, "keep": self.keep, "views": views,
                                  **({"video": self.video_status()} if self.keep == "compressed" else {}),
                                  "rig": {"judged_from": self.live.source, "last_error": self.place_error,
                                          "view_checks": self.view_checks, "swaps": self.swaps,
                                          "cameras": {v: {k: m[k] for k in ("angle_rad", "z_m", "placed")}
                                                      for v, m in ((v, self.place_message(v)) for v in VIEWS)},
                                          **({} if rig is None else {
                                              "placed": rig.created, "miss_px": round(rig.miss_px, 1),
                                              "side_deg": round(rig.facing_deg("side"), 1),
                                              "front45_deg": round(rig.facing_deg("front45"), 1)})},
                                  "load_average": os.getloadavg(),
                                  "back": self.back.status() if self.back is not None else None})

    @staticmethod
    async def root(request: web.Request) -> web.Response:
        raise web.HTTPFound("/camera")  # both laptops open the same page

    # -- the after-row question about the back ----------------------------
    async def back_page(self, request: web.Request) -> web.Response:
        return web.Response(body=BACK_PAGE.read_bytes(), content_type="text/html",
                            headers={"Cache-Control": "no-store"})

    async def moments_list(self, request: web.Request) -> web.Response:
        rows = []
        for path in moments.all_files(self.sessions_dir):
            try:
                data = moments.MomentsFile.read(path)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                log.warning("cannot read %s: %s", path.name, exc)
                continue
            rows.append({"file": path.name, **data.to_dict()})
        return web.json_response({"rows": rows}, headers={"Cache-Control": "no-store"})

    async def moment_gif(self, request: web.Request) -> web.StreamResponse:
        name = request.match_info["name"]
        path = self.sessions_dir / name
        if not GIF_NAME.match(name) or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def moment_answer(self, request: web.Request) -> web.Response:
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.headers.get("Host"):
            raise web.HTTPForbidden(text="cross-site answer refused")
        try:
            data = await request.json()
            moment = moments.answer(self.sessions_dir, str(data["file"]), int(data["number"]), str(data["answer"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from None
        await self._broadcast(self.moments_message())
        return web.json_response({"answer": moment.answer, "answered_at": moment.answered_at})

    def app(self) -> web.Application:
        app = web.Application(client_max_size=MAX_POST_BYTES)
        app.router.add_get("/", self.root)
        app.router.add_get("/camera", self.camera_page)
        app.router.add_get("/ws", self.socket)
        app.router.add_post("/link", self.link)
        app.router.add_get("/api/status", self.status)
        app.router.add_get("/pose/{version}/{name}", self.pose_asset)
        app.router.add_get("/back", self.back_page)
        app.router.add_get("/back/gif/{name}", self.moment_gif)
        CoachPages(self.sessions_dir).add_routes(app)
        app.router.add_get("/api/moments", self.moments_list)
        app.router.add_post("/api/moments/answer", self.moment_answer)
        return app


# -- TLS ---------------------------------------------------------------------
def tailscale_bin() -> str:
    found = shutil.which("tailscale") or str(Path.home() / ".local" / "bin" / "tailscale")
    if not Path(found).exists():
        raise SystemExit("tailscale was not found")
    return found


def tailnet_name_and_ip() -> tuple[str, str]:
    out = subprocess.run([tailscale_bin(), "status", "--self", "--json"], capture_output=True, text=True, check=True)
    me = json.loads(out.stdout)["Self"]
    ip4 = next(ip for ip in me["TailscaleIPs"] if "." in ip)
    return me["DNSName"].rstrip("."), ip4


def cert_files(dns_name: str) -> tuple[Path, Path]:
    return CERT_DIR / f"{dns_name}.crt", CERT_DIR / f"{dns_name}.key"


def renew_cert(dns_name: str) -> None:
    """`tailscale cert` for this computer's own tailnet name. It touches no Serve or Funnel setting."""
    crt, key = cert_files(dns_name)
    CERT_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    subprocess.run([tailscale_bin(), "cert", "--cert-file", str(crt), "--key-file", str(key), dns_name], check=True)
    os.chmod(key, 0o600)


def watch_bridge(hub: Hub, bridge_url: str) -> BridgeWatcher:
    """The hub's bridge feed as serve() runs it: the PM5's link, strokes and count in, live poses out."""
    watcher = BridgeWatcher(hub.gate, bridge_url, hub.on_gate, on_stroke=hub.on_stroke, on_count=hub.on_count,
                            params=hub.feed_params, replay=hub.wants_replay, shown=hub.rowing())
    hub.pose_out = watcher.send_latest
    return watcher


async def serve(hub: Hub, bridge_url: str, port: int, tls_port: int, local_only: bool) -> None:
    stop = asyncio.Event()  # launchd stops the hub with SIGTERM, mid-row included
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    runner = web.AppRunner(hub.app(), access_log=None)
    await runner.setup()
    tls = {"ctx": None, "crt": None, "key": None}

    async def bind_tls() -> None:
        """Tries the HTTPS port; called again every minute while it is unbound, because the
        tailnet address or the certificate may not exist yet when the hub starts at login."""
        try:
            dns, ip = tailnet_name_and_ip()
            crt, key = cert_files(dns)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(crt, key)
            await web.TCPSite(runner, ip, tls_port, ssl_context=ctx).start()
            tls.update(ctx=ctx, crt=crt, key=key)
            log.info("camera hub on https://%s:%d (tailnet only)", dns, tls_port)
        except (OSError, ssl.SSLError, subprocess.CalledProcessError, SystemExit, StopIteration, KeyError, ValueError) as exc:
            log.error("no HTTPS port yet: %s. Run `row form hub cert` once; a page cannot use a camera over plain http.", exc)

    await hub.start()  # before any port opens: a page must find the row it was filming already resumed
    await web.TCPSite(runner, "127.0.0.1", port).start()
    log.info("camera hub on http://127.0.0.1:%d", port)

    def fetch_models() -> None:
        """Before the first row, so its first minute does not go to a download."""
        try:
            webpose.ensure()
        except Exception as exc:  # the pages then read no pose themselves, and the hub's model reads it
            log.error("cannot serve the pose model to the camera pages: %s", exc)
        try:
            rtmpose.model_file()
        except Exception as exc:  # the side view's live process tries again when the cameras come on
            log.error("cannot fetch the side view's pose model: %s", exc)
        try:
            rtmpose.model_file(spine.MODEL_URL, spine.MODEL_SHA256)
        except Exception as exc:  # the live back curve's process tries again when it starts
            log.error("cannot fetch the back curve's model: %s", exc)

    asyncio.get_running_loop().run_in_executor(None, fetch_models)
    watcher = watch_bridge(hub, bridge_url)
    await watcher.start()
    reloaded = time.monotonic()
    try:
        while not stop.is_set():
            if not local_only and tls["ctx"] is None:
                await bind_tls()
            try:
                await asyncio.wait_for(stop.wait(), TLS_RETRY_S)
            except asyncio.TimeoutError:  # its own class until Python 3.11
                pass
            if tls["ctx"] is not None and time.monotonic() - reloaded > 3600:  # a renewed certificate, no restart
                reloaded = time.monotonic()
                try:
                    tls["ctx"].load_cert_chain(tls["crt"], tls["key"])
                except (OSError, ssl.SSLError) as exc:
                    log.error("certificate reload failed: %s", exc)
    finally:
        await watcher.stop()
        await hub.stop()
        await runner.cleanup()
    # A join or a model download still running in a thread would hold the exit until launchd kills the hub.
    # Both are done again by the next one.
    logging.shutdown()
    os._exit(0)
