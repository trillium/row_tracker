"""The back's curve live, from both cameras, in a process of its own beside the hub's pose reader.

Neither live pose model gives the spine: both views' RTMPose stops at the hips and shoulders. So this process
decodes both views' pictures again and, BACK_HZ times a second, reads SpinePose (rowform.spine) on the newest
side picture and the 45-degree picture taken at the same instant, then hands both pictures' points to the hub.
The hub lays the pairs into 3D through the row's rig (rowform.tri.angles.triangulate_points), reads the back's
bend (rowform.spine.back_bend_3d), finds each catch from the hands' travel, and asks rowform.backwatch whether
the reading is trusted and the catch rounded.
Until the hub has placed the cameras (LiveJoin.rig) there is no 3D, so no picture is sent here and nothing is
read: one camera's picture from 45 degrees shortens the back's side plane and reads its bend several degrees off.

The hub's own pose reading must not slow down for this (`row form hub`'s live side view). Here every
picture is decoded, as H.264 needs, but SpinePose reads at most BACK_HZ pairs a second, newest first,
skipping what piled up while it read, and the process runs at a lower CPU priority (BACK_NICE) than the
pose reader's.

Each reading and catch goes to `<started>-hub-back.jsonl` beside the row's streams: the points (in the side
camera's frame, rig units) and the judgements, for tuning the trust rule on real rows. Like the rest of the
sessions folder they measure the rower's body and stay on the hub's computer.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import queue
import statistics
import time
from collections import deque
from pathlib import Path

import numpy as np

from .. import spine
from ..backwatch import STEADY, BackWatch, CatchCheck
from ..strokes import MIN_DRIVE_CM, REVERSAL_CM, turning_points
from ..tri.angles import triangulate_points
from ..tri.calibrate import MAX_MISS_PX
from .protocol import H264_DELTA, Frame
from .video import FrameDecoder

log = logging.getLogger("rowform.hub.backlive")

VIEWS = ("side", "front45")  # the rig's first and second views
BACK_HZ = 10.0
BACK_NICE = 10  # the pose reader runs at the hub's own priority, 0
GPU = True  # Core ML's GPU: on the CPU, SpinePose took 70-180 ms a pair from the cores the pose reader needs too
QUEUE = 300  # five seconds of both views at 30 fps
RING = 8  # decoded pictures kept per view
PAIR_MS = 17.0  # half a frame apart at 30 fps: the cameras free-run, so the nearest pictures are never further
CATCH_WINDOW_S = 0.15  # readings this near a catch make its reading (their median)
SIGNAL_S = 12.0  # the hands' travel kept for finding catches: four strokes at a slow rate
FRESH_S = 0.5  # a newer reading than this is the back now; an older one is no reading
MATCH_S = 0.1  # the spine drawn with a 3D body is the reading taken this near the body's own moment
STATS_S = 5.0


def newest_pair(side: deque, front: deque, offset_ms: float, after_ms: float) -> tuple | None:
    """The newest side picture taken after `after_ms` with a 45-degree picture of the same instant, as
    ((t, image), (t, image)), or None. The 45-degree camera's clock runs `offset_ms` ahead (LiveJoin.offset_s)."""
    for ts, img in reversed(side):
        if ts <= after_ms:
            return None
        best = min(front, key=lambda f: abs(f[0] - offset_ms - ts), default=None)
        if best is not None and abs(best[0] - offset_ms - ts) <= PAIR_MS:
            return (ts, img), best
    return None


def back_worker(inq, outq, gpu: bool = GPU, threads: int = 2) -> None:
    """Decodes both views and reads SpinePose on the newest pair of the same instant, at most BACK_HZ a second."""
    try:
        os.nice(BACK_NICE)
        model = spine.load(threads=threads, gpu=gpu)
    except Exception as exc:  # the hub must hear why there is no back reading
        outq.put(("error", repr(exc)))
        return
    outq.put(("ready", None))
    decoders = {v: FrameDecoder() for v in VIEWS}
    rings = {v: deque(maxlen=RING) for v in VIEWS}
    readers = {v: spine.SpineReader(model) for v in VIEWS}
    offset_ms, read_at, last_side = 0.0, -1e9, -1e18
    while True:
        try:
            batch = [inq.get(timeout=1 / BACK_HZ)]
        except queue.Empty:
            batch = []
        while True:
            try:
                batch.append(inq.get_nowait())
            except queue.Empty:
                break
        for msg in batch:
            if msg[0] == "stop":
                return
            if msg[0] == "offset":
                offset_ms = msg[1]
            elif msg[0] == "reset":
                decoders[msg[1]].reset()
                rings[msg[1]].clear()
            elif msg[0] == "frame":
                _, view, kind, capture_ms, payload = msg
                rings[view].extend(decoders[view].decode(kind, capture_ms, payload))
        if time.monotonic() - read_at < 1 / BACK_HZ:
            continue
        pair = newest_pair(rings["side"], rings["front45"], offset_ms, last_side)
        if pair is None:
            continue
        read_at = time.monotonic()
        (ts, side_img), (tf, front_img) = pair
        last_side = ts
        side_pts = readers["side"].process(ts / 1000.0, side_img)
        front_pts = readers["front45"].process(tf / 1000.0, front_img)
        ms = (time.monotonic() - read_at) * 1000.0
        if side_pts is None or front_pts is None:
            outq.put(("unseen", ts, ms))
            continue
        outq.put(("read", ts, tf, side_pts.xy, side_pts.score, front_pts.xy, front_pts.score, ms))


def points_3d(rig, side_xy: np.ndarray, side_score: np.ndarray, front_xy: np.ndarray,
              front_score: np.ndarray) -> dict[str, np.ndarray]:
    """The points both views read surely (spine.MIN_SCORE) and whose lines of sight meet, by name, (3,) in
    the side camera's frame."""
    sure = (side_score >= spine.MIN_SCORE) & (front_score >= spine.MIN_SCORE)
    a = np.where(sure[:, None], side_xy, np.nan)
    b = np.where(sure[:, None], front_xy, np.nan)
    xyz, miss = triangulate_points(rig, a, b)
    with np.errstate(invalid="ignore"):
        # A point missing by more than the worst placing of the cameras the hub keeps misses at its median is a
        # wrong sighting in one view, not the rig's own error.
        good = np.isfinite(xyz).all(1) & (miss <= MAX_MISS_PX)
    return {name: xyz[i] for i, name in enumerate(spine.POINT_NAMES) if good[i]}


class CatchFinder:
    """The catches in a live run of readings, with the back's reading at each.

    As rowform.kinematics measures the handle from the side view: how far the hands are from the feet along
    the rail, least at the catch and most at the finish. The rail is the line the pelvis slides along (the main
    direction of its last SIGNAL_S), read from the points alone, and the feet, which stay on the footplate, are
    one place: their median. A catch is a turning point of that travel nearest the feet
    (rowform.strokes.turning_points), counted once the drive after it has gone MIN_DRIVE_CM, in centimetres of
    the rig's own scale (the rower's torso as the ruler, near enough for those thresholds). Its reading is the
    median of the back's within CATCH_WINDOW_S of it, or None where none was read."""

    MIN_SLIDE_M = 0.15  # the pelvis must have slid this far for its rail to be told

    def __init__(self) -> None:
        self._rows: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray, float]] = deque()
        self._last = -np.inf

    def add(self, t: float, points: dict[str, np.ndarray], deg: float | None) -> list[tuple[float, float | None]]:
        nan3 = np.full(3, np.nan)
        hands = spine.mean_point(points, "left_wrist", "right_wrist")
        feet = spine.mean_point(points, "left_ankle", "right_ankle")
        self._rows.append((t, points.get("hip", nan3), nan3 if hands is None else hands, nan3 if feet is None else feet,
                           np.nan if deg is None else deg))
        while self._rows[0][0] < t - SIGNAL_S:
            self._rows.popleft()
        handle = self._handle_cm()
        if handle is None:
            return []
        ts, d = np.array([r[0] for r in self._rows]), np.array([r[4] for r in self._rows])
        found = []
        for i, kind in turning_points(handle, REVERSAL_CM):
            if kind != "min" or ts[i] <= self._last or not np.nanmax(handle[i:]) - handle[i] >= MIN_DRIVE_CM:
                continue
            self._last = float(ts[i])
            near = d[(np.abs(ts - ts[i]) <= CATCH_WINDOW_S) & np.isfinite(d)]
            found.append((float(ts[i]), float(np.median(near)) if len(near) else None))
        return found

    def _handle_cm(self) -> np.ndarray | None:
        pelvis, hands, feet = (np.array([r[k] for r in self._rows]) for k in (1, 2, 3))
        slid = pelvis[np.isfinite(pelvis).all(1)]
        footplate = feet[np.isfinite(feet).all(1)]
        if len(slid) < 3 or not len(footplate):
            return None
        centred = slid - slid.mean(axis=0)
        rail = np.linalg.svd(centred, full_matrices=False)[2][0]
        if np.ptp(centred @ rail) < self.MIN_SLIDE_M:
            return None
        foot = np.median(footplate, axis=0)
        if (slid.mean(axis=0) - foot) @ rail < 0:
            rail = -rail
        return 100.0 * (hands - foot) @ rail


class BackLive:
    """One row's live back curve: the reading process, and what the hub makes of what it reads."""

    def __init__(self, sessions_dir: Path, started_ms: float, worker=back_worker, clock=time.time):
        stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(started_ms / 1000.0))
        self.path = Path(sessions_dir) / f"{stamp}-hub-back.jsonl"
        self.rig = None
        self.offset_s: float | None = None
        self.watch = BackWatch()
        self.catches = CatchFinder()
        self.check: CatchCheck | None = None
        self.error: str | None = None
        self.dropped = 0
        self._need_key = {v: True for v in VIEWS}
        self._recent: deque[tuple[float, float | None, dict]] = deque(maxlen=int(2 * BACK_HZ))  # (t_s, deg, pts)
        self._times: deque[tuple[float, float, bool]] = deque()  # (monotonic, model ms, read)
        self._log = None
        self._worker, self._proc, self._sent_offset = worker, None, None
        self.clock = clock  # the hub's clock, which stamps every picture

    @property
    def running(self) -> bool:
        """Whether the reading process has started: only once there is a rig and a picture for it."""
        return self._proc is not None

    # -- the hub's side --------------------------------------------------------
    def set_geometry(self, rig, offset_s: float | None) -> None:
        """The row's rig (None until one fits the cameras) and the 45-degree camera's offset, as LiveJoin
        holds them. Pictures go to the reading process only while there is a rig."""
        if rig is None and self.rig is not None:
            self._need_key = {v: True for v in VIEWS}
        self.rig, self.offset_s = rig, offset_s

    def feed(self, view: str, frame: Frame) -> None:
        """Every picture of a view, as the hub receives it (capture_ms on the hub's clock). The process starts
        with the first picture there is a rig for, so a row with none (or a test) never loads the model."""
        if self.rig is None or view not in VIEWS:
            return
        if self._need_key[view] and frame.kind == H264_DELTA:
            return
        if self._proc is None:
            ctx = mp.get_context("spawn")
            self._in, self._out = ctx.Queue(QUEUE), ctx.Queue()
            self._proc = ctx.Process(target=self._worker, daemon=True, args=(self._in, self._out))
            self._proc.start()
        try:
            if self.offset_s is not None and self.offset_s != self._sent_offset:
                self._in.put_nowait(("offset", self.offset_s * 1000.0))
                self._sent_offset = self.offset_s
            if self._need_key[view]:
                self._in.put_nowait(("reset", view))
                self._need_key[view] = False
            self._in.put_nowait(("frame", view, frame.kind, frame.capture_ms, frame.payload))
        except queue.Full:
            # A dropped delta picture breaks the ones after it, so wait for the next keyframe.
            self.dropped += 1
            self._need_key[view] = True

    def feed_reset(self, view: str) -> None:
        """The view's page restarted its encoder: the next picture starts a new stream."""
        if view in VIEWS:
            self._need_key[view] = True

    def swap_views(self) -> None:
        """The two laptops traded places: each view's pictures start again from the other camera, and the readings
        kept so far, in the old side camera's frame, would be drawn in the wrong place."""
        for view in VIEWS:
            self.feed_reset(view)
        self._recent.clear()

    def drain(self) -> None:
        """Reads what the process has said; the hub calls it many times a second."""
        if self._proc is None:
            return
        while True:
            try:
                msg = self._out.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "read":
                _, ts, tf, sxy, ssc, fxy, fsc, ms = msg
                self._times.append((time.monotonic(), ms, True))
                if self.rig is not None:
                    self.add(ts / 1000.0, points_3d(self.rig, sxy, ssc, fxy, fsc))
            elif msg[0] == "unseen":
                self._times.append((time.monotonic(), msg[2], False))
            elif msg[0] == "error":
                self.error = msg[1]
                log.error("the live back reading failed: %s", msg[1])

    def add(self, t: float, pts: dict[str, np.ndarray]) -> None:
        """One instant's points in 3D (points_3d): its bend, any catch it confirms, and the row's record."""
        deg = spine.back_bend_3d(pts)
        self._recent.append((t, deg, pts))
        self._write({"type": "read", "t": round(t, 3), "deg": None if deg is None else round(deg, 1),
                     "pts": {n: [round(float(v), 4) for v in p] for n, p in pts.items()}})
        for tc, catch_deg in self.catches.add(t, pts, deg):
            self.check = self.watch.add(tc, catch_deg)
            self._write({"type": "catch", **self.check.to_dict()})

    def now(self) -> dict | None:
        """The back as the bridge's pages draw it, {"deg", "trusted", "warn"}, or None with no fresh reading:
        deg the bend now, trusted and warn from the last catch (rowform.backwatch)."""
        now_s = self.clock()
        fresh = [deg for t, deg, _ in self._recent if now_s - t <= FRESH_S and deg is not None]
        if not fresh:
            return None
        return {"deg": round(fresh[-1], 1), "trusted": self.check is not None and self.check.state == STEADY,
                "warn": self.check is not None and self.check.warn}

    def spine_at(self, t: float) -> np.ndarray | None:
        """The spine's nine points (pelvis first, spine.SPINE_NAMES), (9, 3) in the side camera's frame, from
        the reading nearest `t` (seconds) within MATCH_S, or None where that reading lacks one."""
        near = min(self._recent, key=lambda r: abs(r[0] - t), default=None)
        if near is None or abs(near[0] - t) > MATCH_S or not all(n in near[2] for n in spine.SPINE_NAMES):
            return None
        return np.array([near[2][n] for n in spine.SPINE_NAMES])

    def status(self) -> dict:
        """For the hub's /api/status: the reading's own pace and the trust rule's state."""
        cutoff = time.monotonic() - STATS_S
        while self._times and self._times[0][0] < cutoff:
            self._times.popleft()
        reads = [ms for _, ms, read in self._times if read]
        return {"rig": self.rig is not None, "running": self.running, "per_second": round(len(reads) / STATS_S, 1),
                "unseen": sum(1 for *_, read in self._times if not read),
                "model_ms": round(statistics.median(reads), 1) if reads else None,
                "dropped": self.dropped, "error": self.error, "now": self.now(),
                "catch": None if self.check is None else self.check.to_dict()}

    def suspend(self) -> None:
        """The hub stops mid-row: the process goes with it. The next hub's reading of the row goes on into the
        same record, and its trust is learned again from the catches that hub sees."""
        if self._proc is not None:
            self._in.cancel_join_thread()  # pictures still queued for the stopped process must not hold the hub's exit
            self._proc.terminate()
            self._proc.join(2)
        if self._log is not None:
            self._log.close()
            self._log = None

    def finish(self, timeout: float = 10.0) -> None:
        """Stops the process and closes the row's record."""
        if self._proc is not None:
            try:
                self._in.put(("stop",), timeout=2)
            except queue.Full:
                self._proc.terminate()
            deadline = time.monotonic() + timeout
            while self._proc.is_alive() and time.monotonic() < deadline:
                self.drain()
                self._proc.join(0.1)
            if self._proc.is_alive():
                self._proc.terminate()
            self.drain()
        if self._log is not None:
            self._log.close()
            self._log = None

    def _write(self, record: dict) -> None:
        if self._log is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.path, "a", encoding="utf-8")
        self._log.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._log.flush()
