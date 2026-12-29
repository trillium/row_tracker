"""One camera's pose pipeline: live while the rower rows, then re-scored from the whole film.

Live, the hub reads both views' landmarks, with a model that keeps the rower in
them (`HUB_MODELS`). A view left out of there is read by its camera page's own
browser, which sends the landmarks with each frame's stamp (`Recording.add_pose`),
or by the hub where that browser cannot. The hub gives each camera it reads its own
process (MediaPipe holds a core while it works, and a crash there must not stop
the other camera or the clock), started on the first frame it is given.
Either way the parent keeps the one live track of the view, and spools every
frame it receives, even those no live model read, so the re-score after the row
sees the whole film.

The hub's live process always runs the model on the newest picture it has: when
the model falls behind, it decodes the pictures that piled up (each H.264
picture needs the one before) and skips the model on all but the last, so the
pose a page draws is never more than one model run old. The live track then has
gaps, which the re-score fills.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import socket
import subprocess
import sys
import time
import math
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from .. import head, moments
from ..framing import Framing, black, shoulder_share
from ..headtilt import frame_tilt
from ..posture import frame_posture, near_side
from ..rtmpose import MODEL_NAME as RTMPOSE
from ..session import TURNED
from ..track import JOINT_NAMES, JOINTS, PoseTrack, TrackBuilder, read_csv, write_csv
from .keep import Quiet
from .protocol import H264_DELTA, H264_KEY, JPEG, Frame
from .resume import FILMING
from .spool import Paths, SpoolWriter, apply_retention, read_meta, whole_frames, write_meta
from .video import FrameDecoder, pictures

log = logging.getLogger("rowform.hub.pipeline")

LIVE_QUEUE = 150  # five seconds of 30 fps; past that even the decoder is behind and frames drop
STATS_EVERY_S = 2.0

LIVE_MODEL, RESCORE_MODEL = "full", "heavy"
# The views the hub always reads itself, with this one model both live and after the row. From the side
# MediaPipe's full model finds the rower in under half the pictures while they row, and its heavy model
# puts the body in the wrong place at the finish (rowform.rtmpose). From the front left MediaPipe leans the
# torso about 10 degrees too little at the catch, which the side view built out of both cameras would inherit.
HUB_MODELS = {"side": RTMPOSE, "front45": RTMPOSE}


def open_reader(model: str, outline: bool = False):
    """The pose reader for a model name, as a context manager whose `process` reads one picture. After
    each picture its `back` holds the back's outline (rowform.posture.back_outline) when `outline` asks
    for it and the model gives one, else None."""
    if model == RTMPOSE:
        from ..rtmpose import RTMPoseExtractor

        return RTMPoseExtractor(outline=outline)
    from ..pose import PoseExtractor

    return PoseExtractor(model, outline=outline)


def hub_clock() -> str:
    """The name of the computer whose clock stamps every frame: the hub's own. The bridge's stroke
    times are on the same clock only when it runs on this computer too."""
    return socket.gethostname().split(".")[0]


class TrackSink:
    """Builds the track of one camera in hub time: t is seconds after t0, t0 is the epoch second."""

    def __init__(self, view: str, t0_ms: float, model: str, extra: dict | None = None):
        self.view, self.t0_ms, self.model = view, t0_ms, model
        self.extra = extra or {}
        self._builder: TrackBuilder | None = None

    def __len__(self) -> int:
        return len(self._builder) if self._builder else 0

    def add(self, capture_ms: float, frame_shape: tuple, landmarks: np.ndarray | None,
            back: np.ndarray | None = None) -> None:
        if self._builder is None:
            h, w = frame_shape[:2]
            meta = {"source": "hub", "view": self.view, "clock": hub_clock(), "t0": f"{self.t0_ms / 1000:.3f}",
                    "model": self.model, **self.extra}
            self._builder = TrackBuilder(w, h, meta)
        self._builder.add((capture_ms - self.t0_ms) / 1000.0, landmarks, back)

    @staticmethod
    def _ordered(track: PoseTrack, **meta: str) -> PoseTrack:
        # Landmarks from the browser and from the hub's own model can arrive out of order when a view
        # switches between them mid-row (the hub's model may still be reading frames it queued earlier).
        order = np.argsort(track.t, kind="stable")
        order = order[np.concatenate(([True], np.diff(track.t[order]) > 0))]
        return PoseTrack(track.t[order], track.xy[order], track.vis[order], track.world[order],
                         track.width, track.height, {**track.meta, **meta}, track.back[order])

    def tail(self, seconds: float) -> PoseTrack | None:
        """The last `seconds` of the track so far, for the live join; None before the first frame."""
        if self._builder is None or len(self._builder) == 0:
            return None
        return self._ordered(self._builder.build_tail(seconds))

    def write(self, path: Path, **meta: str) -> bool:
        if self._builder is None or len(self._builder) == 0:
            return False
        track = self._ordered(self._builder.build(), **meta)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        write_csv(track, tmp)
        os.replace(tmp, path)  # a reader never sees a half-written track
        return True


# The joints a live pose names. The bridge's /strokes page refuses a pose naming any
# other, so a joint the track gains (the ears) stays out until the bridge knows it.
PREVIEW_JOINTS = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
                  "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
                  "left_heel", "right_heel", "left_foot_index", "right_foot_index")


def preview_pose(landmarks: np.ndarray | None, shape: tuple) -> dict | None:
    if landmarks is None:
        return None
    h, w = shape[:2]
    return {name: [round(float(landmarks[i, 0]) / w, 3), round(float(landmarks[i, 1]) / h, 3)]
            for name in PREVIEW_JOINTS
            for i in (JOINT_NAMES.index(name),) if np.isfinite(landmarks[i, 0]) and landmarks[i, 2] > 0.3}


def _newest_first(batch: list[tuple]) -> tuple[list[tuple], bool, bool]:
    """What the live process does with what piled up: (frames to decode, reset first, stop after).

    Frames before the last keyframe (or JPEG, which stands alone) are never needed: nothing after
    it refers to them. A reset means the page's stream started again, so what came before goes too."""
    frames, reset, stop = [], False, False
    for msg in batch:
        if msg[0] == "stop":
            stop = True
            break
        if msg[0] == "reset":
            frames, reset = [], True
        else:
            frames.append(msg)
    last_key = max((i for i, f in enumerate(frames) if f[1] in (H264_KEY, JPEG)), default=0)
    if last_key:
        frames, reset = frames[last_key:], True
    return frames, reset, stop


def _ms(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 1)


class LiveStats:
    """The live process's own timings over the last few seconds, as the hub's /api/status shows them."""

    def __init__(self) -> None:
        self.received = self.skipped = 0  # since the camera started
        self.width = self.height = None
        self._window()

    def _window(self) -> None:
        self.since = time.monotonic()
        self.model_ms, self.decode_ms, self.wait_ms, self.lag_ms = [], [], [], []
        self.runs = self.detected = 0

    def due(self) -> bool:
        return time.monotonic() - self.since >= STATS_EVERY_S

    def report(self) -> dict:
        span = max(time.monotonic() - self.since, 1e-6)
        out = {
            "model_fps": round(self.runs / span, 1),
            "model_ms": _ms(self.model_ms, 0.5), "model_ms_p95": _ms(self.model_ms, 0.95),
            "decode_ms": _ms(self.decode_ms, 0.5),
            "queue_ms": _ms(self.wait_ms, 0.5),
            "pose_lag_ms": _ms(self.lag_ms, 0.5), "pose_lag_ms_p95": _ms(self.lag_ms, 0.95),
            "detected": round(self.detected / self.runs, 2) if self.runs else None,
            "received": self.received, "skipped": self.skipped,
            "frame": f"{self.width}x{self.height}" if self.width else None,
        }
        self._window()
        return out


def page_landmarks(points: list, world: list | None, width: int, height: int) -> np.ndarray | None:
    """A page's landmarks as a track row: (J, 6) of x, y in pixels, visibility, world x, y, z.

    `points` holds MediaPipe's 33 pose landmarks as flat x, y, z, visibility (x and y are fractions of
    the frame), `world` their 33 world x, y, z in metres; the empty list means nobody was seen."""
    if not points:
        return None
    pts = np.asarray(points, dtype=float).reshape(33, 4)
    wl = np.asarray(world, dtype=float).reshape(33, 3) if world else np.full((33, 3), np.nan)
    idx = [JOINTS[name] for name in JOINT_NAMES]
    out = np.empty((len(JOINT_NAMES), 6))
    out[:, 0] = pts[idx, 0] * width
    out[:, 1] = pts[idx, 1] * height
    out[:, 2] = pts[idx, 3]
    out[:, 3:6] = wl[idx]
    return out


class PoseMeter:
    """A view's landmarks as they reach the hub: how many a second, and how long after the frame's capture."""

    def __init__(self, window_s: float = 5.0):
        self.window_s = window_s
        self._seen: deque[tuple[float, float]] = deque(maxlen=1000)  # (monotonic s, latency ms)

    def add(self, latency_ms: float, now: float | None = None) -> None:
        self._seen.append((time.monotonic() if now is None else now, latency_ms))

    def reading(self, now: float | None = None) -> dict | None:
        now = time.monotonic() if now is None else now
        recent = [lat for t, lat in self._seen if now - t <= self.window_s]
        if not recent:
            return None
        p50, p95 = np.percentile(recent, [50, 95])
        return {"per_second": round(len(recent) / self.window_s, 1), "latency_ms": round(float(p50)),
                "latency_p95_ms": round(float(p95))}


def live_worker(inq, outq, t0_ms: float, model: str) -> None:
    """The hub's live process: decode, run the pose model on the newest picture, hand its landmarks to the parent."""
    decoder = FrameDecoder()
    try:
        extractor = open_reader(model)
    except Exception as exc:  # the parent must hear why there is no live pose
        outq.put(("error", repr(exc)))
        return
    outq.put(("ready", None))
    stats = LiveStats()
    with extractor:
        stop = False
        while not stop:
            batch = [inq.get()]
            while True:
                try:
                    batch.append(inq.get_nowait())
                except queue.Empty:
                    break
            got_ms = time.time() * 1000.0
            frames, reset, stop = _newest_first(batch)
            n_frames = sum(1 for m in batch if m[0] == "frame")
            stats.received += n_frames
            if reset:
                decoder.reset()
            newest = None
            for i, (_, kind, capture_ms, queued_ms, payload) in enumerate(frames):
                last = i == len(frames) - 1
                t = time.perf_counter()
                out = decoder.decode(kind, capture_ms, payload, keep=last)
                stats.decode_ms.append((time.perf_counter() - t) * 1000.0)
                if out:
                    newest = out[-1]
                    stats.wait_ms.append(got_ms - queued_ms)
            stats.skipped += n_frames - (1 if newest else 0)
            if newest is not None:
                when, image = newest
                t = time.perf_counter()
                lm = extractor.process((when - t0_ms) / 1000.0, image)
                stats.model_ms.append((time.perf_counter() - t) * 1000.0)
                stats.runs += 1
                stats.detected += lm is not None
                stats.height, stats.width = image.shape[:2]
                stats.lag_ms.append(time.time() * 1000.0 - when)
                outq.put(("lm", when, image.shape[:2], lm, black(image)))
            if stats.due() or stop:
                outq.put(("stats", stats.report()))


class Recording:
    """One camera view, from its first frame in a PM5-connected stretch until the cameras go off. A restarted
    hub makes it again with the same view and start, and it films on into the same spool."""

    def __init__(self, view: str, started_ms: float, sessions_dir: Path, model: str | None = None,
                 on_pose: Callable[[dict | None, float, dict], object] | None = None):
        model = model or HUB_MODELS.get(view, LIVE_MODEL)
        self.view, self.started_ms, self.model, self.on_pose = view, started_ms, model, on_pose
        self.paths = Paths.for_recording(sessions_dir, view, started_ms)
        self.frames, self.last_ms, end = whole_frames(self.paths.spool)
        if self.paths.spool.exists():
            os.truncate(self.paths.spool, end)  # a frame the stop cut short would hide every frame after it
        self.dropped = 0
        self.live_error: str | None = None
        self.live_stats: dict | None = None
        self.meter = PoseMeter()
        self._sources: set[str] = set()
        self._sink = TrackSink(view, started_ms, model)
        self._framing = Framing(view)
        # What the newest landmarks say about this camera and the body: the repositioning hint, and on the
        # side view the torso's hinge (rowform.framing, rowform.posture.frame_posture).
        self.look: dict = {"hint": None}
        # How many pictures named each side the nearer: the live hinge reads the side most have named, as one
        # picture alone can name the far side (RTMPose, with no depth, in 4-19% of the Navy video's pictures).
        self._near = {"left": 0, "right": 0}
        self._shoulders: deque[float] = deque(maxlen=150)  # how wide apart they looked, over the last few seconds
        # Each scored picture's head tilt, (epoch seconds, degrees), for the row's live level (rowform.headtilt).
        self.head_frames: list[tuple[float, float]] = []
        self._need_key = True  # the hub's model starts on a keyframe, whenever it is first needed
        self._proc = None
        self._spool = SpoolWriter(self.paths)
        write_meta(self.paths, view=view, started_ms=started_ms, state="recording", live_model=model)

    def _start_live(self) -> None:
        ctx = mp.get_context("spawn")
        self._in, self._out = ctx.Queue(LIVE_QUEUE), ctx.Queue()
        self._proc = ctx.Process(target=live_worker, daemon=True, args=(self._in, self._out, self.started_ms, self.model))
        self._proc.start()

    def feed(self, frame: Frame, live: bool = True) -> None:
        """frame.capture_ms is hub time. The spool gets every frame; the hub's own model reads it only when
        `live` (the page is not reading the pose itself) and it can keep up."""
        self._spool.write(frame)
        self.frames, self.last_ms = self.frames + 1, frame.capture_ms
        if not live:
            self._need_key = True  # whatever the hub's model reads next must start a new picture group
            return
        if self._proc is None:
            self._start_live()
        if self._need_key and frame.kind == H264_DELTA:
            self.dropped += 1
            return
        try:
            if self._need_key:
                self._in.put_nowait(("reset",))
                self._need_key = False
            self._in.put_nowait(("frame", frame.kind, frame.capture_ms, time.time() * 1000.0, frame.payload))
        except queue.Full:
            # A dropped delta picture breaks the ones after it, so wait for the next keyframe.
            self.dropped += 1
            self._need_key = True

    def feed_reset(self) -> None:
        """The page restarted its encoder: the next picture starts a new stream for the decoder."""
        self._need_key = True

    def park(self) -> None:
        """The first half of trading places with the other view (rowform.tri.roles): the stream's files step
        aside, since both views' files of one row can share a name but for the view."""
        aside = Paths(self.paths.spool.with_name(self.paths.spool.name + ".swap"),
                      self.paths.meta.with_name(self.paths.meta.name + ".swap"), self.paths.track)
        self._move(aside)

    def rename(self, view: str) -> None:
        """This camera turned out to stand in the other place: everything it filmed is still one camera's, so its
        stream goes on under the other view's name. The open spool keeps writing into the renamed file. The live
        model stays, as both views are read with the same one (HUB_MODELS)."""
        self._move(Paths.for_recording(self.paths.track.parent, view, self.started_ms))
        self.view = self._sink.view = view
        self._framing = Framing(view)
        self._near, self._shoulders = {"left": 0, "right": 0}, deque(maxlen=self._shoulders.maxlen)
        self.look = {"hint": None}
        write_meta(self.paths, view=view)

    def _move(self, to: Paths) -> None:
        for old, new in ((self.paths.spool, to.spool), (self.paths.meta, to.meta)):
            if old.exists():
                os.replace(old, new)
        self.paths = to

    def add_pose(self, capture_ms: float, shape: tuple, landmarks: np.ndarray | None, source: str = "browser",
                 now_ms: float | None = None, dark: bool = False) -> None:
        """One frame's landmarks, read by the page's browser or the hub's model; capture_ms is hub time. `dark`:
        the hub's model found the picture black (rowform.framing.black); a page's browser sends no picture to tell."""
        self._sink.add(capture_ms, shape, landmarks)
        self._sources.add(source)
        tilt = frame_tilt(landmarks)
        if math.isfinite(tilt):
            self.head_frames.append((capture_ms / 1000.0, tilt))
        look = {"hint": self._framing.update((capture_ms - self.started_ms) / 1000.0, landmarks, shape, dark)}
        if self.view == "side":
            if landmarks is not None:
                self._near[near_side(landmarks)] += 1
                share = shoulder_share(landmarks)
                if np.isfinite(share):
                    self._shoulders.append(share)
            # A camera that is not square to the rower sees the hinge foreshortened: better none than a wrong one.
            look["posture"] = None if np.median(self._shoulders or [0.0]) > TURNED else \
                frame_posture(landmarks, max(self._near, key=self._near.get))
        self.look = look
        self.meter.add((time.time() * 1000.0 if now_ms is None else now_ms) - capture_ms)

    def tail(self, seconds: float) -> PoseTrack | None:
        return self._sink.tail(seconds)

    def drain(self, forward: bool = True) -> None:
        """Reads what the hub's live process has said; the hub calls it many times a second.

        Only the newest pose of what piled up goes on: an older one would be drawn and replaced at once.
        finish() runs on a worker thread and drains without forwarding: a preview
        pose has nobody left to see it, and the hub's callback belongs to its event loop."""
        if self._proc is None:
            return
        newest = None
        while True:
            try:
                msg = self._out.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "lm":
                _, when, shape, lm, dark = msg
                self.add_pose(when, shape, lm, source="hub", dark=dark)
                newest = msg
            elif msg[0] == "stats":
                self.live_stats = msg[1]
            elif msg[0] == "error":
                self.live_error = msg[1]
                log.error("%s live pose failed: %s", self.view, msg[1])
        if newest is not None and forward and self.on_pose:
            _, when, shape, lm, _ = newest
            self.on_pose(preview_pose(lm, shape), when, self.look)

    def suspend(self) -> None:
        """The hub stops mid-row: the spool ends on a whole frame and waits for the next hub. The live track
        goes with this process; the re-score reads the whole spool."""
        self._spool.close()
        if self._proc is not None:
            self._in.cancel_join_thread()
            self._proc.terminate()
        write_meta(self.paths, state="interrupted", last_frame_ms=self.last_ms, frames=self.frames)

    def finish(self, timeout: float = 120.0) -> bool:
        """Stops the hub's live process, if it ran, and writes the live track; the spool stays for the re-score."""
        self._spool.close()
        if self._proc is not None:
            try:
                self._in.put(("stop",), timeout=5)
            except queue.Full:
                self._proc.terminate()
            # Drain while waiting: a child cannot exit while its landmarks still fill the pipe to us.
            deadline = time.monotonic() + timeout
            while self._proc.is_alive() and time.monotonic() < deadline:
                self.drain(forward=False)
                self._proc.join(0.1)
            if self._proc.is_alive():
                self._proc.terminate()
            self.drain(forward=False)
        ok = self._sink.write(self.paths.track, pose_source="+".join(sorted(self._sources)))
        write_meta(self.paths, state="pending", ended_ms=time.time() * 1000, frames=self.frames,
                   dropped=self.dropped, live_track=ok)
        return ok


def rescore(meta_path: Path, sessions_dir: Path, model: str | None = None, keep: str = "none",
            quiet: Callable[[], None] | None = None) -> Path | None:
    """Re-runs the pose model over the whole spooled stream and replaces the live track with it.

    Every picture any of its steps reads waits first while the hub films (`quiet`): its pose model shares the GPU
    with the live one, where the process's nice level does not reach."""
    quiet = quiet or Quiet(sessions_dir, "the re-score")
    paths = Paths.from_meta(sessions_dir, meta_path)
    meta = read_meta(meta_path)
    model = model or HUB_MODELS.get(meta["view"], RESCORE_MODEL)
    sink = TrackSink(meta["view"], meta["started_ms"], model, {"rescored": "1"})
    # Only the side view's sessions use the back's outline, and reading it costs model time on every picture.
    with open_reader(model, outline=meta["view"] == "side") as extractor:
        for when, image in pictures(paths.film()):
            quiet()
            lm = extractor.process((when - meta["started_ms"]) / 1000.0, image)
            sink.add(when, image.shape, lm, extractor.back)
    if not sink.write(paths.track):
        raise RuntimeError(f"nothing could be decoded from {paths.spool.name}")
    if meta["view"] == "side":
        # The side view sees the whole back: each stroke's posture and the moments to ask about come from it.
        # Both read the film while it still exists, before retention may delete it, and the track as saved,
        # which the row's joined session reads after them (rowform.hub.rowjoin) and finds the same strokes in.
        track = read_csv(paths.track)
        for step in (save_side_posture, save_moments):
            try:
                step(track, paths, sessions_dir, quiet)
            except Exception:  # the track is safe on disk; one step failing must not lose the rest
                log.exception("%s after the re-score of %s failed", step.__name__, paths.spool.name)
    # A kept video re-scored with a newer model stays kept: the spool is gone and its state says so.
    state = {} if meta.get("state") == "kept" else {"state": "rescored"}
    write_meta(paths, **state, rescored_at=time.time(), rescore_model=model, rescore_frames=len(sink))
    apply_retention(sessions_dir, keep)
    return paths.track


def spool_pictures(paths: Paths, t0_ms: float, quiet: Callable[[], None] | None = None
                   ) -> Iterator[tuple[float, np.ndarray]]:
    """The film again, from its spool or its kept video, as (track seconds, BGR picture), each after `quiet`."""
    for when, image in pictures(paths.film()):
        if quiet is not None:
            quiet()
        yield (when - t0_ms) / 1000.0, image


def save_side_posture(track: PoseTrack, paths: Paths, sessions_dir: Path,
                      quiet: Callable[[], None] | None = None) -> Path | None:
    """Each stroke's posture, its neck read again by RTMPose whole-body from the film (rowform.head), kept
    beside the track for the row's joined session (rowform.join.session.read_posture). None when the row had
    no stroke the video could see, or the camera did not stand square to the rower."""
    from ..join.session import save_posture
    from ..kinematics import compute
    from ..rules import score
    from ..strokes import segment

    k = compute(track)
    if not np.isfinite(k.cm_per_px) or k.side_on_ratio > TURNED:
        return None
    strokes = segment(k.handle_cm)
    results = score(k, strokes)
    if not results:
        return None
    try:
        head.reread_necks(results, strokes, k, track, spool_pictures(paths, float(track.meta["t0"]) * 1000.0, quiet),
                          head.Reader())
    except Exception:  # the posture is still worth keeping with the track's own necks
        log.exception("RTMPose could not read the necks of %s", paths.spool.name)
    return save_posture(results, paths.track)


def save_moments(track: PoseTrack, paths: Paths, sessions_dir: Path,
                 quiet: Callable[[], None] | None = None) -> Path | None:
    """The moments a hand went to the lower back, each with its GIF from the spooled film."""
    return moments.save(paths.track, track, spool_pictures(paths, float(track.meta["t0"]) * 1000.0, quiet))


def start_rescore(meta_path: Path, sessions_dir: Path, keep: str) -> subprocess.Popen:
    """The re-score in its own low-priority process. nice reaches only its CPU work, so the hub starts it while
    nobody rows and it waits out a row that starts (rescore's `quiet`)."""
    # `nice` rather than preexec_fn: running Python code between fork and exec can deadlock in a threaded process.
    cmd = ["nice", "-n", "10", sys.executable, "-m", "rowform", "--sessions-dir", str(sessions_dir), "hub",
           "rescore", str(meta_path), "--keep", keep]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL)


def pending(sessions_dir: Path) -> list[Path]:
    """Streams still waiting for a re-score, including a row cut short by a crash or restart."""
    out = []
    for meta_path in sorted((sessions_dir / ".spool").glob("*.json")):
        if read_meta(meta_path).get("state") in (*FILMING, "pending"):
            out.append(meta_path)
    return out
