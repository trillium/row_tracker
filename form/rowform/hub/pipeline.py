"""One camera's pose pipeline: live with the full model, then re-scored with the heavy one.

Live, each camera has its own process (MediaPipe holds a core while it works,
and a crash there must not stop the other camera or the clock). The parent
spools every frame it receives, even those the live process was too busy for,
so the re-score after the row sees the whole film.

The live process always runs the model on the newest picture it has: when the
model falls behind, it decodes the pictures that piled up (each H.264 picture
needs the one before) and skips the model on all but the last, so the pose a
page draws is never more than one model run old. The live track then has gaps,
which the re-score fills.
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
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..track import JOINT_NAMES, TrackBuilder, write_csv
from .protocol import H264_DELTA, H264_KEY, JPEG, Frame
from .spool import Paths, SpoolWriter, apply_retention, read_meta, read_spool, write_meta
from .video import FrameDecoder

log = logging.getLogger("rowform.hub.pipeline")

LIVE_QUEUE = 150  # five seconds of 30 fps; past that even the decoder is behind and frames drop
STATS_EVERY_S = 2.0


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

    def add(self, capture_ms: float, frame_shape: tuple, landmarks: np.ndarray | None) -> None:
        if self._builder is None:
            h, w = frame_shape[:2]
            meta = {"source": "hub", "view": self.view, "clock": hub_clock(), "t0": f"{self.t0_ms / 1000:.3f}",
                    "model": self.model, **self.extra}
            self._builder = TrackBuilder(w, h, meta)
        self._builder.add((capture_ms - self.t0_ms) / 1000.0, landmarks)

    def write(self, path: Path) -> bool:
        if self._builder is None or len(self._builder) == 0:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        write_csv(self._builder.build(), tmp)
        os.replace(tmp, path)  # a reader never sees a half-written track
        return True


def preview_pose(landmarks: np.ndarray | None, shape: tuple) -> dict | None:
    if landmarks is None:
        return None
    h, w = shape[:2]
    return {name: [round(float(landmarks[i, 0]) / w, 3), round(float(landmarks[i, 1]) / h, 3)]
            for i, name in enumerate(JOINT_NAMES) if np.isfinite(landmarks[i, 0]) and landmarks[i, 2] > 0.3}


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


def live_worker(inq, outq, view: str, t0_ms: float, track_path: str, model: str) -> None:
    """The live process: decode, run the pose model on the newest picture, keep the track, write it when told to stop."""
    from ..pose import PoseExtractor

    decoder, sink = FrameDecoder(), TrackSink(view, t0_ms, model)
    try:
        extractor = PoseExtractor(model)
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
                sink.add(when, image.shape, lm)
                stats.runs += 1
                stats.detected += lm is not None
                stats.height, stats.width = image.shape[:2]
                stats.lag_ms.append(time.time() * 1000.0 - when)
                outq.put(("pose", when, preview_pose(lm, image.shape)))
            if stats.due() or stop:
                outq.put(("stats", stats.report()))
    wrote = sink.write(Path(track_path))
    outq.put(("done", len(sink) if wrote else 0))


class Recording:
    """One camera view, from its first frame in a PM5-connected stretch until the cameras go off."""

    def __init__(self, view: str, started_ms: float, sessions_dir: Path, model: str = "full",
                 on_pose: Callable[[dict | None, float], object] | None = None):
        self.view, self.started_ms, self.model, self.on_pose = view, started_ms, model, on_pose
        self.paths = Paths.for_recording(sessions_dir, view, started_ms)
        self.frames = 0
        self.dropped = 0
        self.live_error: str | None = None
        self.live_stats: dict | None = None
        self._need_key = False
        self._spool = SpoolWriter(self.paths)
        write_meta(self.paths, view=view, started_ms=started_ms, state="recording", live_model=model)
        ctx = mp.get_context("spawn")
        self._in, self._out = ctx.Queue(LIVE_QUEUE), ctx.Queue()
        self._proc = ctx.Process(target=live_worker, daemon=True,
                                 args=(self._in, self._out, view, started_ms, str(self.paths.track), model))
        self._proc.start()

    def feed(self, frame: Frame) -> None:
        """frame.capture_ms is hub time. The spool gets it whatever the live model can keep up with."""
        self._spool.write(frame)
        self.frames += 1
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

    def drain(self, forward: bool = True) -> None:
        """Reads what the live process has said; the hub calls it many times a second.

        Only the newest pose of what piled up goes on: an older one would be drawn and replaced at once.
        finish() runs on a worker thread and drains without forwarding: a preview
        pose has nobody left to see it, and the hub's callback belongs to its event loop."""
        newest = None
        while True:
            try:
                msg = self._out.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "pose":
                newest = msg
            elif msg[0] == "stats":
                self.live_stats = msg[1]
            elif msg[0] == "error":
                self.live_error = msg[1]
                log.error("%s live pose failed: %s", self.view, msg[1])
        if newest is not None and forward and self.on_pose:
            _, when, pose = newest
            self.on_pose(pose, when)

    def finish(self, timeout: float = 120.0) -> bool:
        """Stops the live process and writes the live track; the spool stays for the re-score."""
        self._spool.close()
        try:
            self._in.put(("stop",), timeout=5)
        except queue.Full:
            self._proc.terminate()
        self._proc.join(timeout)
        if self._proc.is_alive():
            self._proc.terminate()
        self.drain(forward=False)
        ok = self.paths.track.exists()
        write_meta(self.paths, state="pending", ended_ms=time.time() * 1000, frames=self.frames,
                   dropped=self.dropped, live_track=ok)
        return ok


def rescore(meta_path: Path, sessions_dir: Path, model: str = "heavy", keep: str = "none") -> Path | None:
    """Re-runs the pose model over the whole spooled stream and replaces the live track with it."""
    from ..pose import PoseExtractor

    paths = Paths.from_meta(sessions_dir, meta_path)
    meta = read_meta(meta_path)
    sink = TrackSink(meta["view"], meta["started_ms"], model, {"rescored": "1"})
    decoder = FrameDecoder()
    with PoseExtractor(model) as extractor:
        for frame in read_spool(paths.spool):
            for when, image in decoder.decode(frame.kind, frame.capture_ms, frame.payload):
                sink.add(when, image.shape, extractor.process((when - meta["started_ms"]) / 1000.0, image))
    if not sink.write(paths.track):
        raise RuntimeError(f"nothing could be decoded from {paths.spool.name}")
    write_meta(paths, state="rescored", rescored_at=time.time(), rescore_model=model, rescore_frames=len(sink))
    apply_retention(sessions_dir, keep)
    return paths.track


def start_rescore(meta_path: Path, sessions_dir: Path, keep: str) -> subprocess.Popen:
    """The re-score in its own low-priority process, so a long one never slows the live cameras."""
    # `nice` rather than preexec_fn: running Python code between fork and exec can deadlock in a threaded process.
    cmd = ["nice", "-n", "10", sys.executable, "-m", "rowform", "--sessions-dir", str(sessions_dir), "hub",
           "rescore", str(meta_path), "--keep", keep]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL)


def pending(sessions_dir: Path) -> list[Path]:
    """Streams still waiting for a re-score, including a row cut short by a crash or restart."""
    out = []
    for meta_path in sorted((sessions_dir / ".spool").glob("*.json")):
        if read_meta(meta_path).get("state") in ("recording", "pending"):
            out.append(meta_path)
    return out
