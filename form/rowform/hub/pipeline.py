"""One camera's pose pipeline: live with the full model, then re-scored with the heavy one.

Live, each camera has its own process (MediaPipe holds a core while it works,
and a crash there must not stop the other camera or the clock). The parent
spools every frame it receives, even those the live process was too busy for,
so the re-score after the row sees the whole film.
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
from .protocol import H264_DELTA, Frame
from .spool import Paths, SpoolWriter, apply_retention, read_meta, read_spool, write_meta
from .video import FrameDecoder

log = logging.getLogger("rowform.hub.pipeline")

LIVE_QUEUE = 150  # five seconds of 30 fps; past that the live model is behind and drops
POSE_EVERY = 3  # one preview pose message per this many frames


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


def live_worker(inq, outq, view: str, t0_ms: float, track_path: str, model: str) -> None:
    """The live process: decode, run the pose model, keep the track, write it when told to stop."""
    from ..pose import PoseExtractor

    decoder, sink, n = FrameDecoder(), TrackSink(view, t0_ms, model), 0
    try:
        extractor = PoseExtractor(model)
    except Exception as exc:  # the parent must hear why there is no live pose
        outq.put(("error", repr(exc)))
        return
    outq.put(("ready", None))
    with extractor:
        while True:
            msg = inq.get()
            if msg[0] == "stop":
                break
            if msg[0] == "reset":
                decoder.reset()
                continue
            _, kind, capture_ms, payload = msg
            for when, image in decoder.decode(kind, capture_ms, payload):
                lm = extractor.process((when - t0_ms) / 1000.0, image)
                sink.add(when, image.shape, lm)
                n += 1
                if n % POSE_EVERY == 0:
                    outq.put(("pose", when, preview_pose(lm, image.shape)))
    wrote = sink.write(Path(track_path))
    outq.put(("done", len(sink) if wrote else 0))


class Recording:
    """One camera view, from its first frame in a PM5-connected stretch until the cameras go off."""

    def __init__(self, view: str, started_ms: float, sessions_dir: Path, model: str = "full",
                 on_pose: Callable[[dict | None], object] | None = None):
        self.view, self.started_ms, self.model, self.on_pose = view, started_ms, model, on_pose
        self.paths = Paths.for_recording(sessions_dir, view, started_ms)
        self.frames = 0
        self.dropped = 0
        self.live_error: str | None = None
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
            self._in.put_nowait(("frame", frame.kind, frame.capture_ms, frame.payload))
        except queue.Full:
            # A dropped delta picture breaks the ones after it, so wait for the next keyframe.
            self.dropped += 1
            self._need_key = True

    def feed_reset(self) -> None:
        """The page restarted its encoder: the next picture starts a new stream for the decoder."""
        self._need_key = True

    def drain(self, forward: bool = True) -> None:
        """Reads what the live process has said; the hub calls it a few times a second.

        finish() runs on a worker thread and drains without forwarding: a preview
        pose has nobody left to see it, and the hub's callback belongs to its event loop."""
        while True:
            try:
                msg = self._out.get_nowait()
            except queue.Empty:
                return
            if msg[0] == "pose":
                if forward and self.on_pose:
                    self.on_pose(msg[2])
            elif msg[0] == "error":
                self.live_error = msg[1]
                log.error("%s live pose failed: %s", self.view, msg[1])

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
