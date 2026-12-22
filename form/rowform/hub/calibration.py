"""One calibration run: the captain holds the board for about 30 s while both cameras film it.

The hub turns the cameras on for the run, decodes each page's pictures in memory (nothing is spooled,
no video is kept: a picture lives only as long as it takes to look for the board in it), finds the
ChArUco corners, and when the time is up solves the rig (`rowform.tri.calibrate`) and writes it beside
the sessions. It also keeps, per camera, a reference of the room (`rowform.tri.viewcheck`) so a later
row can tell whether a laptop has moved.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path

from ..tri import viewcheck
from ..tri.calibrate import (
    MIN_PAIRS, RIG_FILE, VIEWS, CalibrationError, Detection, calibrate, detect, mark_still, pair_detections,
)
from .protocol import Frame
from .video import FrameDecoder

log = logging.getLogger("rowform.hub.calibration")

DURATION_S = 30.0
DETECT_EVERY_MS = 100.0  # at most ten searches a second per camera: the board is held nearly still, and a search takes ~20 ms
QUEUE = 120  # four seconds of one camera's frames; past that the decoder is behind and frames are dropped
REFERENCE_AFTER_FRAMES = 5  # the room picture is taken once the page's camera has settled its exposure


class _ViewWorker(threading.Thread):
    """Decodes and searches one camera's frames. H.264 pictures refer to the one before, so every frame is
    decoded; only the search is thinned."""

    def __init__(self, view: str):
        super().__init__(daemon=True, name=f"calibrate-{view}")
        self.view = view
        self.inbox: queue.Queue = queue.Queue(maxsize=QUEUE)
        self.decoder = FrameDecoder()
        self.detections: list[Detection] = []
        self.frames = 0
        self.dropped = 0
        self.size: tuple[int, int] | None = None
        self.reference: viewcheck.Reference | None = None
        self.last_seen_ms: float | None = None
        self._last_search = -1e18
        self._lock = threading.Lock()

    def feed(self, frame: Frame) -> None:
        try:
            self.inbox.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def run(self) -> None:
        while True:
            frame = self.inbox.get()
            if frame is None:
                return
            for ms, img in self.decoder.decode(frame.kind, frame.capture_ms, frame.payload):
                self.frames += 1
                self.size = (img.shape[1], img.shape[0])
                if self.reference is None and self.frames > REFERENCE_AFTER_FRAMES:
                    self.reference = viewcheck.reference_from(img)
                if ms - self._last_search < DETECT_EVERY_MS:
                    continue
                self._last_search = ms
                found = detect(img, ms)
                if found is None:
                    continue
                with self._lock:
                    mark_still(self.detections[-1] if self.detections else None, found)
                    self.detections.append(found)
                    self.last_seen_ms = ms

    def snapshot(self) -> list[Detection]:
        with self._lock:
            return list(self.detections)

    def stop(self) -> None:
        self.inbox.put(None)


class CalibrationRun:
    def __init__(self, sessions_dir: Path, duration_s: float = DURATION_S,
                 clock: Callable[[], float] = time.monotonic):
        self.sessions_dir, self.duration_s, self._clock = Path(sessions_dir), duration_s, clock
        self.started = clock()
        self.workers = {v: _ViewWorker(v) for v in VIEWS}
        for w in self.workers.values():
            w.start()
        self.state = "running"
        self.message = ""
        self.pairs = 0

    def feed(self, view: str, frame: Frame) -> None:
        if self.state == "running":
            self.workers[view].feed(frame)

    @property
    def seconds_left(self) -> float:
        return max(0.0, self.duration_s - (self._clock() - self.started))

    @property
    def due(self) -> bool:
        return self.state == "running" and self.seconds_left <= 0.0

    def status(self) -> dict:
        """What the pages show the captain while the board is up: what each camera sees now, and how many
        moments both saw it held still (`MIN_PAIRS` are needed)."""
        dets = {v: w.snapshot() for v, w in self.workers.items()}
        if self.state == "running":
            self.pairs = len(pair_detections(dets["side"], dets["front45"]))
        now_ms = time.time() * 1000.0
        return {
            "type": "calibration", "state": self.state, "message": self.message,
            "seconds_left": round(self.seconds_left, 1), "duration_s": self.duration_s,
            "need_pairs": MIN_PAIRS, "shared": self.pairs,
            "views": {v: {"frames": w.frames, "boards": len(dets[v]),
                          "seeing": w.last_seen_ms is not None and now_ms - w.last_seen_ms < 1500}
                      for v, w in self.workers.items()},
        }

    def finish(self) -> dict:
        """Solves the rig from what both cameras saw and writes it, with the room references. Blocking: the hub
        runs it off the event loop."""
        for w in self.workers.values():
            w.stop()
        for w in self.workers.values():
            w.join(timeout=10)
        dets = {v: w.snapshot() for v, w in self.workers.items()}
        self.pairs = len(pair_detections(dets["side"], dets["front45"]))
        try:
            if any(w.size is None for w in self.workers.values()):
                raise CalibrationError("A camera sent no pictures. Open its page and allow its camera.")
            rig = calibrate(dets, {v: w.size for v, w in self.workers.items()})
        except CalibrationError as exc:
            self.state, self.message = "failed", str(exc)
            log.warning("calibration failed: %s", exc)
            return self.status()
        rig.save(self.sessions_dir / RIG_FILE)
        refs = {v: w.reference for v, w in self.workers.items() if w.reference is not None}
        ref_path = self.sessions_dir / viewcheck.REFERENCE_FILE
        if len(refs) == len(VIEWS):
            viewcheck.save_references(ref_path, refs)
        elif ref_path.exists():  # the old room pictures belong to the old rig
            ref_path.unlink()
        self.state = "done"
        self.message = (f"Calibrated: the cameras are {rig.baseline_m:.2f} m apart; the board fits to "
                        f"{max(rig.rms_px.values()):.2f} px." +
                        ("" if len(refs) == len(VIEWS) else
                         " The room could not be learned, so a moved camera will not be noticed."))
        log.info("rig saved: %s", self.message)
        return self.status()

    def abort(self, why: str = "Stopped.") -> None:
        for w in self.workers.values():
            w.stop()
        self.state, self.message = "failed", why
