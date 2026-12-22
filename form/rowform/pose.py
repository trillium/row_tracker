"""MediaPipe pose extraction from a recorded video or a live camera.

Only this module imports MediaPipe (OpenCV is also used to draw and show
frames), so scoring and its tests run from a saved pose track without either.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .posture import back_outline
from .track import JOINTS, JOINT_NAMES

# Google's published pose landmarker models. "full" keeps a live camera near
# real time on a laptop CPU; "heavy" is slower and steadier for recordings.
MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}


def model_path(variant: str) -> Path:
    """Path to the cached model, downloading it on first use."""
    if variant not in MODEL_URLS:
        raise ValueError(f"unknown model {variant!r} (choose {', '.join(MODEL_URLS)})")
    cache = Path(os.environ.get("ROWFORM_MODEL_DIR", Path.home() / ".cache" / "rowform"))
    path = cache / f"pose_landmarker_{variant}.task"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print(f"Downloading the MediaPipe {variant} pose model to {path} ...", flush=True)
        urllib.request.urlretrieve(MODEL_URLS[variant], tmp)
        tmp.rename(path)
    return path


@dataclass
class Crop:
    x: int
    y: int
    w: int
    h: int

    @classmethod
    def parse(cls, text: str) -> "Crop":
        parts = [int(p) for p in text.split(",")]
        if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
            raise ValueError("crop must be x,y,width,height in pixels")
        return cls(*parts)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y : self.y + self.h, self.x : self.x + self.w]


def video_frames(
    path: str | Path, start: float = 0.0, end: float | None = None, crop: Crop | None = None
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds since start, BGR frame) from a recorded video."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            # Some containers report 0 for every frame; fall back to the frame count.
            t = (pos if pos > 0 else start + index / fps) - start
            if end is not None and t + start > end:
                break
            index += 1
            yield t, (crop.apply(frame) if crop else frame)
    finally:
        cap.release()


def camera_source(text: str) -> int | str:
    """A camera number (0, 1, ...) or a stream address such as a phone camera app's."""
    return int(text) if text.isdigit() else text


def camera_frames(
    source: int | str = 0, crop: Crop | None = None, seconds: float | None = None
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds since start, BGR frame) from a live camera or stream until stopped."""
    import cv2

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        hint = (" On macOS, allow camera access for your terminal app in System Settings >"
                " Privacy & Security > Camera." if isinstance(source, int) else "")
        raise RuntimeError(f"cannot open camera {source}.{hint}")
    t0 = time.monotonic()
    pos0 = None
    last = -1.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # A stream stamps each frame; use that when it has one, so a frame
            # that waited in the buffer while the model was busy keeps its own
            # time. A camera that gives no stamp is timed on arrival.
            pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if pos > 0 and pos0 is None:
                pos0 = pos
            t = pos - pos0 if pos0 is not None and pos > 0 else time.monotonic() - t0
            t = max(t, last + 1e-3)
            last = t
            if seconds is not None and t > seconds:
                break
            yield t, (crop.apply(frame) if crop else frame)
    finally:
        cap.release()


@contextlib.contextmanager
def _quiet_native_stderr() -> Iterator[None]:
    """Hides the native log lines MediaPipe writes while loading its model.

    They are printed by C++ straight to file descriptor 2, so Python's
    sys.stderr cannot filter them. The lines are replayed if loading fails.
    """
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as sink:
        os.dup2(sink.fileno(), 2)
        try:
            yield
        except BaseException:
            os.dup2(saved, 2)
            sink.seek(0)
            sys.stderr.write(sink.read().decode(errors="replace"))
            raise
        finally:
            os.dup2(saved, 2)
            os.close(saved)


class PoseExtractor:
    """Runs the MediaPipe pose landmarker frame by frame (VIDEO mode).

    With `outline` the model also gives its body mask, which is read for the
    back's outline (rowform.posture.back_outline): `back` holds the outline of
    the frame `process` last read, None without one, and `mask` that frame's
    mask, which MediaPipe reuses, so it holds only until the next `process`.
    The mask costs model time, so the live views leave it off and the
    recordings' reads turn it on."""

    def __init__(self, variant: str = "full", outline: bool = False):
        path = model_path(variant)
        self._outline = outline
        self.back: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        with _quiet_native_stderr():
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision

            options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                output_segmentation_masks=outline,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ms = -1
        self._first = True

    def close(self) -> None:
        with _quiet_native_stderr():
            self._landmarker.close()

    def __enter__(self) -> "PoseExtractor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def process(self, t: float, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Landmarks for one frame as a (J, 6) array, or None when nobody is seen."""
        import cv2
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        # VIDEO mode requires strictly increasing timestamps.
        ms = max(int(round(t * 1000)), self._last_ms + 1)
        self._last_ms = ms
        if self._first:
            # The first frame logs one more native warning, then nothing.
            with _quiet_native_stderr():
                result = self._landmarker.detect_for_video(image, ms)
            self._first = False
        else:
            result = self._landmarker.detect_for_video(image, ms)
        self.back = self.mask = None
        if not result.pose_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        lms = result.pose_landmarks[0]
        world = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
        out = np.full((len(JOINT_NAMES), 6), np.nan)
        for j, name in enumerate(JOINT_NAMES):
            lm = lms[JOINTS[name]]
            vis = lm.visibility if lm.visibility is not None else 1.0
            out[j, 0:3] = (lm.x * w, lm.y * h, vis)
            if world is not None:
                wl = world[JOINTS[name]]
                out[j, 3:6] = (wl.x, wl.y, wl.z)
        if self._outline and result.segmentation_masks:
            self.mask = result.segmentation_masks[0].numpy_view()
            self.back = back_outline(self.mask, out)
        return out
