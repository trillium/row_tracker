"""The two person models, each downloaded to the model cache at first use and checked against a pinned hash.

Robust Video Matting's weights are GPL-3.0 (github.com/PeterL1n/RobustVideoMatting), so they are never kept in
this repository. MediaPipe's selfie segmenter only masks the rower out of the room average.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

MATTING_URL = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx"
MATTING_SHA256 = "25db300fcb6ee27f941a1b52c97856e8d1f13c7f35817f81a612f89af0e8a85c"
SELFIE_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/"
              "float16/1/selfie_segmenter_landscape.tflite")
SELFIE_SHA256 = "490e9ea734313e0de10fa0cd9e3c6133e36ea4db2b7a49bde9ef019f72796b8e"


def cached(url: str, sha256: str, fetch: Callable[[str, Path], object] = urllib.request.urlretrieve) -> Path:
    """The model file at `url` in the cache (ROWFORM_MODEL_DIR), downloaded whole and checked the first time."""
    cache = Path(os.environ.get("ROWFORM_MODEL_DIR", Path.home() / ".cache" / "rowform"))
    path = cache / url.rsplit("/", 1)[1]
    if path.exists():
        return path
    cache.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    print(f"Downloading {path.name} to {path} ...", flush=True)
    try:
        fetch(url, part)
        digest = hashlib.sha256()
        with open(part, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError(f"{path.name} does not match its pinned sha256")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path


class Matting:
    """Robust Video Matting's person alpha. It remembers the pictures before, so give it every picture in order."""

    def __init__(self, ratio: float = 0.5):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(cached(MATTING_URL, MATTING_SHA256)), options,
                                             providers=["CPUExecutionProvider"])
        self._state = [np.zeros([1, 1, 1, 1], np.float32)] * 4
        self._ratio = np.array([ratio], np.float32)

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        x = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        feed = {"src": x, "downsample_ratio": self._ratio}
        feed.update({f"r{i + 1}i": s for i, s in enumerate(self._state)})
        _, alpha, *self._state = self._session.run(None, feed)
        return np.clip(alpha[0, 0], 0, 1)


class Selfie:
    """MediaPipe's selfie segmenter: a quick person mask for one picture."""

    def __init__(self):
        from mediapipe.tasks.python import BaseOptions, vision

        self._segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(cached(SELFIE_URL, SELFIE_SHA256))),
            output_confidence_masks=True, output_category_mask=False))

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        mask = self._segmenter.segment(image).confidence_masks[0].numpy_view()
        return np.squeeze(mask).copy()
