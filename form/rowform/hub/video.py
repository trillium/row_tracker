"""Turns the pictures a camera page sends back into frames the pose model reads."""

from __future__ import annotations

import numpy as np

from .protocol import H264_DELTA, H264_KEY, JPEG


class FrameDecoder:
    """Decodes one page's stream; each call may give nothing, for a picture it cannot use yet."""

    def __init__(self) -> None:
        self._ctx = None
        self._pending: dict[int, float] = {}
        self._n = 0

    def reset(self) -> None:
        self._ctx = None
        self._pending.clear()

    def decode(self, kind: int, capture_ms: float, payload: bytes, keep: bool = True) -> list[tuple[float, np.ndarray]]:
        """keep=False still decodes an H.264 picture, which the pictures after it refer to, but
        returns nothing and skips turning it into an image."""
        if kind == JPEG:
            if not keep:
                return []
            import cv2

            img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            return [(capture_ms, img)] if img is not None else []
        if kind not in (H264_KEY, H264_DELTA):
            return []
        import av

        if self._ctx is None:
            self._ctx = av.CodecContext.create("h264", "r")
            self._ctx.thread_count = 1
        self._n += 1
        # The packet carries a whole picture, so it is decoded at once; av's
        # parser would hold it back until the next picture's start code arrived.
        packet = av.Packet(payload)
        packet.pts = packet.dts = self._n
        self._pending[self._n] = capture_ms
        try:
            frames = self._ctx.decode(packet)
        except av.error.FFmpegError:
            self.reset()
            return []
        out = []
        for frame in frames:
            when = self._pending.pop(frame.pts, None)
            if when is not None and keep:
                out.append((when, frame.to_ndarray(format="bgr24")))
        return out
