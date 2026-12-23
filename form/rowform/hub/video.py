"""Turns the pictures a camera page sends back into frames the pose model reads."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .protocol import H264_DELTA, H264_KEY, JPEG
from .spool import read_spool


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


def pictures(path: Path) -> Iterator[tuple[float, np.ndarray]]:
    """(hub ms, BGR picture) of a stream's film, from its spool or from the kept video (`<name>.mp4` with
    `<name>.timestamps.txt` beside it). A kept video's own clock can run behind the stamps, so each picture's
    time is the stamps file's, never the MP4's."""
    path = Path(path)
    if path.suffix != ".mp4":
        decoder = FrameDecoder()
        for frame in read_spool(path):
            yield from decoder.decode(frame.kind, frame.capture_ms, frame.payload)
        return
    import av

    stamps = [float(x) for x in path.with_suffix(".timestamps.txt").read_text().split()]
    n = 0
    with av.open(str(path)) as video:
        video.streams.video[0].thread_type = "AUTO"
        for frame in video.decode(video=0):
            if n >= len(stamps):
                raise ValueError(f"{path.name} holds more pictures than its {len(stamps)} stamps")
            yield stamps[n], frame.to_ndarray(format="bgr24")
            n += 1
    if n != len(stamps):
        raise ValueError(f"{path.name} holds {n} pictures, its stamps file {len(stamps)}")
