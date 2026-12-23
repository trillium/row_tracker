"""The binary frame message a camera page sends, over its WebSocket or in a post (link.py).

Layout (little endian): kind u8, reserved u8, the page's stamp for the frame
f64 in the page's own clock (milliseconds since the epoch), then the encoded
picture. The stamp is the camera's own capture time when the page can read it
and the time the page received the frame otherwise (the page reports which, and
how late, as a "delay" message). The hub turns the stamp into hub time with
that page's ClockSync.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

H264_KEY, H264_DELTA, JPEG = 0, 1, 2
KINDS = (H264_KEY, H264_DELTA, JPEG)
_HEADER = struct.Struct("<BBd")
VIEWS = ("side", "front45")


class ProtocolError(ValueError):
    pass


@dataclass
class Frame:
    kind: int
    capture_ms: float
    payload: bytes


def pack(kind: int, capture_ms: float, payload: bytes) -> bytes:
    return _HEADER.pack(kind, 0, capture_ms) + payload


HEADER_BYTES = _HEADER.size


def frame_ms(header: bytes) -> float:
    """The capture time in a packed frame's first HEADER_BYTES."""
    return _HEADER.unpack_from(header)[2]


def unpack(data: bytes) -> Frame:
    if len(data) <= _HEADER.size:
        raise ProtocolError("frame shorter than its header")
    kind, _, capture_ms = _HEADER.unpack_from(data)
    if kind not in KINDS:
        raise ProtocolError(f"unknown frame kind {kind}")
    if not (1e11 < capture_ms < 1e15):
        raise ProtocolError("capture time is not milliseconds since the epoch")
    return Frame(kind, capture_ms, bytes(data[_HEADER.size:]))
