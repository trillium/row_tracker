"""A camera page's link to the hub over plain requests, for when its browser has no WebSocket to give. Chrome limits
those open across all its tabs (at a number it varies, from about 255 up) and leaves a new one waiting, without an
error, until others close, which can take minutes.

The page posts what it has to say, one request at a time, and each answer carries what the hub has to say. A body
is the page's messages end to end: binary u8 (1 for a frame, 0 for text), length u32 (little endian), the bytes.
"""

from __future__ import annotations

import json
import struct
import time

from .protocol import ProtocolError

_HEAD = struct.Struct("<BI")
SILENT_S = 10.0  # a page that posts nothing for this long is gone; it posts at least twice a second
MAX_POST_BYTES = 8 * 1024 * 1024  # the page stops filling a post at half of this


def messages(body: bytes) -> list[tuple[bool, bytes]]:
    out, at = [], 0
    while at < len(body):
        if at + _HEAD.size > len(body):
            raise ProtocolError("a post ends inside a message's head")
        binary, n = _HEAD.unpack_from(body, at)
        at += _HEAD.size
        if at + n > len(body):
            raise ProtocolError("a post ends inside a message")
        out.append((bool(binary), body[at:at + n]))
        at += n
    return out


class PostLink:
    """Stands where a page's WebSocketResponse stands: the hub sends to it and closes it the same way."""

    def __init__(self):
        self.client = None
        self.heard = time.monotonic()
        self.closed: str | None = None  # why, once the hub has closed it
        self._out: list[str] = []

    async def send_json(self, message: dict) -> None:
        if self.closed is not None:
            raise ConnectionResetError("the link is closed")
        self._out.append(json.dumps(message))

    async def close(self, *, code: int = 1000, message: bytes = b"") -> None:
        self.closed = message.decode()

    def answer(self) -> dict:
        out, self._out = self._out, []
        return {"messages": out, "closed": self.closed}

    def silent(self) -> bool:
        return time.monotonic() - self.heard > SILENT_S
