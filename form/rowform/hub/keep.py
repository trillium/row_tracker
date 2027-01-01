"""Keeping a row's video: each finished stream re-encoded small, checked, and only then its spool deleted.

`--keep compressed` is the hub's answer to a recording that is 18 MB a minute a camera as the browser's encoder
sends it. After a row's re-score and join the hub starts one `row form hub keep` process per view
(start_keep): it waits while any stream reads `recording`, decodes the spool on the hardware decoder, encodes
HEVC at constant quality 55 on the hardware encoder into `video/<name>.mp4` and writes each picture's exact hub
stamp beside it in `video/<name>.timestamps.txt`. It then decodes the copy back: the picture count, every stamp
and the pace must be the spool's. Only a copy that passes is renamed into place; its meta (state `kept`, bytes,
settings) moves beside it and the spool goes. Anything else leaves the spool and the stream's meta as they were,
with `keep_error` in the meta, and the next hub start tries again.

Three sharp edges: PyAV applies the encoder's constant quality only through the QSCALE flag with `global_quality`
as a percentage; the ffmpeg command line's `q:v` is silently unused. A stream's stamps can step back, which
an MP4's times cannot, so (as in rowform.hub.export) the MP4's own clock can run behind the stamps and the
stamps file, not the MP4, gives each picture's moment. And the keyframe interval is a ceiling, not a schedule:
while another program on the Mac encodes video, VideoToolbox adds keyframes at pictures of its own choosing, as
Apple's header allows, and counts the interval again from each. They cost their bytes and no picture. The
encoder's `realtime` option kept them away when measured, but encodes five times slower and promises nothing.

The free-space floor (enforce_floor) deletes only kept videos, oldest row first.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from .export import CODECS, MIN_STEP, TICKS_PER_MS, TIME_BASE, _playable, _starts, video_dir
from .protocol import Frame
from .spool import Paths, read_meta, read_spool, write_meta

log = logging.getLogger("rowform.hub.keep")

QUALITY = 55  # 0-100, higher is larger and closer to the camera's own picture
KEYFRAME_EVERY_S = 10  # at most: the encoder may add more (above)
FLOOR_BYTES = 50 * 10**9  # free space on the sessions disk below which the oldest kept videos go
SETTINGS = {"codec": "hevc_videotoolbox", "tag": "hvc1", "quality": QUALITY, "keyframe_every_s": KEYFRAME_EVERY_S,
            "decoder": "videotoolbox"}
CHECK_EVERY = 100  # pictures between a look at whether a row has started
LUMA_EVERY = 50  # pictures whose brightness the copy is compared on, to catch a black or garbled encode
LUMA_TOLERANCE = 12  # of 255: the lossy copy's mean luma against the source's
STEP_TOLERANCE = 1  # ticks: the muxed clock's rounding
LOOK_EVERY_S = 1.0  # how often a Quiet reads the cameras' state


class KeepError(RuntimeError):
    """The copy is not a faithful copy: the spool stays."""


@dataclass
class Kept:
    video: Path
    timestamps: Path
    meta: Path
    frames: int
    bytes: int
    left_out: int
    seconds: float


def recording(sessions_dir: Path) -> bool:
    """Some stream's meta reads `recording`: the cameras are filming."""
    for meta_path in (Path(sessions_dir) / ".spool").glob("*.json"):
        try:
            if read_meta(meta_path).get("state") == "recording":
                return True
        except (OSError, ValueError):
            continue
    return False


def wait_for_quiet(sessions_dir: Path, poll_s: float = 5.0, sleep: Callable[[float], None] = time.sleep) -> None:
    told = False
    while recording(sessions_dir):
        if not told:
            log.info("a row is being filmed: the video copy waits for it to end")
            told = True
        sleep(poll_s)


class Quiet:
    """Waits while the hub films. Each call is cheap; it looks at the cameras once in LOOK_EVERY_S. `who` names
    the job that waits in its log line."""

    def __init__(self, sessions_dir: Path, who: str = "the job", sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self._dir, self._who, self._sleep, self._clock = Path(sessions_dir), who, sleep, clock
        self._looked = -math.inf
        self.waited_s = 0.0

    def __call__(self) -> None:
        if self._clock() - self._looked < LOOK_EVERY_S:
            return
        told = False
        while recording(self._dir):
            if not told:
                log.info("a row is being filmed: %s waits for it to end", self._who)
                told = True
            self._sleep(LOOK_EVERY_S)
            self.waited_s += LOOK_EVERY_S
        self._looked = self._clock()


def _context(codec: str, hardware: bool) -> av.CodecContext:
    if hardware:
        from av.codec.hwaccel import HWAccel

        ctx = av.CodecContext.create(codec, "r", hwaccel=HWAccel("videotoolbox"))
    else:
        ctx = av.CodecContext.create(codec, "r")
    return ctx


def _pictures(spool: Path, codec: str, shown: set[int], hardware: bool) -> Iterator[tuple[float, av.VideoFrame]]:
    """(stamp ms, decoded picture) for each picture in `shown`, in order. The count is checked by the caller."""
    if codec == "mjpeg":
        import cv2

        for n, frame in enumerate(read_spool(spool)):
            if n in shown:
                img = cv2.imdecode(np.frombuffer(frame.payload, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    yield frame.capture_ms, av.VideoFrame.from_ndarray(img, format="bgr24")
        return
    ctx = _context("h264", hardware)
    pending: dict[int, float] = {}
    count = 0
    for n, frame in enumerate(read_spool(spool)):
        if n not in shown:
            continue
        count += 1
        packet = av.Packet(frame.payload)
        packet.pts = packet.dts = count
        pending[count] = frame.capture_ms
        for out in ctx.decode(packet):
            yield pending.pop(out.pts), out
    for out in ctx.decode(None):
        yield pending.pop(out.pts), out


def _expected(spool: Path, codec: str, shown: set[int], pause: Callable[[], None]) -> tuple[list[float], int]:
    """(the stamps of the pictures to copy, how many pictures of the spool are left out)."""
    stamps, total = [], 0
    for n, f in enumerate(read_spool(spool)):
        if n % CHECK_EVERY == 0:
            pause()
        total += 1
        if n in shown and CODECS.get(f.kind) == codec:
            stamps.append(f.capture_ms)
    return stamps, total - len(stamps)


def _ticks(stamps: list[float]) -> list[int]:
    """Each picture's MP4 time: its stamp, but never at or before the one before it (as rowform.hub.export)."""
    out, last = [], 0
    for i, ms in enumerate(stamps):
        last = 0 if i == 0 else last + max(round((ms - stamps[i - 1]) * TICKS_PER_MS), MIN_STEP)
        out.append(last)
    return out


def _luma(frame: av.VideoFrame) -> float:
    return float(frame.to_ndarray(format="gray").mean())


def _first(spool: Path) -> Frame:
    for frame in read_spool(spool):
        if _starts(frame):
            return frame
    raise ValueError(f"{spool.name} holds no picture a player could start from")


def _encoder(out: av.container.OutputContainer, width: int, height: int, fps: float):
    stream = out.add_stream("hevc_videotoolbox", rate=round(fps) or 30)
    ctx = stream.codec_context
    ctx.width, ctx.height, ctx.pix_fmt = width, height, "nv12"
    ctx.time_base = stream.time_base = TIME_BASE
    ctx.gop_size = max(round(fps * KEYFRAME_EVERY_S), 1)
    ctx.max_b_frames = 0  # one picture out per picture in, so a picture's time is its own
    ctx.flags = ctx.flags | av.codec.context.Flags.qscale
    ctx.global_quality = QUALITY
    ctx.options = {"allow_sw": "0"}  # a software HEVC encode would take the live pose model's cores
    ctx.codec_tag = "hvc1"  # what QuickTime and Safari need to open it
    return stream


def _encode(spool: Path, video_part: Path, stamps_part: Path, expected: list[float], shown: set[int],
            codec: str, hardware: bool, pause: Callable[[], None]) -> tuple[int, list[float]]:
    """Writes the copy; returns (pictures, a brightness reading at every LUMA_EVERY-th)."""
    ticks = _ticks(expected)
    seconds = ticks[-1] / (TICKS_PER_MS * 1000.0) if ticks else 0.0
    fps = (len(expected) - 1) / seconds if seconds > 0 else 30.0
    lumas: list[float] = []
    stream = out = None
    n = 0
    try:
        for ms, picture in _pictures(spool, codec, shown, hardware):
            if n >= len(expected) or ms != expected[n]:
                raise KeepError(f"picture {n} of {spool.name} came back stamped {ms}, the spool says "
                                f"{expected[n] if n < len(expected) else 'nothing more'}")
            if out is None:
                out = av.open(str(video_part), "w", format="mp4")
                stream = _encoder(out, picture.width, picture.height, fps)
            elif (picture.width, picture.height) != (stream.codec_context.width, stream.codec_context.height):
                raise KeepError(f"{spool.name} changes size at picture {n}")
            if n % LUMA_EVERY == 0:
                lumas.append(_luma(picture))
            frame = picture.reformat(format="nv12")
            frame.pts, frame.time_base = ticks[n], TIME_BASE
            # The camera's own keyframes (one a second) would otherwise be copied: the encoder obeys a picture
            # marked I with a keyframe of its own.
            frame.pict_type = av.video.frame.PictureType.NONE
            for packet in stream.encode(frame):
                out.mux(packet)
            n += 1
            if n % CHECK_EVERY == 0:
                pause()
        if out is None:
            raise KeepError(f"nothing could be decoded from {spool.name}")
        for packet in stream.encode(None):
            out.mux(packet)
    finally:
        if out is not None:
            out.close()
    if n != len(expected):
        raise KeepError(f"{spool.name} decoded to {n} pictures, its stamps say {len(expected)}")
    stamps_part.write_text("".join(f"{ms:.3f}\n" for ms in expected))
    return n, lumas


def _verify(video_part: Path, stamps_part: Path, expected: list[float], lumas: list[float], hardware: bool,
            pause: Callable[[], None]) -> None:
    """Decodes the copy: its picture count, every stamp beside it and each picture's moment are the spool's."""
    if [float(x) for x in stamps_part.read_text().split()] != [round(ms, 3) for ms in expected]:
        raise KeepError("the stamps file does not hold the spool's stamps")
    ticks = _ticks(expected)
    count = 0
    seen = []
    if hardware:
        from av.codec.hwaccel import HWAccel

        container = av.open(str(video_part), hwaccel=HWAccel("videotoolbox"))
    else:
        container = av.open(str(video_part))
    with container:
        name = container.streams.video[0].codec_context.name
        if name != "hevc":
            raise KeepError(f"the copy is {name}, not HEVC")
        for frame in container.decode(video=0):
            if count % CHECK_EVERY == 0:
                pause()
            if count >= len(ticks):
                raise KeepError(f"the copy holds more than the spool's {len(ticks)} pictures")
            if abs(round(frame.pts * frame.time_base / TIME_BASE) - ticks[count]) > STEP_TOLERANCE:
                raise KeepError(f"picture {count} of the copy is at the wrong moment")
            if count % LUMA_EVERY == 0:
                seen.append(_luma(frame))
            count += 1
    if count != len(expected):
        raise KeepError(f"the copy decodes to {count} pictures, the spool holds {len(expected)}")
    if any(abs(a - b) > LUMA_TOLERANCE for a, b in zip(lumas, seen)):
        raise KeepError("the copy's pictures are not the spool's (brightness differs)")


def compress_spool(spool: Path, out_dir: Path, pause: Callable[[], None] = lambda: None) -> Kept:
    """`<name>.mp4` and `<name>.timestamps.txt` in out_dir from one spool, each whole, decoded back and checked,
    or not at all. The hardware decoder first; a stream it cannot read goes through the software one."""
    out_dir.mkdir(parents=True, exist_ok=True)
    video, stamps = out_dir / f"{spool.stem}.mp4", out_dir / f"{spool.stem}.timestamps.txt"
    video_part, stamps_part = (p.with_name(p.name + ".part") for p in (video, stamps))
    first = _first(spool)
    codec = CODECS[first.kind]
    pause()
    shown = _playable(spool, codec, pause)
    expected, left_out = _expected(spool, codec, shown, pause)
    try:
        for hardware in (True, False):
            try:
                _, lumas = _encode(spool, video_part, stamps_part, expected, shown, codec, hardware and codec == "h264", pause)
                _verify(video_part, stamps_part, expected, lumas, hardware, pause)
                break
            except (av.error.FFmpegError, KeepError) as exc:
                if not hardware:
                    raise
                # A stream the hardware decoder mis-reads is retried on the software one, slow but exact.
                video_part.unlink(missing_ok=True)
                stamps_part.unlink(missing_ok=True)
                _log_fallback(spool, exc)
    except BaseException:
        for p in (video_part, stamps_part):
            p.unlink(missing_ok=True)
        raise
    size = video_part.stat().st_size
    # The timestamps first: whoever finds the video finds its times beside it.
    os.replace(stamps_part, stamps)
    os.replace(video_part, video)
    seconds = _ticks(expected)[-1] / (TICKS_PER_MS * 1000.0)
    return Kept(video, stamps, out_dir / f"{spool.stem}.json", len(expected), size, left_out, seconds)


def _log_fallback(spool: Path, exc: Exception) -> None:
    log.warning("hardware copy of %s failed (%s); trying the software decoder", spool.name, exc)


def _rename_meta(kept: Kept, meta: dict) -> None:
    tmp = kept.meta.with_suffix(".json.part")
    tmp.write_text(json.dumps(meta, indent=1) + "\n")
    os.replace(tmp, kept.meta)


def keep_stream(meta_path: Path, sessions_dir: Path, pause: Callable[[], None] | None = None) -> Kept:
    """The keep job of one stream: wait for the cameras to be quiet, copy, check, then move the meta beside the
    video and delete the spool. A copy that fails leaves the spool and the meta, with keep_error."""
    sessions_dir = Path(sessions_dir)
    paths = Paths.from_meta(sessions_dir, meta_path)
    if pause is None:
        def pause() -> None:
            wait_for_quiet(sessions_dir, poll_s=2.0)
    wait_for_quiet(sessions_dir)
    meta = read_meta(meta_path)
    if "exported_at" not in meta and meta.get("state") == "rescored":
        raise KeepError(f"{meta_path.name} has no export yet: the export and this copy would write the same video")
    if meta.get("state") != "rescored":
        raise KeepError(f"{meta_path.name} is {meta.get('state')}, not re-scored: its spool is the only copy")
    try:
        kept = compress_spool(paths.spool, video_dir(sessions_dir), pause)
    except Exception as exc:
        write_meta(paths, keep_error=f"{type(exc).__name__}: {exc}", keep_failed_at=time.time())
        raise
    meta = read_meta(meta_path)
    meta.pop("keep_error", None)
    meta.pop("keep_failed_at", None)
    meta.update(state="kept", kept_at=time.time(), kept_bytes=kept.bytes, kept_frames=kept.frames,
                kept_left_out=kept.left_out, keep_settings=SETTINGS, video=str(kept.video))
    _rename_meta(kept, meta)
    paths.spool.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)
    return kept


def keep_copy(spool: Path, out_dir: Path) -> Kept:
    """A hand copy (`row form keep`): the video and a kept meta beside it, the spool and its meta left alone."""
    kept = compress_spool(spool, out_dir)
    source = spool.with_suffix(".json")
    meta = read_meta(source) if source.exists() else {}
    meta.pop("keep_error", None)
    meta.update(state="kept", kept_at=time.time(), kept_bytes=kept.bytes, kept_frames=kept.frames,
                kept_left_out=kept.left_out, keep_settings=SETTINGS, video=str(kept.video))
    _rename_meta(kept, meta)
    return kept


# -- the hub's side ------------------------------------------------------------------------------------

def start_keep(meta_path: Path, sessions_dir: Path) -> subprocess.Popen:
    """The keep job in its own process in macOS's background band (CPU, disk and network after everything
    else) and at nice 20, so it never takes from a row being filmed."""
    background = ["taskpolicy", "-b"] if shutil.which("taskpolicy") else []
    cmd = [*background, "nice", "-n", "20", sys.executable, "-m", "rowform", "--sessions-dir", str(sessions_dir),
           "hub", "keep", str(meta_path)]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL)


def to_keep(sessions_dir: Path) -> list[Path]:
    """The streams re-scored and exported and not yet kept, a failed one among them: the next start tries it
    again. A stream not yet exported waits for its export, which the hub follows with this job, so the two
    never write the same video/<name>.mp4.part."""
    return [m for m in sorted((Path(sessions_dir) / ".spool").glob("*.json")) if ready(m)]


def ready(meta_path: Path) -> bool:
    try:
        meta = read_meta(meta_path)
    except (OSError, ValueError):
        return False
    return meta.get("state") == "rescored" and "exported_at" in meta


def clear_parts(sessions_dir: Path) -> list[Path]:
    """A copy a restart cut short: its .part files go and the stream is copied again."""
    gone = []
    for part in video_dir(sessions_dir).glob("*.part"):
        part.unlink(missing_ok=True)
        gone.append(part)
    return gone


def exclude_folder(folder: Path) -> bool:
    """Time Machine skips a folder of footage or of what was cut from it; it never leaves the computer. Sticky:
    the mark is on the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    tmutil = shutil.which("tmutil")
    if tmutil is None:
        return False
    return subprocess.run([tmutil, "addexclusion", str(folder)], capture_output=True, timeout=30).returncode == 0


def exclude_from_backup(sessions_dir: Path) -> bool:
    return exclude_folder(video_dir(sessions_dir))


def kept_videos(sessions_dir: Path) -> list[Path]:
    """The kept metas, oldest row first (their names start with the row's time)."""
    out = []
    for meta_path in sorted(video_dir(sessions_dir).glob("*.json")):
        try:
            if read_meta(meta_path).get("state") == "kept":
                out.append(meta_path)
        except (OSError, ValueError):
            continue
    return out


def free_bytes(sessions_dir: Path) -> int:
    return shutil.disk_usage(sessions_dir).free


ROW_SPAN_MS = 60_000  # a row's two views start within seconds of each other


def deletable(sessions_dir: Path) -> list[Path]:
    """The kept videos the floor may delete, oldest row first: never the newest row's (either view), since
    the captain's low-disk answer is that recent rows stay and the earliest lose their pictures."""
    metas = [(m, read_meta(m).get("started_ms", 0.0)) for m in kept_videos(sessions_dir)]
    if not metas:
        return []
    newest = max(started for _, started in metas)
    return [m for m, started in metas if started < newest - ROW_SPAN_MS]


def enforce_floor(sessions_dir: Path, floor: int = FLOOR_BYTES,
                  free: Callable[[Path], int] = free_bytes) -> list[Path]:
    """Below the floor, deletes kept videos, the oldest row first, until it is cleared or none may go. Only
    a kept video and its stamps file go; a spool, track, posture, moments and joined session never do, and
    neither does the newest row's video, so the oldest rows lose their pictures and keep their numbers. The
    meta stays, now saying `video_deleted`."""
    removed = []
    for meta_path in deletable(sessions_dir):
        if free(Path(sessions_dir)) >= floor:
            break
        meta = read_meta(meta_path)
        for p in (meta_path.with_suffix(".mp4"), meta_path.with_suffix(".timestamps.txt")):
            p.unlink(missing_ok=True)
            removed.append(p)
        meta.update(state="video_deleted", video_deleted_at=time.time(), video_deleted_for="low disk")
        tmp = meta_path.with_suffix(".json.part")
        tmp.write_text(json.dumps(meta, indent=1) + "\n")
        os.replace(tmp, meta_path)
    return removed


def archive_status(sessions_dir: Path, floor: int = FLOOR_BYTES, free: Callable[[Path], int] = free_bytes) -> dict:
    """The /api/status video block: rows kept, their bytes and the oldest, what waits and what failed, the
    videos deleted for space, and the free space against the floor."""
    sessions_dir = Path(sessions_dir)
    kept, size, failed, waiting, oldest = 0, 0, [], 0, None
    for meta_path in kept_videos(sessions_dir):
        kept += 1
        oldest = oldest or meta_path.stem
        size += read_meta(meta_path).get("kept_bytes", 0)
    removed, removed_at = 0, None
    for meta_path in video_dir(sessions_dir).glob("*.json"):
        try:
            meta = read_meta(meta_path)
        except (OSError, ValueError):
            continue
        if meta.get("state") == "video_deleted":
            removed += 1
            removed_at = max(removed_at or 0.0, meta.get("video_deleted_at", 0.0))
    for meta_path in (sessions_dir / ".spool").glob("*.json"):
        try:
            meta = read_meta(meta_path)
        except (OSError, ValueError):
            continue
        if meta.get("state") == "rescored":
            waiting += 1
            if meta.get("keep_error"):
                failed.append({"stream": meta_path.stem, "error": meta["keep_error"]})
    available = free(sessions_dir)
    return {"kept": kept, "kept_bytes": size, "oldest": oldest, "waiting": waiting, "failed": failed,
            "removed_for_disk": removed, "removed_for_disk_at": removed_at, "deletable": len(deletable(sessions_dir)),
            "free_gb": round(available / 1e9, 1), "floor_gb": round(floor / 1e9, 1), "floor_breached": available < floor}
