"""A recording's film as a video any player opens: the spooled pictures copied into an MP4, never re-encoded,
with each picture's hub time beside it.

`row form export` and the hub after each row run this same code. `<name>.timestamps.txt` holds, one line per
picture of the MP4, its capture time on the hub's clock in ms since the epoch: it lines the side and front-left
videos up with each other and with the PM5's strokes. `<name>.mp4` holds the camera's pictures in the order they
came, each as long after the one before as their stamps say, so it plays at the camera's real, uneven pace. A
stamp can step back (on recordings made before the hub kept its clock steady through slow pings, by up to 7 s,
while the pictures kept coming every 33 ms), and an MP4's times only go forward: such a picture comes 1 ms after
the one before, and the pictures after it keep their spacing. The MP4's clock then runs that much behind the
stamps, which is why the timestamps file, not the MP4's own times, gives each picture's moment. A picture no player could show is left out of both files. An H.264 spool
becomes H.264, a JPEG one (the page's fallback) motion JPEG.
"""

from __future__ import annotations

import io
import itertools
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av

from .protocol import H264_DELTA, H264_KEY, JPEG, Frame
from .spool import Paths, read_meta, read_spool, write_meta

VIDEO_DIR = "video"  # under the sessions folder
TICKS_PER_MS = 90
TIME_BASE = Fraction(1, 1000 * TICKS_PER_MS)  # the usual video clock, 90 kHz
MIN_STEP = TICKS_PER_MS  # after a picture stamped no later than the one before it
# An MP4 drops a last picture that lasts no time; a lone picture has no others to take its length from.
LONE_TICKS = 3000  # 1/30 s
MAX_LOST = 8  # most pictures lost in a row that a decoder still conceals; frame_num stepping further back means a lost IDR
CODECS = {H264_KEY: "h264", H264_DELTA: "h264", JPEG: "mjpeg"}


@dataclass
class Exported:
    video: Path
    timestamps: Path
    codec: str
    frames: int
    left_out: int  # pictures a player cannot show: before the first it can start from, or lost their reference, or of the stream's other codec
    seconds: float  # the MP4's, first picture to last

    def line(self) -> str:
        rate = f" ({(self.frames - 1) / self.seconds:.1f} a second)" if self.seconds > 0 else ""
        out = f"{self.video.stem}: {self.frames} pictures, {self.seconds:.1f} s{rate}, {self.codec}"
        return out + (f", {self.left_out} left out" if self.left_out else "") + f" -> {self.video}"


def video_dir(sessions_dir: Path) -> Path:
    return Path(sessions_dir) / VIDEO_DIR


def outputs(out_dir: Path, name: str) -> tuple[Path, Path]:
    return out_dir / f"{name}.mp4", out_dir / f"{name}.timestamps.txt"


def _starts(frame: Frame) -> bool:
    """A picture a player can start from: an H.264 keyframe (it carries SPS and PPS) or a JPEG."""
    return frame.kind in (H264_KEY, JPEG)


class _Bits:
    """An H.264 RBSP (emulation-prevention bytes removed) read bit by bit."""

    def __init__(self, nal: bytes):
        rbsp = nal.replace(b"\x00\x00\x03", b"\x00\x00")
        self.data, self.left = int.from_bytes(rbsp, "big"), len(rbsp) * 8

    def u(self, n: int) -> int:
        self.left -= n
        return (self.data >> self.left) & ((1 << n) - 1)

    def ue(self) -> int:
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
            if self.left <= 0:
                raise ValueError("ran out of bits")
        return (1 << zeros) - 1 + (self.u(zeros) if zeros else 0)


_HIGH_PROFILES = (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135)


def _nals(unit: bytes):
    """(type, bytes after the NAL header) of each NAL unit of an Annex B access unit."""
    starts = [m.end() for m in re.finditer(rb"\x00\x00\x01", unit)]
    for i, at in enumerate(starts):
        end = starts[i + 1] - 3 if i + 1 < len(starts) else len(unit)
        yield unit[at] & 31, unit[at + 1:end].rstrip(b"\x00")


def _frame_nums(frames: Iterator[Frame]) -> Iterator[tuple[int, tuple[int, int, bool] | None]]:
    """For each picture: its kind and (frame_num, its modulus, is IDR), or None when unreadable. frame_num
    counts the pictures a decoder keeps, 0 at each IDR, so a gap in it means a picture the stream never delivered."""
    sps_bits: dict[int, int] = {}  # SPS id -> log2_max_frame_num
    pps_sps: dict[int, int] = {}
    for frame in frames:
        found = None
        try:
            for kind, body in _nals(frame.payload):
                if kind == 7:
                    r = _Bits(body)
                    profile = r.u(8)
                    r.u(16)
                    sid = r.ue()
                    if profile in _HIGH_PROFILES:
                        if r.ue() == 3:
                            r.u(1)
                        r.ue(); r.ue(); r.u(1)
                        if r.u(1):
                            raise ValueError("scaling lists")
                    sps_bits[sid] = r.ue() + 4
                elif kind == 8:
                    r = _Bits(body)
                    pid = r.ue()
                    pps_sps[pid] = r.ue()
                elif kind in (1, 5) and found is None:
                    r = _Bits(body)
                    r.ue(); r.ue()
                    bits = sps_bits[pps_sps[r.ue()]]
                    found = (r.u(bits), 1 << bits, kind == 5)
        except (ValueError, KeyError):
            found = None
        yield frame.kind, found


def _playable(spool: Path, codec: str, pause=None) -> set[int]:
    """Which pictures of the stream (counted from 0 over every picture of the spool) a player can show.

    An H.264 picture refers to the ones before it. When a keyframe never reached the spool (the hub lost it),
    every picture up to the next keyframe refers to nothing: copied into an MP4 they play as nothing and ffprobe
    decodes fewer pictures than the file holds, with missing-reference warnings. frame_num, which counts the
    pictures a decoder keeps and restarts at each IDR, shows the break: a picture is playable once an IDR has
    come and its frame_num has not gone back since (it wraps, so the step is read modulo its range) or jumped by more than MAX_LOST. A picture lost mid-stream leaves a step forward, which a
    decoder fills in from the picture before, so the pictures after it still play. A picture's number, not its time, names it, since
    stamps repeat and step back."""
    if codec != "h264":
        n = 0
        for n, _ in enumerate(read_spool(spool), 1):
            if pause is not None and n % 100 == 0:
                pause()
        return set(range(n))
    shown: set[int] = set()
    last: int | None = None  # frame_num of the last picture shown, None while no IDR has come
    for n, (kind, info) in enumerate(_frame_nums(read_spool(spool))):  # streamed: a spool is hundreds of MB
        if pause is not None and n % 100 == 0:
            pause()
        if kind not in (H264_KEY, H264_DELTA) or info is None:
            last = None
            continue
        num, modulo, idr = info
        if idr or (last is not None and 0 <= (num - last) % modulo <= MAX_LOST):
            last = num
            shown.add(n)
        else:
            last = None
    return shown


def _write(spool: Path, video_part: Path, stamps_part: Path) -> tuple[str, int, int, float]:
    """(codec, pictures, pictures left out, seconds from the first picture to the last in the MP4)."""
    frames_in = enumerate(read_spool(spool))
    left_out = 0
    for n, first in frames_in:
        if _starts(first):
            break
        left_out += 1
    else:
        raise ValueError(f"{spool.name} holds no picture a player could start from")
    codec = CODECS[first.kind]
    shown = _playable(spool, codec)
    # The first picture's own stream gives the MP4 its codec parameters (size, and H.264's SPS and PPS).
    with av.open(io.BytesIO(first.payload), format=codec) as template, \
            av.open(str(video_part), "w", format="mp4") as out, stamps_part.open("w") as times:
        stream = out.add_stream_from_template(template.streams.video[0])
        stream.time_base = TIME_BASE
        held: av.Packet | None = None  # muxed once the next picture says how long it lasts
        frames = last_pts = 0
        last_ms = first.capture_ms
        for n, frame in itertools.chain([(n, first)], frames_in):
            if CODECS.get(frame.kind) != codec or n not in shown:
                left_out += 1
                continue
            pts = 0
            if held is not None:
                pts = last_pts + max(round((frame.capture_ms - last_ms) * TICKS_PER_MS), MIN_STEP)
                held.duration = pts - last_pts
                out.mux(held)
            held = av.Packet(frame.payload)
            held.pts = held.dts = pts
            held.is_keyframe = _starts(frame)
            held.stream = stream
            last_pts, last_ms = pts, frame.capture_ms
            times.write(f"{frame.capture_ms:.3f}\n")
            frames += 1
        held.duration = last_pts // (frames - 1) if frames > 1 else LONE_TICKS
        out.mux(held)
    return codec, frames, left_out, last_pts * float(TIME_BASE)


def export_spool(spool: Path, out_dir: Path) -> Exported:
    """Writes `<name>.mp4` and `<name>.timestamps.txt` in out_dir from one spool, each whole or not at all."""
    video, stamps = outputs(out_dir, spool.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_part, stamps_part = (p.with_name(p.name + ".part") for p in (video, stamps))
    try:
        codec, frames, left_out, seconds = _write(spool, video_part, stamps_part)
    except BaseException:
        for p in (video_part, stamps_part):
            p.unlink(missing_ok=True)
        raise
    # The timestamps first: whoever finds the video finds its times beside it.
    os.replace(stamps_part, stamps)
    os.replace(video_part, video)
    return Exported(video, stamps, codec, frames, left_out, seconds)


def _spool_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*.spool") if p.is_file())  # the glob also names the .spool folder


def spools_in(target: Path) -> list[Path]:
    """The spools a `row form export` target names: a spool, its .json, or a folder of them (or the sessions
    folder, whose spools live in .spool)."""
    if target.is_dir():
        found = _spool_files(target) or _spool_files(target / ".spool")
        if not found:
            raise FileNotFoundError(f"no .spool files in {target}")
        return found
    spool = target.with_suffix(".spool")
    if not spool.exists():
        raise FileNotFoundError(f"no spool at {spool}")
    return [spool]


def export(spool: Path, sessions_dir: Path, out_dir: Path | None = None) -> Exported:
    """One spool's export; a stream the hub recorded has it noted in its .json, which retention waits for."""
    done = export_spool(spool, out_dir or video_dir(sessions_dir))
    meta = spool.with_suffix(".json")
    if meta.exists():
        write_meta(Paths.from_meta(sessions_dir, meta), exported_at=time.time(), video=str(done.video),
                   video_frames=done.frames)
    return done


def unexported(sessions_dir: Path) -> list[Path]:
    """The hub's streams with no video yet, a row cut short by a crash or restart among them."""
    return [m for m in sorted((Path(sessions_dir) / ".spool").glob("*.json")) if "exported_at" not in read_meta(m)]


def start_export(meta_path: Path, sessions_dir: Path) -> subprocess.Popen:
    """`row form export` of one stream in its own process at the lowest priority the computer has, so it never
    takes from a row being filmed: taskpolicy -b puts it in macOS's background band (CPU, disk and network
    after everything else), and nice 20 last among the rest."""
    background = ["taskpolicy", "-b"] if shutil.which("taskpolicy") else []
    cmd = [*background, "nice", "-n", "20", sys.executable, "-m", "rowform", "--sessions-dir", str(sessions_dir),
           "export", str(meta_path)]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
