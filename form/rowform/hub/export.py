"""A recording's film as a video any player opens: the spooled pictures copied into an MP4, never re-encoded,
with each picture's hub time beside it.

`row form export` and the hub after each row run this same code. `<name>.timestamps.txt` holds, one line per
picture of the MP4, its capture time on the hub's clock in ms since the epoch: it lines the side and front-left
videos up with each other and with the PM5's strokes. `<name>.mp4` holds the camera's pictures in the order they
came, each as long after the one before as their stamps say, so it plays at the camera's real, uneven pace. A
stamp can step back (on recordings made before the hub kept its clock steady through slow pings, by up to 7 s,
while the pictures kept coming every 33 ms), and an MP4's times only go forward: such a picture comes 1 ms after
the one before, and the pictures after it keep their spacing. The MP4's clock then runs that much behind the
stamps, which is why the timestamps file, not the MP4's own times, gives each picture's moment. An H.264 spool
becomes H.264, a JPEG one (the page's fallback) motion JPEG.
"""

from __future__ import annotations

import io
import itertools
import os
import shutil
import subprocess
import sys
import time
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
CODECS = {H264_KEY: "h264", H264_DELTA: "h264", JPEG: "mjpeg"}


@dataclass
class Exported:
    video: Path
    timestamps: Path
    codec: str
    frames: int
    left_out: int  # pictures before the first one a player can start from, or of the stream's other codec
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


def _write(spool: Path, video_part: Path, stamps_part: Path) -> tuple[str, int, int, float]:
    """(codec, pictures, pictures left out, seconds from the first picture to the last in the MP4)."""
    frames_in = read_spool(spool)
    left_out = 0
    for first in frames_in:
        if _starts(first):
            break
        left_out += 1
    else:
        raise ValueError(f"{spool.name} holds no picture a player could start from")
    codec = CODECS[first.kind]
    # The first picture's own stream gives the MP4 its codec parameters (size, and H.264's SPS and PPS).
    with av.open(io.BytesIO(first.payload), format=codec) as template, \
            av.open(str(video_part), "w", format="mp4") as out, stamps_part.open("w") as times:
        stream = out.add_stream_from_template(template.streams.video[0])
        stream.time_base = TIME_BASE
        held: av.Packet | None = None  # muxed once the next picture says how long it lasts
        frames = last_pts = 0
        last_ms = first.capture_ms
        for frame in itertools.chain([first], frames_in):
            if CODECS.get(frame.kind) != codec:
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
