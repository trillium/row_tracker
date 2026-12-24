"""Lays the clips under a kept video and writes the sound, the clip list and the video with it.

The sound is timed by the video's own pictures: each has a hub time in its stamps file, so a clip lands under
the picture filmed when it was said, whatever the MP4's clock did. The pictures are copied, never re-encoded.
"""

from __future__ import annotations

import heapq
import os
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from ..clip.footage import _stamped
from ..hub.export import video_dir
from . import VoiceError
from .place import Clip, read_audio

RATE = 48000
FADE_S = 0.01
BIT_RATE = 128_000
CLIP_NAME = re.compile(r"(.+-hub-front45)-(\d+\.\d)-(\d+\.\d)-(?:black|blur|picture)(?:-room)?\.mp4")


@dataclass
class Picture:
    """A video to lay sound under: each picture's time in it, and the hub time it was filmed."""

    path: Path
    video_s: np.ndarray
    hub_ms: np.ndarray
    seconds: float

    def at(self, hub_ms: float) -> float:
        """Seconds into the video of a hub time; before the first picture or after the last it runs on."""
        if hub_ms < self.hub_ms[0]:
            return float(self.video_s[0] + (hub_ms - self.hub_ms[0]) / 1000)
        if hub_ms > self.hub_ms[-1]:
            return float(self.video_s[-1] + (hub_ms - self.hub_ms[-1]) / 1000)
        return float(np.interp(hub_ms, self.hub_ms, self.video_s))


def picture_times(path: Path) -> tuple[np.ndarray, float]:
    """(each picture's seconds into the video, the video's length)."""
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        base = float(stream.time_base)
        packets = sorted((p.pts, p.duration or 0) for p in video.demux(stream) if p.pts is not None)
    times = np.array([p[0] for p in packets]) * base
    return times, float((packets[-1][0] + packets[-1][1]) * base)


def read_stamps(video: Path) -> np.ndarray:
    ms = np.array([float(x) for x in video.with_suffix(".timestamps.txt").read_text().split()])
    return np.maximum.accumulate(ms)  # a stamp can step back; the video's order does not


def kept_video(sessions_dir: Path, row: str, view: str) -> Path:
    """The row's kept (or exported) video of one view: the one whose stream began nearest after the row did."""
    from .gather import find_row, row_metas
    from ..hub.spool import stamp

    folder = video_dir(sessions_dir)
    names = {s for s, m in row_metas(sessions_dir) if "row_ms" in m and stamp(m["row_ms"]) == row} | {row}
    found = [p for p in folder.glob(f"*-hub-{view}.mp4")
             if p.name.split("-hub-")[0] in names and p.with_suffix(".timestamps.txt").exists()]
    if not found:  # a row filmed before the hub noted row_ms: its cameras started within seconds of it
        began = _stamped(row)
        found = [p for p in folder.glob(f"*-hub-{view}.mp4")
                 if p.with_suffix(".timestamps.txt").exists() and _stamped(p.name) is not None
                 and abs((_stamped(p.name) - began).total_seconds()) <= 30]
    if not found:
        raise VoiceError(f"row {row} has no {view} video in {folder} yet: the hub writes it once the row is over")
    # A row filmed in several stretches has several: the longest one.
    return max(found, key=lambda p: p.stat().st_size)


def whole_video(video: Path) -> Picture:
    times, seconds = picture_times(video)
    stamps = read_stamps(video)
    if len(times) != len(stamps):
        raise VoiceError(f"{video.name} holds {len(times)} pictures, its stamps file {len(stamps)}")
    return Picture(video, times, stamps, seconds)


def room_clip(sessions_dir: Path, clip: Path) -> Picture:
    """A `row form clip` video: its pictures are a run of the kept video's, timed from its first one as they
    were stamped, which is how the run is found."""
    clip = Path(clip)
    m = CLIP_NAME.fullmatch(clip.name)
    if not m or not clip.exists():
        raise VoiceError(f"{clip} is not a video `row form clip` made (sessions/clips)")
    film = video_dir(sessions_dir) / f"{m.group(1)}.mp4"
    if not film.with_suffix(".timestamps.txt").exists():
        raise VoiceError(f"the kept video {film.name} that {clip.name} was cut from is gone")
    stamps = np.array([float(x) for x in film.with_suffix(".timestamps.txt").read_text().split()])
    times, seconds = picture_times(clip)
    n, start_ms = len(times), stamps[0] + float(m.group(2)) * 1000
    near = np.flatnonzero(np.abs(stamps - start_ms) <= 1000)
    near = near[near + n <= len(stamps)]
    if not len(near):
        raise VoiceError(f"{clip.name} is not a stretch of {film.name}")
    own = (times - times[0]) * 1000

    def miss(i: int) -> float:
        run = stamps[i:i + n]
        return float(np.abs(np.maximum.accumulate(run - run[0]) - own).max())

    first = min(near, key=miss)
    if miss(first) > 1.0:
        raise VoiceError(f"{clip.name} does not match the times of {film.name}")
    return Picture(clip, times, np.maximum.accumulate(stamps[first:first + n]), seconds)


def place_audio(out: np.ndarray, at_s: float, audio: np.ndarray) -> None:
    """Writes one stretch over what is there, fading in and out. Over, not added: the recordings are one
    microphone, so two that overlap hold the same sound twice."""
    first = round(at_s * RATE)
    lo, hi = max(first, 0), min(first + len(audio), len(out))
    if hi <= lo:
        return
    fade = min(int(RATE * FADE_S), len(audio) // 2)
    level = np.ones(len(audio), np.float32)
    if fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        level[:fade], level[-fade:] = ramp, ramp[::-1]
    level = level[lo - first:hi - first]
    out[lo:hi] = out[lo:hi] * (1 - level) + audio[lo - first:hi - first] * level


def track(folder: Path, clips: list[Clip], picture: Picture, hub_shift_ms) -> tuple[np.ndarray, set[str]]:
    """(the video's whole sound at RATE, the ids of the clips heard in it). `hub_shift_ms(mac_ms)` turns a
    MacBook time into a hub one. Handy goes over Talon."""
    out = np.zeros(round(picture.seconds * RATE), np.float32)
    heard = set()
    for clip in sorted(clips, key=lambda c: (c.source == "handy", c.start_ms)):
        audio = None
        for seg in clip.segments:
            at = picture.at(hub_shift_ms(seg.at_ms))
            if at + seg.seconds <= 0 or at >= picture.seconds:
                continue
            if audio is None:
                audio = read_audio(folder / clip.file, RATE)
            a = round(seg.offset_s * RATE)
            place_audio(out, at, audio[a:a + round(seg.seconds * RATE)])
            heard.add(clip.id)
    return out, heard


def write_sound(path: Path, sound: np.ndarray) -> None:
    part = path.with_name(path.name + ".part")
    with av.open(str(part), "w", format="ipod") as out:
        stream = out.add_stream("aac", rate=RATE, layout="mono")
        stream.codec_context.bit_rate = BIT_RATE
        for at in range(0, len(sound), RATE):
            frame = av.AudioFrame.from_ndarray(sound[None, at:at + RATE], format="fltp", layout="mono")
            frame.sample_rate, frame.pts, frame.time_base = RATE, at, Fraction(1, RATE)
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    os.replace(part, path)


def write_video(path: Path, video: Path, sound: Path) -> None:
    """The video's pictures and the sound, both copied as they are."""
    part = path.with_name(path.name + ".part")
    with av.open(str(video)) as pictures, av.open(str(sound)) as audio, \
            av.open(str(part), "w", format="mp4", options={"movflags": "faststart"}) as out:
        sources = [pictures.streams.video[0], audio.streams.audio[0]]
        copies = [out.add_stream_from_template(s) for s in sources]

        def packets(container, i):
            for packet in container.demux(sources[i]):
                if packet.dts is not None:
                    yield float(packet.dts * packet.time_base), i, packet

        for _, i, packet in heapq.merge(packets(pictures, 0), packets(audio, 1), key=lambda x: x[0]):
            packet.stream = copies[i]
            out.mux(packet)
    os.replace(part, path)
