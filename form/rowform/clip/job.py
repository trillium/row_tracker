"""Makes one clip: the room average from the row around it, the matting model on every picture of it, the room
check, then the handle, chain and machine added back over the chosen fill.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from . import body, chain, machine, room
from .footage import ClipError, Footage, Poses, find_video, parse_time
from .room import smoothstep

CLIPS = "clips"
ROOM_PAD_S = 300.0  # the room average reads this long either side of the clip
ROOM_EVERY_S = 1.0
WARMUP_S = 3.0  # pictures the matting model sees before the first one kept, to settle
MOVED_PX = 1.5  # a picture whose camera stands farther than this from the clip's is left out of the room average
TIME_BASE = Fraction(1, 90000)


@dataclass
class Made:
    video: Path
    room_video: Path | None
    frames: int
    outline: str
    shift: tuple[int, int]
    chain_seen: int
    poses: Path

    def lines(self) -> list[str]:
        out = [f"{self.frames} pictures, outline {self.outline} moved ({self.shift[0]:+d}, {self.shift[1]:+d}) px, "
               f"chain found in {self.chain_seen}, poses from {self.poses.name}", str(self.video)]
        return out + ([str(self.room_video)] if self.room_video else [])


def make(sessions_dir: Path, row: str, start: str, end: str, fill: str = "black", room_too: bool = False,
         matting: Callable[[], Callable] | None = None, selfie: Callable[[], Callable] | None = None,
         say: Callable[[str], None] = lambda line: print(line, flush=True)) -> Made:
    """`fill` is black, blur, or a picture's path. `matting` and `selfie` open the person models."""
    from .models import Matting, Selfie

    sessions_dir = Path(sessions_dir)
    film = Footage(find_video(sessions_dir, row))
    start_s, end_s = parse_time(start, film.ms[0]), parse_time(end, film.ms[0])
    numbers = film.between(start_s, end_s)
    if not len(numbers):
        raise ClipError(f"no pictures from {start} to {end}: the video runs {film.seconds.max():.0f} s")
    picture = None
    if fill not in ("black", "blur"):
        picture = cv2.imread(str(fill))
        if picture is None:
            raise ClipError(f"cannot read the fill picture {fill!r}: use black, blur or a picture file")
    poses = Poses(sessions_dir, film.path.stem)
    shape = (film.height, film.width)

    outlines = machine.load(sessions_dir)
    first = next(film.pictures(numbers[:1]))[1]
    placed = machine.best(outlines, first)
    if placed is None:
        raise ClipError(f"no traced outline fits this camera placement ({len(outlines)} kept in "
                        f"{sessions_dir / machine.FOLDER}); add one with `row form clip-outline`")
    outline, dx, dy = placed
    shifts = {}

    say("reading the room from the row around the clip")
    selfie_model = (selfie or Selfie)()
    pictures, rowers, used = [], [], []
    around = film.between(start_s - ROOM_PAD_S, end_s + ROOM_PAD_S)
    every = around[np.unique(np.searchsorted(film.seconds[around], np.arange(
        film.seconds[around[0]], film.seconds[around[-1]], ROOM_EVERY_S)).clip(0, len(around) - 1))]
    for n, image in film.pictures(every):
        mx, my, score = outline.shift(image, (dx, dy), reach=20)
        if score < machine.MATCH or np.hypot(mx - dx, my - dy) > MOVED_PX:
            continue
        points = poses.at(film.ms[n])
        rower = (cv2.resize(selfie_model(image), (film.width, film.height)) > 0.4) | (body.drawn(points, shape) > 0)
        pictures.append(image)
        rowers.append(rower)
        used.append(n)
    if not pictures:
        raise ClipError("no picture around the clip shows the camera standing where it did at the clip's start")

    def widen(mask: np.ndarray) -> np.ndarray:
        return cv2.dilate(mask.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0

    background = room.average(pictures, [widen(r) for r in rowers])

    say(f"matting {len(numbers)} pictures")
    matte = (matting or Matting)()
    lead = film.between(film.seconds[numbers[0]] - WARMUP_S, film.seconds[numbers[0]])
    alphas, lines = {}, {}
    wanted = set(numbers.tolist())
    for n, image in film.pictures(np.concatenate([lead[lead < numbers[0]], numbers])):
        alpha = matte(image)
        if n not in wanted:
            continue
        points = poses.at(film.ms[n])
        alphas[n] = np.round(alpha * 255).astype(np.uint8)
        handle = body.handle_point(points)
        found = None
        if handle is not None and 0 <= handle[0] < film.width and 0 <= handle[1] < film.height:
            differences = background.differences(image, _rower(alpha, points)) * background.seen
            found = chain.find(differences, handle)
        lines[n] = (handle, found)
        shifts[n] = outline.shift(image, (dx, dy), reach=6)
        if len(alphas) % 50 == 0:
            say(f"  {len(alphas)} of {len(numbers)}")
    offsets, angles, seen = chain.smooth([lines[n][1] for n in numbers])

    if seen.any():  # leave the chain out of the room average too, or a ghost of it stays there
        angle = float(np.median(angles[seen]))
        for i, (n, rower) in enumerate(zip(used, rowers)):
            handle = body.handle_point(poses.at(film.ms[n]))
            if handle is not None:
                start_, end_ = chain.line(handle, 0.0, angle, shape)
                rowers[i] = rower | (chain.band(shape, start_, end_, 15) > 0)
        background = room.average(pictures, [widen(r) for r in rowers])

    say("composing")
    out_dir = sessions_dir / CLIPS
    out_dir.mkdir(parents=True, exist_ok=True)
    label = "picture" if picture is not None else fill
    name = f"{film.path.stem}-{start_s:.1f}-{end_s:.1f}-{label}"
    back = backdrop(fill, picture, background, shape)
    video = Writer(out_dir / f"{name}.mp4", film.width, film.height)
    removed = Writer(out_dir / f"{name}-room.mp4", film.width, film.height) if room_too else None
    try:
        for i, (n, image) in enumerate(film.pictures(numbers)):
            sx, sy, score = shifts[n]
            if score < machine.MATCH:  # the corner is covered or changed: stay where the clip began
                sx, sy = dx, dy
            keep = kept(image, alphas[n].astype(np.float32) / 255, poses.at(film.ms[n]), background,
                        outline.masks(shape, sx, sy), lines[n][0], offsets[i], angles[i], bool(seen[i]))[..., None]
            video.add(keep * image + (1 - keep) * back, film.ms[n])
            if removed:
                removed.add((1 - keep) * image, film.ms[n])
        video.close()
        if removed:
            removed.close()
    except BaseException:
        video.abandon()
        if removed:
            removed.abandon()
        raise
    return Made(video.path, removed.path if removed else None, len(numbers), outline.name, (dx, dy),
                int(seen.sum()), poses.path)


def _rower(alpha: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Where the rower may be: widened matting and pose, so the exposure is read from the room alone."""
    mask = cv2.dilate((alpha > 0.3).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    return mask | (cv2.dilate(body.drawn(points, alpha.shape), np.ones((31, 31), np.uint8)) > 0)


def kept(image: np.ndarray, alpha: np.ndarray, points: np.ndarray, background: room.Room,
         outline: tuple[np.ndarray, np.ndarray], handle: np.ndarray | None, offset: float, angle: float,
         seen: bool) -> np.ndarray:
    """How much of each pixel of one picture stays: the checked person, the handle, the chain and the machine."""
    shape = alpha.shape
    differences = background.differences(image, _rower(alpha, points))
    trusted = differences * background.seen
    person = room.check(alpha, differences, points)
    bar = body.handle_bar(points, shape) * np.maximum(smoothstep(differences, 12, 28), alpha)
    links = np.zeros(shape, np.float32)
    if handle is not None:
        start, end = chain.line(handle, offset, angle, shape)
        links = chain.band(shape, start, end, 11 if seen else 21) * smoothstep(trusted, 6, 18)
        if seen:  # a thin core, past the hands, so the chain stays whole over a dark patch
            past = start + 40 * (end - start) / max(np.linalg.norm(end - start), 1)
            links = np.maximum(links, 0.85 * chain.band(shape, past, end, 3))
        links = cv2.dilate(links, np.ones((2, 2), np.uint8))
    fixed, path = outline
    seat = cv2.morphologyEx(path * smoothstep(differences, 10, 24), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    machine_ = np.maximum(fixed, seat)
    keep = np.clip(np.maximum.reduce([person, bar.astype(np.float32), links, machine_]), 0, 1)
    keep = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 0.8)
    # A soft edge between a bright picture and a bright room is mostly room: thin it.
    luma = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edge = (keep > 0.03) & (keep < 0.97) & (links < 0.3) & (machine_ < 0.3)
    thinned = keep * (1 - 0.6 * smoothstep(luma, 110, 160) * smoothstep(background.gray, 110, 160))
    return np.where(edge, thinned, keep).astype(np.float32)


def backdrop(fill: str, picture: np.ndarray | None, background: room.Room, shape) -> np.ndarray:
    h, w = shape
    if fill == "blur":
        return cv2.GaussianBlur(background.picture, (0, 0), 15).astype(np.float32)
    if picture is None:
        return np.zeros((h, w, 3), np.float32)
    scale = max(w / picture.shape[1], h / picture.shape[0])  # cover the frame, cutting what sticks out
    big = cv2.resize(picture, (max(w, round(picture.shape[1] * scale)), max(h, round(picture.shape[0] * scale))))
    y, x = (big.shape[0] - h) // 2, (big.shape[1] - w) // 2
    return big[y:y + h, x:x + w].astype(np.float32)


class Writer:
    """A silent H.264 MP4 with each picture shown when its stamp says; whole or not at all."""

    def __init__(self, path: Path, width: int, height: int):
        self.path = path
        self._part = path.with_name(path.name + ".part")
        self._out = av.open(str(self._part), "w", format="mp4", options={"movflags": "faststart"})
        self._stream = self._out.add_stream("libx264", rate=30, options={"crf": "20", "preset": "medium"})
        codec = self._stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        codec.thread_count, codec.time_base = 2, TIME_BASE
        self._first: float | None = None
        self._last = -1

    def add(self, image: np.ndarray, ms: float) -> None:
        frame = av.VideoFrame.from_ndarray(np.clip(image, 0, 255).astype(np.uint8), format="bgr24")
        self._first = ms if self._first is None else self._first
        # An MP4's times only go forward, and a stamp can step back (rowform.hub.export).
        self._last = max(round((ms - self._first) * 90), self._last + 1)
        frame.pts, frame.time_base = self._last, TIME_BASE
        self._out.mux(self._stream.encode(frame))

    def close(self) -> None:
        self._out.mux(self._stream.encode())
        self._out.close()
        os.replace(self._part, self.path)

    def abandon(self) -> None:
        try:
            self._out.close()
        finally:
            self._part.unlink(missing_ok=True)
