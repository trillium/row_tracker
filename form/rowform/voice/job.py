"""`row form voice ROW`: gather what is new, place every recording, check the clocks against the strokes, mix."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..join.pm5 import read_strokes
from . import SOURCE, VoiceError, gather, mix, place, strokefit

DISAGREE_S = 0.5


@dataclass
class Made:
    sound: Path
    listing: Path
    video: Path
    heard: int
    seconds: float
    timing: str
    notes: list[str]

    def lines(self) -> list[str]:
        return [f"{self.heard} recordings, {self.seconds:.0f} s of sound; {self.timing}", *self.notes,
                str(self.sound), str(self.listing), str(self.video)]


def offset_at(readings: list[dict], mac_ms: float) -> float:
    """MacBook minus hub, from the reading taken nearest the moment."""
    return min(readings, key=lambda r: abs(r["at_ms"] - mac_ms))["offset_ms"]


def timing(folder: Path, clips: list[place.Clip], readings: list[dict],
           strokes: list) -> tuple[Callable[[float], float], dict]:
    """How a MacBook time becomes a hub time, and what the clip list says about why."""
    def by_clock(mac_ms: float) -> float:
        return mac_ms - (offset_at(readings, mac_ms) if readings else 0.0)

    sounds = []
    for clip in clips:
        audio = place.read_audio(folder / clip.file)
        for seg in clip.segments:
            a = round(seg.offset_s * place.RATE)
            sounds.append((by_clock(seg.at_ms) / 1000, audio[a:a + round(seg.seconds * place.RATE)]))
    fit = strokefit.fit(sounds, place.RATE, strokes)
    used = fit is not None and (not readings or abs(fit.offset_s) > DISAGREE_S)
    if readings:
        offsets = [r["offset_ms"] for r in readings]
        said = f"MacBook clock {min(offsets):+.0f} to {max(offsets):+.0f} ms from the hub's ({len(readings)} readings)"
    else:
        said = "no clock reading"
    if used:
        why = "differs from the clock by over 0.5 s" if readings else "is all there is"
        said += f"; placed by the stroke sound, {fit.offset_s:+.2f} s, which {why}"
    elif fit is not None:
        said += f"; the stroke sound agrees ({fit.offset_s:+.2f} s), placed by the clock"
    else:
        said += "; the stroke sound gave no match" + ("" if readings else ", so the two clocks are taken as equal")
    record = {"placed_by": "strokes" if used else "clock" if readings else "assumed", "said": said,
              "clock_readings": readings,
              "stroke_check": None if fit is None else {"offset_s": fit.offset_s, "r": round(fit.r, 3),
                                                        "chance_r": round(fit.chance_r, 3), "bands": fit.bands}}
    if used:
        return lambda mac_ms: by_clock(mac_ms) + fit.offset_s * 1000, record
    return by_clock, record


def make(sessions_dir: Path, row: str, view: str = "side", clip: str | None = None, drop: tuple[str, ...] = (),
         host: str | None = SOURCE, gatherer=gather.gather) -> Made:
    """`host` None mixes what has been copied without asking the MacBook for more."""
    sessions_dir = Path(sessions_dir)
    row = gather.find_row(sessions_dir, row)
    if clip is not None:
        picture = mix.room_clip(sessions_dir, Path(clip))
        row = gather.find_row(sessions_dir, picture.path.name)
    notes = []
    if host is not None:
        try:
            gatherer(sessions_dir, row, host)
        except (VoiceError, OSError, TimeoutError) as exc:
            notes.append(f"Nothing new copied: {exc}")
    folder = gather.folder(sessions_dir, row)
    files = gather.read_manifest(folder)["files"]
    clips, unplaced = place.clips(folder, files)
    if not clips:
        raise VoiceError("\n".join(notes + [f"no recordings of row {row} in {folder}"]))
    if clip is None:
        picture = mix.whole_video(mix.kept_video(sessions_dir, row, view))
    known = {c.id for c in clips}
    unknown = [i for i in drop if i not in known]
    if unknown:
        raise VoiceError(f"no clip called {', '.join(unknown)} in row {row}")
    kept = [c for c in clips if c.id not in drop]
    log = sessions_dir / f"{row}-hub-pm5.strokes.jsonl"
    to_hub, record = timing(folder, kept, gather.clock_readings(sessions_dir, row),
                            read_strokes(log) if log.exists() else [])
    sound, heard = mix.track(folder, kept, picture, to_hub)

    name = picture.path.stem if clip is not None else row if view == "side" else f"{row}-{view}"
    out = Made(folder / f"{name}.voice.m4a", folder / f"{name}.voice.json", folder / f"{name}.voice.mp4",
               len(heard), sum(c.seconds for c in kept if c.id in heard), record["said"], notes)
    mix.write_sound(out.sound, sound)
    mix.write_video(out.video, picture.path, out.sound)
    listing = [{"id": c.id, "source": c.source, "file": c.file, "hub_ms": round(to_hub(c.start_ms)),
                "at": datetime.fromtimestamp(to_hub(c.start_ms) / 1000).strftime("%H:%M:%S.%f")[:-4],
                "video_s": round(picture.at(to_hub(c.start_ms)), 2), "length_s": round(c.seconds, 2),
                "placed": c.how, "text": c.text, "dropped": c.id in drop, "heard": c.id in heard} for c in clips]
    out.listing.write_text(json.dumps({"row": row, "video": str(picture.path), **record, "unplaced": unplaced,
                                       "clips": listing}, indent=1, ensure_ascii=False) + "\n")
    if unplaced:
        out.notes.append(f"{len(unplaced)} files could not be placed: {', '.join(unplaced[:5])}")
    return out
