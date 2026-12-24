"""Copies a row's recordings from the MacBook into sessions/voice/<row>/ and reads the two clocks' offset.

The hub runs this every few minutes while a row films, since Handy's log rolls over within the hour, and
again once the row ends. A copy that fails (the MacBook asleep) leaves the row's manifest incomplete, which
the hub tries again (unfinished). The hub lists a row as it begins filming (listed), so a row that ends
before its first copy, or that a restart came between, is still copied once it ends.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..hub.clock import ClockSync
from ..hub.export import video_dir
from ..hub.spool import read_meta, stamp
from ..join.pm5 import read_strokes
from ..track import read_csv
from . import FOLDER, SOURCE, VoiceError, macbook

PINGS = 20
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15"]
ECHO = "import sys,time\nfor _ in sys.stdin: print(time.time(), flush=True)"
NAMES = re.compile(r"(talon/(reject/)?[^/]+\.flac|talon/commands/[^/]+\.json|handy/handy-\d+\.wav|"
                   r"handy/history\.db|handy/stops\.log)")
RETRY_DAYS = 7


@dataclass
class Window:
    row: str
    start_ms: float
    end_ms: float
    filming: bool


def row_metas(sessions_dir: Path):
    """(stream name, meta) of every stream the hub has on disk, still spooled or kept."""
    for folder in (Path(sessions_dir) / ".spool", video_dir(sessions_dir)):
        for path in sorted(folder.glob("*-hub-*.json")):
            try:
                yield path.name.split("-hub-")[0], read_meta(path)
            except (OSError, ValueError):
                continue


def find_row(sessions_dir: Path, row: str) -> str:
    """The row's stamp, from that stamp, from a stamp of one of its streams or from a video's name."""
    name = Path(row).name.split("-hub-")[0].split(".")[0]
    if (Path(sessions_dir) / f"{name}-hub-pm5.strokes.jsonl").exists():
        return name
    for stream, meta in row_metas(sessions_dir):
        if stream == name and "row_ms" in meta:
            return stamp(meta["row_ms"])
    return name


def window(sessions_dir: Path, row: str, now_ms: float | None = None) -> Window:
    """When the row ran, on the hub's clock, from whatever of it is on disk."""
    sessions_dir = Path(sessions_dir)
    now_ms = time.time() * 1000 if now_ms is None else now_ms
    try:
        start = datetime.strptime(row, "%Y%m%dT%H%M%S").timestamp() * 1000
    except ValueError:
        raise VoiceError(f"{row!r} is not a row: give its stamp, such as 20261223T153559")
    ends, filming, streams = [], False, set()
    for stream, meta in row_metas(sessions_dir):
        if stream == row or ("row_ms" in meta and stamp(meta["row_ms"]) == row):
            streams.add(stream)
            filming |= meta.get("state") == "recording"
            ends += [meta[k] for k in ("ended_ms", "last_frame_ms") if k in meta]
    log = sessions_dir / f"{row}-hub-pm5.strokes.jsonl"
    if log.exists():
        ends += [s.t * 1000 for s in read_strokes(log)]
    for stream in streams | {row}:
        for stamps in video_dir(sessions_dir).glob(f"{stream}-hub-*.timestamps.txt"):
            ends += [float(x) for x in stamps.read_text().split()[-1:]]
        for track in sessions_dir.glob(f"{stream}-hub-*.pose.csv"):
            if track.name.endswith(".teacher.pose.csv"):
                continue
            read = read_csv(track)
            if "t0" in read.meta and len(read.t):
                ends.append((float(read.meta["t0"]) + float(read.t[-1])) * 1000)
    if filming:
        ends.append(now_ms)
    if not ends:
        raise VoiceError(f"nothing of row {row} in {sessions_dir}")
    return Window(row, start, max(ends), filming)


def folder(sessions_dir: Path, row: str) -> Path:
    return Path(sessions_dir) / FOLDER / row


def read_manifest(path: Path) -> dict:
    try:
        return json.loads((path / "manifest.json").read_text())
    except (OSError, ValueError):
        return {"files": {}, "complete": False}


def write_manifest(path: Path, manifest: dict) -> None:
    part = path / f"manifest.json.{os.getpid()}.part"
    part.write_text(json.dumps(manifest, indent=1) + "\n")
    os.replace(part, path / "manifest.json")


def listed(sessions_dir: Path, row: str, row_ms: float) -> None:
    """Lists a row the hub films as unfinished until a copy has everything, unless it is listed already."""
    into = folder(sessions_dir, row)
    if (into / "manifest.json").exists():
        return
    into.mkdir(parents=True, exist_ok=True)
    into.parent.chmod(0o700)
    write_manifest(into, {"row": row, "start_ms": row_ms, "files": {}, "complete": False})


def unfinished(sessions_dir: Path, now_s: float | None = None) -> list[str]:
    """Rows whose recordings are not all here yet, recent enough that the MacBook should still hold them."""
    now_s = time.time() if now_s is None else now_s
    out = []
    for path in sorted((Path(sessions_dir) / FOLDER).glob("*/manifest.json")):
        manifest = read_manifest(path.parent)
        # A row listed but never asked for counts from its start.
        since = manifest.get("asked_at", manifest.get("start_ms", 0) / 1000)
        if not manifest.get("complete") and now_s - since < RETRY_DAYS * 86400:
            out.append(path.parent.name)
    return out


def ssh_fetch(host: str, request: dict) -> bytes:
    """The tar stream rowform.voice.macbook answers `request` with, run by the host's own python3."""
    source = Path(macbook.__file__).read_text()
    script = f"{source}\nmain({request!r})\n"
    try:
        done = subprocess.run([*SSH, host, "/usr/bin/python3", "-"], input=script.encode(), capture_output=True,
                              timeout=900)
    except subprocess.TimeoutExpired:
        raise VoiceError(f"could not copy from {host}: no answer in 15 minutes")
    if done.returncode:
        raise VoiceError(f"could not copy from {host}: {done.stderr.decode(errors='replace').strip()[-400:]}")
    return done.stdout


def ssh_clock(host: str, pings: int = PINGS) -> dict:
    """The host's clock minus this computer's, by hub/clock.py's smallest-round-trip rule."""
    proc = subprocess.Popen([*SSH, host, f"/usr/bin/python3 -u -c '{ECHO}'"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    sync = ClockSync()
    try:
        for i in range(pings + 1):
            c0 = time.time() * 1000
            proc.stdin.write("\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            c1 = time.time() * 1000
            if not line:
                break
            if i:  # the first answer waits for the connection and Python to start
                sync.add(c0, float(line) * 1000, c1)
    except OSError:
        pass
    finally:
        proc.kill()
        proc.wait()
    if not sync.ready:
        raise VoiceError(f"could not read {host}'s clock")
    return {"at_ms": round(time.time() * 1000, 1), "offset_ms": round(sync.offset_ms, 2),
            "rtt_ms": round(sync.rtt_ms, 2)}


def unpack(data: bytes, into: Path) -> dict:
    """Writes the answer's files, each under its own name only, and returns their write times and sizes."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|") as tar:
        for member in tar:
            if not member.isfile() or not NAMES.fullmatch(member.name) or ".." in member.name.split("/"):
                continue
            body = tar.extractfile(member).read()
            target = into / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if member.name == "handy/stops.log" and target.exists():
                # Lines the MacBook's log has since rolled past stay.
                body = "".join(f"{x}\n" for x in sorted(set(target.read_text().splitlines())
                                                        | set(body.decode().splitlines()))).encode()
            part = target.with_name(f"{target.name}.{os.getpid()}.part")
            part.write_bytes(body)
            os.replace(part, target)
            if not member.name.endswith(("history.db", "stops.log")):
                files[member.name] = {"written": float(member.mtime), "size": member.size}
    return files


def gather(sessions_dir: Path, row: str, host: str = SOURCE, fetch=ssh_fetch, clock=ssh_clock) -> dict:
    """Copies what is new of the row and adds a clock reading. Returns the row's manifest."""
    spot = window(sessions_dir, row)
    into = folder(sessions_dir, row)
    into.mkdir(parents=True, exist_ok=True)
    into.parent.chmod(0o700)
    manifest = read_manifest(into)
    manifest.update(row=row, start_ms=spot.start_ms, end_ms=spot.end_ms, complete=False, asked_at=time.time())
    write_manifest(into, manifest)
    # Read before the copy too: a copy cut short still leaves a reading from the row's own time.
    reading = clock(host)
    with (into / "clock.jsonl").open("a") as f:
        f.write(json.dumps(reading) + "\n")
    asked = time.time()
    have = {name: f["size"] for name, f in manifest["files"].items() if (into / name).exists()}
    answer = fetch(host, {"start_s": spot.start_ms / 1000, "end_s": spot.end_ms / 1000, "have": have})
    manifest["files"].update(unpack(answer, into))
    manifest["complete"] = not spot.filming and asked >= spot.end_ms / 1000 + macbook.MARGIN_S
    write_manifest(into, manifest)
    return manifest


def start_gather(row: str, sessions_dir: Path) -> subprocess.Popen:
    """`row form voice ROW --gather-only` in its own process, in macOS's background band, as the keep job is."""
    background = ["taskpolicy", "-b"] if shutil.which("taskpolicy") else []
    cmd = [*background, "nice", "-n", "20", sys.executable, "-m", "rowform", "--sessions-dir", str(sessions_dir),
           "voice", row, "--gather-only"]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL)


def clock_readings(sessions_dir: Path, row: str) -> list[dict]:
    path = folder(sessions_dir, row) / "clock.jsonl"
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out
