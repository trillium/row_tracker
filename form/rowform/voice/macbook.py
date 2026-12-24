"""The half of the gather step that runs on the MacBook, sent to its python3 over ssh (rowform.voice.gather).

It only reads, and needs nothing but that Python's standard library (3.9 there). Its answer is one tar stream
on stdout, each file under its own write time. Of the two records that hold more than the row, only the row's
part leaves the MacBook: Handy's history is backed up and then cut to the row's recordings, and of Handy's log
only the lines that give a recording's length are sent.
"""

from __future__ import annotations

import datetime
import glob
import io
import json
import os
import re
import sqlite3
import sys
import tarfile
import tempfile

TALON = "~/.talon/recordings"
HANDY = "~/Library/Application Support/com.pais.handy"
HANDY_LOGS = "~/Library/Logs/com.pais.handy"
MARGIN_S = 60.0
# A dictation that began inside the row can stop well after it, and its file is written when it stops.
HANDY_AFTER_S = 300.0
STOPPED = "recording stopped after"
LOG_TIME = re.compile(r"^\[(\d{4}-\d\d-\d\d)\]\[(\d\d:\d\d:\d\d)\]")  # UTC, Handy's logger's default


def log_time(line):
    """Epoch seconds of one line of Handy's log, None for a line that does not start with its time."""
    m = LOG_TIME.match(line)
    if not m:
        return None
    when = datetime.datetime.strptime(m.group(1) + " " + m.group(2), "%Y-%m-%d %H:%M:%S")
    return when.replace(tzinfo=datetime.timezone.utc).timestamp()


def months(start_s, end_s):
    out, day = [], datetime.date.fromtimestamp(start_s)
    last = datetime.date.fromtimestamp(end_s)
    while day <= last:
        name = day.strftime("%Y-%m")
        if name not in out:
            out.append(name)
        day += datetime.timedelta(days=1)
    return out


def written_between(pattern, start_s, end_s):
    for path in glob.glob(pattern):
        try:
            st = os.stat(path)
        except OSError:
            continue
        if start_s <= st.st_mtime <= end_s:
            yield path, st


def wanted(start_s, end_s):
    """(name in the answer, path, stat) of every recording of the window."""
    talon, handy = os.path.expanduser(TALON), os.path.expanduser(HANDY)
    lo, hi = start_s - MARGIN_S, end_s + MARGIN_S
    for month in months(lo, hi):
        for folder in (month, month + "/reject"):
            for path, st in written_between(os.path.join(glob.escape(talon), folder, "*.flac"), lo, hi):
                reject = "reject/" if folder.endswith("reject") else ""
                yield "talon/" + reject + os.path.basename(path), path, st
    for path, st in written_between(os.path.join(glob.escape(talon), "commands", "*.json"), lo, hi):
        yield "talon/commands/" + os.path.basename(path), path, st
    for path, st in written_between(os.path.join(glob.escape(handy), "recordings", "handy-*.wav"),
                                    lo, end_s + HANDY_AFTER_S):
        yield "handy/" + os.path.basename(path), path, st


def add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def history(path, names):
    """A backup of Handy's database holding only the rows of `names`."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = os.path.join(tmp, "history.db")
        source = sqlite3.connect("file:" + path.replace("?", "%3f").replace("#", "%23") + "?mode=ro", uri=True)
        out = sqlite3.connect(copy)
        try:
            source.backup(out)
            marks = ",".join("?" * len(names))
            out.execute("delete from transcription_history where file_name not in (%s)" % marks, names)
            out.commit()
            out.execute("vacuum")  # or the deleted dictations stay readable in the file's free pages
        finally:
            out.close()
            source.close()
        with open(copy, "rb") as f:
            return f.read()


def gather(request, output):
    start_s, end_s, have = request["start_s"], request["end_s"], request["have"]
    with tarfile.open(fileobj=output, mode="w|", format=tarfile.PAX_FORMAT) as tar:  # PAX keeps sub-second times
        wavs = []
        for name, path, st in wanted(start_s, end_s):
            if name.startswith("handy/"):
                wavs.append(os.path.basename(path))
            if have.get(name) != st.st_size:
                tar.add(path, arcname=name, recursive=False)
        db = os.path.join(os.path.expanduser(HANDY), "history.db")
        if wavs and os.path.exists(db):
            add_bytes(tar, "handy/history.db", history(db, wavs))
        lines = []
        for path in glob.glob(os.path.join(glob.escape(os.path.expanduser(HANDY_LOGS)), "*.log")):
            with open(path, errors="replace") as f:
                for line in f:
                    if STOPPED in line:
                        t = log_time(line)
                        if t is not None and start_s - MARGIN_S <= t <= end_s + HANDY_AFTER_S:
                            lines.append(line.rstrip("\n"))
        add_bytes(tar, "handy/stops.log", "".join(line + "\n" for line in sorted(lines)).encode())


def main(request):
    gather(request, sys.stdout.buffer)
    sys.stdout.flush()
