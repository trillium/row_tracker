"""What the coach page keeps under `sessions/coach/`: `links.json`, `notes.jsonl` and `asks.jsonl`.

Standard library only, so `rowform.daily` (run by `row` with the system python3) can count notes. Every file is
private to the computer the hub runs on; a link is the only way in for anyone else.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path

DIR = "coach"
LINK_DAYS = 30
ASK_DAY = 14
DAY_S = 86400.0
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}")
RESERVED = {"you"}  # /coach/you is the rower's own page
MAX_NOTE = 2000
MAX_ANSWER = 1000
USE_ANSWERS = ("yes", "maybe", "no")


class CoachError(ValueError):
    """Why a request was refused, in words for whoever asked."""


def folder(sessions_dir: Path) -> Path:
    return Path(sessions_dir) / DIR


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _read_links(sessions_dir: Path) -> list[dict]:
    path = folder(sessions_dir) / "links.json"
    try:
        return json.loads(path.read_text())["links"]
    except FileNotFoundError:
        return []


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(text)
    os.replace(part, path)


def _write_links(sessions_dir: Path, links: list[dict]) -> None:
    _write_private(folder(sessions_dir) / "links.json", json.dumps({"links": links}, indent=1) + "\n")


def make_link(sessions_dir: Path, name: str, now: float | None = None) -> tuple[str, dict]:
    """A new link for `name` with a 128-bit random token, good for LINK_DAYS days. An older live link of the same
    name is ended, so one name has one way in. The token is shown once: only its SHA-256 is kept."""
    if not NAME.fullmatch(name) or name.lower() in RESERVED:
        raise CoachError(f"{name!r} is not a usable name: 1 to 40 letters, digits, spaces, dots, dashes or underscores, "
                         f"and not {', '.join(sorted(RESERVED))}")
    now = time.time() if now is None else now
    links = _read_links(sessions_dir)
    for old in links:
        if old["name"] == name and not old.get("revoked_at"):
            old["revoked_at"] = now
    token = secrets.token_urlsafe(16)
    link = {"name": name, "hash": _digest(token), "created_at": now, "expires_at": now + LINK_DAYS * DAY_S,
            "first_visit": None, "revoked_at": None}
    links.append(link)
    _write_links(sessions_dir, links)
    return token, link


def revoke(sessions_dir: Path, name: str, now: float | None = None) -> int:
    """Ends every live link of `name`; gives how many."""
    now = time.time() if now is None else now
    links = _read_links(sessions_dir)
    live = [l for l in links if l["name"] == name and not l.get("revoked_at")]
    if not live:
        raise CoachError(f"no live link named {name!r}")
    for link in live:
        link["revoked_at"] = now
    _write_links(sessions_dir, links)
    return len(live)


def listing(sessions_dir: Path, now: float | None = None) -> list[dict]:
    now = time.time() if now is None else now
    return [{**l, "state": "revoked" if l.get("revoked_at") else "expired" if l["expires_at"] <= now else "live"}
            for l in _read_links(sessions_dir)]


def find(sessions_dir: Path, token: str, now: float | None = None) -> dict | None:
    """The live link this token opens, else None: unknown, revoked and expired look the same to the asker."""
    now = time.time() if now is None else now
    want = _digest(token)
    found = None
    for link in _read_links(sessions_dir):  # every link is compared, so timing tells nothing about which exist
        if hmac.compare_digest(link["hash"], want) and not link.get("revoked_at") and link["expires_at"] > now:
            found = link
    return found


def note_visit(sessions_dir: Path, link: dict, now: float | None = None) -> dict:
    """Stamps the link's first visit once; gives the link as now kept."""
    now = time.time() if now is None else now
    links = _read_links(sessions_dir)
    for mine in links:
        if mine["hash"] == link["hash"]:
            if mine.get("first_visit") is None:
                mine["first_visit"] = now
                _write_links(sessions_dir, links)
            return mine
    return link


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as out:
        out.write(json.dumps(record, separators=(",", ":")) + "\n")


def _read_lines(path: Path) -> list[dict]:
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # a line cut short by a crash is not the others' loss
    return out


def add_note(sessions_dir: Path, link: dict, row: str, stroke: int, text: str, now: float | None = None) -> dict:
    text = text.strip()
    if not text:
        raise CoachError("the note is empty")
    if len(text) > MAX_NOTE:
        raise CoachError(f"a note holds at most {MAX_NOTE} characters")
    note = {"at": time.time() if now is None else now, "coach": link["name"], "row": row, "stroke": int(stroke),
            "text": text}
    _append(folder(sessions_dir) / "notes.jsonl", note)
    return note


def notes(sessions_dir: Path, coach: str | None = None) -> list[dict]:
    """Every note, oldest first; only `coach`'s where a name is given."""
    return [n for n in _read_lines(folder(sessions_dir) / "notes.jsonl") if coach is None or n["coach"] == coach]


def ask_due(link: dict, answered: bool, now: float | None = None) -> bool:
    """The day-14 ask: due from ASK_DAY days after the link's first visit, until the coach has answered."""
    now = time.time() if now is None else now
    first = link.get("first_visit")
    return first is not None and not answered and now >= first + ASK_DAY * DAY_S


def answers(sessions_dir: Path) -> list[dict]:
    return _read_lines(folder(sessions_dir) / "asks.jsonl")


def has_answered(sessions_dir: Path, link: dict) -> bool:
    return any(a["coach"] == link["name"] and a.get("link") == link["hash"][:12] for a in answers(sessions_dir))


def add_answer(sessions_dir: Path, link: dict, use: str, pay: str, now: float | None = None) -> dict:
    if use not in USE_ANSWERS:
        raise CoachError(f"would you use it: one of {', '.join(USE_ANSWERS)}")
    pay = pay.strip()
    if not pay or len(pay) > MAX_ANSWER:
        raise CoachError(f"what you would pay a month: 1 to {MAX_ANSWER} characters")
    answer = {"at": time.time() if now is None else now, "coach": link["name"], "link": link["hash"][:12],
              "would_use": use, "would_pay_a_month": pay}
    _append(folder(sessions_dir) / "asks.jsonl", answer)
    return answer


SEEN = "rower-seen.json"


def rower_seen(sessions_dir: Path) -> float:
    try:
        return float(json.loads((folder(sessions_dir) / SEEN).read_text())["at"])
    except (FileNotFoundError, ValueError, KeyError):
        return 0.0


def mark_rower_seen(sessions_dir: Path, now: float | None = None) -> None:
    _write_private(folder(sessions_dir) / SEEN, json.dumps({"at": time.time() if now is None else now}) + "\n")


def new_note_count(sessions_dir: str | Path) -> int:
    """Notes written since the rower last opened /coach/you."""
    seen = rower_seen(Path(sessions_dir))
    return sum(1 for n in notes(Path(sessions_dir)) if n["at"] > seen)
