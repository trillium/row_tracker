"""The terminal report: a pass/fail grid per stroke, then each rule's misses."""

from __future__ import annotations

import os
import sys
from collections import Counter

from .rules import RULES, StrokeResult

_SHORT = {
    "catch": "Catch",
    "drive_order": "Drive",
    "finish": "Finish",
    "recovery_order": "Recov",
    "rhythm": "Rhythm",
    "handle_path": "Handle",
    "consistency": "Consist",
}


def _colors(enabled: bool) -> dict[str, str]:
    if not enabled:
        return {"red": "", "grn": "", "yel": "", "dim": "", "rst": ""}
    return {"red": "\033[31m", "grn": "\033[32m", "yel": "\033[33m", "dim": "\033[2m", "rst": "\033[0m"}


def use_color() -> bool:
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _mark(status: str, c: dict[str, str]) -> tuple[str, str]:
    """(plain text, coloured text) for one cell."""
    if status == "pass":
        return "pass", f"{c['grn']}pass{c['rst']}"
    if status == "fail":
        return "FAIL", f"{c['red']}FAIL{c['rst']}"
    return "-", f"{c['dim']}-{c['rst']}"


def _cell(status: str, width: int, c: dict[str, str]) -> str:
    plain, coloured = _mark(status, c)
    return coloured + " " * max(1, width - len(plain))


def _clock(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:04.1f}"


def stroke_line(s: StrokeResult, color: bool = False) -> str:
    """One line for a stroke as it completes (the live view)."""
    c = _colors(color)
    verdict = f"{c['grn']}PASS{c['rst']}" if s.passed else f"{c['red']}FAIL{c['rst']}"
    failed = [r.title.lower() for r in s.rules if r.status == "fail"]
    tail = f" - {', '.join(failed)}" if failed else ""
    return f"Stroke {s.number} at {_clock(s.t_catch)}: {verdict} ({s.rate_spm:g} spm){tail}"


def stroke_panel(s: StrokeResult) -> list[str]:
    """The same verdict as stroke_line, short enough for a video overlay."""
    lines = [f"Stroke {s.number}: {'PASS' if s.passed else 'FAIL'} ({s.rate_spm:g} spm)"]
    failed = [_SHORT[r.key].lower() for r in s.rules if r.status == "fail"]
    if failed:
        lines.append("missed: " + ", ".join(failed))
    return lines


def render(session: dict, detail: bool = False, color: bool = False) -> str:
    """Text report for a session dict (Session.to_dict())."""
    c = _colors(color)
    lines = []
    cam = session["camera"]
    strokes = session["strokes"]
    summary = session["summary"]
    lines.append(f"Rowing form - {session['source']} (recorded {session['recorded_at'][:16].replace('T', ' ')})")
    if session.get("row"):
        lines.append(f"Logged row: {session['row']}")
    lines.append(f"Camera: {cam['side']} side toward the camera, {cam['seconds']:g} s analysed, "
                 f"{summary['strokes']} complete stroke{'' if summary['strokes'] == 1 else 's'}")
    for w in session.get("warnings", []):
        lines.append(f"{c['yel']}Note: {w}{c['rst']}")
    if not strokes:
        return "\n".join(lines)

    lines.append("")
    head = f"{'Stroke':<7}{'Time':<8}{'Rate':<6}" + "".join(f"{n} {_SHORT[k]:<9}" for n, k, _ in RULES) + "Result"
    lines.append(head)
    for s in strokes:
        row = f"{s['number']:<7}{_clock(s['t_catch']):<8}{s['rate_spm']:<6g}"
        for _, key, _ in RULES:
            status = next(r["status"] for r in s["rules"] if r["key"] == key)
            row += "  " + _cell(status, 9, c)
        row += f"{c['grn']}PASS{c['rst']}" if s["passed"] else f"{c['red']}FAIL{c['rst']}"
        lines.append(row)

    lines.append("")
    lines.append(f"{summary['passed']} of {summary['strokes']} strokes passed every judged rule.")
    lines.append("")
    lines.append("By rule (strokes passed of strokes judged):")
    for number, key, title in RULES:
        r = summary["rules"][key]
        judged = r["pass"] + r["fail"]
        if judged == 0:
            notes = {x["note"] for s in strokes for x in s["rules"] if x["key"] == key and x["note"]}
            lines.append(f"  {number} {title:<16} not judged{(' - ' + sorted(notes)[0]) if notes else ''}")
            continue
        tally = f"{r['pass']}/{judged}"
        colour = c["grn"] if r["fail"] == 0 else c["red"]
        line = f"  {number} {title:<16} {colour}{tally:<6}{c['rst']}"
        if r["fail"]:
            misses = Counter()
            for s in strokes:
                rule = next(x for x in s["rules"] if x["key"] == key)
                for chk in rule["checks"]:
                    if not chk["ok"]:
                        misses[chk["name"]] += 1
            top = ", ".join(f"{name} ({n})" for name, n in misses.most_common(2))
            line += f" missed: {top}"
        lines.append(line)

    if detail:
        lines.append("")
        lines.append("Stroke detail:")
        for s in strokes:
            lines.append(f"  Stroke {s['number']} at {_clock(s['t_catch'])}: drive {s['drive_s']:g} s, "
                         f"recovery {s['recovery_s']:g} s, length {s['length_cm']:g} cm")
            for r in s["rules"]:
                if r["status"] == "skip":
                    lines.append(f"    {r['number']} {r['title']}: not judged ({r['note']})")
                    continue
                checks = "; ".join(
                    f"{x['name']} {('-' if x['value'] is None else format(x['value'], 'g'))} "
                    f"(want {x['target']}){'' if x['ok'] else ' X'}"
                    for x in r["checks"]
                )
                status = "pass" if r["status"] == "pass" else "FAIL"
                note = f" [{r['note']}]" if r["note"] else ""
                lines.append(f"    {r['number']} {r['title']}: {status} - {checks}{note}")
    else:
        lines.append("")
        lines.append(f"{c['dim']}Run with --detail for every measured angle.{c['rst']}")
    return "\n".join(lines)
