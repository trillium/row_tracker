"""The terminal report: a pass/fail grid per stroke, then each rule's misses."""

from __future__ import annotations

import os
import statistics
import sys
from collections import Counter

from .head import NECK_FROM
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


def _deg(v: float | None) -> str:
    return "-" if v is None else f"{v:+.0f}°"


def _median(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def posture_lines(strokes: list[dict]) -> list[str]:
    """The posture measures (rowform.posture) as the median stroke, for the report."""
    rows = [s["posture"] for s in strokes if s.get("posture")]
    if not rows:
        return []

    def med(*path: str) -> str:
        vals = []
        for p in rows:
            v = p
            for key in path:
                v = v.get(key) if isinstance(v, dict) else None
            vals.append(v)
        return _deg(_median(vals))

    lines = [f"Posture, median of {len(rows)} stroke{'' if len(rows) == 1 else 's'} (measured, not judged):",
             f"  {'':<13}{'catch':<9}{'finish':<9}over the stroke",
             f"  {'Torso hinge':<13}{med('catch', 'hinge'):<9}{med('finish', 'hinge'):<9}"
             f"{med('hinge_back_most')} to {med('hinge_forward_most')}",
             f"  {'Neck':<13}{med('catch', 'neck'):<9}{med('finish', 'neck'):<9}most forward {med('neck_forward_most')}",
             f"  {'Back curve':<13}{med('catch', 'back'):<9}{med('finish', 'back'):<9}roundest {med('back_roundest')}",
             "  hinge + toward the feet, - leaning back; neck + head forward of the torso line;",
             "  back + rounded, - arched; - where that part was not seen"]
    heads = [p.get("head") or {} for p in rows]
    tilts = [h.get("tilt") for h in heads if h.get("tilt") is not None]
    diffs = [h.get("diff") for h in heads if h.get("diff") is not None]
    if tilts:
        shown = _median(diffs)
        against = "the row's level is not set yet" if shown is None else (
            "level with this row" if round(shown) == 0 else
            f"{abs(shown):.0f}\u00b0 {'lower' if shown > 0 else 'higher'} than this row")
        lines.append(f"  Head tilt {_deg(_median(tilts))}, {against}")
        lines.append("  head + nose below the ear; compared with this row's own level, never a fixed angle")
    if any(p.get("neck_from") == NECK_FROM for p in rows):
        lines.append("  neck read again by RTMPose whole-body at the catch, the finish and its most forward picture")
    return lines


def stroke_posture_line(p: dict) -> str:
    c, f = p.get("catch", {}), p.get("finish", {})
    line = (f"Posture: hinge catch {_deg(c.get('hinge'))} finish {_deg(f.get('hinge'))} "
            f"({_deg(p.get('hinge_back_most'))} to {_deg(p.get('hinge_forward_most'))}); "
            f"neck catch {_deg(c.get('neck'))} finish {_deg(f.get('neck'))}; "
            f"back catch {_deg(c.get('back'))} finish {_deg(f.get('back'))} (roundest {_deg(p.get('back_roundest'))})")
    head = p.get("head") or {}
    if head.get("tilt") is not None:
        diff = head.get("diff")
        against = "" if diff is None else (
            ", level with this row" if round(diff) == 0 else
            f", {abs(diff):.0f}\u00b0 {'lower' if diff > 0 else 'higher'} than this row")
        line += f"; head {_deg(head['tilt'])}{against}"
    return line


def render(session: dict, detail: bool = False, color: bool = False) -> str:
    """Text report for a session dict (Session.to_dict(), or a joined row's)."""
    if str(session.get("format", "")).startswith("rowform-session/2"):
        return render_joined(session, detail, color)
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

    posture = posture_lines(strokes)
    if posture:
        lines.append("")
        lines += posture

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
            if s.get("posture"):
                lines.append("    " + stroke_posture_line(s["posture"]))
    else:
        lines.append("")
        lines.append(f"{c['dim']}Run with --detail for every measured angle.{c['rst']}")
    return "\n".join(lines)


_SHORT_FRONT = {"lr_timing": "L-R time", "knees_in_line": "Knees", "hands_level": "Hands"}


def _front_cell(stroke: dict, key: str, width: int, c: dict[str, str]) -> str:
    view = stroke["views"]["front45"]
    status = next(r["status"] for r in view["rules"] if r["key"] == key) if view else "skip"
    return _cell(status, width, c)


def _left_out(n: int) -> str:
    return f"{n} camera stroke{'' if n == 1 else 's'} the PM5 did not count"


def render_joined(session: dict, detail: bool = False, color: bool = False) -> str:
    """Text report for a `rowform-session/2` row: the PM5 stroke and both views' verdicts per stroke."""
    from .join.front import FRONT_RULES
    from .tri.angles import THREE_D_RULES

    c = _colors(color)
    strokes, summary, sync = session["strokes"], session["summary"], session["sync"]
    cam = session["views"]["side"]["camera"]
    lines = [f"Rowing form - joined row (recorded {session['recorded_at'][:16].replace('T', ' ')})"]
    if session.get("row"):
        lines.append(f"Logged row: {session['row']}")
    if session.get("bridge_session") is not None:
        lines.append(f"PM5 session: {session['bridge_session']}")
    pm5 = sync.get("pm5", {})
    left_out = session.get("camera_only", [])
    side_line = (f"Side camera: {cam['side']} side toward the camera, {cam['seconds']:g} s analysed, "
                 f"{summary['strokes']} complete stroke{'' if summary['strokes'] == 1 else 's'}")
    if summary.get("counted_by") == "pm5":
        side_line += " matched to a PM5 stroke"
        if left_out:
            side_line += f"; {_left_out(len(left_out))} listed apart"
    else:
        side_line += f", {summary['matched_to_pm5']} matched to a PM5 stroke"
    lines.append(side_line)
    off = sync.get("front45_offset")
    if off:
        lines.append(f"Front-left camera: stamps {off['offset_s'] * 1000:+.0f} ms against the side camera "
                     f"({off['votes']} joints, correlation {off['correlation']:g}); "
                     f"{sync['paired_frames']} frames paired within {sync['pair_tolerance_s'] * 1000:g} ms")
    else:
        lines.append("Front-left camera: not judged")
    angles = session["views"]["side"].get("angles") or {}
    if angles.get("angles") == "both cameras":
        lines.append(f"Angles: from the side view built out of both cameras (they face {angles['side_deg']:g} and "
                     f"{angles['front45_deg']:g} deg from square to the rower's right)")
    elif angles.get("angles") == "side camera" and "side_deg" in angles:
        lines.append(f"Angles: from the side camera, {abs(angles['side_deg']):g} deg from square")
    if "lag_catch_s" in pm5:
        lines.append(f"PM5 lag: {pm5['lag_catch_s']:+.2f} s from the catch, {pm5['lag_finish_s']:+.2f} s from the "
                     f"finish (stroke pairing followed the {pm5['anchor']}, spread {pm5['spread_s']:g} s)")
    for w in session.get("warnings", []):
        lines.append(f"{c['yel']}Note: {w}{c['rst']}")
    if not strokes:
        return "\n".join(lines)

    lines.append("")
    head = f"{'Stroke':<7}{'PM5':<6}{'Time':<8}{'Rate':<6}" + "".join(f"{n} {_SHORT[k]:<9}" for n, k, _ in RULES)
    head += "".join(f"{n} {_SHORT_FRONT[k]:<9}" for n, k, _ in FRONT_RULES) + "Result"
    lines.append(head)
    for s in strokes:
        side = s["views"]["side"]
        pm = s["pm5"]["stroke"] if s["pm5"] else "-"
        row = f"{s['number']:<7}{pm!s:<6}{_clock(side['t_catch']):<8}{side['rate_spm']:<6g}"
        for _, key, _ in RULES:
            status = next(r["status"] for r in side["rules"] if r["key"] == key)
            row += "  " + _cell(status, 9, c)
        for _, key, _ in FRONT_RULES:
            row += "   " + _front_cell(s, key, 9, c)
        row += f"{c['grn']}PASS{c['rst']}" if s["passed"] else f"{c['red']}FAIL{c['rst']}"
        lines.append(row)

    if left_out:
        lines.append("")
        lines.append(f"Left out and not judged, {_left_out(len(left_out))}:")
        lines.append(f"  {'Time':<8}{'Rate':<6}Length")
        for x in left_out:
            lines.append(f"  {_clock(x['t_catch']):<8}{x['rate_spm']:<6g}{x['length_cm']:g} cm")

    lines.append("")
    lines.append(f"{summary['passed']} of {summary['strokes']} strokes passed every judged rule in every view.")
    lines.append("")
    lines.append("By rule (strokes passed of strokes judged):")
    for number, key, title in RULES + FRONT_RULES + THREE_D_RULES:
        r = summary["rules"][key]
        judged = r["pass"] + r["fail"]
        if judged == 0 and (number, key, title) in THREE_D_RULES:
            continue  # rule 11 exists only where both cameras were placed
        if judged == 0:
            lines.append(f"  {number:<2} {title:<18} not judged")
            continue
        tally = f"{r['pass']}/{judged}"
        colour = c["grn"] if r["fail"] == 0 else c["red"]
        timers = [f"the {by} on {n}" for by, n in r.get("timed_by", {}).items() if n]
        said = [f"timed by {' and '.join(timers)}"] if timers else []
        if r.get("rested"):
            said.append(f"not judged on {r['rested']} the rower rested after")
        if said:
            lines.append(f"  {number:<2} {title:<18} {colour}{tally:<8}{c['rst']}{'; '.join(said)}")
            continue
        lines.append(f"  {number:<2} {title:<18} {colour}{tally}{c['rst']}")

    posture = posture_lines([s["views"]["side"] for s in strokes])
    if posture:
        lines.append("")
        lines += posture

    if detail:
        lines.append("")
        lines.append("Stroke detail:")
        for s in strokes:
            side = s["views"]["side"]
            lines.append(f"  Stroke {s['number']} at {_clock(side['t_catch'])}: drive {side['drive_s']:g} s, "
                         f"recovery {side['recovery_s']:g} s, length {side['length_cm']:g} cm")
            if s["pm5"]:
                p = s["pm5"]
                lines.append(f"    PM5 stroke {p['stroke']}: drive {p['drive_time_s']} s, "
                             f"recovery before it {p['recovery_time_s']} s, "
                             f"length {p['drive_length_m']} m, peak {p['peak_force_lbf']} lbf, "
                             f"force flags {','.join(p['flags']) if p['flags'] else '-'}")
            for view in ("side", "front45"):
                v = s["views"][view]
                for r in v["rules"] if v else []:
                    if r["status"] == "skip":
                        lines.append(f"    {r['number']} {r['title']}: not judged ({r['note']})")
                        continue
                    checks = "; ".join(
                        f"{x['name']} {('-' if x['value'] is None else format(x['value'], 'g'))} "
                        f"(want {x['target']}){'' if x['ok'] else ' X'}" for x in r["checks"])
                    lines.append(f"    {r['number']} {r['title']}: {'pass' if r['status'] == 'pass' else 'FAIL'} - {checks}")
            if side.get("posture"):
                lines.append("    " + stroke_posture_line(side["posture"]))
    else:
        lines.append("")
        lines.append(f"{c['dim']}Run with --detail for every measured value.{c['rst']}")
    return "\n".join(lines)
