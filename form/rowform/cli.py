"""Command line for the form checker; row.sh runs it as `row form ...`."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import daily
from .hub import BRIDGE_FEED, CAMERA_URL, LOCAL_PORT, TLS_PORT
from .kinematics import compute
from .report import render, stroke_line, stroke_panel, use_color
from .rules import score
from .session import (
    DEFAULT_SESSIONS_DIR,
    Session,
    camera_info,
    file_time,
    link_row,
    local_now,
    save,
    view_warnings,
)
from .strokes import segment
from .track import JOINT_NAMES, PoseTrack, TrackBuilder, read_csv, write_csv

# How much recent video the live view re-scores to find the stroke that just
# finished: long enough for two slow strokes.
LIVE_WINDOW_S = 15.0


def analyse(track: PoseTrack, side: str | None, source: str, model: str, recorded_at: str,
            rows_file: str | None) -> Session:
    k = compute(track, side)
    if not np.isfinite(k.cm_per_px):
        raise SystemExit("No rower to measure in the video: are the hands, shoulders and hips in frame?")
    strokes = segment(k.handle_cm)
    results = score(k, strokes)
    return Session(
        recorded_at=recorded_at,
        source=source,
        model=model,
        camera=camera_info(k),
        strokes=results,
        warnings=view_warnings(k, len(results)),
        row=link_row(recorded_at, rows_file),
    )


def _finish(session: Session, track: PoseTrack, args: argparse.Namespace) -> None:
    data = session.to_dict()
    if args.json:
        print(json.dumps(data, indent=1))
    else:
        print(render(data, detail=args.detail, color=use_color()))
    if not args.no_save:
        path = save(session, args.sessions_dir)
        if getattr(args, "save_track", True):
            write_csv(track, path.with_suffix(".pose.csv"))
        if not args.json:
            print(f"\nSaved {path}")


def cmd_video(args: argparse.Namespace) -> None:
    from .pose import Crop, PoseExtractor, video_frames

    crop = Crop.parse(args.crop) if args.crop else None
    builder = None
    frames = 0
    with PoseExtractor(args.model, outline=True) as extractor:
        for t, frame in video_frames(args.path, args.start, args.end, crop):
            if builder is None:
                h, w = frame.shape[:2]
                builder = TrackBuilder(w, h, {"source": Path(args.path).name, "model": args.model})
            builder.add(t, extractor.process(t, frame), extractor.back)
            frames += 1
            if frames % 150 == 0:
                print(f"  ... {t:.0f} s read", file=sys.stderr, flush=True)
    if builder is None:
        raise SystemExit(f"No frames read from {args.path}")
    track = builder.build()
    session = analyse(track, args.side, Path(args.path).name, args.model,
                      args.at or file_time(args.path), args.rows_file)
    _finish(session, track, args)
    if args.annotate:
        annotate(args.path, track, session, args.annotate, args.start, args.end, crop)
        print(f"Annotated video: {args.annotate}")


def cmd_track(args: argparse.Namespace) -> None:
    track = read_csv(args.path)
    session = analyse(track, args.side, track.meta.get("source", Path(args.path).name),
                      track.meta.get("model", "saved track"), args.at or file_time(args.path), args.rows_file)
    args.save_track = False
    _finish(session, track, args)


def cmd_live(args: argparse.Namespace) -> None:
    import cv2

    from .overlay import GREEN, RED, YELLOW, draw_panel, draw_pose, side_points
    from .pose import Crop, PoseExtractor, camera_frames, camera_source

    crop = Crop.parse(args.crop) if args.crop else None
    source = camera_source(args.camera)
    recorded_at = local_now()
    builder = None
    reported_until = -1.0
    count = 0
    last_lines = ["Row when ready - strokes are scored as they finish"]
    last_color = YELLOW
    color = use_color()
    print("Live form check: press q in the video window (or Ctrl-C) to stop.", flush=True)
    try:
        with PoseExtractor(args.model) as extractor:
            for t, frame in camera_frames(source, crop, args.seconds):
                if builder is None:
                    h, w = frame.shape[:2]
                    builder = TrackBuilder(w, h, {"source": f"camera {args.camera}", "model": args.model})
                lm = extractor.process(t, frame)
                builder.add(t, lm)
                # Re-score the recent window twice a second; report strokes not yet shown.
                if len(builder) % 15 == 0 and t > 3.0:
                    tail = builder.build_tail(LIVE_WINDOW_S)
                    try:
                        k = compute(tail, args.side)
                        found = score(k, segment(k.handle_cm))
                    except ValueError:
                        found = []
                    for s in found:
                        if s.t_catch > reported_until + 0.3:
                            count += 1
                            s.number = count
                            reported_until = s.t_catch
                            print(stroke_line(s, color), flush=True)
                            last_lines = stroke_panel(s)
                            last_color = GREEN if s.passed else RED
                if not args.no_window:
                    if lm is not None:
                        side = args.side or _visible_side(lm)
                        draw_pose(frame, side_points(lm[:, 0:2], JOINT_NAMES, side))
                    draw_panel(frame, [
                        (f"Strokes scored: {count}", YELLOW),
                        *[(text, last_color) for text in last_lines],
                        ("q: stop and show the report", YELLOW),
                    ])
                    cv2.imshow("row form", frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        if not args.no_window:
            cv2.destroyAllWindows()
    if builder is None or len(builder) < 2:
        raise SystemExit("No video came from the camera.")
    track = builder.build()
    print()
    session = analyse(track, args.side, f"camera {args.camera}", args.model, recorded_at, args.rows_file)
    _finish(session, track, args)


def _visible_side(landmarks: np.ndarray) -> str:
    vis = {side: np.nanmean([landmarks[JOINT_NAMES.index(f"{side}_{j}"), 2] for j in ("shoulder", "hip", "knee", "ankle")])
           for side in ("left", "right")}
    return "left" if vis["left"] >= vis["right"] else "right"


def cmd_report(args: argparse.Namespace) -> None:
    if args.session:
        path = Path(args.session)
    else:
        # The folder also holds other JSON files (a row's moments), so only sessions count.
        found = {p: json.loads(p.read_text()) for p in sorted(Path(args.sessions_dir).glob("*.json"))}
        found = {p: d for p, d in found.items() if str(d.get("format", "")).startswith("rowform-session/")}
        if not found:
            raise SystemExit(f"No saved sessions in {args.sessions_dir}")
        path = max(found, key=lambda p: found[p].get("recorded_at", ""))
    data = json.loads(path.read_text())
    print(render(data, detail=args.detail, color=use_color()))


def cmd_today(args: argparse.Namespace) -> None:
    day = args.day or local_now()[:10]
    line = daily.summary_line(args.sessions_dir, day)
    print(line or f"No form sessions recorded on {day}.")


def cmd_join(args: argparse.Namespace) -> None:
    from .hub.rowjoin import join_stretches
    from .join.session import save as save_joined

    try:
        session = join_stretches([Path(p) for p in args.side], [Path(p) for p in args.front],
                                 [Path(p) for p in args.pm5], args.rows_file)
    except ValueError as exc:
        raise SystemExit(str(exc))
    data = session.to_dict()
    print(json.dumps(data, indent=1) if args.json else render(data, detail=args.detail, color=use_color()))
    if not args.no_save:
        path = save_joined(session, args.sessions_dir)
        if not args.json:
            print(f"\nSaved {path}")


def cmd_clip(args: argparse.Namespace) -> None:
    import cv2

    from .clip import job
    from .clip.footage import ClipError

    # The lowest priority: a row being filmed comes first. Set, not added: macOS refuses os.nice at 20.
    os.setpriority(os.PRIO_PROCESS, 0, 20)
    cv2.setNumThreads(2)
    try:
        made = job.make(Path(args.sessions_dir), args.row, args.start, args.end, args.fill, args.room_too)
    except ClipError as exc:
        raise SystemExit(str(exc))
    print("\n".join(made.lines()))


def cmd_review(args: argparse.Namespace) -> None:
    import cv2

    from .clip.footage import ClipError
    from .review import job
    from .review.files import ReviewError

    # The lowest priority: a row being filmed comes first. Set, not added: macOS refuses os.nice at 20.
    os.setpriority(os.PRIO_PROCESS, 0, 20)
    cv2.setNumThreads(2)
    try:
        made = job.make(Path(args.sessions_dir), args.row, args.footage)
    except (ReviewError, ClipError) as exc:
        raise SystemExit(str(exc))
    print("\n".join(made.lines()))


def cmd_coach(args: argparse.Namespace) -> None:
    from datetime import datetime

    from .coach import store

    sessions = Path(args.sessions_dir)
    if args.action in ("link", "revoke") and not args.name:
        raise SystemExit(f"row form coach {args.action} needs the coach's name")
    try:
        if args.action == "link":
            token, link = store.make_link(sessions, args.name)
            where = f"/coach/{token}"
            try:
                from .hub import TLS_PORT
                from .hub.server import tailnet_name_and_ip

                where = f"https://{tailnet_name_and_ip()[0]}:{TLS_PORT}{where}"
            except Exception:  # no tailscale here: the path alone, to put after the hub's address
                pass
            print(f"{where}\nfor {link['name']}, good until {datetime.fromtimestamp(link['expires_at']):%Y-%m-%d}. "
                  "This is the only time the link is shown.")
        elif args.action == "revoke":
            print(f"ended {store.revoke(sessions, args.name)} link(s) named {args.name}")
        else:
            for l in store.listing(sessions):
                when = lambda t: "never" if not t else datetime.fromtimestamp(t).strftime("%Y-%m-%d")
                print(f"{l['name']:<20} {l['state']:<8} made {when(l['created_at'])} expires {when(l['expires_at'])} "
                      f"first visit {when(l['first_visit'])}")
    except store.CoachError as exc:
        raise SystemExit(str(exc))


def cmd_voice(args: argparse.Namespace) -> None:
    import socket

    from .voice import HOST, VoiceError, gather, job

    if socket.gethostname().split(".")[0] != HOST:
        raise SystemExit(f"row form voice runs only on {HOST}, where the videos and strokes are")
    # A row being filmed comes first. Set, not added: the hub starts this at 20 already, where macOS
    # refuses os.nice.
    os.setpriority(os.PRIO_PROCESS, 0, 20)
    sessions = Path(args.sessions_dir)
    try:
        if args.gather_only:
            manifest = gather.gather(sessions, gather.find_row(sessions, args.row), args.source)
            print(f"{len(manifest['files'])} recordings of row {manifest['row']} copied"
                  + ("" if manifest["complete"] else ", more may come"))
            return
        made = job.make(sessions, args.row, args.view, args.clip,
                        tuple(i for i in args.drop.split(",") if i), None if args.no_gather else args.source)
    except (VoiceError, OSError, TimeoutError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(str(exc))
    print("\n".join(made.lines()))


def cmd_clip_outline(args: argparse.Namespace) -> None:
    from .clip import machine
    from .clip.footage import ClipError, Footage, find_video, parse_time

    try:
        film = Footage(find_video(Path(args.sessions_dir), args.row))
        numbers = film.between(parse_time(args.at, film.ms[0]), float("inf"))
        if not len(numbers):
            raise ClipError(f"no picture at {args.at}: the video runs {film.seconds.max():.0f} s")
        image = next(film.pictures(numbers[:1]))[1]
        if args.picture:
            import cv2

            cv2.imwrite(args.picture, image)
            print(f"Picture to trace on: {args.picture}")
        if args.outline:
            path = machine.save(Path(args.sessions_dir), args.name or film.path.stem,
                                json.loads(Path(args.outline).read_text()), image)
            print(f"Kept the outline at {path}")
    except (ClipError, ValueError) as exc:
        raise SystemExit(str(exc))


def cmd_hub(args: argparse.Namespace) -> None:
    import asyncio
    import logging
    import socket

    from .hub import server

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    sessions = Path(args.sessions_dir)
    if args.action == "cert":
        dns, _ = server.tailnet_name_and_ip()
        server.renew_cert(dns)
        print(f"Certificate for {dns} written to {server.CERT_DIR}")
    elif args.action == "rescore":
        from .hub.pipeline import rescore

        rescore(Path(args.target), sessions, keep=args.keep)
    elif args.action == "keep":
        from .hub.keep import keep_stream

        keep_stream(Path(args.target), sessions)
    else:
        from .voice import HOST, gather

        voice = gather.start_gather if socket.gethostname().split(".")[0] == HOST else None
        hub = server.Hub(sessions, keep=args.keep, camera_url=None if args.no_verdicts else args.camera_url,
                         voice=voice, review=args.review)
        try:
            asyncio.run(server.serve(hub, args.bridge, args.port, args.tls_port, args.local_only))
        except KeyboardInterrupt:
            pass


def cmd_export(args: argparse.Namespace) -> None:
    from .hub.export import export, spools_in

    try:
        spools = spools_in(Path(args.target))
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))
    failed = 0
    for spool in spools:
        try:
            done = export(spool, Path(args.sessions_dir), Path(args.out) if args.out else None)
        except Exception as exc:  # one broken stream must not stop the folder's others
            print(f"{spool.stem}: not exported: {exc}", file=sys.stderr, flush=True)
            failed += 1
            continue
        print(done.line(), flush=True)
    if failed:
        raise SystemExit(f"{failed} of {len(spools)} not exported")


def cmd_keep(args: argparse.Namespace) -> None:
    from .hub.export import spools_in, video_dir
    from .hub.keep import keep_copy

    try:
        spools = spools_in(Path(args.target))
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))
    out = Path(args.out) if args.out else video_dir(Path(args.sessions_dir))
    failed = 0
    for spool in spools:
        try:
            done = keep_copy(spool, out)
        except Exception as exc:  # one broken stream must not stop the folder's others
            print(f"{spool.stem}: not kept: {exc}", file=sys.stderr, flush=True)
            failed += 1
            continue
        print(f"{spool.stem}: {done.frames} pictures, {done.bytes / 1e6:.1f} MB, checked -> {done.video}", flush=True)
    if failed:
        raise SystemExit(f"{failed} of {len(spools)} not kept")


def cmd_reread(args: argparse.Namespace) -> None:
    import logging

    from .reread import job
    from .reread.readers import TEACHERS, open_teacher

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    models = tuple(args.models.split(",")) if args.models else job.MODELS
    unknown = [m for m in models if m not in TEACHERS]
    if unknown:
        raise SystemExit(f"unknown model {', '.join(unknown)}; the teachers are {', '.join(TEACHERS)}")
    try:
        done = job.run(Path(args.sessions_dir), open_teacher, models, args.stride, args.row)
    except job.Busy as exc:
        print(f"{exc}: nothing started", flush=True)
        return
    for record in done:
        print(record, flush=True)


def annotate(video: str, track: PoseTrack, session: Session, out: str, start: float,
             end: float | None, crop) -> None:
    """Writes the video again with the tracked side drawn and each stroke's verdict."""
    import cv2

    from .overlay import GREEN, RED, YELLOW, draw_panel, draw_pose, side_points
    from .pose import video_frames

    k = compute(track, session.camera["side"])
    writer = None
    strokes = session.strokes
    for i, (t, frame) in enumerate(video_frames(video, start, end, crop)):
        if i >= len(track):
            break
        if writer is None:
            h, w = frame.shape[:2]
            fps = session.camera["fps"] or 30.0
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        draw_pose(frame, side_points(track.xy[i], JOINT_NAMES, k.side))
        angles = (("knee", k.knee[i], ".0f"), ("torso", k.lean[i], "+.0f"), ("elbow", k.elbow[i], ".0f"))
        lines = [("  ".join(f"{n} {format(x, f) if np.isfinite(x) else '-'}" for n, x, f in angles), YELLOW)]
        done = [s for s in strokes if s.t_next_catch <= track.t[i]]
        current = next((s for s in strokes if s.t_catch <= track.t[i] < s.t_next_catch), None)
        if current is not None:
            phase = "drive" if track.t[i] < current.t_finish else "recovery"
            lines.append((f"stroke {current.number}: {phase}", YELLOW))
        if done:
            last = done[-1]
            lines += [(text, GREEN if last.passed else RED) for text in stroke_panel(last)]
        draw_panel(frame, lines)
        writer.write(frame)
    if writer is not None:
        writer.release()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="row form",
        description="Rowing form checker: side-view pose, each stroke scored pass/fail on seven rules.",
    )
    p.add_argument("--sessions-dir", default=str(DEFAULT_SESSIONS_DIR), help=argparse.SUPPRESS)
    p.add_argument("--rows-file", default=None, help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="command", required=True)

    def scoring(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--side", choices=["left", "right"], help="body side facing the camera (default: detected)")
        sp.add_argument("--detail", action="store_true", help="print every measured angle for every stroke")
        sp.add_argument("--json", action="store_true", help="print the session as JSON instead of the report")
        sp.add_argument("--no-save", action="store_true", help="do not save the session")
        sp.add_argument("--at", help="when the rowing happened (ISO 8601), to link the session to a logged row")

    v = sub.add_parser("video", help="score a recorded side-view video")
    v.add_argument("path")
    v.add_argument("--start", type=float, default=0.0, help="start at this many seconds")
    v.add_argument("--end", type=float, default=None, help="stop at this many seconds")
    v.add_argument("--crop", help="x,y,width,height in pixels: score only this part of the frame")
    v.add_argument("--model", default="heavy", choices=["lite", "full", "heavy"], help="pose model (default heavy)")
    v.add_argument("--annotate", metavar="OUT.mp4", help="also write the video with the pose and verdicts drawn")
    scoring(v)
    v.set_defaults(func=cmd_video)

    lv = sub.add_parser("live", help="score strokes live from a camera")
    lv.add_argument("--camera", default="0",
                    help="camera number (default 0), or a stream address such as a phone camera app's rtsp:// URL")
    lv.add_argument("--crop", help="x,y,width,height in pixels")
    lv.add_argument("--model", default="full", choices=["lite", "full", "heavy"], help="pose model (default full)")
    lv.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    lv.add_argument("--no-window", action="store_true", help="no preview window; stop with Ctrl-C")
    scoring(lv)
    lv.set_defaults(func=cmd_live)

    tr = sub.add_parser("track", help="re-score a saved pose track (.pose.csv)")
    tr.add_argument("path")
    scoring(tr)
    tr.set_defaults(func=cmd_track)

    rp = sub.add_parser("report", help="print a saved session's report (default: the latest)")
    rp.add_argument("session", nargs="?")
    rp.add_argument("--detail", action="store_true")
    rp.set_defaults(func=cmd_report)

    jn = sub.add_parser("join", help="join a row's side and front-left pose tracks with the PM5's strokes")
    jn.add_argument("side", nargs="+", help="the side view's .pose.csv from the hub, one per stretch of the row")
    jn.add_argument("--front", nargs="+", default=[], help="the front-left view's .pose.csv, one per stretch")
    jn.add_argument("--pm5", nargs="+", default=[],
                    help="the row's stroke messages (.strokes.jsonl, saved by the hub), one or more logs")
    jn.add_argument("--json", action="store_true", help="print the session as JSON instead of the report")
    jn.add_argument("--detail", action="store_true")
    jn.add_argument("--no-save", action="store_true", help="do not save the session")
    jn.set_defaults(func=cmd_join)

    ex = sub.add_parser("export", help="copy a camera hub recording into an MP4, with each picture's hub time beside it")
    ex.add_argument("target", help="a stream's .spool or its .json (sessions/.spool), or a folder of them")
    ex.add_argument("--out", help="folder for <name>.mp4 and <name>.timestamps.txt (default: sessions/video)")
    ex.set_defaults(func=cmd_export)

    kp = sub.add_parser("keep", help="copy a camera hub recording into a small, checked MP4 (HEVC), leaving the spool")
    kp.add_argument("target", help="a stream's .spool or its .json (sessions/.spool), or a folder of them")
    kp.add_argument("--out", help="folder for <name>.mp4, .timestamps.txt and .json (default: sessions/video)")
    kp.set_defaults(func=cmd_keep)

    rr = sub.add_parser("reread", help="read each kept row's videos again with the slow pose models (overnight) "
                                       "and write their median as a teacher track")
    rr.add_argument("--models", help="comma-separated, default rtmpose-x,rtmw-x,vitpose-l")
    rr.add_argument("--stride", type=int, default=2, help="read every Nth picture (default 2)")
    rr.add_argument("--row", help="only the row whose side stream's name starts with this stamp, e.g. 20261222T201936")
    rr.set_defaults(func=cmd_reread)

    td = sub.add_parser("today", help="one-line summary of a day's sessions")
    td.add_argument("--day", help="YYYY-MM-DD (default today)")
    td.set_defaults(func=cmd_today)
    cl = sub.add_parser("clip", help="a silent video of a stretch of a kept row with the room removed, the machine kept")
    cl.add_argument("row", help="the kept row's stamp (20261222T201936) or front-left video")
    cl.add_argument("start", help="seconds into the video (395.4), M:SS (6:35) or a clock time (20:26:12)")
    cl.add_argument("end", help="the same forms as start")
    cl.add_argument("--fill", default="black", help="what replaces the room: black (default), blur, or a picture file")
    cl.add_argument("--room-too", action="store_true", help="also write the removed room alone")
    cl.set_defaults(func=cmd_clip)

    rv = sub.add_parser("review", help="rank a joined row's strokes by fault for a coach and cut clips of the worst")
    rv.add_argument("row", help="the row's stamp (20261227T130443) or its joined session")
    rv.add_argument("--footage", default="video", choices=["video", "skeleton", "none"],
                    help="video: 3-second clips of the 12 worst strokes from each kept video (default); "
                         "skeleton: their bodies as points at 30 a second; none: the ranking only")
    rv.set_defaults(func=cmd_review)

    co = sub.add_parser("coach", help="private links to the coach review page (/coach/<link> on the hub)")
    co.add_argument("action", choices=["link", "revoke", "list"], help="link: a new 30-day link; revoke: end it")
    co.add_argument("name", nargs="?", help="the coach's name, for link and revoke")
    co.set_defaults(func=cmd_coach)

    vo = sub.add_parser("voice", help="a kept row's video with its sound rebuilt from the Talon and Handy recordings")
    vo.add_argument("row", help="the row's stamp (20261223T153559) or one of its videos'")
    which = vo.add_mutually_exclusive_group()
    which.add_argument("--view", default="side", choices=["side", "front45"], help="the kept video (default side)")
    which.add_argument("--clip", metavar="FILE", help="a video `row form clip` made, instead of the whole row")
    vo.add_argument("--drop", default="", metavar="IDS", help="leave these clips out: ids from the .voice.json, comma-separated")
    vo.add_argument("--from", dest="source", default="macbook", help="the computer that recorded (default macbook)")
    vo.add_argument("--no-gather", action="store_true", help="mix what was already copied")
    vo.add_argument("--gather-only", action="store_true", help="only copy the recordings and read the clock (the hub does this)")
    vo.set_defaults(func=cmd_voice)

    co = sub.add_parser("clip-outline", help="keep a traced machine outline for a camera placement (once per placement)")
    co.add_argument("row", help="a kept row filmed from that placement")
    co.add_argument("at", help="the moment to trace on, in clip's time forms")
    co.add_argument("outline", nargs="?", help='JSON: {"parts": [{"name", "kind": "fixed"|"seat", "poly"}]} in its pixels')
    co.add_argument("--name", help="what to call the outline (default: the video's name)")
    co.add_argument("--picture", help="write the moment's picture here, to trace on")
    co.set_defaults(func=cmd_clip_outline)

    hb = sub.add_parser("hub", help="the camera hub: laptop cameras in, private pose tracks out")
    hb.add_argument("action", nargs="?", default="run", choices=["run", "cert", "rescore", "keep"],
                    help="run the hub (default); cert: renew its tailnet certificate; rescore: re-run a stream's pose track (a kept video's too); keep: copy a re-scored stream small and delete its spool")
    hb.add_argument("target", nargs="?", help="rescore, keep: the stream's .json file in sessions/.spool (rescore also takes a kept video's in sessions/video)")
    hb.add_argument("--keep", default="compressed", choices=["none", "week", "all", "compressed"],
                    help="video after the re-score: compressed (default) keeps a small checked copy and deletes the "
                         "spool, none deletes it after the export, week keeps the spool 7 days, all keeps it")
    hb.add_argument("--review", default="video", choices=["video", "skeleton", "none"],
                    help="after a row is joined and kept, rank its strokes (sessions/<row>-hub-review.json) and cut "
                         "3-second clips of the 12 worst from each kept video (video, default) or save their bodies "
                         "as points (skeleton); none writes no review")
    hb.add_argument("--port", type=int, default=LOCAL_PORT, help="loopback port (default 8767)")
    hb.add_argument("--tls-port", type=int, default=TLS_PORT, help="HTTPS port on the tailnet address (default 8766)")
    hb.add_argument("--bridge", default=BRIDGE_FEED, help="the bridge feed that says the PM5 is connected")
    hb.add_argument("--camera-url", default=CAMERA_URL,
                    help="where each stroke's live verdicts go: the bridge's PUT /api/form/camera on its tailnet address")
    hb.add_argument("--no-verdicts", action="store_true", help="send no live verdicts to the bridge")
    hb.add_argument("--local-only", action="store_true", help="no HTTPS port")
    hb.set_defaults(func=cmd_hub)
    return p


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"video", "live", "track", "report", "today", "hub", "join", "export", "keep", "reread", "review", "coach", "clip", "clip-outline", "voice", "-h", "--help"}
    # `row form clip.mp4` is short for `row form video clip.mp4`.
    first = next((i for i, a in enumerate(argv) if not a.startswith("--")
                  and (i == 0 or argv[i - 1] not in ("--sessions-dir", "--rows-file"))), None)
    if first is not None and argv[first] not in commands:
        argv.insert(first, "track" if argv[first].endswith(".csv") else "video")
    args = build_parser().parse_args(argv)
    args.func(args)
