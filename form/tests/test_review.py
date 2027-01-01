"""Intent (ROT-180 part review-builder): after each filmed row's join the hub writes `<row>-hub-review.json`
(`rowform-review/1`) with, for every counted stroke, its ten verdicts, catch back curve (the live 3D bend where
trusted, else the side re-score's mask curve), hinge and neck, the PM5's split, rate, drive and recovery times,
drive length, forces and flags, and its place in both kept videos; a fault score (failed checks plus a rounded
catch); the row's 12 worst strokes; and, with footage `video`, a 3-second H.264 720p clip of each from each kept
video, or with `skeleton` each one's body points at 30 a second. `row form review ROW` rebuilds one row.

Rows are the repository's real Navy pose readings joined with real PM5 stroke messages (fixtures/README.md); the
kept videos are its real Navy finish photograph stamped on the joined row's own clock."""

import json
import sqlite3
from fractions import Fraction
import time

import av
import cv2
import numpy as np
import pytest

from conftest import FIXTURES
from rowfixtures import catches_of, navy_row, pm5_messages, second_camera, symmetric_front
from rowform import cli
from rowform.join.pm5 import PM5Stroke
from rowform.join.session import join_row, save
from rowform.review import clips, files, job
from rowform.review.build import WORST, back_at_catch, build, span
from rowform.track import write_csv

OFFSET = 0.123
PICTURE = cv2.imread(str(FIXTURES / "navy-finish.jpg"))
SECONDS = 1.0 / 15


def row(tmp_path, *, video=False, tracks=False):
    """The Navy row joined to its PM5 strokes and saved under tmp_path; with `video`, both views' kept videos."""
    side = navy_row()
    front = second_camera(symmetric_front(side), OFFSET)
    pm5 = [PM5Stroke.from_message(m) for m in pm5_messages(catches_of(side), 0.45)]
    session = join_row(side, front, pm5, side_name="20261228T101500-hub-side.pose.csv",
                       front_name="20261228T101501-hub-front45.pose.csv")
    joined = save(session, tmp_path)
    if tracks:
        write_csv(side, tmp_path / "20261228T101500-hub-side.pose.csv")
        write_csv(front, tmp_path / "20261228T101501-hub-front45.pose.csv")
    if video:
        for view, shift in (("side", 0.0), ("front45", OFFSET)):
            kept_video(tmp_path, view, joined.name[:15], session.t0 + shift - 2.0, session.t0 + shift + 40.0)
    return session, joined


def kept_video(sessions, view, stamp, start_s, end_s):
    folder = sessions / "video"
    folder.mkdir(exist_ok=True)
    name = f"{stamp}-hub-{view}"
    stamps = np.arange(start_s, end_s, SECONDS) * 1000.0
    small = cv2.resize(PICTURE, (320, 180))
    with av.open(str(folder / f"{name}.mp4"), "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=15)
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = 320, 180, "yuv420p"
        for i, _ in enumerate(stamps):
            frame = av.VideoFrame.from_ndarray(small, format="bgr24")
            frame.pts, frame.time_base = i, Fraction(1, 15)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    (folder / f"{name}.timestamps.txt").write_text("\n".join(f"{ms:.1f}" for ms in stamps) + "\n")
    (folder / f"{name}.json").write_text(json.dumps({"state": "kept"}))


def back_catch(t, deg, state="steady", rounded=False):
    return {"type": "catch", "t": t, "deg": deg, "state": state, "run": 7, "need": 6, "step": 1.0,
            "baseline": 20.0, "over": deg - 20.0, "rounded": rounded, "warn": rounded}


def test_each_stroke_holds_its_ten_verdicts_and_a_fault_of_failed_checks_plus_a_rounded_catch():
    session, _ = row_dict()
    data = session
    review = build(data, "x-hub-joined.json", [], {}, {}, None)
    assert review["format"] == "rowform-review/1"
    assert len(review["strokes"]) == len(data["strokes"]) == 8
    for mine, theirs in zip(review["strokes"], data["strokes"]):
        rules = theirs["views"]["side"]["rules"] + theirs["views"]["front45"]["rules"]
        ten = [r for r in rules if r["number"] <= 10]
        assert len(ten) == 10 and set(mine["checks"]) >= {r["key"] for r in ten}
        assert mine["failed"] == [r["key"] for r in ten if r["status"] == "fail"]
        assert mine["fault"] == len(mine["failed"]) + (1 if mine["back_at_catch"]["rounded"] else 0)


def row_dict():
    side = navy_row()
    front = second_camera(symmetric_front(side), OFFSET)
    pm5 = [PM5Stroke.from_message(m) for m in pm5_messages(catches_of(side), 0.45)]
    return join_row(side, front, pm5).to_dict(), side


def test_the_worst_strokes_are_named_by_fault_then_number_and_only_faulty_ones_count():
    data, _ = row_dict()
    review = build(data, "x", [], {}, {}, None)
    faults = {s["number"]: s["fault"] for s in review["strokes"]}
    assert review["worst"] == sorted((n for n in faults if faults[n] > 0), key=lambda n: (-faults[n], n))[:WORST]
    assert max(faults.values()) > 0  # the Navy mistake clips are faulty by design


def test_a_trusted_live_catch_gives_the_back_curve_and_its_rounded_flag_adds_one_to_the_fault():
    data, _ = row_dict()
    plain = build(data, "x", [], {}, {}, None)["strokes"][2]
    t = plain["hub_t"]
    live = build(data, "x", [back_catch(t + 0.05, 41.5, rounded=True)], {}, {}, None)["strokes"][2]
    assert live["back_at_catch"] == {"source": "live3d", "deg": 41.5, "rounded": True, "baseline": 20.0, "over": 21.5}
    assert live["fault"] == len(live["failed"]) + 1


def test_an_untrusted_or_distant_live_catch_falls_back_to_the_side_rescores_mask_curve():
    data, _ = row_dict()
    t = build(data, "x", [], {}, {}, None)["strokes"][2]["hub_t"]
    for catches in ([back_catch(t, 41.5, state="learning")], [back_catch(t + 2.0, 41.5)]):
        back = build(data, "x", catches, {}, {}, None)["strokes"][2]["back_at_catch"]
        assert back["source"] in ("mask", None)
        assert back["deg"] != 41.5


def test_a_mask_curve_over_the_rows_median_by_the_margin_is_rounded():
    stroke = {"views": {"side": {"posture": {"catch": {"back": 30.0}}}}}
    assert back_at_catch(stroke, 5.0, [], 20.0)["rounded"] is True  # 10 over, margin 8
    assert back_at_catch(stroke, 5.0, [], 25.0)["rounded"] is False  # 5 over


def test_a_strokes_place_in_each_video_is_its_seconds_and_pictures_and_the_front_camera_stamps_late():
    ms = (np.arange(1000.0, 1010.0, 0.1)) * 1000.0  # 10 pictures a second from the epoch second 1000
    side = span(ms, 1002.0, 1004.5)
    assert side == {"start_s": 2.0, "end_s": 4.5, "start_frame": 20, "end_frame": 45}
    assert span(ms, 1002.0, 1004.5, shift_s=0.5)["start_s"] == 2.5
    assert span(ms, 1009.0, 1012.0) is None  # the video ends first


def test_the_split_and_rate_come_from_the_bridges_database_by_piece_and_stroke(tmp_path):
    db = tmp_path / "rowing.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE strokes (id INTEGER PRIMARY KEY, session_id INTEGER, t REAL, stroke_count INTEGER, "
                "elapsed_s REAL, split_s REAL, stroke_rate REAL)")
    con.execute("INSERT INTO strokes (session_id, t, stroke_count, split_s, stroke_rate) VALUES (38, 1.0, 100, 128.4, 19.5)")
    con.commit()
    con.close()
    data, _ = row_dict()
    extra = files.pm5_extra(db, data)
    assert extra == {(38, 100): {"split_s": 128.4, "rate_spm": 19.5}}
    review = build(data, "x", [], extra, {}, None)
    first = review["strokes"][0]["pm5"]
    assert (first["split_s"], first["rate_spm"], first["drive_s"], first["peak_force_lbf"]) == (
        128.4, 19.5, 0.88, 98.8)
    assert review["strokes"][1]["pm5"]["split_s"] is None
    assert files.pm5_extra(tmp_path / "none.db", data) == {}


def test_a_row_with_video_gets_a_review_and_a_720p_h264_clip_of_three_seconds_of_each_worst_stroke_per_view(tmp_path):
    session, joined = row(tmp_path, video=True)
    made = job.make(tmp_path, joined.name[:15], "video", db=tmp_path / "none.db", quiet=lambda: None)
    review = json.loads(files.review_path(joined).read_text())
    assert review["format"] == "rowform-review/1" and review["footage"] == "video"
    assert made.clips == 2 * len(review["worst"]) > 0
    for number, views in review["clips"].items():
        assert set(views) == {"side", "front45"}
        for path in views.values():
            assert path.startswith("clips/review/")
            with av.open(str(tmp_path / path)) as clip:
                stream = clip.streams.video[0]
                assert (stream.codec_context.name, stream.codec_context.height) == ("h264", 720)
                assert float(clip.duration) / 1_000_000 == pytest.approx(3.0, abs=0.2)
    assert not list((tmp_path / "clips" / "review").glob("*.part"))


def test_the_front_view_is_read_at_the_cameras_offset_from_the_sides_clock(tmp_path):
    """The front video here starts OFFSET later than the side's, as a camera that stamps an instant OFFSET late
    does, so a stroke sits at the same second in both only when the review shifts the front by the offset."""
    _, joined = row(tmp_path, video=True)
    job.make(tmp_path, joined.name[:15], "none", db=tmp_path / "none.db")
    review = json.loads(files.review_path(joined).read_text())
    for s in review["strokes"]:
        assert s["video"]["front45"]["start_s"] == pytest.approx(s["video"]["side"]["start_s"], abs=0.02)  # the learned offset is within 0.005 of OFFSET
    assert review["clips"] == {}


def test_skeleton_saves_each_worst_strokes_points_at_thirty_a_second(tmp_path):
    _, joined = row(tmp_path, tracks=True)
    job.make(tmp_path, joined.name[:15], "skeleton", db=tmp_path / "none.db", quiet=lambda: None)
    review = json.loads(next(tmp_path.glob("*-hub-review.json")).read_text())
    assert review["footage"] == "skeleton" and review["worst"]
    body = json.loads((tmp_path / review["clips"][str(review["worst"][0])]).read_text())
    assert body["format"] == "rowform-skeleton/1" and body["fps"] == 30
    assert len(body["side_2d"]) == len(body["front45_2d"]) == len(body["spine"]) == 90
    assert sum(f is not None for f in body["side_2d"]) > 80
    assert body["body3d"] is None  # no rig saved for this row
    assert not list((tmp_path / "clips" / "review").glob("*.mp4"))


def test_the_command_rebuilds_one_row_by_hand(tmp_path, capsys):
    _, joined = row(tmp_path)
    cli.main(["--sessions-dir", str(tmp_path), "review", joined.name[:15], "--footage", "none"])
    assert "worst" in capsys.readouterr().out
    assert list(tmp_path.glob("*-hub-review.json"))
    with pytest.raises(SystemExit, match="no joined row"):
        cli.main(["--sessions-dir", str(tmp_path), "review", "20200101T000000", "--footage", "none"])


def test_a_row_is_due_once_joined_after_the_first_review_run_and_its_streams_are_kept(tmp_path):
    _, joined = row(tmp_path)
    stamp = joined.name[:15]
    assert job.due(tmp_path, 0.0, True) == [stamp]
    assert job.due(tmp_path, time.time() + 100, True) == []  # joined before reviews began
    (tmp_path / ".spool").mkdir()
    (tmp_path / ".spool" / f"{stamp}-hub-side.json").write_text("{}")
    assert job.due(tmp_path, 0.0, True) == []  # a stream not yet kept
    assert job.due(tmp_path, 0.0, False) == [stamp]
    files.review_path(joined).write_text("{}")
    assert job.due(tmp_path, 0.0, False) == []


async def test_the_hub_starts_a_review_of_each_due_row_and_leaves_an_unkept_one_for_later(tmp_path, monkeypatch):
    from rowform.hub.gate import CaptureGate
    from rowform.hub.server import Hub
    from test_hub_server import FakeRecording, until

    _, joined = row(tmp_path)
    (tmp_path / ".review-since").write_text("0\n")
    asked = []

    class Done:
        def poll(self):
            return 0

        def terminate(self):
            pass

    hub = Hub(tmp_path, keep="compressed", gate=CaptureGate(grace_s=0.0), recording_factory=FakeRecording,
              camera_url=None, reviewer=lambda sessions, row_, footage: asked.append((row_, footage)) or Done())
    await hub.start()
    await until(lambda: asked, 3.0)
    assert asked == [(joined.name[:15], "video")]
    await hub.stop()


def test_the_review_clips_folder_is_excluded_from_time_machine(tmp_path, monkeypatch):
    from rowform.hub import keep

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tmutil").write_text(f"#!/bin/sh\necho \"$@\" >> {tmp_path}/tmutil.log\n")
    (bin_dir / "tmutil").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    assert keep.exclude_folder(clips.review_dir(tmp_path))
    assert (tmp_path / "tmutil.log").read_text().strip() == f"addexclusion {tmp_path}/clips/review"
