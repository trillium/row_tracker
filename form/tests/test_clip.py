"""`row form clip`: a kept row's front-left video with the room removed and the machine kept.

Intent (ROT-90's accepted plan, with ROT-95's room check): the clip keeps the rower, handle, chain and the traced
machine, fills the rest with black, a picture or the blurred room, can write the removed room alone, drops
matting that matches the room average while sparing the pose's thighs and shins, and follows a camera move by a
still corner of the room.

The pose is the real Navy stroke track (fixtures/README.md) scaled into a small picture; the room, rail, chain
and rower are drawn here, and stand-ins take the two person models' places, so no footage is in the repository.
"""

import subprocess
import sys
from datetime import datetime

import av
import cv2
import numpy as np
import pytest

from rowform import cli
from rowform.clip import body, footage, job, machine, models, room
from rowform.track import PoseTrack, read_csv, write_csv

from conftest import FIXTURES

W, H = 640, 360
FPS = 10
NAME = "20261222T201937-hub-front45"
T0 = datetime(2026, 12, 22, 20, 19, 37).timestamp()
FRAMES = 120
ROWER = (40, 30, 200)  # BGR: a red nothing in the room has
STILL = [500, 20, 600, 100]
RAIL = [[420, 300], [600, 300], [600, 320], [420, 320]]
SPILL = (slice(30, 90), slice(30, 90))  # room that the stand-in matting wrongly calls a person
CHAIN_ANGLE = np.deg2rad(170)


def the_room(seed: int = 3, rail_at: tuple[int, int] = (0, 0)) -> np.ndarray:
    noise = np.random.default_rng(seed).integers(40, 180, (H // 8, W // 8, 3), np.uint8)
    room_ = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
    room_[:, :, 2] = room_[:, :, 2] // 2  # so nothing in the room is the rower's red
    cv2.fillPoly(room_, [np.array(RAIL, np.int32) + rail_at], (210, 210, 210))
    x, y = np.array(RAIL[0]) + rail_at
    cv2.rectangle(room_, (int(x) + 150, int(y) + 4), (int(x) + 170, int(y) + 16), (20, 20, 20), -1)  # its end cap
    return room_


def stroke() -> PoseTrack:
    """The Navy stroke, over and over, fitted into the small picture and stamped from the video's start."""
    real = read_csv(FIXTURES / "navy-demo-stroke.pose.csv")
    pick = np.arange(FRAMES) % len(real)
    xy = real.xy[pick] * (H / real.height * 0.9) + (60, 20)
    return PoseTrack(np.arange(FRAMES) / FPS, xy, real.vis[pick], real.world[pick], W, H,
                     {"source": "hub", "view": "front45", "t0": f"{T0:.3f}"})


def points_of(track: PoseTrack, i: int) -> np.ndarray:
    return np.nan_to_num(np.concatenate([track.xy[i], track.vis[i][:, None]], axis=1))


def rower_mask(image: np.ndarray) -> np.ndarray:
    return (np.abs(image.astype(int) - ROWER).max(axis=2) < 60).astype(np.float32)


def picture_of(track: PoseTrack, i: int, backdrop: np.ndarray) -> np.ndarray:
    image = backdrop.copy()
    points = points_of(track, i)
    hand = body.handle_point(points)
    end = hand + 700 * np.array([np.cos(CHAIN_ANGLE), np.sin(CHAIN_ANGLE)])
    cv2.line(image, (int(hand[0]), int(hand[1])), (int(end[0]), int(end[1])), (250, 250, 250), 3)
    image[body.drawn(points, (H, W)) > 0] = ROWER
    return image


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    """A sessions folder holding one kept row of the drawn scene and its pose track."""
    folder = tmp_path_factory.mktemp("sessions")
    (folder / "video").mkdir()
    track, backdrop = stroke(), the_room()
    with av.open(str(folder / "video" / f"{NAME}.mp4"), "w") as out:
        stream = out.add_stream("libx264", rate=FPS, options={"crf": "12", "g": "30"})
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = W, H, "yuv420p"
        for i in range(FRAMES):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture_of(track, i, backdrop), format="bgr24")))
        out.mux(stream.encode())
    (folder / "video" / f"{NAME}.timestamps.txt").write_text(
        "".join(f"{(T0 + i / FPS) * 1000:.3f}\n" for i in range(FRAMES)))
    (folder / "video" / f"{NAME}.json").write_text('{"state": "kept", "view": "front45"}')
    write_csv(track, folder / f"{NAME}.pose.csv")
    machine.save(folder, "drawn", {"parts": [{"name": "rail", "kind": "fixed", "poly": RAIL}], "still": STILL},
                 backdrop)
    return folder


def matting():
    def alpha(image):
        a = rower_mask(image)
        a[SPILL] = 1.0
        return a

    return alpha


def selfie():
    return rower_mask


def make(sessions, **kwargs):
    return job.make(sessions, "20261222T201936", "4", "6", matting=matting, selfie=selfie,
                    say=lambda line: None, **kwargs)


def frames_of(path):
    with av.open(str(path)) as video:
        assert not video.streams.audio
        return [(float(f.pts * f.time_base), f.to_ndarray(format="bgr24")) for f in video.decode(video=0)]


def test_the_clip_keeps_rower_chain_and_rail_and_blacks_out_the_room(sessions):
    made = make(sessions)
    out = frames_of(made.video)
    assert len(out) == 20 and made.frames == 20  # 4 s to 6 s at 10 pictures a second
    assert out[-1][0] - out[0][0] == pytest.approx(1.9, abs=0.01)  # the camera's own pace
    assert made.outline == "drawn" and made.shift == (0, 0)
    assert made.chain_seen >= 18
    track = stroke()
    for at, i in ((0, 40), (10, 50)):
        image = out[at][1].astype(int)
        legs = body.limbs(points_of(track, i), (H, W), body.THIGHS_AND_SHINS, scale=0.5) > 0
        assert np.abs(image[legs] - ROWER).mean() < 20
        assert image[310, 560].min() > 180  # the rail, inside the outline
        hand = body.handle_point(points_of(track, i))
        x, y = (hand + 150 * np.array([np.cos(CHAIN_ANGLE), np.sin(CHAIN_ANGLE)])).astype(int)
        assert image[y - 1:y + 2, x].max() > 180  # the chain, past the hands
        assert image[SPILL].mean() < 8  # the spill matched the room average and went
        assert image[10:100, 540:630].mean() < 4


def test_the_room_can_be_written_alone_and_a_picture_fills_behind(sessions, tmp_path):
    sea = tmp_path / "sea.png"
    cv2.imwrite(str(sea), np.full((100, 100, 3), (200, 120, 0), np.uint8))
    made = make(sessions, fill=str(sea), room_too=True)
    filled, removed = frames_of(made.video)[0][1].astype(int), frames_of(made.room_video)[0][1].astype(int)
    assert np.abs(filled[50, 560] - (200, 120, 0)).max() < 12
    assert np.abs(removed[50, 560] - the_room()[50, 560].astype(int)).max() < 25
    assert removed[310, 560].max() < 20  # the rail stays with the rower, so it is black here


def test_the_blurred_fill_is_the_room_without_its_detail(sessions):
    image = frames_of(make(sessions, fill="blur").video)[0][1].astype(float)
    corner = (slice(10, 110), slice(420, 630))
    assert abs(image[corner].mean() - the_room()[corner].mean()) < 15
    detail = lambda picture: np.abs(np.diff(picture[corner].astype(float), axis=1)).mean()
    assert detail(image) < 0.3 * detail(the_room())


def test_a_clip_from_an_untraced_placement_says_how_to_add_the_outline(sessions, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "video").symlink_to(sessions / "video")
    (other / f"{NAME}.pose.csv").symlink_to(sessions / f"{NAME}.pose.csv")
    machine.save(other, "elsewhere", {"parts": [{"kind": "fixed", "poly": RAIL}], "still": STILL}, the_room(seed=9))
    with pytest.raises(footage.ClipError, match="clip-outline"):
        make(other)


def test_the_command_runs_when_started_at_the_lowest_priority(sessions):
    # Bug: at nice 20, the hub's level for its own jobs, macOS refuses os.nice and the command died before it read
    # the row. A stretch past the video's end is answered from the kept video, before any person model opens.
    done = subprocess.run(["nice", "-n", "20", sys.executable, "-m", "rowform", "--sessions-dir", str(sessions),
                           "clip", NAME, "60", "62"], capture_output=True, text=True)
    assert done.stderr.splitlines()[-1] == "no pictures from 60 to 62: the video runs 12 s"


def test_clip_outline_keeps_a_traced_outline_and_the_clip_then_finds_it(sessions, tmp_path, capsys):
    other = tmp_path / "other"
    other.mkdir()
    (other / "video").symlink_to(sessions / "video")
    spec = tmp_path / "rail.json"
    spec.write_text('{"parts": [{"name": "rail", "kind": "fixed", "poly": %s}], "still": %s}' % (RAIL, STILL))
    cli.main(["--sessions-dir", str(other), "clip-outline", NAME, "20:19:41", str(spec),
              "--picture", str(tmp_path / "trace.png")])
    assert cv2.imread(str(tmp_path / "trace.png")).shape == (H, W, 3)
    kept = machine.load(other)
    assert [o.name for o in kept] == [NAME]
    assert machine.best(kept, the_room())[1:] == (0, 0)


def test_the_outline_follows_the_machine_where_the_room_moved_differently(sessions):
    """The real move after 8:33 PM: the room's corner shifted 13 px from where the machine did."""
    moved = cv2.warpAffine(the_room(rail_at=(-13, 0)), np.float32([[1, 0, 8], [0, 1, -15]]), (W, H),
                           borderMode=cv2.BORDER_REFLECT)
    outline, dx, dy = machine.best(machine.load(sessions), moved)
    assert (dx, dy) == (8, -15)
    assert outline.machine_shift(moved, (dx, dy)) == (-5, -15)
    fixed, _ = outline.masks((H, W), -5, -15)
    assert fixed[295, 420] > 0.9 and fixed[295, 605] < 0.1


def test_the_outline_follows_a_moved_camera_and_refuses_another_room(sessions):
    moved = cv2.warpAffine(the_room(), np.float32([[1, 0, 8], [0, 1, -15]]), (W, H), borderMode=cv2.BORDER_REFLECT)
    outlines = machine.load(sessions)
    found = machine.best(outlines, moved)
    assert found is not None and found[1:] == (8, -15)
    assert found[0].machine_shift(moved, (8, -15)) == (8, -15)
    assert machine.best(outlines, the_room(seed=9)) is None


def test_the_room_check_drops_what_matches_the_room_but_spares_thighs_and_shins():
    points = points_of(stroke(), 0)
    alpha = np.full((H, W), 0.6, np.float32)  # unsure everywhere, so no solid core protects anything
    checked = room.check(alpha, np.zeros((H, W), np.float32), points)  # every pixel matches the room
    legs = body.limbs(points, (H, W), body.THIGHS_AND_SHINS, scale=0.5) > 0
    assert checked[legs].min() > 0.55
    assert checked[30, 600] == 0
    differs = room.check(alpha, np.full((H, W), 40, np.float32), points)
    assert np.allclose(differs, alpha)


@pytest.mark.parametrize("text,seconds", [("395.4", 395.4), ("6:35", 395.0), ("20:26:12", 395.0)])
def test_a_time_is_seconds_minutes_into_the_video_or_the_clock(text, seconds):
    assert footage.parse_time(text, T0 * 1000) == pytest.approx(seconds)


def test_a_clock_time_past_midnight_is_on_the_next_day():
    late = datetime(2026, 12, 22, 23, 59, 0).timestamp()
    assert footage.parse_time("00:01:00", late * 1000) == pytest.approx(120)


def test_words_that_are_not_a_time_are_refused():
    with pytest.raises(footage.ClipError):
        footage.parse_time("noonish", T0 * 1000)


def test_a_model_that_is_not_the_published_one_is_refused_and_not_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("ROWFORM_MODEL_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="sha256"):
        models.cached(models.MATTING_URL, models.MATTING_SHA256,
                      fetch=lambda url, to: to.write_bytes(b"<html>rate limited</html>"))
    assert list(tmp_path.iterdir()) == []
