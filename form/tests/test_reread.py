"""The overnight re-read of kept rows (ROT-74's approved plan, part overnight-reread, Dec 23).

The asks: "keeping the video of me doing this thing, especially having two angles, would let us run the same data
with the joint points as well, to see if we can get better data about where I'm situated", and "rerun it with
slower or better models, compare against the live joints". The job rules: one job at a time, never while the hub
films, footage never leaves the computer.

The pictures are rendered here (a number's worth of grey frames, encoded by libx264) with the hub's own stamp file
beside them; what the models "read" is the tririg rower filmed by two virtual laptops, with a typed amount of jitter
per model, so what a test expects is typed in, never computed by the job."""

import json
import shutil
from pathlib import Path

import av
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from conftest import FIXTURES
from rowfixtures import T0, catches_of, pm5_messages
from rowform.hub.spool import stamp
from rowform.join.pm5 import PM5Stroke
from rowform.kinematics import compute
from rowform.reread import job, median
from rowform.reread.checks import check_row, stroke_check
from rowform.reread.job import Busy, Quiet, one_job
from rowform.reread.readers import ViTPoseRead, coreml_file, crop_for, without_scalar_gathers
from rowform.rtmpose import RTMPoseExtractor
from rowform.strokes import segment
from rowform.track import JOINT_NAMES, PoseTrack, read_csv
from tririg import FRONT_LEFT, SQUARE, film, rower

W, H = 1280, 720


@pytest.fixture(scope="module")
def body():
    return rower()


# -- the median -------------------------------------------------------------------------------------
def one_frame(xy: list[tuple[float, float]], vis: list[float]) -> PoseTrack:
    n = len(JOINT_NAMES)
    pts = np.full((1, n, 2), 100.0)
    pts[0, : len(xy)] = xy
    v = np.full((1, n), 0.9)
    v[0, : len(vis)] = vis
    return PoseTrack(np.array([0.0]), pts, v, np.full((1, n, 3), np.nan), W, H, {"t0": "1.000"})


def test_a_joint_is_the_median_of_the_models_that_are_sure_of_it():
    a = one_frame([(100.0, 50.0)], [0.9])
    b = one_frame([(102.0, 52.0)], [0.8])
    c = one_frame([(300.0, 250.0)], [0.7])  # one model wildly elsewhere: outvoted
    out = median.median_track([a, b, c])
    assert out.xy[0, 0].tolist() == [102.0, 52.0]
    assert out.vis[0, 0] == pytest.approx(0.8)


def test_a_point_one_model_alone_is_sure_of_is_left_blank_and_an_unsure_model_does_not_vote():
    a = one_frame([(100.0, 50.0), (10.0, 10.0)], [0.9, 0.9])
    b = one_frame([(102.0, 52.0), (999.0, 999.0)], [0.8, 0.1])
    c = one_frame([(104.0, 54.0), (999.0, 999.0)], [0.7, 0.2])
    out = median.median_track([a, b, c])
    assert out.xy[0, 0].tolist() == [102.0, 52.0]
    assert np.isnan(out.xy[0, 1]).all() and out.vis[0, 1] == 0.0


def test_only_the_pictures_every_model_read_are_in_the_median():
    base = one_frame([(1.0, 1.0)], [0.9])
    late = PoseTrack(np.array([0.5]), base.xy, base.vis, base.world, W, H, {})
    with pytest.raises(ValueError, match="no picture|at least"):
        median.median_track([base])
    assert len(median.median_track([base, base, late])) == 0


# -- the checks against the PM5 -----------------------------------------------------------------------
def pm5_for(track: PoseTrack, ratio: float, drive_shift_s: float, gap_m: float, spread_s: float) -> list[PM5Stroke]:
    """PM5 strokes the camera reads `ratio` times as long and `drive_shift_s` slower, and which besides wander from
    the camera's by 0, +, - `gap_m` and `spread_s` in turn: two strokes in three are off by exactly the typed number."""
    k = compute(track)
    msgs = pm5_messages(catches_of(track), 0.0)
    for i, (m, s) in enumerate(zip(msgs, segment(k.handle_cm))):
        turn = (0, 1, -1)[i % 3]
        m["drive_length_m"] = (k.handle_cm[s.finish] - k.handle_cm[s.catch]) / 100.0 / ratio + turn * gap_m
        m["drive_time_s"] = k.t[s.finish] - k.t[s.catch] - drive_shift_s + turn * spread_s
    return [PM5Stroke.from_message(m) for m in msgs]


def test_the_stroke_check_reads_how_far_the_strokes_wander_from_the_pm5s_and_not_a_constant_bias(body):
    """The measure the pose models were ranked by on the row of Dec 22, 2026, which the re-read is to reproduce: there
    every model read the strokes about a tenth short and the drive about 0.24 s long."""
    side = film(body, SQUARE, "side", 1.0)
    result = stroke_check(side, pm5_for(side, ratio=0.9, drive_shift_s=0.24, gap_m=0.02, spread_s=0.05))
    assert result["matched"] >= 6
    assert result["length_ratio"] == pytest.approx(0.9, abs=0.001)
    assert result["length_gap_cm"] == pytest.approx(2.0, abs=0.05)
    assert result["drive_spread_s"] == pytest.approx(0.05, abs=0.002)


def test_a_row_with_no_pm5_strokes_has_strokes_but_no_gaps(body):
    out = stroke_check(film(body, SQUARE, "side", 1.0), [])
    assert out["camera_strokes"] >= 6 and out["matched"] == 0 and out["length_gap_cm"] is None


def test_the_two_cameras_fit_one_body_to_within_the_jitter_of_the_models(body):
    side, front = film(body, SQUARE, "side", 2.5), film(body, FRONT_LEFT, "front45", 2.5, delay_s=0.12, seed=2)
    out = check_row(side, front, [])
    assert 0 < out["fit"]["miss_px"] < 6.0  # the typed jitter is 2.5 px a point
    assert out["fit"]["moments"] > 100


def test_a_row_too_short_to_place_the_cameras_says_why(body):
    short = [t.slice(0, 200) for t in (film(body, SQUARE, "side", 1.0), film(body, FRONT_LEFT, "front45", 1.0))]
    fit = check_row(short[0], short[1], [])["fit"]
    assert fit["miss_px"] is None and "seconds of rowing" in fit["why_not"]


# -- the readers ------------------------------------------------------------------------------------
def test_a_joint_the_model_has_no_point_for_stays_unread_with_no_confidence():
    """ViTPose-L is COCO-17: no heel and no toe."""
    points = np.tile(np.array([[300.0, 200.0]]), (17, 1))[None]
    scores = np.full((1, 17), 0.9)
    reader = RTMPoseExtractor(read=lambda image, bboxes: (points, scores), index={"right_wrist": 10})
    row = reader.process(0.0, np.zeros((H, W, 3), np.uint8))
    j = JOINT_NAMES.index
    assert row[j("right_wrist"), :3].tolist() == [300.0, 200.0, 0.9]
    assert np.isnan(row[j("right_heel"), 0]) and row[j("right_heel"), 2] == 0.0


def test_the_crop_puts_the_bodys_centre_in_the_middle_of_the_models_input():
    """A 200x400 box is widened to 250x500, then to the input's 3:4 shape, 375x500, which is 192x256 pixels."""
    matrix, scale = crop_for([400.0, 100.0, 600.0, 500.0], (192, 256))
    assert (matrix @ [500.0, 300.0, 1.0]).tolist() == pytest.approx([96.0, 128.0])
    assert scale == pytest.approx(192 / 375)


class StubSession:
    """A model that puts every joint's heatmap peak at one cell of the 48x64 grid."""

    def __init__(self, cell: tuple[int, int]):
        self.cell = cell

    def get_inputs(self):
        return [type("Input", (), {"name": "input"})()]

    def run(self, _, feed):
        heat = np.zeros((1, 17, 64, 48), np.float32)
        heat[:, :, self.cell[1], self.cell[0]] = 0.9
        return [heat]


def test_a_heatmap_peak_is_put_back_in_the_pictures_own_pixels():
    """The peak at cell (24, 32) is input pixel (96, 128), the crop's centre, which is the box's centre."""
    points, scores = ViTPoseRead(StubSession((24, 32)))(np.zeros((H, W, 3), np.uint8), [[400.0, 100.0, 600.0, 500.0]])
    assert points[0, 0].tolist() == pytest.approx([500.0, 300.0], abs=1.0)
    assert scores[0, 0] == pytest.approx(0.9)


def attention_block(path: Path) -> Path:
    """One attention block written the way ViTPose-L's file writes its own: q, k and v each picked by a scalar Gather from
    one five-dimensional tensor."""
    rng = np.random.default_rng(3)
    node, array = onnx.helper.make_node, onnx.numpy_helper.from_array
    ints = {"heads": [1, 12, 3, 2, 4], "flat": [1, 12, 8]}
    nodes = [node("Constant", [], [f"i{i}"], value=array(np.array(i, np.int64))) for i in range(3)] + [
        node("MatMul", ["x", "w"], ["m"]), node("Add", ["b", "m"], ["qkv"]), node("Reshape", ["qkv", "heads"], ["r"]),
        node("Transpose", ["r"], ["five"], perm=[2, 0, 3, 1, 4]),
        *(node("Gather", ["five", f"i{i}"], [name], axis=0) for i, name in enumerate("qkv")),
        node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]), node("MatMul", ["q", "kt"], ["a"]),
        node("Softmax", ["a"], ["s"], axis=3), node("MatMul", ["s", "v"], ["o"]),
        node("Transpose", ["o"], ["ot"], perm=[0, 2, 1, 3]), node("Reshape", ["ot", "flat"], ["y"])]
    weights = [array(rng.normal(size=(8, 24)).astype(np.float32), "w"), array(rng.normal(size=24).astype(np.float32), "b"),
               *(array(np.array(v, np.int64), k) for k, v in ints.items())]
    value = lambda name, shape: onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
    graph = onnx.helper.make_graph(nodes, "block", [value("x", ["batch_size", 12, 8])], [value("y", [1, 12, 8])], weights)
    onnx.save(onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 11)], ir_version=6), path)
    return path


X = np.random.default_rng(4).normal(size=(1, 12, 8)).astype(np.float32)


def test_the_file_made_for_core_ml_gives_the_published_files_own_numbers(tmp_path):
    published = attention_block(tmp_path / "vit.onnx")
    made = coreml_file(published)
    own, other = (ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"x": X})[0]
                  for p in (published, made))
    assert made != published and np.array_equal(own, other)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([published.name, made.name])


@pytest.mark.skipif("CoreMLExecutionProvider" not in ort.get_available_providers(), reason="Core ML is on a Mac only")
def test_core_ml_takes_every_step_of_the_file_made_for_it_and_not_of_the_published_one(tmp_path):
    published = attention_block(tmp_path / "vit.onnx")

    def whole(path: Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.add_free_dimension_override_by_name("batch_size", 1)
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")  # a step left to the processor raises
        return ort.InferenceSession(str(path), options, providers=[
            ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"})])

    with pytest.raises(Exception, match="fallback"):
        whole(published)
    made = whole(coreml_file(published)).run(None, {"x": X})[0]
    own = ort.InferenceSession(str(published), providers=["CPUExecutionProvider"]).run(None, {"x": X})[0]
    assert made == pytest.approx(own, abs=1e-4)


def test_a_gather_that_core_ml_takes_as_it_is_stays(tmp_path):
    """Only a scalar Gather from a five-dimensional tensor is rewritten: the shape sums of a published file have others."""
    model = onnx.load(attention_block(tmp_path / "vit.onnx"))
    model.graph.node.append(onnx.helper.make_node("Gather", ["ot", "i0"], ["first"], axis=1))
    after = without_scalar_gathers(model).graph.node
    assert [list(n.input) for n in after if n.output[0] == "first"] == [["ot", "i0"]]
    assert sum(n.op_type == "Squeeze" for n in after) == 3


# -- the job ----------------------------------------------------------------------------------------
BRIGHTNESS = {"side": 30, "front45": 150}  # what tells the fake models which camera a picture is from


def write_kept_video(sessions: Path, track: PoseTrack, view: str, started_ms: float) -> str:
    """A kept video as the hub's keep job leaves it (video/<name>.mp4, .timestamps.txt and .json), its pictures
    grey, as bright as its camera's own, at the track's own stamps."""
    name = f"{stamp(started_ms)}-hub-{view}"
    folder = sessions / "video"
    folder.mkdir(parents=True, exist_ok=True)
    with av.open(str(folder / f"{name}.mp4"), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        for i in range(len(track)):
            frame = av.VideoFrame.from_ndarray(np.full((H, W, 3), BRIGHTNESS[view] + i % 60, np.uint8), format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    (folder / f"{name}.timestamps.txt").write_text("".join(f"{s:.3f}\n" for s in started_ms + track.t * 1000.0))
    (folder / f"{name}.json").write_text(json.dumps({"view": view, "started_ms": started_ms, "state": "kept"}))
    return name


class FakeModel:
    """A model that reads the virtual rower as one camera filmed it, told apart from the other by the picture's brightness,
    and is a little surer of its `near` side's joints."""

    def __init__(self, reads: dict[str, PoseTrack], seen: list | None = None, near: str = "left"):
        self.reads, self.seen, self.near = reads, seen if seen is not None else [], near

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def process(self, t, image):
        view = "front45" if image.mean() > 100 else "side"
        self.seen.append((view, t))
        track = self.reads[view]
        i = int(np.argmin(np.abs(track.t - t)))
        out = np.full((len(JOINT_NAMES), 6), np.nan)
        out[:, :2] = track.xy[i]
        out[:, 2] = [0.9 if name.startswith(self.near) else 0.8 for name in JOINT_NAMES]
        return out


@pytest.fixture(scope="module")
def kept(tmp_path_factory, body):
    """A kept row of both cameras. Each model reads the same body with its own typed jitter: 1, 2 and 3 px."""
    sessions = tmp_path_factory.mktemp("sessions")
    started = T0 * 1000.0
    reads = {m: {view: film(body, laptop, view, noise, delay_s=delay, seed=seed)
                 for view, laptop, delay, seed in (("side", SQUARE, 0.0, 1), ("front45", FRONT_LEFT, 0.12, 2))}
             for m, noise in zip(job.MODELS, (1.0, 2.0, 3.0))}
    names = {view: write_kept_video(sessions, reads["rtmpose-x"][view], view, started + shift)
             for view, shift in (("side", 0.0), ("front45", 300.0))}
    (sessions / f"{stamp(started - 1000.0)}-hub-pm5.strokes.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in pm5_messages(catches_of(reads["rtmpose-x"]["side"]), 0.0)))
    return sessions, started, reads, names


def test_the_rows_the_hub_kept_are_found_with_their_other_camera_and_their_pm5_strokes(kept):
    sessions, started, _, names = kept
    (row,) = job.find_rows(sessions)
    assert row.stamp == stamp(started)
    assert (row.side.name, row.front.name) == (names["side"], names["front45"])
    assert row.pm5.name == f"{stamp(started - 1000.0)}-hub-pm5.strokes.jsonl"


def test_the_job_waits_while_the_hub_films_and_goes_on_when_it_stops(tmp_path):
    (tmp_path / ".spool").mkdir()
    meta = tmp_path / ".spool" / "x.json"
    meta.write_text(json.dumps({"state": "recording"}))
    slept = []

    def sleep(s):
        slept.append(s)
        if len(slept) == 3:
            meta.write_text(json.dumps({"state": "rescored"}))

    Quiet(tmp_path, sleep=sleep)()
    assert len(slept) == 3


def test_a_second_job_does_not_start_while_one_runs(tmp_path):
    with one_job(tmp_path):
        with pytest.raises(Busy):
            with one_job(tmp_path):
                pass
    with one_job(tmp_path):  # free again once the first ends
        pass


def test_every_model_reads_both_cameras_and_the_medians_and_checks_are_written_beside_the_row(kept):
    sessions, started, reads, names = kept
    near = {"rtmpose-x": "left", "rtmw-x": "right", "vitpose-l": "left"}
    (record,) = job.run(sessions, lambda model: FakeModel(reads[model], near=near[model]), stride=1, quiet=lambda: None)
    body = json.loads(record.read_text())
    assert body["models"] == ["rtmpose-x", "rtmw-x", "vitpose-l"] and body["stride"] == 1
    for name in names.values():
        for model in job.MODELS:
            assert (sessions / "teacher" / f"{name}.{model}.pose.csv").exists()
    teacher = read_csv(sessions / body["tracks"]["side"])
    assert teacher.meta["teacher"] == "median" and float(teacher.meta["t0"]) == pytest.approx(started / 1000.0)
    assert set(body["checks"]) == {"median", *job.MODELS}  # no live track in this folder to hold them against
    assert body["checks"]["median"]["side"]["matched"] >= 6
    # RTMW-x alone is surer of the right arm, as on the front-left camera of the row of Dec 22, 2026: it is still
    # compared with the others on the same one.
    assert {(c["side"]["arm"], c["front45"]["arm"]) for c in body["checks"].values()} == {("left", "left")}
    assert body["checks"]["median"]["fit"].get("why_not") is None, body["checks"]["median"]["fit"]
    assert body["checks"]["median"]["fit"]["miss_px"] < 6.0  # the typed jitter is 1 to 3 px a point
    labels = json.loads((sessions / f"{body['row']}-hub-labels.json").read_text())
    assert labels["cameras"]["side"]["joints_passed"] > 0 and labels["cameras"]["front45"]["joints_passed"] > 0
    # Only joint tracks, labels and numbers were written: the footage stays where it was read.
    assert all(p.name == ".lock" or p.name.endswith(".pose.csv") for p in (sessions / "teacher").iterdir())
    assert [p.name for p in sessions.glob("*.mp4*")] == []


def test_a_row_already_re_read_with_the_same_models_is_not_read_again(kept):
    sessions, started, reads, _ = kept
    seen: list = []
    job.run(sessions, lambda model: FakeModel(reads[model], seen), stride=1, quiet=lambda: None)
    assert seen == []


def test_a_row_re_read_before_its_second_video_was_kept_is_finished_from_that_camera_alone(kept, tmp_path):
    """The bug of Dec 23, 2026: the hub keeps a row's two videos one after the other, and a job that started between
    them recorded the row from its side video alone, so it never read the other and the row got no training labels."""
    sessions, _, reads, names = kept
    shutil.copytree(sessions / "video", tmp_path / "video")
    late = tmp_path / "video" / f"{names['front45']}.json"
    late_meta = late.read_text()
    late.unlink()  # its video is still being encoded

    def run() -> tuple[dict, dict, set[str]]:
        seen: list = []
        (record,) = job.run(tmp_path, lambda model: FakeModel(reads[model], seen), stride=1, quiet=lambda: None)
        body = json.loads(record.read_text())
        return body, json.loads((tmp_path / f"{body['row']}-hub-labels.json").read_text()), {view for view, _ in seen}

    body, labels, read = run()
    assert set(body["tracks"]) == read == {"side"} and labels["cameras"] == {}
    late.write_text(late_meta)
    body, labels, read = run()
    assert set(body["tracks"]) == {"side", "front45"} and read == {"front45"}
    assert labels["cameras"]["side"]["joints_passed"] > 0 and labels["cameras"]["front45"]["joints_passed"] > 0
    late.unlink()  # the free-space floor took it
    again, _, read = run()
    assert read == set() and again == body


def test_a_row_whose_cameras_came_on_minutes_after_it_began_gets_its_pm5_strokes_and_its_record_is_made_again(
        kept, tmp_path):
    """The bug of Dec 23, 2026: that row began 4 min 18 s before its side camera, and the job looked for the PM5 log
    within two minutes of the camera, so the row was recorded with none of its 827 strokes. The hub names the log for
    the row's own start, which each kept video's json holds as row_ms. That record is to be made again with them."""
    sessions, started, reads, names = kept
    shutil.copytree(sessions / "video", tmp_path / "video")
    row_ms = started - 258141.0  # side started_ms minus row_ms in that row's kept json
    for name in names.values():
        meta_path = tmp_path / "video" / f"{name}.json"
        meta_path.write_text(json.dumps({**json.loads(meta_path.read_text()), "row_ms": row_ms}))
    messages = pm5_messages(catches_of(reads["rtmpose-x"]["side"]), 0.0)
    pm5 = tmp_path / f"{stamp(row_ms)}-hub-pm5.strokes.jsonl"

    def run() -> tuple[dict, set[str]]:
        seen: list = []
        (record,) = job.run(tmp_path, lambda model: FakeModel(reads[model], seen), stride=1, quiet=lambda: None)
        return json.loads(record.read_text()), {view for view, _ in seen}

    before, _ = run()  # no log yet: recorded as the job of Dec 23 recorded that row
    assert before["pm5"] is None and before["checks"]["median"]["side"]["length_gap_cm"] is None
    pm5.write_text("".join(json.dumps(m) + "\n" for m in messages))
    assert job.find_rows(tmp_path)[0].pm5 == pm5
    after, read = run()
    assert read == set()
    assert (after["pm5"], after["pm5_strokes"]) == (pm5.name, len(messages))
    for view in ("side", "front45"):
        assert after["checks"]["median"][view]["matched"] >= 6
        assert after["checks"]["median"][view]["length_gap_cm"] is not None


def test_a_pass_that_stopped_part_way_continues_from_its_checkpoint_and_reads_no_picture_twice(kept, tmp_path):
    sessions, started, reads, _ = kept
    shutil.copytree(sessions / "video", tmp_path / "video")
    (row,) = job.find_rows(tmp_path)
    seen: list = []

    class Stop(Exception):
        pass

    class Interrupted(FakeModel):
        def process(self, t, image):
            if len(self.seen) == 50:
                raise Stop
            return super().process(t, image)

    with pytest.raises(Stop):
        job.read_pass(tmp_path, row.side, "rtmpose-x", lambda m: Interrupted(reads[m], seen), lambda: None, 1)
    assert not job.model_track_path(tmp_path, row.side, "rtmpose-x").exists()
    out = job.read_pass(tmp_path, row.side, "rtmpose-x", lambda m: FakeModel(reads[m], seen), lambda: None, 1)
    times = [t for _, t in seen]
    assert len(times) == len(reads["rtmpose-x"]["side"]) and len(set(times)) == len(times)
    assert len(read_csv(out)) == len(times)
    assert not out.with_name(out.name + ".part.jsonl").exists()


def test_every_second_picture_is_read_by_default(kept, tmp_path):
    sessions, started, reads, _ = kept
    shutil.copytree(sessions / "video", tmp_path / "video")
    (row,) = job.find_rows(tmp_path)
    seen: list = []
    job.read_pass(tmp_path, row.side, "rtmpose-x", lambda m: FakeModel(reads[m], seen), lambda: None)
    assert len(seen) == -(-len(reads["rtmpose-x"]["side"]) // 2)
