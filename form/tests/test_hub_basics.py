"""Camera hub building blocks: frames placed on the hub's clock from the ping with the smallest possible
error, which a stalled network does not move, cameras on only while the PM5 is connected and for 60 s after, and the video retention
setting (none deletes a stream once it is re-scored and exported)."""

import json
import os
import random
import struct

import pytest

from rowform.hub.clock import ClockSync
from rowform.hub.gate import CaptureGate
from rowform.hub.protocol import H264_KEY, JPEG, ProtocolError, pack, unpack
from rowform.hub.spool import Paths, SpoolWriter, apply_retention, read_spool, write_meta
from rowform.hub.protocol import Frame

PAGE_BEHIND_HUB_MS = 1234.5  # the page's clock reads this much less than the hub's


def ping(clock: ClockSync, t: float, out_ms: float, back_ms: float) -> None:
    """One ping as a page sees it: the hub's clock is read when the ping arrives."""
    c0 = t
    s = c0 + out_ms + PAGE_BEHIND_HUB_MS
    c1 = c0 + out_ms + back_ms
    clock.add(c0, s, c1)


def test_offset_error_is_within_half_the_best_round_trip():
    rng = random.Random(7)
    clock = ClockSync()
    for i in range(20):
        # Wi-Fi: 3-40 ms each way, a different delay each way
        ping(clock, 1_800_000_000_000 + i * 5000, rng.uniform(3, 40), rng.uniform(3, 40))
    best_rtt = clock.rtt_ms
    assert abs(clock.offset_ms - PAGE_BEHIND_HUB_MS) <= best_rtt / 2 + 1e-6
    assert best_rtt < 25  # twenty random pings reach a quiet one


def test_one_slow_ping_does_not_move_the_estimate():
    clock = ClockSync()
    for i in range(10):
        ping(clock, 1_800_000_000_000 + i * 5000, 4.0, 4.0)
    steady = clock.offset_ms
    ping(clock, 1_800_000_060_000, 5.0, 300.0)  # the answer came back late
    assert clock.offset_ms == steady
    assert steady == pytest.approx(PAGE_BEHIND_HUB_MS, abs=0.001)


@pytest.mark.parametrize("back_ms", [900.0, 3200.0, 20_000.0])
def test_a_stall_longer_than_twenty_pings_does_not_move_the_estimate(back_ms):
    """An answer that comes back late reads half its round trip too low: following the best of only slow
    ones would step every frame's stamp back by that much."""
    clock = ClockSync()
    ping(clock, 1_800_000_000_000, 4.0, 4.0)
    for i in range(1, 61):
        ping(clock, 1_800_000_000_000 + i * 5000, 4.0, back_ms)
        assert clock.offset_ms == pytest.approx(PAGE_BEHIND_HUB_MS, abs=0.001)


def test_a_page_that_starts_in_a_stall_is_placed_in_time_by_its_first_quick_ping():
    clock = ClockSync()
    for i in range(6):
        ping(clock, 1_800_000_000_000 + i * 250, 4.0, 3200.0)
    assert not clock.ready  # an estimate from these would be 1.6 s off, and correcting it would step the stamps
    ping(clock, 1_800_000_010_000, 4.0, 4.0)
    assert clock.offset_ms == pytest.approx(PAGE_BEHIND_HUB_MS, abs=0.001)


def test_slowly_drifting_clocks_stay_within_an_ordinary_pings_error():
    """The quickest ping of an hour does not outlive its use while the two clocks drift apart."""
    clock = ClockSync()
    start = 1_800_000_000_000
    clock.add(start, start + 2.0 + PAGE_BEHIND_HUB_MS, start + 4.0)
    for i in range(1, 721):
        c0 = start + i * 5000
        behind = PAGE_BEHIND_HUB_MS + 15e-6 * i * 5000  # 54 ms in the hour
        clock.add(c0, c0 + 5.0 + behind, c0 + 10.0)
        assert abs(clock.offset_ms - behind) <= 5.0


def test_a_clock_that_was_set_is_followed_at_the_next_quick_ping():
    clock = ClockSync()
    clock.add(1_800_000_000_000.0, 1_800_000_000_000.5 + 5000.0, 1_800_000_000_001.0)  # best ping, an old clock relation
    ping(clock, 1_800_000_005_000, 6.0, 6.0)
    assert clock.offset_ms == pytest.approx(PAGE_BEHIND_HUB_MS, abs=0.001)


def test_a_backwards_page_clock_is_not_a_sample():
    clock = ClockSync()
    clock.add(1000.0, 5000.0, 990.0)
    assert not clock.ready


def test_jitter_is_the_wander_of_the_estimate():
    clock = ClockSync()
    ping(clock, 1_800_000_000_000, 10.0, 10.0)
    ping(clock, 1_800_000_005_000, 2.0, 4.0)  # a quieter ping, 1 ms of asymmetry
    assert clock.jitter_ms == pytest.approx(1.0, abs=0.001)


def test_frame_round_trip_and_rejects_nonsense():
    wire = pack(H264_KEY, 1_800_000_000_123.456, b"\x00\x00\x00\x01abc")
    frame = unpack(wire)
    assert (frame.kind, frame.capture_ms, frame.payload) == (H264_KEY, 1_800_000_000_123.456, b"\x00\x00\x00\x01abc")
    for bad in (b"", wire[:10], struct.pack("<BBd", 9, 0, 1.8e12) + b"x", struct.pack("<BBd", JPEG, 0, 12.0) + b"x"):
        with pytest.raises(ProtocolError):
            unpack(bad)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_cameras_stay_on_for_sixty_seconds_after_the_pm5_drops():
    clock = Clock()
    gate = CaptureGate(grace_s=60, clock=clock)
    assert not gate.on  # nothing known yet
    gate.update(True)
    clock.now += 900
    assert gate.on
    gate.update(False)  # the PM5 drops at t0
    clock.now += 59
    assert gate.on
    clock.now += 2
    assert not gate.on


def test_a_reconnect_inside_the_grace_keeps_the_cameras_on():
    clock = Clock()
    gate = CaptureGate(grace_s=60, clock=clock)
    gate.update(True)
    gate.update(False)
    clock.now += 40
    gate.update(True)
    clock.now += 100
    assert gate.on  # 140 s after the drop, but it came back and is connected


def test_an_unreachable_bridge_never_turns_the_cameras_on():
    gate = CaptureGate(grace_s=60, clock=Clock())
    gate.lost_feed()
    assert not gate.on


def test_lost_feed_while_connected_starts_the_grace_from_the_loss():
    clock = Clock()
    gate = CaptureGate(grace_s=60, clock=clock)
    gate.update(True)
    clock.now += 600  # an hour of rowing with messages every second would keep refreshing; here none came
    gate.lost_feed()
    clock.now += 30
    assert gate.on
    clock.now += 31
    assert not gate.on


def finished_stream(sessions, name, state, rescored_at, exported=True):
    paths = Paths(sessions / ".spool" / f"{name}.spool", sessions / ".spool" / f"{name}.json",
                  sessions / f"{name}.pose.csv")
    writer = SpoolWriter(paths)
    writer.write(Frame(H264_KEY, 1_800_000_000_000.0, b"\x00\x00\x00\x01x"))
    writer.close()
    write_meta(paths, view="side", started_ms=1_800_000_000_000.0, state=state, rescored_at=rescored_at,
               **({"exported_at": rescored_at} if exported else {}))
    return paths


def test_none_deletes_video_once_rescored_and_exported_and_never_before(tmp_path):
    waiting = finished_stream(tmp_path, "a-hub-side", "pending", 0)
    no_mp4 = finished_stream(tmp_path, "f-hub-side", "rescored", 1_800_000_000, exported=False)
    done = finished_stream(tmp_path, "b-hub-side", "rescored", 1_800_000_000)
    removed = apply_retention(tmp_path, "none", now=1_800_000_100)
    assert not done.spool.exists() and not done.meta.exists()
    assert waiting.spool.exists() and waiting.meta.exists()  # a stream awaiting its re-score is the only copy
    assert no_mp4.spool.exists() and no_mp4.meta.exists()  # and one awaiting its MP4 (rowform.hub.export)
    assert len(removed) == 2


def test_week_keeps_seven_days_then_deletes(tmp_path):
    paths = finished_stream(tmp_path, "c-hub-side", "rescored", 1_800_000_000)
    apply_retention(tmp_path, "week", now=1_800_000_000 + 6 * 86400)
    assert paths.spool.exists()
    apply_retention(tmp_path, "week", now=1_800_000_000 + 8 * 86400)
    assert not paths.spool.exists()


def test_all_keeps_everything(tmp_path):
    paths = finished_stream(tmp_path, "d-hub-side", "rescored", 1)
    apply_retention(tmp_path, "all", now=1_900_000_000)
    assert paths.spool.exists()


def test_spool_read_stops_at_a_frame_cut_by_a_crash(tmp_path):
    paths = finished_stream(tmp_path, "e-hub-side", "pending", 0)
    with paths.spool.open("ab") as f:
        f.write(struct.pack("<I", 5000) + b"half")
    frames = list(read_spool(paths.spool))
    assert [f.capture_ms for f in frames] == [1_800_000_000_000.0]
