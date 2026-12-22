"""Camera hub building blocks. Intent: the captain's wiring brief (ROT-23): frames stamped in
mini1 time from the lowest round trip of the last 20 pings, cameras on only while the PM5 is
connected and 60 s after, video kept per the captain's answer (none: delete after the re-score)."""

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

PAGE_BEHIND_HUB_MS = 1234.5  # the page's clock reads this much less than mini1's


def ping(clock: ClockSync, rng: random.Random, t: float, out_ms: float, back_ms: float) -> None:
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
        ping(clock, rng, 1_800_000_000_000 + i * 5000, rng.uniform(3, 40), rng.uniform(3, 40))
    best_rtt = clock.rtt_ms
    assert abs(clock.offset_ms - PAGE_BEHIND_HUB_MS) <= best_rtt / 2 + 1e-6
    assert best_rtt < 25  # twenty random pings reach a quiet one


def test_one_slow_ping_does_not_move_the_estimate():
    clock = ClockSync()
    for i in range(10):
        ping(clock, random.Random(i), 1_800_000_000_000 + i * 5000, 4.0, 4.0)
    steady = clock.offset_ms
    ping(clock, random.Random(0), 1_800_000_060_000, 5.0, 300.0)  # the answer came back late
    assert clock.offset_ms == steady
    assert steady == pytest.approx(PAGE_BEHIND_HUB_MS, abs=0.001)


def test_only_the_last_twenty_pings_count():
    clock = ClockSync()
    clock.add(1_800_000_000_000.0, 1_800_000_000_000.5 + 5000.0, 1_800_000_000_001.0)  # best ping, an old clock relation
    for i in range(20):
        ping(clock, random.Random(i), 1_800_000_010_000 + i * 5000, 6.0, 6.0)
    assert clock.offset_ms == pytest.approx(PAGE_BEHIND_HUB_MS, abs=0.001)


def test_a_backwards_page_clock_is_not_a_sample():
    clock = ClockSync()
    clock.add(1000.0, 5000.0, 990.0)
    assert not clock.ready


def test_jitter_is_the_wander_of_the_estimate():
    clock = ClockSync()
    ping(clock, random.Random(0), 1_800_000_000_000, 10.0, 10.0)
    ping(clock, random.Random(0), 1_800_000_005_000, 2.0, 4.0)  # a quieter ping, 1 ms of asymmetry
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
    clock.now += 40
    assert gate.on  # 80 s after the drop but only 40 s after it came back, and it is connected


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


def finished_stream(sessions, name, state, rescored_at):
    paths = Paths(sessions / ".spool" / f"{name}.spool", sessions / ".spool" / f"{name}.json",
                  sessions / f"{name}.pose.csv")
    writer = SpoolWriter(paths)
    writer.write(Frame(H264_KEY, 1_800_000_000_000.0, b"\x00\x00\x00\x01x"))
    writer.close()
    write_meta(paths, view="side", started_ms=1_800_000_000_000.0, state=state, rescored_at=rescored_at)
    return paths


def test_none_deletes_video_once_rescored_and_never_before(tmp_path):
    waiting = finished_stream(tmp_path, "a-hub-side", "pending", 0)
    done = finished_stream(tmp_path, "b-hub-side", "rescored", 1_800_000_000)
    removed = apply_retention(tmp_path, "none", now=1_800_000_100)
    assert not done.spool.exists() and not done.meta.exists()
    assert waiting.spool.exists() and waiting.meta.exists()  # a stream awaiting its re-score is the only copy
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
