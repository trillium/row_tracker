"""Tests for ``row health`` (health/chain.py).

Intent: after the live /strokes page stopped updating mid-row, the ask was for
one command that checks each link of the rowing chain and says which one is
broken. Each test takes readings recorded from the live chain on that night
(fixtures/), breaks one link the way it was seen to break, and checks that the
command names that link.

Run: npm run test:health
"""
import copy
import json
import os
import socket
import sqlite3
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain  # noqa: E402

NAMES = {"bridge": "studio:8765", "hub": "studio:8766"}


def fixture(name):
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as f:
        return json.load(f)


def verdicts(readings, names=NAMES):
    links, notes = chain.diagnose(readings, names)
    return {name: (status, detail) for name, status, detail in links}, chain.summary(links), notes


def setUpModule():
    # The fixtures' times are written as the live chain's clock read them.
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()


class HealthyChain(unittest.TestCase):
    def test_a_healthy_chain_names_no_broken_link(self):
        got, line, _ = verdicts(fixture("readings-healthy.json"))
        self.assertEqual(line, "All links OK. Check: camera hub.")
        self.assertEqual(got["camera hub"], (chain.WARN, "up, but no camera page is open"))
        self.assertEqual(got["Caddy"], (chain.OK, "row.example.com serves this bridge's feed"))
        self.assertEqual(got["db writes"], (chain.OK, "newest stroke 207 written 2 s ago"))


class BrokenLinks(unittest.TestCase):
    def test_the_bridge_not_answering_is_named_first(self):
        # Recorded with the bridge address pointed at a closed port.
        got, line, _ = verdicts(fixture("readings-bridge-down.json"), {"bridge": "studio:8799", "hub": "studio:8766"})
        self.assertEqual(line, "Broken: bridge. Not answering at studio:8799 ([Errno 61] Connection refused). "
                               "Also failing: /obs/ws.")
        self.assertEqual(got["PM5 link"][0], chain.SKIP)

    def test_a_stalled_bridge_loop_is_named(self):
        # That night's Home Assistant posts held the loop this long (seconds, from
        # the bridge log), and the computer's load was 710 on 10 cores.
        r = fixture("readings-healthy.json")
        r["http"] = [{"status": 200, "seconds": s} for s in (0.04, 1.32, 2.55, 0.31, 3.29)]
        r["load"] = {"one_minute": 710.6, "cores": 10}
        got, line, notes = verdicts(r)
        self.assertEqual(got["bridge"], (chain.FAIL, (
            "its loop is stalling: answers took up to 3.3 s, so strokes reach the page late; "
            "this computer's load is 711 on 10 cores")))
        self.assertTrue(line.startswith("Broken: bridge. Its loop is stalling"), line)
        self.assertIn("this computer's load is 711 on 10 cores, so the bridge can fall behind during a row", notes)

    def test_the_db_falling_behind_the_feed_is_named(self):
        # The bridge's real rows for strokes 198-207 of that piece; the db stops
        # at stroke 200 while the feed goes on counting to 207.
        strokes = [
            (16029, 1797924624.30213, 198, 717.36, 2104.3), (16030, 1797924627.03249, 199, 719.91, 2110.8),
            (16031, 1797924629.56015, 200, 722.95, 2120.2),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rowing.db")
            con = sqlite3.connect(path)
            con.executescript(BRIDGE_SCHEMA)
            con.executemany("INSERT INTO strokes (id, session_id, t, stroke_count, elapsed_s, distance_m) "
                            "VALUES (?, 38, ?, ?, ?, ?)", strokes)
            con.commit()
            con.close()
            r = fixture("readings-healthy.json")
            r["db"] = chain.probe_db(path)
        got, line, _ = verdicts(r)
        self.assertEqual(got["db writes"], (chain.FAIL, (
            "the bridge counted stroke 207 at 11:31:37 PM, but rowing.db's newest is stroke 200 from 11:30:29 PM")))
        self.assertTrue(line.startswith("Broken: db writes."), line)

    def test_another_program_on_the_feed_port_is_named_as_the_feed(self):
        # The answer a voice server holding 127.0.0.1:8765 gave a WebSocket client that night.
        answer = (b"HTTP/1.1 403 Forbidden\r\nDate: Tue, 22 Dec 2026 07:19:35 GMT\r\nConnection: close\r\n"
                  b"Content-Length: 0\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n")
        with OneShotServer(lambda conn: conn.sendall(answer)) as url:
            feed = chain.ws_read(url + "/obs/ws", seconds=1.0)
        self.assertEqual(feed["status"], 403)
        r = fixture("readings-healthy.json")
        r["feed"] = feed
        got, line, _ = verdicts(r)
        self.assertEqual(got["/obs/ws"], (chain.FAIL, "studio:8765/obs/ws answered HTTP 403 instead of a WebSocket"))
        self.assertTrue(line.startswith("Broken: /obs/ws."), line)

    def test_a_proxy_serving_another_bridge_is_named_as_caddy(self):
        # The public site answering with the feed as it stood four minutes earlier
        # is what a proxy left pointing at the old bridge looks like.
        r = fixture("readings-healthy.json")
        r["public"]["feed"] = fixture("feed-earlier.json")
        got, line, _ = verdicts(r)
        self.assertEqual(got["Caddy"], (chain.FAIL, (
            "row.example.com serves a different bridge: it shows stroke 183, this bridge stroke 207")))
        self.assertTrue(line.startswith("Broken: Caddy."), line)

    def test_a_refused_slack_sign_in_is_named(self):
        r = fixture("readings-healthy.json")
        r["slack"] = {"ok": False, "error": "invalid_auth"}  # Slack's answer for a signed-out token
        got, line, _ = verdicts(r)
        self.assertEqual(got["row_tracker/Slack"], (chain.FAIL, "Slack refuses the row log's sign-in: invalid_auth"))
        self.assertTrue(line.startswith("Broken: row_tracker/Slack."), line)

    def test_a_hub_that_does_not_see_the_pm5_is_named(self):
        r = fixture("readings-healthy.json")
        r["hub"] = copy.deepcopy(r["hub"])
        r["hub"]["json"]["capture"] = False
        got, line, _ = verdicts(r)
        self.assertEqual(got["camera hub"], (chain.FAIL, (
            "up, but it does not see the PM5 as connected, so it is not filming: check its --bridge feed; "
            "127.0.0.1:8765 is speech-to-speech (pid 831)")))
        self.assertTrue(line.startswith("Broken: camera hub."), line)


class KeptVideo(unittest.TestCase):
    """The hub keeps every row's video small (ROT-75, `--keep compressed`) and says in /api/status how it is
    going; the ask was that this line names a failed copy, free space under the 50 GB floor, and the videos
    deleted for space. The block's shape is what rowform.hub.keep.archive_status returns."""

    def hub_with(self, **video):
        r = fixture("readings-healthy.json")
        r["hub"] = copy.deepcopy(r["hub"])
        r["hub"]["json"]["keep"] = "compressed"
        r["hub"]["json"]["video"] = {"kept": 41, "kept_bytes": 7_900_000_000, "oldest": "20261201T060000-hub-side",
                                     "waiting": 0, "failed": [], "removed_for_disk": 0, "removed_for_disk_at": None,
                                     "deletable": 39, "free_gb": 450.2, "floor_gb": 50.0, "floor_breached": False,
                                     **video}
        return r

    def test_a_healthy_archive_changes_nothing(self):
        got, _, _ = verdicts(self.hub_with())
        self.assertEqual(got["camera hub"], (chain.WARN, "up, but no camera page is open"))

    def test_a_failed_copy_is_named_with_its_stream_and_why(self):
        r = self.hub_with(waiting=2, failed=[{"stream": "20261222T203505-hub-side", "error": "KeepError: the copy "
                                              "decodes to 59 pictures, the spool holds 60"}])
        got, line, _ = verdicts(r)
        self.assertEqual(got["camera hub"], (chain.WARN, (
            "up, but the video copy of 20261222T203505-hub-side failed, its spool is kept and it is tried again at "
            "the next hub start: KeepError: the copy decodes to 59 pictures, the spool holds 60")))

    def test_free_space_under_the_floor_with_older_videos_left_is_a_warning_not_broken(self):
        got, line, _ = verdicts(self.hub_with(free_gb=41.3, floor_breached=True))
        self.assertEqual(got["camera hub"], (chain.WARN, (
            "up, but free space is 41.3 GB, under the 50.0 GB floor: the oldest of 39 kept videos go at the next copy")))
        self.assertFalse(line.startswith("Broken"), line)

    def test_free_space_under_the_floor_with_nothing_older_to_delete_is_broken(self):
        got, line, _ = verdicts(self.hub_with(kept=1, deletable=0, free_gb=41.3, floor_breached=True))
        self.assertEqual(got["camera hub"], (chain.FAIL, (
            "up, but free space is 41.3 GB, under the 50.0 GB floor with no older kept video left to delete: "
            "free some disk")))
        self.assertTrue(line.startswith("Broken: camera hub."), line)

    def test_videos_deleted_for_space_this_week_are_named(self):
        deleted_at = time.time() - 3600
        got, _, _ = verdicts(self.hub_with(removed_for_disk=3, removed_for_disk_at=deleted_at))
        status, text = got["camera hub"]
        self.assertEqual(status, chain.WARN)
        self.assertIn("3 kept videos deleted for space", text)
        self.assertIn("the oldest kept is 20261201T060000-hub-side", text)

    def test_videos_deleted_for_space_weeks_ago_are_not(self):
        got, _, _ = verdicts(self.hub_with(removed_for_disk=3, removed_for_disk_at=time.time() - 30 * 86400))
        self.assertEqual(got["camera hub"], (chain.WARN, "up, but no camera page is open"))


class Tailnet(unittest.TestCase):
    """Camera frames reached the hub 14 to 100 s late while tailscaled ran as a throttled
    launchd daemon and other work pushed the load past 500; the ask was to keep them within a
    few hundred milliseconds, so row health names tailscaled when it is the slow link and
    when its plist has lost ProcessType Interactive. Readings recorded on the bridge's
    computer at load 700 to 1,000 (fixtures/tailnet-*.json, launchctl-*.txt): throttled-*
    before tailscaled-interactive.sh ran, interactive-loaded after it."""

    def with_tailnet(self, name):
        r = fixture("readings-healthy.json")
        r.update(fixture(name))
        return r

    def test_tailscaled_holding_round_trips_up_is_named_as_the_tailnet_not_the_bridge(self):
        got, line, notes = verdicts(self.with_tailnet("tailnet-throttled-held.json"))
        self.assertEqual(got["tailnet"], (chain.FAIL, (
            "a round trip through tailscaled took up to 451 ms (28 ms on the LAN address, so the delay is "
            "tailscaled's), and camera frames and the feed wait as long; tailscaled runs as a throttled launchd "
            "daemon at priority 20 (see the note for the fix)")))
        self.assertEqual(got["bridge"], (chain.WARN, (
            "answers took up to 1.9 s, but over a tailnet that is late itself (see tailnet)")))
        self.assertTrue(line.startswith("Broken: tailnet. A round trip through tailscaled"), line)
        # The fix sits in a note: the summary line ends with a period a copied command would keep.
        self.assertIn("to run tailscaled at the normal priority, between rows (the tailnet drops for a few "
                      "seconds): " + chain.FIX_TAILSCALED, notes)

    def test_a_throttled_tailscaled_is_named_while_the_tailnet_is_still_quick(self):
        got, line, _ = verdicts(self.with_tailnet("tailnet-throttled-quiet.json"))
        self.assertEqual(got["tailnet"], (chain.WARN, (
            "tailscaled runs as a throttled launchd daemon at priority 20, so under load camera frames and the "
            "feed wait for it (round trips through it take up to 7 ms now; see the note for the fix)")))
        self.assertEqual(line, "All links OK. Check: tailnet, camera hub.")

    def test_an_interactive_tailscaled_under_load_reads_ok_with_no_fix(self):
        got, _, notes = verdicts(self.with_tailnet("tailnet-interactive-loaded.json"))
        self.assertEqual(got["tailnet"], (chain.OK, (
            "tailscaled runs as an interactive launchd job at priority 31; round trips through it take up to 14 ms")))
        self.assertFalse([n for n in notes if "tailscaled" in n], notes)

    def test_reads_tailscaleds_class_from_launchctl(self):
        with open(os.path.join(HERE, "fixtures", "launchctl-tailscaled-daemon.txt"), encoding="utf-8") as f:
            printed = f.read()
        answers = {"launchctl": printed, "ps": "  20\n"}  # what ps -o pri= printed for that pid
        real_run = chain.run
        chain.run = lambda argv, **_: (0, answers[argv[0]], "")
        try:
            got = chain.probe_tailscaled()
        finally:
            chain.run = real_run
        self.assertEqual(got, {"spawn_type": "daemon (3)", "pid": 299, "priority": 20})

    def test_a_refused_handshake_still_times_a_round_trip(self):
        # The bridge being down must not read as tailscaled losing packets.
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        ms = chain.connect_ms("127.0.0.1", port)
        self.assertIsInstance(ms, float)
        self.assertLess(ms, 1000)


class BridgeClass(unittest.TestCase):
    """On Dec 23 the bridge logged the camera hub's feed socket falling behind again and again
    mid-row. Two plain readers opened beside it on the same computer fell behind at the same
    moments by the same counts, while the hub answered in under half a second: the bridge's own
    loop went up to 20 s at a time without a turn, because its plist had no ProcessType and
    launchd ran it throttled at priority 20 while phone checks loaded the computer. So row health names
    a bridge job in that class, with the fix, even while it still answers quickly.
    fixtures/launchctl-bridge-interactive.txt is the bridge's job after the fix, and
    launchctl-agent-daemon.txt a LaunchAgent with no ProcessType on the same computer."""

    PLIST = "/Users/m1studio1/Library/LaunchAgents/com.m1studio1.pm5bridge.plist"
    FIX = ("to run the bridge at the normal priority (the PM5 link drops for a few seconds): give "
           "~/Library/LaunchAgents/com.m1studio1.pm5bridge.plist ProcessType Interactive, as pm5-ha-bridge's own "
           "copy has, then run launchctl bootout gui/501/com.m1studio1.pm5bridge && launchctl bootstrap gui/501 "
           "~/Library/LaunchAgents/com.m1studio1.pm5bridge.plist")

    def with_job(self, spawn_type, priority):
        r = fixture("readings-healthy.json")
        r["launchd"].update(spawn_type=spawn_type, priority=priority, path=self.PLIST)
        return r

    def verdicts_on_the_bridges_computer(self, r):
        with mock.patch.dict(os.environ, {"HOME": "/Users/m1studio1"}), mock.patch.object(chain.os, "getuid",
                                                                                          return_value=501):
            return verdicts(r)

    def test_a_throttled_bridge_that_still_answers_quickly_is_named_with_the_fix(self):
        got, line, notes = self.verdicts_on_the_bridges_computer(self.with_job("daemon (3)", 20))
        self.assertEqual(got["bridge"], (chain.WARN, (
            "running (pid 80448, answers in 479 ms), but launchd runs it as a throttled daemon at priority 20, "
            "so under load its loop goes seconds without a turn and every socket of the feed falls behind "
            "(see the note for the fix)")))
        self.assertEqual(line, "All links OK. Check: bridge, camera hub.")
        self.assertIn(self.FIX, notes)

    def test_a_stalling_throttled_bridge_names_its_class_beside_the_load(self):
        # The gaps a plain reader of the feed saw at 4:58 PM that day, in seconds: each is a
        # stretch the loop had no turn, which an answer waits out too. The load was 840 on 10
        # cores later in that row.
        r = self.with_job("daemon (3)", 20)
        r["http"] = [{"status": 200, "seconds": s} for s in (0.978, 3.964, 3.834, 5.255, 7.666)]
        r["load"] = {"one_minute": 840.0, "cores": 10}
        got, line, notes = self.verdicts_on_the_bridges_computer(r)
        self.assertEqual(got["bridge"], (chain.FAIL, (
            "its loop is stalling: answers took up to 7.7 s, so strokes reach the page late; launchd runs it as a "
            "throttled daemon at priority 20 (see the note for the fix); this computer's load is 840 on 10 cores")))
        self.assertTrue(line.startswith("Broken: bridge. Its loop is stalling"), line)
        self.assertIn(self.FIX, notes)

    def test_an_interactive_bridge_reads_ok_with_no_fix(self):
        got, _, notes = self.verdicts_on_the_bridges_computer(self.with_job("interactive (4)", 31))
        self.assertEqual(got["bridge"], (chain.OK, "running (pid 80448, answers in 479 ms)"))
        self.assertFalse([n for n in notes if "bridge at the normal priority" in n], notes)

    def test_a_plist_path_with_a_space_is_quoted_whole_in_the_fix(self):
        r = self.with_job("daemon (3)", 20)
        r["launchd"]["path"] = "/Users/m1studio1/Library/Launch Agents/com.m1studio1.pm5bridge.plist"
        _, _, notes = self.verdicts_on_the_bridges_computer(r)
        fix = next(n for n in notes if "bridge at the normal priority" in n)
        self.assertTrue(fix.endswith(
            "launchctl bootstrap gui/501 '/Users/m1studio1/Library/Launch Agents/com.m1studio1.pm5bridge.plist'"), fix)

    def probe(self, name, ps):
        with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as f:
            answers = {"launchctl": f.read(), "ps": ps}
        with mock.patch.object(chain, "run", lambda argv, **_: (0, answers[argv[0]], "")):
            return chain.probe_launchd("com.m1studio1.pm5bridge")

    def test_reads_the_bridge_jobs_class_from_launchctl(self):
        self.assertEqual(self.probe("launchctl-bridge-interactive.txt", "  31\n"), {
            "label": "com.m1studio1.pm5bridge", "loaded": True, "pid": 69922, "last_exit": 0,
            "spawn_type": "interactive (4)", "path": self.PLIST, "priority": 31})

    def test_reads_a_launch_agent_with_no_process_type_as_a_daemon(self):
        got = self.probe("launchctl-agent-daemon.txt", "  20\n")
        self.assertEqual((got["spawn_type"], got["priority"], got["last_exit"]), ("daemon (3)", 20, "(never exited)"))
        self.assertIsInstance(got["pid"], int)


class FeedReader(unittest.TestCase):
    def test_reads_the_bridge_feed_as_sent(self):
        # The recorded feed, sent as the bridge's aiohttp server frames it: one
        # unfragmented text frame per message, with a ping between two of them.
        sent = [m for _, m in fixture("feed-earlier.json")["messages"]]

        def serve(conn):
            request = b""
            while b"\r\n\r\n" not in request:
                request += conn.recv(4096)
            conn.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                         b"Sec-WebSocket-Accept: unused\r\n\r\n")
            for i, message in enumerate(sent):
                conn.sendall(server_frame(1, json.dumps(message).encode()))
                if i == 1:
                    conn.sendall(server_frame(9, b"hb"))
            conn.sendall(server_frame(8, struct.pack("!H", 1000)))

        with OneShotServer(serve) as url:
            feed = chain.ws_read(url + "/obs/ws", seconds=3.0)
        self.assertEqual(feed["status"], 101)
        self.assertIsNone(feed["error"])
        self.assertEqual([m for _, m in feed["messages"]], sent)


def server_frame(op, payload):
    n = len(payload)
    head = bytes([0x80 | op, n]) if n < 126 else (
        bytes([0x80 | op, 126]) + struct.pack("!H", n) if n < 65536 else bytes([0x80 | op, 127]) + struct.pack("!Q", n))
    return head + payload


class OneShotServer:
    """A loopback TCP server that hands its first connection to ``handle``."""

    def __init__(self, handle):
        self.handle = handle
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)

    def _run(self):
        conn, _ = self.sock.accept()
        try:
            self.handle(conn)
            time.sleep(0.2)  # let the client read before the socket closes under it
        finally:
            conn.close()

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.sock.getsockname()[1]}"

    def __exit__(self, *exc):
        self.thread.join(5)
        self.sock.close()


# The bridge's own tables, as its rowing.db holds them (pm5_db.py).
BRIDGE_SCHEMA = """
CREATE TABLE strokes (
  id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, t REAL NOT NULL, stroke_count INTEGER,
  elapsed_s REAL, distance_m REAL, stroke_m REAL, split_s REAL, stroke_rate REAL, heart_rate REAL,
  drive_length_m REAL, drive_time_s REAL, recovery_time_s REAL, stroke_distance_m REAL,
  peak_force_lbf REAL, avg_force_lbf REAL, work_j REAL, stroke_power_w REAL,
  stroke_calories_per_hour REAL, projected_work_time_s REAL, projected_work_distance_m REAL,
  drag_factor INTEGER, total_calories INTEGER, avg_power_w REAL, force_curve TEXT);
CREATE TABLE row_log (
  session_id INTEGER NOT NULL, mark INTEGER NOT NULL DEFAULT 1, mark_at REAL NOT NULL,
  ts TEXT NOT NULL UNIQUE, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
  next_try REAL, updated_at REAL, note TEXT, PRIMARY KEY (session_id, mark));
"""

if __name__ == "__main__":
    unittest.main()
