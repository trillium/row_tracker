#!/usr/bin/env python3
"""``row health``: check each link of the live rowing chain and name the broken one.

The chain, in the order a stroke travels:

    PM5 link    the erg's Bluetooth link to the bridge (``connected`` in the feed)
    bridge      pm5_bridge.py under launchd: running, at the normal priority, and its
                one event loop answering
    db writes   the bridge's rowing.db keeps up with the strokes it counts
    tailnet     tailscaled on this computer, which carries the feed out, Caddy's copy
                of it and every camera frame, and even the camera hub's own reads of
                the bridge (traffic to this computer's own tailnet address goes out
                through tailscaled and back): its launchd class, and how long a round
                trip through it takes beside one on the LAN address
    /obs/ws     the live feed the /strokes page reads, on the tailnet address
    Caddy       the public site's reverse proxy serves this same feed
    row_tracker/Slack  the row log the bridge runs at each 5,000 m: rows.txt's
                checkout, GitHub, and the Slack sign-in it posts with
    camera hub  ``row form hub``: answering, and filming while the PM5 is connected

Every probe only reads: the Slack check is ``auth.test`` (posts nothing), the
GitHub check is ``git ls-remote``, the database opens read-only, the tailnet
check opens and closes TCP connections. The tailnet line's fix,
``sudo health/tailscaled-interactive.sh``, is a separate script. Standard
library only, because macOS's own python3 (3.9) is what ``row`` runs.

Configuration, all optional (row.sh loads ``.env.health`` beside it first):

    ROW_BRIDGE_URL   default http://<this computer's tailnet IPv4>:8765
    ROW_BRIDGE_DB    default ~/.pm5-bridge/rowing.db
    ROW_BRIDGE_LABEL default the ~/Library/LaunchAgents job whose name has "pm5bridge"
    ROW_PUBLIC_URL   the public site, e.g. https://row.example.com (unset: Caddy is skipped)
    ROW_TRACKER_DIR  the checkout the bridge's row log runs, default ~/code/row_tracker
    ROW_HUB_URL      default https://<this computer's tailnet name>:8766

Exit status: 0 when no link is broken, 1 when one is.
"""
from __future__ import annotations

import base64
import concurrent.futures
import datetime
import json
import os
import shlex
import shutil
import socket
import sqlite3
import ssl
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"

FEED_SECONDS = 3.0
# A bridge whose loop answers this slowly is stalling: on the night this check
# was written, blocking Home Assistant posts held the loop 1-3 s at a time and
# strokes reached the page up to 2 minutes late.
STALL_S = 1.0
# The db's newest stroke may trail the feed's by the writer thread's queue,
# never by this much.
DB_BEHIND_S = 10.0
# A load this many times the core count starves the bridge's loop of CPU.
OVERLOAD_PER_CORE = 4
LATENCY_SAMPLES = 5
LATENCY_SPACING_S = 0.5
BRIDGE_PORT = 8765
HUB_PORT = 8766
TAILSCALED_LABEL = "com.tailscale.tailscaled"
# launchd's class for a job whose plist sets ProcessType Interactive; without it
# a job is a "daemon (3)", throttled to priority 20. tailscaled's installer and the
# bridge's own plist both once left it out.
INTERACTIVE = "interactive (4)"
_FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tailscaled-interactive.sh")
FIX_TAILSCALED = "sudo " + (shlex.quote(_FIX) if " " in _FIX else _FIX.replace(os.path.expanduser("~"), "~", 1))
# A camera frame or a feed update held longer than this in tailscaled is late on
# the page: the goal is "within a few hundred milliseconds".
TAILNET_SLOW_MS = 300.0
ROUND_TRIPS = 20
ROUND_TRIP_SPACING_S = 0.15


# -- probes (each returns plain data; nothing here decides a verdict) --------
def run(argv, timeout=10.0, env=None):
    """(exit status, stdout, stderr) of a command; (None, "", error) when it cannot run."""
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "", str(exc)


def tailnet_self():
    """This computer's tailnet (IPv4, short name), or (None, None) without Tailscale."""
    exe = shutil.which("tailscale")
    if not exe:
        return None, None
    code, out, _ = run([exe, "status", "--self", "--json"], timeout=5.0)
    if code != 0:
        return None, None
    try:
        me = json.loads(out)["Self"]
        ip4 = next(ip for ip in me["TailscaleIPs"] if "." in ip)
        return ip4, me["DNSName"].rstrip(".")
    except (ValueError, KeyError, StopIteration):
        return None, None


def _priority(pid):
    """A process's scheduling priority as ``ps -o pri=`` prints it, or None."""
    if not pid:
        return None
    code, out, _ = run(["ps", "-o", "pri=", "-p", str(pid)], timeout=5.0)
    return int(out) if code == 0 and out.strip().isdigit() else None


def probe_launchd(label=None):
    """The bridge's launchd job: {label, loaded, pid, last_exit, spawn_type, path, priority},
    or None when there is none.

    Read with ``launchctl print gui/<uid>/<label>``: ``launchctl list`` only lists the
    caller's own session, so from a background shell it misses the job.
    """
    if label is None:
        agents = os.path.expanduser("~/Library/LaunchAgents")
        found = sorted(f[:-6] for f in os.listdir(agents) if "pm5bridge" in f and f.endswith(".plist")) \
            if os.path.isdir(agents) else []
        if not found:
            return None
        label = found[0]
    code, out, _ = run(["launchctl", "print", f"gui/{os.getuid()}/{label}"], timeout=5.0)
    if code != 0:
        return {"label": label, "loaded": False, "pid": None, "last_exit": None,
                "spawn_type": None, "path": None, "priority": None}
    fields = {}
    for line in out.splitlines():
        key, sep, value = line.strip().partition(" = ")
        if sep and key in ("pid", "last exit code", "spawn type", "path") and key not in fields:
            fields[key] = value.strip()
    pid = fields.get("pid")
    pid = int(pid) if pid and pid.isdigit() else None
    last = fields.get("last exit code", "")
    return {"label": label, "loaded": True, "pid": pid,
            "last_exit": int(last) if last.lstrip("-").isdigit() else (last or None),
            "spawn_type": fields.get("spawn type"), "path": fields.get("path"), "priority": _priority(pid)}


def probe_tailscaled():
    """tailscaled's launch daemon: {spawn_type, pid, priority}, or None where there is none.

    ``tailscaled install-system-daemon`` installs that job; the Tailscale app runs its
    own system extension instead. ``launchctl print system/...`` needs no root.
    """
    code, out, _ = run(["launchctl", "print", f"system/{TAILSCALED_LABEL}"], timeout=5.0)
    if code != 0:
        return None
    fields = {}
    for line in out.splitlines():
        key, sep, value = line.strip().partition(" = ")
        if sep and key in ("pid", "spawn type") and key not in fields:
            fields[key] = value.strip()
    pid = int(fields["pid"]) if fields.get("pid", "").isdigit() else None
    return {"spawn_type": fields.get("spawn type"), "pid": pid, "priority": _priority(pid)}


def lan_ipv4(tailnet_ip=None):
    """This computer's IPv4 address on its default route, or None.

    Read from a UDP socket's own end after connect(), which sends nothing. With an exit
    node the default route is the tailnet itself, so that answer is no LAN address.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))      # TEST-NET-1 (RFC 5737)
            ip = s.getsockname()[0]
    except OSError:
        return None
    return None if ip in ("0.0.0.0", tailnet_ip) else ip


def connect_ms(ip, port, timeout=4.0):
    """One TCP handshake's time in ms, or None when nothing answered in ``timeout``.

    The kernel answers a handshake, with a SYN-ACK or a refusal alike, so no program's own
    loop is in this time: only the path to the address and back.
    """
    t0 = time.monotonic()
    try:
        socket.create_connection((ip, port), timeout=timeout).close()
    except ConnectionRefusedError:
        pass
    except OSError:
        return None
    return round((time.monotonic() - t0) * 1000, 1)


def probe_tailnet(tailnet_ip, lan_ip, port=BRIDGE_PORT):
    """tailscaled's launchd job, and handshake times to this computer's own tailnet
    address (out through tailscaled and back in) beside the same to its LAN address."""
    out = {"tailscaled": probe_tailscaled(), "tailnet_ms": [], "lan_ms": []}
    if not tailnet_ip:
        return out
    for i in range(ROUND_TRIPS):
        if i:
            time.sleep(ROUND_TRIP_SPACING_S)
        out["tailnet_ms"].append(connect_ms(tailnet_ip, port))
        if lan_ip:
            out["lan_ms"].append(connect_ms(lan_ip, port))
    return out


def http_get(url, timeout=4.0, data=None, headers=None):
    """{status, seconds, body} or {error, seconds}."""
    t0 = time.monotonic()
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return {"status": resp.status, "seconds": time.monotonic() - t0, "body": body}
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "seconds": time.monotonic() - t0, "body": b""}
    except (OSError, ValueError) as exc:
        reason = getattr(exc, "reason", None) or exc
        return {"error": str(reason) or type(exc).__name__, "seconds": time.monotonic() - t0}


def probe_latency(base):
    samples = []
    for i in range(LATENCY_SAMPLES):
        if i:
            time.sleep(LATENCY_SPACING_S)
        r = http_get(base + "/api/viewers")
        r.pop("body", None)
        samples.append(r)
    return samples


class _Frames:
    """Reads WebSocket frames (RFC 6455) from a socket; server frames are unmasked."""

    def __init__(self, sock, buf=b""):
        self.sock, self.buf = sock, buf

    def _exact(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("the server closed the socket")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def message(self):
        """(opcode, payload) of the next whole message; continuation frames are joined."""
        parts, first_op = [], None
        while True:
            b0, b1 = self._exact(2)
            op, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._exact(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._exact(8))[0]
            mask = self._exact(4) if b1 & 0x80 else None
            payload = self._exact(n)
            if mask:
                payload = bytes(c ^ mask[i % 4] for i, c in enumerate(payload))
            if op >= 8:                       # control frames may sit inside a fragmented message
                return op, payload
            if first_op is None:
                first_op = op
            parts.append(payload)
            if b0 & 0x80:
                return first_op, b"".join(parts)


def _client_frame(op, payload=b""):
    """A masked client frame (a client must mask, RFC 6455 5.3); payload under 126 bytes."""
    mask = os.urandom(4)
    return bytes([0x80 | op, 0x80 | len(payload)]) + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(payload))


def ws_read(url, seconds=FEED_SECONDS, timeout=4.0):
    """Read a WebSocket feed for ``seconds``.

    {status, error, messages: [(seconds since connect, decoded JSON)]}: status is the
    handshake's HTTP status (101 when it upgraded), None when nothing answered.
    """
    u = urllib.parse.urlsplit(url)
    secure = u.scheme in ("wss", "https")
    port = u.port or (443 if secure else 80)
    path = (u.path or "/") + ("?" + u.query if u.query else "")
    out = {"status": None, "error": None, "messages": []}
    sock = None
    t0 = time.monotonic()
    try:
        sock = socket.create_connection((u.hostname, port), timeout=timeout)
        if secure:
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=u.hostname)
        key = base64.b64encode(os.urandom(16)).decode()
        sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {u.netloc}\r\nUpgrade: websocket\r\n"
                      f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                      "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise ConnectionError("the server closed the socket during the handshake")
            buf += chunk
        head, buf = buf.split(b"\r\n\r\n", 1)
        out["status"] = int(head.split(b" ", 2)[1])
        if out["status"] != 101:
            return out
        frames, deadline = _Frames(sock, buf), t0 + seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            sock.settimeout(left)
            try:
                op, payload = frames.message()
            except socket.timeout:
                break
            if op == 8:
                break
            if op == 9:
                sock.sendall(_client_frame(10, payload[:125]))
            elif op == 1:
                try:
                    out["messages"].append((time.monotonic() - t0, json.loads(payload)))
                except ValueError:
                    pass
        try:
            sock.sendall(_client_frame(8, struct.pack("!H", 1000)))
        except OSError:
            pass
    except (OSError, ValueError, IndexError) as exc:
        out["error"] = str(exc) or type(exc).__name__
    finally:
        if sock is not None:
            sock.close()
    return out


def probe_db(path):
    """The newest stroke and the newest row-log entries in the bridge's rowing.db."""
    if not os.path.exists(path):
        return {"error": f"{path} does not exist"}
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        try:
            row = con.execute("SELECT session_id, t, stroke_count FROM strokes ORDER BY id DESC LIMIT 1").fetchone()
            log = con.execute("SELECT session_id, mark, ts, state, attempts, note FROM row_log "
                              "ORDER BY mark_at DESC LIMIT 5").fetchall()
        finally:
            con.close()
    except sqlite3.Error as exc:
        return {"error": str(exc)}
    newest = dict(zip(("session_id", "t", "stroke_count"), row)) if row else None
    keys = ("session_id", "mark", "ts", "state", "attempts", "note")
    return {"newest": newest, "row_log": [dict(zip(keys, r)) for r in log]}


def probe_tracker(path):
    if not os.path.isdir(os.path.join(path, ".git")):
        return {"exists": False}
    rows = os.path.join(path, "rows.txt")
    last = None
    if os.path.exists(rows):
        with open(rows, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        last = lines[-1] if lines else None
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    code, _, err = run(["git", "-C", path, "ls-remote", "--exit-code", "origin", "HEAD"], timeout=10.0, env=env)
    remote = {"ok": code == 0, "error": None if code == 0 else (err.strip().splitlines() or ["git ls-remote failed"])[-1]}
    return {"exists": True, "last_row": last, "remote": remote}


def slack_creds(path):
    """SLACK_TOKEN, SLACK_COOKIE, SLACK_API_BASE from the creds file row.sh sources.

    Read by sourcing it in bash, exactly as row.sh does, so its quoting can never
    read differently here; the values come back over a pipe, never on a command line.
    """
    if not os.path.exists(path):
        return None
    code, out, _ = run(["bash", "-c", 'set -a; . "$1"; printf "%s\\0" "${SLACK_TOKEN:-}" '
                        '"${SLACK_COOKIE:-}" "${SLACK_API_BASE:-}"', "_", path], timeout=5.0)
    if code != 0:
        return None
    token, cookie, base = (out.split("\0") + ["", "", ""])[:3]
    return {"token": token, "cookie": cookie, "base": base}


def probe_slack(creds):
    """Slack's auth.test with the row log's own sign-in: it checks the token, posts nothing."""
    if creds is None:
        return None
    if not creds["token"] or not creds["base"]:
        return {"ok": False, "error": "SLACK_TOKEN or SLACK_API_BASE is empty"}
    data = urllib.parse.urlencode({"token": creds["token"]}).encode()
    r = http_get(creds["base"].rstrip("/") + "/auth.test", timeout=5.0, data=data,
                 headers={"Cookie": creds["cookie"]})
    if "error" in r:
        return {"ok": False, "error": r["error"]}
    try:
        answer = json.loads(r["body"])
    except ValueError:
        return {"ok": False, "error": f"HTTP {r['status']}, not JSON"}
    return {"ok": bool(answer.get("ok")), "error": answer.get("error")}


def probe_hub(url):
    r = http_get(url.rstrip("/") + "/api/status")
    if "error" in r or r["status"] != 200:
        return {k: r.get(k) for k in ("status", "error")}
    try:
        return {"status": 200, "json": json.loads(r["body"])}
    except ValueError:
        return {"status": 200, "error": "not JSON"}


def _program(pid):
    """A process's program name, past its interpreter: ``speech-to-speech``, not ``Python``."""
    code, out, _ = run(["ps", "-o", "args=", "-p", str(pid)], timeout=5.0)
    words = out.split() if code == 0 else []
    for word in words:
        base = os.path.basename(word)
        if base.lower().rstrip("0123456789.") not in ("python", "node", "ruby", "perl", "bash", "zsh", "sh"):
            return base
    return os.path.basename(words[0]) if words else None


def probe_loopback():
    """Whether 127.0.0.1:8765 is the bridge, and if not, which program holds it."""
    r = http_get(f"http://127.0.0.1:{BRIDGE_PORT}/api/viewers", timeout=2.0)
    try:
        if r.get("status") == 200 and "total" in json.loads(r["body"]):
            return {"bridge": True}
    except ValueError:
        pass
    owner = None
    code, out, _ = run(["lsof", "-nP", f"-iTCP@127.0.0.1:{BRIDGE_PORT}", "-sTCP:LISTEN", "-Fpc"], timeout=5.0)
    if code == 0:
        names = [ln[1:] for ln in out.splitlines() if ln.startswith("c")]
        pids = [ln[1:] for ln in out.splitlines() if ln.startswith("p")]
        if pids:
            owner = f"{_program(pids[0]) or (names or ['a program'])[0]} (pid {pids[0]})"
    return {"bridge": False, "owner": owner, "answer": r.get("status") or r.get("error")}


def gather(cfg):
    """Run every probe, those that can in parallel, and return their readings."""
    bridge, public = cfg["bridge_url"].rstrip("/"), (cfg.get("public_url") or "").rstrip("/")
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        jobs = {
            "launchd": pool.submit(probe_launchd, cfg.get("label")),
            "http": pool.submit(probe_latency, bridge),
            "feed": pool.submit(ws_read, bridge + "/obs/ws"),
            "tracker": pool.submit(probe_tracker, cfg["tracker_dir"]),
            "slack": pool.submit(lambda: probe_slack(slack_creds(os.path.join(cfg["tracker_dir"], ".slack-creds")))),
            "hub": pool.submit(probe_hub, cfg["hub_url"]),
            "loopback": pool.submit(probe_loopback),
            "tailnet": pool.submit(probe_tailnet, cfg.get("ip4"), lan_ipv4(cfg.get("ip4"))),
        }
        if public:
            jobs["public_page"] = pool.submit(http_get, public + "/strokes")
            jobs["public_feed"] = pool.submit(ws_read, public + "/obs/ws")
        r = {k: f.result() for k, f in jobs.items()}
    # Read the database after the feed has been read, so a stroke the feed saw
    # last has had the whole feed window to be written.
    r["db"] = probe_db(cfg["db"])
    r["now"] = time.time()
    r["load"] = {"one_minute": os.getloadavg()[0], "cores": os.cpu_count()}
    if public:
        page = r.pop("public_page")
        page.pop("body", None)
        r["public"] = {"url": public, "page": page, "feed": r.pop("public_feed")}
    else:
        r["public"] = None
    return r


# -- verdicts (pure: readings in, one line per link out) ---------------------
def _last(messages, kind):
    for _at, m in reversed(messages):
        if isinstance(m, dict) and m.get("type") == kind:
            return m
    return None


def _clock(t):
    return time.strftime("%-I:%M:%S %p", time.localtime(t))


def _ago(seconds):
    if seconds < 90:
        return f"{seconds:.0f} s ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min ago"
    if seconds < 172800:
        return f"{seconds / 3600:.0f} h ago"
    return f"{seconds / 86400:.0f} days ago"


def _row_time(ts):
    """rows.txt's ISO timestamp as it is read aloud: ``Dec 21, 12:58 PM``."""
    try:
        return datetime.datetime.fromisoformat(ts).strftime("%b %-d, %-I:%M %p")
    except (TypeError, ValueError):
        return ts or "none"


def _overloaded(r):
    load = r.get("load") or {}
    return bool(load.get("cores")) and load.get("one_minute", 0) >= OVERLOAD_PER_CORE * load["cores"]


def check_pm5(r):
    feed = r["feed"]
    stats = _last(feed["messages"], "stats")
    if stats is None:
        return SKIP, "unknown: no feed from the bridge"
    if not stats.get("connected"):
        return WARN, "not connected; the bridge lets go of an idle erg, so row a stroke and check again"
    strokes = _last(feed["messages"], "strokes")
    return OK, "connected, rowing" if strokes and strokes.get("in_row") else "connected, not rowing"


def _bridge_throttled(r):
    job = r.get("launchd")
    return bool(job and job.get("pid")) and job.get("spawn_type") not in (None, INTERACTIVE)


def check_bridge(r, names):
    job = r.get("launchd")
    if job is not None and not job["loaded"]:
        return FAIL, f"launchd job {job['label']} is not loaded: launchctl bootstrap it"
    if job is not None and job["pid"] is None:
        return FAIL, f"launchd job {job['label']} is not running (last exit {job['last_exit']})"
    answered = [s for s in r["http"] if s.get("status") == 200]
    if not answered:
        why = next((s.get("error") or f"HTTP {s.get('status')}" for s in r["http"]), "no answer")
        return FAIL, f"not answering at {names['bridge']} ({why})"
    worst = max(s["seconds"] for s in r["http"])
    throttled = ""
    if _bridge_throttled(r):
        prio = f" at priority {job['priority']}" if job.get("priority") is not None else ""
        throttled = f"launchd runs it as a throttled {job['spawn_type'].split(' (')[0]}{prio}"
    if worst >= STALL_S and check_tailnet(r)[0] == FAIL:
        return WARN, f"answers took up to {worst:.1f} s, but over a tailnet that is late itself (see tailnet)"
    if worst >= STALL_S:
        detail = f"its loop is stalling: answers took up to {worst:.1f} s, so strokes reach the page late"
        if throttled:
            detail += f"; {throttled} (see the note for the fix)"
        if _overloaded(r):
            detail += f"; this computer's load is {r['load']['one_minute']:.0f} on {r['load']['cores']} cores"
        return FAIL, detail
    pid = f"pid {job['pid']}, " if job else ""
    if throttled:
        # A quick answer now does not clear a throttled job: on Dec 23, at priority 20 under
        # phone-check load, the loop went up to 20 s at a time without a turn and fell nearly
        # 2 minutes behind the PM5; it then sent the frames that had piled up all at once, and
        # every socket of the feed fell behind together.
        return WARN, (f"running ({pid}answers in {worst * 1000:.0f} ms), but {throttled}, so under load its "
                      "loop goes seconds without a turn and every socket of the feed falls behind "
                      "(see the note for the fix)")
    return OK, f"running ({pid}answers in {worst * 1000:.0f} ms)"


def check_db(r):
    db = r["db"]
    if "error" in db:
        return FAIL, f"cannot read rowing.db: {db['error']}"
    newest = db["newest"]
    if newest is None:
        return WARN, "rowing.db has no strokes yet"
    strokes = _last(r["feed"]["messages"], "strokes")
    counted = strokes.get("last_stroke_at") if strokes else None
    if isinstance(counted, (int, float)) and counted - newest["t"] > DB_BEHIND_S:
        return FAIL, (f"the bridge counted stroke {strokes.get('stroke_count')} at {_clock(counted)}, but "
                      f"rowing.db's newest is stroke {newest['stroke_count']} from {_clock(newest['t'])}")
    return OK, f"newest stroke {newest['stroke_count']} written {_ago(r['now'] - newest['t'])}"


def _tailscaled_throttled(r):
    daemon = (r.get("tailnet") or {}).get("tailscaled")
    return daemon is not None and daemon["spawn_type"] not in (None, INTERACTIVE)


def check_tailnet(r):
    tn = r.get("tailnet")
    if tn is None:
        return SKIP, "not checked"
    daemon = tn["tailscaled"]
    if daemon is None and not tn["tailnet_ms"]:
        return SKIP, "not checked: no tailnet address and no tailscaled launch daemon here"
    throttled = _tailscaled_throttled(r)
    prio = f" at priority {daemon['priority']}" if daemon and daemon.get("priority") is not None else ""
    if throttled:
        kind = f"tailscaled runs as a throttled launchd {daemon['spawn_type'].split(' (')[0]}{prio}"
    elif daemon and daemon["spawn_type"] == INTERACTIVE:
        kind = f"tailscaled runs as an interactive launchd job{prio}"
    else:
        kind = f"tailscaled runs as a launchd daemon{prio}" if daemon else "tailscaled"
    trips = [ms for ms in tn["tailnet_ms"] if ms is not None]
    lan = [ms for ms in tn["lan_ms"] if ms is not None]
    lost = len(tn["tailnet_ms"]) - len(trips)
    if lost or (trips and max(trips) >= TAILNET_SLOW_MS):
        held = f"{lost} of {len(tn['tailnet_ms'])} round trips through tailscaled got no answer in 4 s" if lost \
            else f"a round trip through tailscaled took up to {max(trips):.0f} ms"
        if lan:
            held += f" ({max(lan):.0f} ms on the LAN address" + (
                ", so the delay is tailscaled's)" if max(lan) < TAILNET_SLOW_MS else ", so this computer itself is behind)")
        detail = f"{held}, and camera frames and the feed wait as long"
        return FAIL, detail + (f"; {kind} (see the note for the fix)" if throttled else "")
    upto = f"round trips through it take up to {max(trips):.0f} ms" if trips else "no round trips measured"
    if throttled:
        return WARN, f"{kind}, so under load camera frames and the feed wait for it ({upto} now; see the note for the fix)"
    return OK, f"{kind}; {upto}"


def check_feed(r, names):
    feed = r["feed"]
    if feed["status"] is None:
        return FAIL, f"cannot connect to {names['bridge']}/obs/ws: {feed['error']}"
    if feed["status"] != 101:
        return FAIL, f"{names['bridge']}/obs/ws answered HTTP {feed['status']} instead of a WebSocket"
    if not feed["messages"]:
        return FAIL, f"connected, but sent nothing in {FEED_SECONDS:.0f} s"
    return OK, f"live: {len(feed['messages'])} updates in {FEED_SECONDS:.0f} s"


def _feed_marks(feed):
    """What identifies a bridge's feed at one moment: its stroke counts and PM5 times."""
    marks = set()
    for _at, m in feed["messages"]:
        if not isinstance(m, dict):
            continue
        if m.get("type") == "strokes" and m.get("stroke_count") is not None:
            marks.add(("stroke", m["stroke_count"]))
        if m.get("type") == "stats":
            marks.add(("elapsed", (m.get("raw") or {}).get("elapsed_time_s")))
    return marks


def check_caddy(r):
    pub = r["public"]
    if pub is None:
        return SKIP, "not checked: set ROW_PUBLIC_URL in .env.health"
    host = urllib.parse.urlsplit(pub["url"]).hostname
    page, feed = pub["page"], pub["feed"]
    if "error" in page:
        return FAIL, f"{host} is not answering ({page['error']}): Caddy or the server it runs on is down"
    if page["status"] in (502, 503, 504):
        return FAIL, f"{host} answers HTTP {page['status']}: Caddy is up but cannot reach the bridge"
    if page["status"] != 200:
        return FAIL, f"{host}/strokes answered HTTP {page['status']}"
    if feed["status"] != 101:
        why = feed["error"] if feed["status"] is None else f"HTTP {feed['status']}"
        return FAIL, f"{host}/obs/ws does not pass the WebSocket through ({why})"
    if not feed["messages"]:
        return FAIL, f"{host}/obs/ws connected, but sent nothing in {FEED_SECONDS:.0f} s"
    here, there = _feed_marks(r["feed"]), _feed_marks(feed)
    if here and there and not here & there:
        theirs = _last(feed["messages"], "strokes") or {}
        ours = _last(r["feed"]["messages"], "strokes") or {}
        return FAIL, (f"{host} serves a different bridge: it shows stroke {theirs.get('stroke_count')}, "
                      f"this bridge stroke {ours.get('stroke_count')}")
    return OK, f"{host} serves this bridge's feed"


def check_tracker(r):
    tr, db, slack = r["tracker"], r["db"], r["slack"]
    if not tr["exists"]:
        return FAIL, "the row_tracker checkout is missing, so the bridge's row log has nowhere to write"
    for entry in db.get("row_log") or []:
        if entry["state"] == "pending" and entry["attempts"]:
            return FAIL, f"the row log for {entry['ts']} failed {entry['attempts']} times: {entry['note']}"
        if entry["state"] == "backfill":
            return WARN, f"{entry['ts']} needs a manual backfill: {entry['note']}"
    if not tr["remote"]["ok"]:
        return FAIL, f"GitHub is not reachable from the row_tracker checkout: {tr['remote']['error']}"
    if slack is None:
        return FAIL, "no .slack-creds in the row_tracker checkout, so rows are not posted"
    if not slack["ok"]:
        return FAIL, f"Slack refuses the row log's sign-in: {slack['error']}"
    return OK, f"last row {_row_time(tr['last_row'])}; GitHub reachable; Slack sign-in OK"


def check_hub(r, names):
    hub = r["hub"]
    if hub.get("status") != 200 or "json" not in hub:
        why = hub.get("error") or f"HTTP {hub.get('status')}"
        return FAIL, f"not answering at {names['hub']} ({why})"
    status = hub["json"]
    stats = _last(r["feed"]["messages"], "stats")
    pm5_on = bool(stats and stats.get("connected"))
    if pm5_on and not status.get("capture"):
        lb = r.get("loopback") or {}
        hint = f"; 127.0.0.1:{BRIDGE_PORT} is {lb.get('owner') or 'another program'}" if lb.get("bridge") is False else ""
        return FAIL, f"up, but it does not see the PM5 as connected, so it is not filming: check its --bridge feed{hint}"
    pages = sum(1 for v in (status.get("views") or {}).values() if v.get("connected"))
    video = _video_problem(status.get("video") or {})
    if video:
        return video
    if pages == 0:
        return WARN, "up, but no camera page is open"
    return OK, f"up, {'filming' if status.get('capture') else 'waiting for the PM5'}, {pages} camera page{'s' if pages != 1 else ''} open"


def _video_problem(video, now=None):
    """The hub's kept-video archive (its /api/status video block, `--keep compressed`) when it needs a person: a
    stream whose copy failed keeps its spool and is tried again at the next hub start; free space under the
    floor, which deletes the oldest kept videos at each copy and never the newest row's; and videos already
    deleted for space in the last week."""
    now = time.time() if now is None else now
    failed = video.get("failed") or []
    parts, status = [], WARN
    if video.get("floor_breached"):
        kept, free = video.get("deletable", 0), f"free space is {video.get('free_gb')} GB, under the {video.get('floor_gb')} GB floor"
        if kept:
            parts.append(f"{free}: the oldest of {kept} kept videos go at the next copy")
        else:
            status = FAIL
            parts.append(f"{free} with no older kept video left to delete: free some disk")
    if failed:
        more = f" (+{len(failed) - 1} more)" if len(failed) > 1 else ""
        parts.append(f"the video copy of {failed[0].get('stream')} failed, its spool is kept and it is tried again at "
                     f"the next hub start: {failed[0].get('error')}{more}")
    at = video.get("removed_for_disk_at")
    if at and now - at < 7 * 86400:
        n = video.get("removed_for_disk", 0)
        parts.append(f"{n} kept video{'s' if n != 1 else ''} deleted for space, the latest "
                     f"{datetime.datetime.fromtimestamp(at).strftime('%b %-d, %-I:%M %p')}; the oldest kept is "
                     f"{video.get('oldest')}")
    return (status, "up, but " + "; ".join(parts)) if parts else None


def diagnose(r, names):
    """[(link, status, detail)] in chain order, and notes that belong to no one link."""
    links = [
        ("PM5 link",) + check_pm5(r),
        ("bridge",) + check_bridge(r, names),
        ("db writes",) + check_db(r),
        ("tailnet",) + check_tailnet(r),
        ("/obs/ws",) + check_feed(r, names),
        ("Caddy",) + check_caddy(r),
        ("row_tracker/Slack",) + check_tracker(r),
        ("camera hub",) + check_hub(r, names),
    ]
    notes = []
    lb = r.get("loopback") or {}
    if lb.get("bridge") is False and lb.get("owner"):
        notes.append(f"127.0.0.1:{BRIDGE_PORT} is {lb['owner']}, not the bridge: anything on this computer "
                     f"that uses localhost:{BRIDGE_PORT} misses the bridge")
    if _bridge_throttled(r):
        notes.append(_bridge_fix(r["launchd"]))
    if _tailscaled_throttled(r):
        # A note, not the tailnet line: the summary line ends its detail with a period, which a
        # copied command would take along.
        notes.append(f"to run tailscaled at the normal priority, between rows (the tailnet drops for a few "
                     f"seconds): {FIX_TAILSCALED}")
    if _overloaded(r):
        notes.append(f"this computer's load is {r['load']['one_minute']:.0f} on {r['load']['cores']} cores, "
                     "so the bridge can fall behind during a row")
    return links, notes


def _bridge_fix(job):
    """The note that moves a throttled bridge job to the normal priority. launchd reads
    ProcessType only when it loads a job, so a kickstart would keep the old class."""
    home = os.path.expanduser("~")
    plist = job.get("path") or os.path.join(home, "Library", "LaunchAgents", job["label"] + ".plist")
    if " " in plist:
        plist = shlex.quote(plist)          # a quoted ~ would not expand
    elif plist.startswith(home + os.sep):
        plist = "~" + plist[len(home):]
    target = f"gui/{os.getuid()}"
    return (f"to run the bridge at the normal priority (the PM5 link drops for a few seconds): give {plist} "
            f"ProcessType Interactive, as pm5-ha-bridge's own copy has, then run "
            f"launchctl bootout {target}/{job['label']} && launchctl bootstrap {target} {plist}")


def summary(links):
    broken = [(name, detail) for name, status, detail in links if status == FAIL]
    if broken:
        name, detail = broken[0]
        line = f"Broken: {name}. {detail[:1].upper()}{detail[1:]}."
        if len(broken) > 1:
            line += " Also failing: " + ", ".join(name for name, _ in broken[1:]) + "."
        return line
    warned = [name for name, status, _ in links if status == WARN]
    return "All links OK." + (" Check: " + ", ".join(warned) + "." if warned else "")


# -- command -----------------------------------------------------------------
def config(env=None):
    env = os.environ if env is None else env
    ip4, name = tailnet_self()
    home = os.path.expanduser("~")
    bridge_url = env.get("ROW_BRIDGE_URL") or f"http://{ip4 or '127.0.0.1'}:{BRIDGE_PORT}"
    hub_url = env.get("ROW_HUB_URL") or f"https://{name or 'localhost'}:{HUB_PORT}"
    return {
        "bridge_url": bridge_url,
        "db": env.get("ROW_BRIDGE_DB") or os.path.join(home, ".pm5-bridge", "rowing.db"),
        "public_url": env.get("ROW_PUBLIC_URL") or None,
        "label": env.get("ROW_BRIDGE_LABEL") or None,
        "tracker_dir": env.get("ROW_TRACKER_DIR") or os.path.join(home, "code", "row_tracker"),
        "hub_url": hub_url,
        "short": (name or "").split(".")[0] or None,
        "ip4": ip4,
    }


def display_names(cfg):
    """How the report names the bridge and the hub: the tailnet short name, not an address."""
    def short(url):
        u = urllib.parse.urlsplit(url)
        host = u.hostname or ""
        if cfg.get("short") and host in (cfg.get("ip4"), "127.0.0.1", "localhost"):
            host = cfg["short"]
        elif host.endswith(".ts.net"):
            host = host.split(".")[0]
        return f"{host}:{u.port}" if u.port else host
    return {"bridge": short(cfg["bridge_url"]), "hub": short(cfg["hub_url"])}


def render(links, notes, color):
    marks = {OK: ("✓", "\033[32m"), WARN: ("!", "\033[33m"), FAIL: ("✗", "\033[31m"), SKIP: ("-", "")}
    width = max(len(name) for name, _, _ in links)
    out = []
    for name, status, detail in links:
        mark, tint = marks[status]
        mark = f"{tint}{mark}\033[0m" if color and tint else mark
        out.append(f"{mark} {name.ljust(width)}  {detail}")
    out += [f"note: {n}" for n in notes]
    out.append(summary(links))
    return "\n".join(out)


def main(argv):
    if any(a in ("-h", "--help") for a in argv):
        print(__doc__.strip())
        return 0
    cfg = config()
    readings = gather(cfg)
    links, notes = diagnose(readings, display_names(cfg))
    if "--json" in argv:
        print(json.dumps({"links": [{"link": n, "status": s, "detail": d} for n, s, d in links],
                          "notes": notes, "summary": summary(links)}, indent=2))
    else:
        print(render(links, notes, sys.stdout.isatty()))
    return 1 if any(s == FAIL for _, s, _ in links) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
