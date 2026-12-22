"""The camera hub: pages send video, the hub stamps it, films it while the PM5 is connected."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import ssl
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from .clock import ClockSync
from .gate import BridgeWatcher, CaptureGate
from .pipeline import Recording, pending, start_rescore
from .protocol import VIEWS, ProtocolError, unpack
from .spool import KEEP_CHOICES, Paths, apply_retention, write_meta

log = logging.getLogger("rowform.hub")

PAGE = Path(__file__).with_name("camera.html")
TLS_RETRY_S = 60.0
CERT_DIR = Path.home() / ".config" / "rowform" / "certs"
JITTER_LIMIT_MS = 5.0
DRAIN_S = 0.02  # how often the live processes' poses are read: at most this much is added to the overlay's lag


@dataclass
class Client:
    view: str
    ws: web.WebSocketResponse
    clock: ClockSync = field(default_factory=ClockSync)
    hello: dict = field(default_factory=dict)
    arrivals: deque = field(default_factory=lambda: deque(maxlen=300))
    transit_ms: deque = field(default_factory=lambda: deque(maxlen=150))  # page stamp to the hub, per frame
    frame_bytes: deque = field(default_factory=lambda: deque(maxlen=150))
    ignored: int = 0
    delay: dict = field(default_factory=dict)  # the page's own report of camera-to-stamp delay

    def fps(self, now: float) -> float:
        recent = [t for t in self.arrivals if now - t <= 5.0]
        return len(recent) / 5.0 if recent else 0.0


def _median(values) -> float | None:
    ordered = sorted(values)
    return round(ordered[len(ordered) // 2], 1) if ordered else None


class Hub:
    def __init__(self, sessions_dir: Path, keep: str = "none", gate: CaptureGate | None = None,
                 recording_factory=Recording, rescorer=start_rescore):
        if keep not in KEEP_CHOICES:
            raise ValueError(f"keep must be one of {KEEP_CHOICES}")
        self.sessions_dir, self.keep = Path(sessions_dir), keep
        self.gate = gate or CaptureGate()
        self._recording_factory, self._rescorer = recording_factory, rescorer
        self.clients: dict[str, Client] = {}
        self.recordings: dict[str, Recording] = {}
        self._rescore_queue: asyncio.Queue[Path] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        for meta_path in pending(self.sessions_dir):
            write_meta(Paths.from_meta(self.sessions_dir, meta_path), state="pending")
            self._rescore_queue.put_nowait(meta_path)
        apply_retention(self.sessions_dir, self.keep)
        self._tasks = [asyncio.create_task(self._drain_loop()), asyncio.create_task(self._rescore_loop())]

    async def stop(self) -> None:
        await self.close_recordings()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def on_gate(self, on: bool) -> None:
        log.info("cameras %s", "on" if on else "off")
        await self._broadcast({"type": "capture", "on": on})
        if not on:
            await self.close_recordings()

    async def close_recordings(self) -> None:
        recs, self.recordings = list(self.recordings.values()), {}
        loop = asyncio.get_running_loop()
        for rec in recs:  # one view failing to finish must not strand the other
            try:
                await loop.run_in_executor(None, rec.finish)
                self._rescore_queue.put_nowait(rec.paths.meta)
            except Exception:
                log.exception("could not finish the %s recording; its stream stays for the next start", rec.view)

    async def _broadcast(self, message: dict) -> None:
        for client in list(self.clients.values()):
            try:
                await client.ws.send_json(message)
            except ConnectionError:
                pass

    async def _drain_loop(self) -> None:
        while True:
            await asyncio.sleep(DRAIN_S)
            for rec in list(self.recordings.values()):
                rec.drain()

    async def _rescore_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            meta_path = await self._rescore_queue.get()
            try:
                proc = self._rescorer(meta_path, self.sessions_dir, self.keep)
                code = await loop.run_in_executor(None, proc.wait)
                if code:
                    log.error("re-score of %s failed (exit %s); the live track and stream are kept", meta_path.name, code)
            except Exception:
                log.exception("re-score of %s could not start", meta_path.name)

    # -- frames ------------------------------------------------------------
    def _recording_for(self, client: Client, hub_ms: float) -> Recording:
        rec = self.recordings.get(client.view)
        if rec is None:
            loop = asyncio.get_running_loop()

            def on_pose(pose, when_ms, view=client.view):
                target = self.clients.get(view)
                if target is not None:  # safe from any thread
                    # lag_ms: from the page's stamp of the frame to now, both on the hub's clock.
                    message = {"type": "pose", "pts": pose, "lag_ms": round(time.time() * 1000.0 - when_ms, 1)}
                    loop.call_soon_threadsafe(lambda: asyncio.ensure_future(target.ws.send_json(message)))

            rec = self._recording_factory(client.view, hub_ms, self.sessions_dir, on_pose=on_pose)
            self.recordings[client.view] = rec
        return rec

    def accept_frame(self, client: Client, data: bytes) -> None:
        try:
            frame = unpack(data)
        except ProtocolError as exc:
            log.warning("%s sent a bad frame: %s", client.view, exc)
            client.ignored += 1
            return
        if not self.gate.on or not client.clock.ready:
            client.ignored += 1  # a late frame after "off", or one nobody can place in time yet
            return
        client.arrivals.append(time.monotonic())
        frame.capture_ms = client.clock.to_hub(frame.capture_ms)
        client.transit_ms.append(time.time() * 1000.0 - frame.capture_ms)
        client.frame_bytes.append(len(frame.payload))
        self._recording_for(client, frame.capture_ms).feed(frame)

    # -- http --------------------------------------------------------------
    async def camera_page(self, request: web.Request) -> web.Response:
        if request.query.get("view") not in VIEWS:
            raise web.HTTPBadRequest(text=f"view must be one of: {', '.join(VIEWS)}")
        return web.Response(body=PAGE.read_bytes(), content_type="text/html",
                            headers={"Cache-Control": "no-store"})

    async def socket(self, request: web.Request) -> web.StreamResponse:
        view = request.query.get("view")
        if view not in VIEWS:
            raise web.HTTPBadRequest(text="unknown view")
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.headers.get("Host"):
            raise web.HTTPForbidden(text="cross-site connection refused")
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)
        client = Client(view, ws)
        previous = self.clients.get(view)
        self.clients[view] = client
        if previous is not None:
            await previous.ws.close(message=b"another page took this view")
        await ws.send_json({"type": "capture", "on": self.gate.on})
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    self.accept_frame(client, msg.data)
                elif msg.type == WSMsgType.TEXT:
                    await self._text(client, msg.data)
        finally:
            if self.clients.get(view) is client:
                del self.clients[view]
        return ws

    async def _text(self, client: Client, raw: str) -> None:
        try:
            data = json.loads(raw)
            kind = data["type"]
            if kind == "ping":
                await client.ws.send_json({"type": "pong", "c0": float(data["c0"]), "s": time.time() * 1000.0})
            elif kind == "sample":
                client.clock.add(float(data["c0"]), float(data["s"]), float(data["c1"]))
            elif kind == "delay":
                client.delay = {"ms": None if data["ms"] is None else float(data["ms"]), "basis": str(data["basis"])}
                if data.get("encode_ms") is not None:  # pages from before the encoder was timed leave it out
                    client.delay["encode_ms"] = float(data["encode_ms"])
            elif kind == "hello":
                client.hello = {k: data.get(k) for k in ("codec", "width", "height")}
                rec = self.recordings.get(client.view)
                if rec is not None:
                    rec.feed_reset()
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("%s sent a bad message: %s", client.view, exc)

    async def status(self, request: web.Request) -> web.Response:
        now = time.monotonic()
        views = {}
        for view in VIEWS:
            c, rec = self.clients.get(view), self.recordings.get(view)
            views[view] = {
                "connected": c is not None,
                "clock_offset_ms": round(c.clock.offset_ms, 2) if c and c.clock.ready else None,
                "clock_rtt_ms": round(c.clock.rtt_ms, 2) if c and c.clock.ready else None,
                "clock_jitter_ms": round(c.clock.jitter_ms, 2) if c and c.clock.ready else None,
                "clock_ok": bool(c and c.clock.ready and c.clock.jitter_ms < JITTER_LIMIT_MS),
                "fps": round(c.fps(now), 1) if c else 0.0,
                "ignored_frames": c.ignored if c else 0,
                "capture_delay": c.delay if c else None,
                "codec": c.hello.get("codec") if c else None,
                "frame_size": f"{c.hello['width']}x{c.hello['height']}" if c and c.hello.get("width") else None,
                "frame_bytes": _median(c.frame_bytes) if c else None,
                "transit_ms": _median(c.transit_ms) if c else None,
                "recording": rec is not None,
                "frames": rec.frames if rec else 0,
                "dropped_by_live_model": rec.dropped if rec else 0,
                "live_error": rec.live_error if rec else None,
                "live": rec.live_stats if rec else None,
            }
        return web.json_response({"capture": self.gate.on, "keep": self.keep, "views": views,
                                  "load_average": os.getloadavg()})

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/camera", self.camera_page)
        app.router.add_get("/ws", self.socket)
        app.router.add_get("/api/status", self.status)
        return app


# -- TLS ---------------------------------------------------------------------
def tailscale_bin() -> str:
    found = shutil.which("tailscale") or str(Path.home() / ".local" / "bin" / "tailscale")
    if not Path(found).exists():
        raise SystemExit("tailscale was not found")
    return found


def tailnet_name_and_ip() -> tuple[str, str]:
    out = subprocess.run([tailscale_bin(), "status", "--self", "--json"], capture_output=True, text=True, check=True)
    me = json.loads(out.stdout)["Self"]
    ip4 = next(ip for ip in me["TailscaleIPs"] if "." in ip)
    return me["DNSName"].rstrip("."), ip4


def cert_files(dns_name: str) -> tuple[Path, Path]:
    return CERT_DIR / f"{dns_name}.crt", CERT_DIR / f"{dns_name}.key"


def renew_cert(dns_name: str) -> None:
    """`tailscale cert` for this computer's own tailnet name. It touches no Serve or Funnel setting."""
    crt, key = cert_files(dns_name)
    CERT_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    subprocess.run([tailscale_bin(), "cert", "--cert-file", str(crt), "--key-file", str(key), dns_name], check=True)
    os.chmod(key, 0o600)


async def serve(hub: Hub, bridge_url: str, port: int, tls_port: int, local_only: bool) -> None:
    runner = web.AppRunner(hub.app(), access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    log.info("camera hub on http://127.0.0.1:%d", port)
    tls = {"ctx": None, "crt": None, "key": None}

    async def bind_tls() -> None:
        """Tries the HTTPS port; called again every minute while it is unbound, because the
        tailnet address or the certificate may not exist yet when the hub starts at login."""
        try:
            dns, ip = tailnet_name_and_ip()
            crt, key = cert_files(dns)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(crt, key)
            await web.TCPSite(runner, ip, tls_port, ssl_context=ctx).start()
            tls.update(ctx=ctx, crt=crt, key=key)
            log.info("camera hub on https://%s:%d (tailnet only)", dns, tls_port)
        except (OSError, ssl.SSLError, subprocess.CalledProcessError, SystemExit, StopIteration, KeyError, ValueError) as exc:
            log.error("no HTTPS port yet: %s. Run `row form hub cert` once; a page cannot use a camera over plain http.", exc)

    await hub.start()
    watcher = BridgeWatcher(hub.gate, bridge_url, hub.on_gate)
    await watcher.start()
    reloaded = time.monotonic()
    try:
        while True:
            if not local_only and tls["ctx"] is None:
                await bind_tls()
            await asyncio.sleep(TLS_RETRY_S)
            if tls["ctx"] is not None and time.monotonic() - reloaded > 3600:  # a renewed certificate, no restart
                reloaded = time.monotonic()
                try:
                    tls["ctx"].load_cert_chain(tls["crt"], tls["key"])
                except (OSError, ssl.SSLError) as exc:
                    log.error("certificate reload failed: %s", exc)
    finally:
        await watcher.stop()
        await hub.stop()
        await runner.cleanup()
