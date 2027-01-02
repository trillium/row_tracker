"""The coach page's routes on the camera hub: `/coach/<link>` for a coach and `/coach/you` for the rower.

A link is the only credential. An unknown, revoked or expired one answers 404, the same as a path that is not
there. Footage is sent with `Cache-Control: no-store` and HTTP range requests (aiohttp's FileResponse), and the
page offers no download control; a coach who films their screen can still keep a clip, which no page can stop.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import web

from . import store, view

log = logging.getLogger("rowform.coach")

PAGES = Path(__file__).with_name("pages")
REVIEW_GLOB = "*-hub-review.json"
ROW = re.compile(r"\d{8}T\d{6}")
VIEW_NAMES = "|".join(view.VIEWS)
# A proxy in front of the hub (the public route) sets one of these; the rower's page is for the tailnet alone.
PROXY_HEADERS = ("X-Forwarded-For", "X-Forwarded-Host", "Forwarded", "Via")
HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer", "X-Robots-Tag": "noindex, nofollow",
           "X-Content-Type-Options": "nosniff",
           "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                      "script-src 'self' 'unsafe-inline'; media-src 'self'; img-src 'self' data:; "
                                      "frame-ancestors 'none'"}
MAX_BODY = 16 * 1024


@web.middleware
async def _headers(request: web.Request, handler):
    try:
        response = await handler(request)
    except web.HTTPException as exc:
        exc.headers.update(HEADERS)
        raise
    response.headers.update(HEADERS)
    return response


class CoachPages:
    def __init__(self, sessions_dir: Path, clock=time.time):
        self.sessions_dir, self.clock = Path(sessions_dir), clock

    def add_routes(self, app: web.Application) -> None:
        sub = web.Application(middlewares=[_headers], client_max_size=MAX_BODY)
        sub.router.add_get("/you", self.you_page)
        sub.router.add_get("/you/api", self.you_api)
        sub.router.add_get("/{token}", self.coach_page)
        sub.router.add_get("/{token}/api/rows", self.rows)
        sub.router.add_get("/{token}/api/rows/{row}", self.row)
        sub.router.add_get("/{token}/clip/{row}/{stroke:\\d+}/{view:" + VIEW_NAMES + "}", self.clip)
        sub.router.add_get("/{token}/skeleton/{row}/{stroke:\\d+}", self.skeleton)
        sub.router.add_post("/{token}/api/note", self.note)
        sub.router.add_post("/{token}/api/ask", self.ask)
        app.add_subapp("/coach", sub)

    # -- what the disk holds ----------------------------------------------
    def reviews(self, since: float = 0.0) -> list[tuple[str, dict]]:
        """(stamp, review) of each reviewed row filmed since `since`, newest first."""
        out = []
        for path in self.sessions_dir.glob(REVIEW_GLOB):
            try:
                review = json.loads(path.read_text())
            except (OSError, ValueError):
                log.warning("cannot read %s", path.name)
                continue
            if review.get("format") == "rowform-review/1" and review["t0"] >= since:
                out.append((path.name[:15], review))
        return sorted(out, key=lambda r: -r[1]["t0"])

    def _review(self, link: dict, row: str) -> dict:
        found = dict(self.reviews(link["created_at"])).get(row) if ROW.fullmatch(row) else None
        if found is None:
            raise web.HTTPNotFound()
        return found

    def _link(self, request: web.Request) -> dict:
        link = store.find(self.sessions_dir, request.match_info["token"], self.clock())
        if link is None:
            raise web.HTTPNotFound()
        return link

    @staticmethod
    def _same_site(request: web.Request) -> None:
        origin = request.headers.get("Origin")
        hosts = {request.headers.get("Host"), request.headers.get("X-Forwarded-Host")}
        if origin and urlsplit(origin).netloc not in hosts:
            raise web.HTTPForbidden(text="cross-site request refused")

    @staticmethod
    async def _json(request: web.Request) -> dict:
        try:
            data = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise web.HTTPBadRequest(text="not JSON") from None
        if not isinstance(data, dict):
            raise web.HTTPBadRequest(text="not an object")
        return data

    # -- the coach --------------------------------------------------------
    async def coach_page(self, request: web.Request) -> web.Response:
        link = self._link(request)
        store.note_visit(self.sessions_dir, link, self.clock())
        return web.Response(body=(PAGES / "coach.html").read_bytes(), content_type="text/html")

    async def rows(self, request: web.Request) -> web.Response:
        link = store.note_visit(self.sessions_dir, self._link(request), self.clock())
        asked = store.ask_due(link, store.has_answered(self.sessions_dir, link), self.clock())
        return web.json_response({
            "coach": link["name"], "ask": asked,
            "expires_at": link["expires_at"],
            "rows": [view.row_list_item(r, stamp) for stamp, r in self.reviews(link["created_at"])]})

    async def row(self, request: web.Request) -> web.Response:
        link = self._link(request)
        stamp = request.match_info["row"]
        review = self._review(link, stamp)
        return web.json_response(view.row_detail(review, stamp, store.notes(self.sessions_dir, link["name"])))

    async def clip(self, request: web.Request) -> web.StreamResponse:
        link = self._link(request)
        stamp, number, name = request.match_info["row"], int(request.match_info["stroke"]), request.match_info["view"]
        path = view.clip_path(self.sessions_dir, self._review(link, stamp), number, name)
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={**HEADERS, "Content-Type": "video/mp4",
                                               "Content-Disposition": "inline"})

    async def skeleton(self, request: web.Request) -> web.StreamResponse:
        link = self._link(request)
        stamp, number = request.match_info["row"], int(request.match_info["stroke"])
        path = view.skeleton_path(self.sessions_dir, self._review(link, stamp), number)
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={**HEADERS, "Content-Type": "application/json"})

    async def note(self, request: web.Request) -> web.Response:
        link = self._link(request)
        self._same_site(request)
        data = await self._json(request)
        try:
            stamp, number = str(data["row"]), int(data["stroke"])
            review = self._review(link, stamp)
            if number not in review["worst"]:
                raise store.CoachError("that stroke is not one of the row's worst")
            note = store.add_note(self.sessions_dir, link, stamp, number, str(data["text"]), self.clock())
        except (KeyError, TypeError, ValueError) as exc:  # CoachError is a ValueError
            raise web.HTTPBadRequest(text=str(exc)) from None
        return web.json_response({"at": note["at"], "text": note["text"]})

    async def ask(self, request: web.Request) -> web.Response:
        link = store.note_visit(self.sessions_dir, self._link(request), self.clock())
        self._same_site(request)
        data = await self._json(request)
        if not store.ask_due(link, store.has_answered(self.sessions_dir, link), self.clock()):
            raise web.HTTPConflict(text="nothing to answer")
        try:
            store.add_answer(self.sessions_dir, link, str(data["would_use"]), str(data["would_pay_a_month"]),
                             self.clock())
        except (KeyError, ValueError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from None
        return web.json_response({"saved": True})

    # -- the rower --------------------------------------------------------
    @staticmethod
    def _tailnet_only(request: web.Request) -> None:
        if any(h in request.headers for h in PROXY_HEADERS):
            raise web.HTTPNotFound()

    async def you_page(self, request: web.Request) -> web.Response:
        self._tailnet_only(request)
        return web.Response(body=(PAGES / "you.html").read_bytes(), content_type="text/html")

    async def you_api(self, request: web.Request) -> web.Response:
        """Each note under its stroke, newest row first, those written since the rower last looked marked new. Opening
        it counts as looking."""
        self._tailnet_only(request)
        seen = store.rower_seen(self.sessions_dir)
        reviews = dict(self.reviews())
        grouped: dict[str, dict[int, list]] = {}
        for n in store.notes(self.sessions_dir):
            grouped.setdefault(n["row"], {}).setdefault(n["stroke"], []).append(
                {"at": n["at"], "coach": n["coach"], "text": n["text"], "new": n["at"] > seen})
        rows = []
        for stamp, review in sorted(reviews.items(), key=lambda r: -r[1]["t0"]):
            if stamp not in grouped:
                continue
            by_number = {s["number"]: s for s in review["strokes"]}
            rows.append({"row": stamp, "recorded_at": review["recorded_at"], "strokes": [
                {"number": number, "failed": view.failed_names(by_number[number]) if number in by_number else [],
                 "notes": notes} for number, notes in sorted(grouped[stamp].items())]})
        store.mark_rower_seen(self.sessions_dir, self.clock())
        return web.json_response({"rows": rows, "new": sum(n["new"] for r in rows for s in r["strokes"] for n in s["notes"])})
