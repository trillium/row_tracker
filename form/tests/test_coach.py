"""Intent (ROT-180 part coach-page): the hub serves `/coach/<link>` to a coach: the rows filmed since the link was made,
newest first; per row the 12 worst strokes with the failed checks named, the picked stroke's clips (range requests,
no-store), its checks, PM5 numbers beside the row's median and a note box, notes kept in `sessions/coach/notes.jsonl`.
`/coach/you` shows the rower each note under its stroke and the `row` report line counts the new ones. On day 14
after a link's first visit the page asks once about use and price. `row form coach link NAME` makes a link of a
128-bit random token that lasts 30 days, `revoke NAME` ends it.

The rows are the Navy row joined to PM5 strokes and cut into clips by the real review job (test_review.py)."""

import base64
import json
import statistics

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from rowform import cli, daily
from rowform.coach import store
from rowform.coach.web import CoachPages
from test_review import row

DAY = 86400.0


@pytest.fixture
def made(tmp_path):
    """A reviewed Navy row with both clips per worst stroke, and the row's start on the hub's clock."""
    from rowform.review import files, job

    session, joined = row(tmp_path, video=True)
    job.make(tmp_path, joined.name[:15], "video", db=tmp_path / "none.db", quiet=lambda: None)
    review = json.loads(files.review_path(joined).read_text())
    return tmp_path, joined.name[:15], review, session.t0


async def client(sessions, now):
    app = web.Application()
    CoachPages(sessions, clock=lambda: now[0]).add_routes(app)
    c = TestClient(TestServer(app))
    await c.start_server()
    return c


async def coach_of(made, *, days_before=1.0):
    sessions, stamp, review, t0 = made
    now = [t0 + 3600.0]
    token, link = store.make_link(sessions, "Jack", now=t0 - days_before * DAY)
    return await client(sessions, now), token, now


def test_a_link_is_128_random_bits_kept_only_as_a_hash_and_lasts_thirty_days(tmp_path):
    token, link = store.make_link(tmp_path, "Jack", now=1000.0)
    assert len(base64.urlsafe_b64decode(token + "==")) == 16
    assert token not in (tmp_path / "coach" / "links.json").read_text()
    assert link["expires_at"] - link["created_at"] == 30 * DAY
    assert store.find(tmp_path, token, now=1000.0 + 30 * DAY - 1)["name"] == "Jack"
    assert store.find(tmp_path, token, now=1000.0 + 30 * DAY) is None
    assert store.find(tmp_path, token[:-1] + ("A" if token[-1] != "A" else "B"), now=1001.0) is None
    assert oct((tmp_path / "coach" / "links.json").stat().st_mode & 0o777) == "0o600"


def test_revoking_a_name_ends_its_links_and_a_new_link_replaces_the_old_one(tmp_path):
    first, _ = store.make_link(tmp_path, "Jack", now=10.0)
    second, _ = store.make_link(tmp_path, "Jack", now=20.0)
    assert store.find(tmp_path, first, now=30.0) is None and store.find(tmp_path, second, now=30.0)
    assert store.revoke(tmp_path, "Jack", now=40.0) == 1
    assert store.find(tmp_path, second, now=41.0) is None
    with pytest.raises(store.CoachError):
        store.revoke(tmp_path, "Jack")
    with pytest.raises(store.CoachError):
        store.make_link(tmp_path, "you")


def test_the_command_makes_and_revokes_a_link(tmp_path, capsys):
    cli.main(["--sessions-dir", str(tmp_path), "coach", "link", "Kevin Leslie"])
    out = capsys.readouterr().out
    token = out.split("/coach/")[1].split()[0]
    assert store.find(tmp_path, token)["name"] == "Kevin Leslie"
    cli.main(["--sessions-dir", str(tmp_path), "coach", "revoke", "Kevin Leslie"])
    assert store.find(tmp_path, token) is None
    with pytest.raises(SystemExit, match="needs the coach's name"):
        cli.main(["--sessions-dir", str(tmp_path), "coach", "link"])


async def test_an_unknown_revoked_or_expired_link_is_a_404_and_the_page_is_never_cached(made):
    c, token, now = await coach_of(made)
    try:
        ok = await c.get(f"/coach/{token}")
        assert ok.status == 200 and ok.headers["Cache-Control"] == "no-store"
        assert "no-referrer" in ok.headers["Referrer-Policy"]
        assert (await c.get("/coach/notalink/api/rows")).status == 404
        now[0] += 31 * DAY
        assert (await c.get(f"/coach/{token}/api/rows")).status == 404
    finally:
        await c.close()


async def test_a_coach_sees_only_rows_filmed_since_the_link_was_made(made):
    sessions, stamp, review, t0 = made
    c, token, _ = await coach_of(made, days_before=1.0)
    later = store.make_link(sessions, "Late", now=t0 + 10.0)[0]
    try:
        rows = await (await c.get(f"/coach/{token}/api/rows")).json()
        assert [r["row"] for r in rows["rows"]] == [stamp] and rows["coach"] == "Jack"
        assert (await (await c.get(f"/coach/{later}/api/rows")).json())["rows"] == []
        assert (await c.get(f"/coach/{later}/api/rows/{stamp}")).status == 404
    finally:
        await c.close()


async def test_rows_come_newest_first(made, tmp_path):
    sessions, stamp, review, t0 = made
    older = {**review, "t0": t0 - 5 * DAY}
    (sessions / "20261223T101500-hub-review.json").write_text(json.dumps(older))
    c, token, _ = await coach_of(made, days_before=9.0)
    try:
        rows = (await (await c.get(f"/coach/{token}/api/rows")).json())["rows"]
        assert [r["row"] for r in rows] == [stamp, "20261223T101500"]
    finally:
        await c.close()


async def test_a_row_lists_its_worst_strokes_ranked_with_failed_checks_named_and_the_pm5_beside_the_median(made):
    sessions, stamp, review, t0 = made
    c, token, _ = await coach_of(made)
    try:
        d = await (await c.get(f"/coach/{token}/api/rows/{stamp}")).json()
        assert [s["number"] for s in d["worst_strokes"]] == review["worst"] and len(d["worst_strokes"]) <= 12
        first = d["worst_strokes"][0]
        by_number = {s["number"]: s for s in review["strokes"]}
        assert first["fault"] == by_number[first["number"]]["fault"] >= 1
        assert len(first["failed"]) == first["fault"] and all(" " in n or n.isalpha() for n in first["failed"])
        assert "failed" not in {c["status"] for c in first["checks"]} - {"fail", "pass", "skip"}
        assert [c["title"] for c in first["checks"] if c["status"] == "fail"] == \
            [n for n in first["failed"] if n != "Rounded back at the catch"]
        assert first["footage"] == {"kind": "video", "views": ["side", "front45"]}
        drives = sorted(x["pm5"]["drive_s"] for x in review["strokes"] if x["pm5"] and x["pm5"]["drive_s"] is not None)
        assert drives and d["median"]["drive_s"] == pytest.approx(statistics.median(drives), abs=0.01)
        assert first["pm5"]["drive_s"] == by_number[first["number"]]["pm5"]["drive_s"]
    finally:
        await c.close()


async def test_a_clip_is_served_in_ranges_with_no_store_and_only_if_the_review_names_it(made):
    sessions, stamp, review, t0 = made
    number = review["worst"][0]
    c, token, _ = await coach_of(made)
    try:
        whole = await c.get(f"/coach/{token}/clip/{stamp}/{number}/side")
        assert whole.status == 200 and whole.headers["Content-Type"] == "video/mp4"
        assert whole.headers["Cache-Control"] == "no-store" and whole.headers["Accept-Ranges"] == "bytes"
        body = await whole.read()
        part = await c.get(f"/coach/{token}/clip/{stamp}/{number}/side", headers={"Range": "bytes=0-99"})
        assert part.status == 206 and await part.read() == body[:100]
        assert part.headers["Content-Range"] == f"bytes 0-99/{len(body)}" and part.headers["Cache-Control"] == "no-store"
        missing = max(s["number"] for s in review["strokes"]) + 1
        assert (await c.get(f"/coach/{token}/clip/{stamp}/{missing}/side")).status == 404
        assert (await c.get(f"/coach/{token}/clip/{stamp}/{number}/top")).status == 404
        assert (await c.get(f"/coach/{token}/clip/..%2F{stamp}/{number}/side")).status == 404
    finally:
        await c.close()


async def test_a_clip_path_outside_the_review_folder_is_never_served(made):
    sessions, stamp, review, t0 = made
    number = review["worst"][0]
    (sessions / "secret.mp4").write_bytes(b"x")
    review["clips"][str(number)]["side"] = "secret.mp4"
    (sessions / f"{stamp}-hub-review.json").write_text(json.dumps(review))
    c, token, _ = await coach_of(made)
    try:
        assert (await c.get(f"/coach/{token}/clip/{stamp}/{number}/side")).status == 404
    finally:
        await c.close()


async def test_a_skeleton_row_shows_stick_figures_from_the_skeleton_file(tmp_path):
    from rowform.review import files, job

    session, joined = row(tmp_path, tracks=True)
    job.make(tmp_path, joined.name[:15], "skeleton", db=tmp_path / "none.db", quiet=lambda: None)
    stamp = joined.name[:15]
    review = json.loads(files.review_path(joined).read_text())
    now = [session.t0 + 100]
    token, _ = store.make_link(tmp_path, "Kevin", now=session.t0 - DAY)
    c = await client(tmp_path, now)
    try:
        d = await (await c.get(f"/coach/{token}/api/rows/{stamp}")).json()
        assert d["worst_strokes"][0]["footage"] == {"kind": "skeleton"}
        body = await (await c.get(f"/coach/{token}/skeleton/{stamp}/{review['worst'][0]}")).json()
        assert body["format"] == "rowform-skeleton/1" and len(body["side_2d"]) == 90
    finally:
        await c.close()


async def test_a_note_is_kept_on_the_stroke_and_shown_back_to_its_coach_only(made):
    sessions, stamp, review, t0 = made
    number = review["worst"][0]
    c, token, now = await coach_of(made)
    other = store.make_link(sessions, "Kevin", now=t0 - DAY)[0]
    try:
        saved = await c.post(f"/coach/{token}/api/note", json={"row": stamp, "stroke": number, "text": " Hips open first. "})
        assert saved.status == 200
        line = json.loads((sessions / "coach" / "notes.jsonl").read_text().splitlines()[0])
        assert line == {"at": now[0], "coach": "Jack", "row": stamp, "stroke": number, "text": "Hips open first."}
        mine = await (await c.get(f"/coach/{token}/api/rows/{stamp}")).json()
        assert mine["worst_strokes"][0]["notes"] == [{"at": now[0], "text": "Hips open first."}]
        theirs = await (await c.get(f"/coach/{other}/api/rows/{stamp}")).json()
        assert theirs["worst_strokes"][0]["notes"] == []
    finally:
        await c.close()


async def test_a_note_is_refused_when_empty_too_long_for_another_stroke_or_from_another_site(made):
    sessions, stamp, review, t0 = made
    number = review["worst"][0]
    c, token, _ = await coach_of(made)
    url = f"/coach/{token}/api/note"
    try:
        assert (await c.post(url, json={"row": stamp, "stroke": number, "text": "  "})).status == 400
        assert (await c.post(url, json={"row": stamp, "stroke": number, "text": "x" * 2001})).status == 400
        assert (await c.post(url, json={"row": stamp, "stroke": 999, "text": "hi"})).status == 400
        assert (await c.post(url, json={"row": "20200101T000000", "stroke": number, "text": "hi"})).status == 404
        assert (await c.post(url, json={"row": stamp, "stroke": number, "text": "hi"},
                             headers={"Origin": "https://evil.example"})).status == 403
        assert (await c.post(url, data=b"not json")).status == 400
        assert not (sessions / "coach" / "notes.jsonl").exists()
    finally:
        await c.close()


async def test_the_rower_sees_each_note_under_its_stroke_and_the_report_counts_the_new_ones(made):
    sessions, stamp, review, t0 = made
    numbers = review["worst"][:2]
    c, token, now = await coach_of(made)
    try:
        for n in numbers:
            await c.post(f"/coach/{token}/api/note", json={"row": stamp, "stroke": n, "text": f"about {n}"})
        assert daily.coach_line(sessions) == "Coach: 2 new notes"
        first = await (await c.get("/coach/you/api")).json()
        assert first["new"] == 2
        strokes = first["rows"][0]["strokes"]
        assert [(s["number"], [n["text"] for n in s["notes"]]) for s in strokes] == \
            sorted((n, [f"about {n}"]) for n in numbers)
        assert strokes[0]["failed"]
        assert daily.coach_line(sessions) == ""
        now[0] += 60
        await c.post(f"/coach/{token}/api/note", json={"row": stamp, "stroke": numbers[0], "text": "again"})
        assert daily.coach_line(sessions) == "Coach: 1 new note"
        again = await (await c.get("/coach/you/api")).json()
        assert again["new"] == 1 and sum(len(s["notes"]) for s in again["rows"][0]["strokes"]) == 3
        assert (await c.get("/coach/you")).status == 200
    finally:
        await c.close()


async def test_the_rowers_page_is_not_served_through_a_proxy(made):
    c, token, _ = await coach_of(made)
    try:
        for path in ("/coach/you", "/coach/you/api"):
            assert (await c.get(path, headers={"X-Forwarded-For": "203.0.113.9"})).status == 404
    finally:
        await c.close()


async def test_the_day_14_ask_comes_once_after_the_first_visit_and_its_answer_is_kept_beside_the_notes(made):
    sessions, stamp, review, t0 = made
    c, token, now = await coach_of(made)
    url = f"/coach/{token}/api/ask"
    try:
        assert (await (await c.get(f"/coach/{token}/api/rows")).json())["ask"] is False  # the first visit
        now[0] += 14 * DAY - 1
        assert (await (await c.get(f"/coach/{token}/api/rows")).json())["ask"] is False
        assert (await c.post(url, json={"would_use": "yes", "would_pay_a_month": "20"})).status == 409
        now[0] += 1
        assert (await (await c.get(f"/coach/{token}/api/rows")).json())["ask"] is True
        assert (await c.post(url, json={"would_use": "sure", "would_pay_a_month": "20"})).status == 400
        assert (await c.post(url, json={"would_use": "yes", "would_pay_a_month": " "})).status == 400
        assert (await c.post(url, json={"would_use": "maybe", "would_pay_a_month": "20 dollars"})).status == 200
        assert (await (await c.get(f"/coach/{token}/api/rows")).json())["ask"] is False
        assert (await c.post(url, json={"would_use": "yes", "would_pay_a_month": "30"})).status == 409
        saved = json.loads((sessions / "coach" / "asks.jsonl").read_text())
        assert (saved["coach"], saved["would_use"], saved["would_pay_a_month"]) == ("Jack", "maybe", "20 dollars")
    finally:
        await c.close()


def test_a_new_link_for_the_same_coach_is_asked_again_only_on_its_own_day_14(tmp_path):
    token, old = store.make_link(tmp_path, "Jack", now=0.0)
    old = store.note_visit(tmp_path, old, now=10.0)
    store.add_answer(tmp_path, old, "yes", "20", now=10 + 14 * DAY)
    _, new = store.make_link(tmp_path, "Jack", now=20 * DAY)
    new = store.note_visit(tmp_path, new, now=20 * DAY)
    assert store.ask_due(new, store.has_answered(tmp_path, new), now=20 * DAY + 14 * DAY)
