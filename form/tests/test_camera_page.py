"""The camera page's own scripts, run by Node with stand-ins for the browser and the hub."""

import json
import shutil
import subprocess

import pytest

from rowform.hub import server

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's scripts")

# The page's worker on a clock this test turns, against a hub that is up except from `down` to `back` (seconds).
# The page is told of a new version at 1 s. Prints the seconds at which the worker let the page reload.
WORKER = r"""
const vm = require('vm');
const { script, down, back } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
let now = 0;
const jobs = [], reloads = [], sockets = [];
const later = (f, ms, every) => jobs.push({ at: now + ms, f, every });
const hubUp = () => now < down * 1000 || now >= back * 1000;
class WebSocket {
  constructor() {
    this.readyState = 0; this.bufferedAmount = 0; sockets.push(this);
    later(() => { if (hubUp()) { this.readyState = 1; this.onopen(); } else this.drop(); }, 5);
  }
  send() {}
  drop() { if (this.readyState < 3) { this.readyState = 3; this.onclose({}); } }
}
const worker = vm.createContext({
  WebSocket, TextEncoder, crypto, performance: { timeOrigin: 0, now: () => now }, setTimeout: (f, ms) => later(f, ms), setInterval: (f, ms) => later(f, ms, ms),
  postMessage: (m) => { if (m.type === 'reload') reloads.push(now / 1000); },
});
vm.runInContext(script, worker);
worker.onmessage({ data: { type: 'init', url: 'wss://hub', origin: 0 } });
later(() => worker.onmessage({ data: { type: 'reload' } }), 1000);
later(() => sockets.forEach((s) => s.drop()), down * 1000);
while (now < 60000) {
  jobs.sort((a, b) => a.at - b.at);
  const job = jobs.shift();
  now = job.at;
  if (job.every) later(job.f, job.every, job.every);
  job.f();
}
process.stdout.write(JSON.stringify(reloads));
"""

# The page's main script, opened from a link that still names its view. Prints whether the lock it took is still held
# once the script has run, and what it told its worker.
PAGE = r"""
const vm = require('vm');
const { script } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const element = new Proxy(function () {}, { get: (_, k) => (k === Symbol.toPrimitive ? () => '' : element), set: () => true, apply: () => element });
class PageURL extends URL { static createObjectURL() { return 'blob:page'; } }
const kept = new Map(), localStorage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, String(v)) };
let held = false, init = null;
vm.runInNewContext(script, {
  document: { getElementById: () => element }, Blob: class {}, URL: PageURL, URLSearchParams, performance, crypto, localStorage,
  Worker: class { postMessage(m) { if (m.type === 'init') init = m; } },
  location: { search: '?view=side', pathname: '/camera', href: 'https://hub/camera?view=side', protocol: 'https:', host: 'hub' },
  history: { replaceState() {} },
  navigator: { locks: { request: async (name, options, work) => { held = true; await work(); held = false; } } },
  setTimeout, setInterval: () => 0,
});
setTimeout(() => process.stdout.write(JSON.stringify({ held, url: init.url, place: init.place })), 50);
"""

# The page's worker joins a hub that moves this laptop to the other place, then restarts. Prints each address it
# opened.
PLACES = r"""
const vm = require('vm');
const { script } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
let now = 0;
const jobs = [], sockets = [];
const later = (f, ms, every) => jobs.push({ at: now + ms, f, every });
class WebSocket {
  constructor(url) { this.url = url; this.readyState = 0; this.bufferedAmount = 0; sockets.push(this); later(() => { this.readyState = 1; this.onopen(); }, 5); }
  send() {}
}
const worker = vm.createContext({
  WebSocket, TextEncoder, crypto, performance: { timeOrigin: 0, now: () => now }, postMessage() {},
  setTimeout: (f, ms) => later(f, ms), setInterval: (f, ms) => later(f, ms, ms),
});
vm.runInContext(script, worker);
worker.onmessage({ data: { type: 'init', url: 'wss://hub/ws?device=laptop-x', origin: 0, place: 'side' } });
later(() => sockets[0].onmessage({ data: JSON.stringify({ type: 'view', view: 'front45', angle_rad: null, z_m: null, placed: null }) }), 100);
later(() => { sockets[0].readyState = 3; sockets[0].onclose({ code: 1012, reason: '' }); }, 200);
while (now < 3000) {
  jobs.sort((a, b) => a.at - b.at);
  const job = jobs.shift();
  now = job.at;
  if (job.every) later(job.f, job.every, job.every);
  job.f();
}
process.stdout.write(JSON.stringify(sockets.map((s) => s.url)));
"""


# The page's main script for one view, given the messages its worker passes on. Prints what the page's line about the
# other cameras said after each.
LINES = r"""
const vm = require('vm');
const { script, view, messages } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const noop = new Proxy(function () {}, { get: (_, k) => (k === Symbol.toPrimitive ? () => '' : noop), apply: () => noop });
const els = {};
const element = (id) => els[id] || (els[id] = new Proxy({ textContent: '' },
  { get: (o, k) => (k in o ? o[k] : noop), set: (o, k, v) => { o[k] = v; return true; } }));
const workers = [];
class PageURL extends URL { static createObjectURL() { return 'blob:page'; } }
const kept = new Map(), localStorage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, String(v)) };
vm.runInNewContext(script, {
  document: { getElementById: element }, Worker: class { constructor() { workers.push(this); } postMessage() {} },
  Blob: class {}, URL: PageURL, URLSearchParams, performance, navigator: {}, setTimeout, setInterval: () => 0, crypto, localStorage,
  location: { search: '', pathname: '/camera', href: 'https://hub/camera', protocol: 'https:', host: 'hub' },
  history: { replaceState() {} },
});
workers[0].onmessage({ data: { type: 'view', view, angle_rad: null, z_m: null, placed: null } });  // the hub gives its place
process.stdout.write(JSON.stringify(messages.map((m) => { workers[0].onmessage({ data: m }); return element('pictures').textContent; })));
"""


# The page's worker in a browser with no WebSocket left to give, against a hub that answers posts. `joined` is when each
# link opened, `pings` how long each ping waited for its post (ms), `frames` the frames that reached the hub.
FULL_BROWSER = r"""
const vm = require('vm');
const { script } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
let now = 0, sockets = 0;
const jobs = [], out = { joined: [], pings: [], frames: 0, waiting: 0 };
const later = (f, ms, every) => { const job = { at: now + (ms || 0), f, every }; jobs.push(job); return job; };
class WebSocket { constructor() { this.readyState = 0; out.waiting++; } close() { this.readyState = 3; out.waiting--; } }
async function fetch(url, { body }) {
  const view = new DataView(await body.arrayBuffer()), messages = [];
  if (url.includes('open=1')) { out.joined.push(now); messages.push({ type: 'capture', on: true }); }
  for (let at = 0; at < view.byteLength;) {
    const n = view.getUint32(at + 1, true), bytes = new Uint8Array(view.buffer, at + 5, n);
    if (view.getUint8(at)) out.frames++;
    else {
      const m = JSON.parse(new TextDecoder().decode(bytes));
      if (m.type === 'ping') { out.pings.push(now - m.c0); messages.push({ type: 'pong', c0: m.c0, s: now }); }
      if (m.type === 'sample') messages.push({ type: 'clock' });
    }
    at += 5 + n;
  }
  return { ok: true, json: async () => ({ messages: messages.map((m) => JSON.stringify(m)), closed: null }) };
}
const worker = vm.createContext({
  WebSocket, fetch, Blob, TextEncoder, crypto, performance: { timeOrigin: 0, now: () => now }, postMessage() {},
  AbortSignal: { timeout: () => undefined }, clearTimeout: (job) => { if (job && jobs.includes(job)) jobs.splice(jobs.indexOf(job), 1); },
  setTimeout: (f, ms) => later(f, ms), setInterval: (f, ms) => later(f, ms, ms),
});
vm.runInContext(script, worker);
worker.onmessage({ data: { type: 'init', url: 'wss://hub/ws?view=side', origin: 0 } });
later(() => vm.runInContext('for (let i = 0; i < 30; i++) send(epoch(), pack(KEY, epoch(), new Uint8Array(100)))', worker), 5000);
(async () => {
  while (now < 20000) {
    jobs.sort((a, b) => a.at - b.at);
    const job = jobs.shift();
    now = job.at;
    if (job.every) later(job.f, job.every, job.every);
    job.f();
    for (let i = 0; i < 20; i++) await new Promise(setImmediate);
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


# The page's worker as a third laptop, in a browser with no WebSocket to give: the hub refuses it while two other laptops
# hold both places, until one closes at 12 s. Prints when each link opened and which the hub let join.
THIRD = r"""
const vm = require('vm');
const { script } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
let now = 0;
const jobs = [], out = { opened: [], joined: [] };
const later = (f, ms, every) => { const job = { at: now + (ms || 0), f, every }; jobs.push(job); return job; };
class WebSocket { constructor() { this.readyState = 0; } close() { this.readyState = 3; } }
const refused = new Set();
async function fetch(url) {
  const attempt = url.match(/attempt=(\d+)/)[1], messages = [];
  if (url.includes('open=1')) {
    out.opened.push(now);
    if (now < 12000) { refused.add(attempt); return { ok: true, json: async () => ({ messages: [], closed: 'both camera places are taken' }) }; }
    out.joined.push(now);
    messages.push({ type: 'capture', on: false });
  } else if (refused.has(attempt)) return { ok: false, status: 410 };  // as the hub answers a link it closed
  return { ok: true, json: async () => ({ messages: messages.map((m) => JSON.stringify(m)), closed: null }) };
}
const worker = vm.createContext({
  WebSocket, fetch, Blob, TextEncoder, crypto, performance: { timeOrigin: 0, now: () => now }, postMessage() {},
  AbortSignal: { timeout: () => undefined }, clearTimeout: (job) => { if (job && jobs.includes(job)) jobs.splice(jobs.indexOf(job), 1); },
  setTimeout: (f, ms) => later(f, ms), setInterval: (f, ms) => later(f, ms, ms),
});
vm.runInContext(script, worker);
worker.onmessage({ data: { type: 'init', url: 'wss://hub/ws?device=laptop-z', origin: 0, place: '' } });
(async () => {
  while (now < 30000) {
    jobs.sort((a, b) => a.at - b.at);
    const job = jobs.shift();
    now = job.at;
    if (job.every) later(job.f, job.every, job.every);
    job.f();
    for (let i = 0; i < 20; i++) await new Promise(setImmediate);
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def run(program, tag, **given):
    html = server.PAGE.read_text().replace("__HUB_MODEL__", "rtmpose-m")
    given["script"] = html.split(tag, 1)[1].split("</script>", 1)[0]
    out = subprocess.run(["node", "-e", program], input=json.dumps(given), capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def reloads(down, back):
    return run(WORKER, '<script id="worker-source" type="text/js-worker">', down=down, back=back)


def test_a_new_page_version_reloads_a_page_whose_hub_stays_up():
    (at,) = reloads(down=60, back=60)
    assert 11 <= at < 11.2  # told at 1 s


@pytest.mark.parametrize("down, back", [(1.1, 13), (5, 17), (10.9, 40)])
def test_a_page_never_reloads_into_the_restart_that_follows_a_new_version(down, back):
    """A reload while the hub is away leaves the tab on the browser's error page, and that camera is lost."""
    (at,) = reloads(down, back)
    assert at >= back + 10


def test_an_open_page_keeps_the_lock_that_stops_chrome_freezing_it():
    assert run(PAGE, "\n<script>\n")["held"] is True


def test_a_link_from_before_still_tells_the_hub_where_its_laptop_stood():
    # The rower, 2026-12-27: "allow both cameras to load the same link". The laptops' open pages reload onto this
    # one mid-row, and must keep their places so neither stream takes the other laptop's pictures.
    told = run(PAGE, "\n<script>\n")
    assert told["url"].startswith("wss://hub/ws?device=") and told["place"] == "side"


def test_after_a_hub_restart_a_laptop_asks_for_the_place_the_hub_last_gave_it():
    first, again = run(PLACES, '<script id="worker-source" type="text/js-worker">')[:2]
    assert first.startswith("wss://hub/ws?device=laptop-x&view=side&")
    assert again.startswith("wss://hub/ws?device=laptop-x&view=front45&")


def test_a_page_with_no_websocket_to_be_had_films_over_plain_requests():
    """Chrome gives no error past its limit: the attempt waits for another tab's socket to close."""
    seen = run(FULL_BROWSER, '<script id="worker-source" type="text/js-worker">')
    assert seen["joined"] == [3000]
    assert seen["waiting"] == 0  # the attempt that got no answer is given up, not left in Chrome's queue
    assert seen["frames"] == 30
    assert len(seen["pings"]) >= 6 and max(seen["pings"]) == 0


def test_the_other_cameras_page_names_a_black_picture_until_it_comes_back():
    """On three rows of Dec 25-27, 2026 the side laptop filmed with its lid shut, so nobody saw its own page. The
    45-degree page says which camera's picture is black; the black camera's own page leaves that to its hint
    (test_hub_pipeline)."""
    told = [{"type": "pictures", "black": ["side"]}, {"type": "pictures", "black": []}]
    assert run(LINES, "\n<script>\n", view="front45", messages=told) == [
        "The side camera's picture is black: open that laptop's lid or uncover its camera.", ""]
    assert run(LINES, "\n<script>\n", view="side", messages=told[:1]) == [""]


def test_a_third_laptop_waits_with_one_link_and_joins_with_one_when_a_place_frees():
    """A bug this change fixed before it shipped: a link the hub closed still sent the page's first words, came back
    refused and closed a second time, which started a second chain of attempts. Two chains then took the place from
    each other every quarter second once it was free."""
    seen = run(THIRD, '<script id="worker-source" type="text/js-worker">')
    assert seen["opened"] == [3000, 11000, 19000]  # each attempt waits 3 s for a WebSocket, then 5 s after a refusal
    assert seen["joined"] == [19000]
