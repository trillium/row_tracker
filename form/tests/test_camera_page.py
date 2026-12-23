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
  WebSocket, performance: { timeOrigin: 0, now: () => now }, setTimeout: (f, ms) => later(f, ms), setInterval: (f, ms) => later(f, ms, ms),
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

# The page's main script. Prints whether the lock it took is still held once the script has run.
PAGE = r"""
const vm = require('vm');
const { script } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const element = new Proxy(function () {}, { get: (_, k) => (k === Symbol.toPrimitive ? () => '' : element), set: () => true, apply: () => element });
class PageURL extends URL { static createObjectURL() { return 'blob:page'; } }
let held = false;
vm.runInNewContext(script, {
  document: { getElementById: () => element }, Worker: class { postMessage() {} }, Blob: class {}, URL: PageURL, URLSearchParams, performance,
  location: { search: '?view=side', href: 'https://hub/camera?view=side', protocol: 'https:', host: 'hub' },
  navigator: { locks: { request: async (name, options, work) => { held = true; await work(); held = false; } } },
  setTimeout, setInterval: () => 0,
});
setTimeout(() => process.stdout.write(JSON.stringify(held)), 50);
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
    assert run(PAGE, "\n<script>\n") is True
