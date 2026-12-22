"""The pose model for the camera pages' own browsers: MediaPipe Tasks for web, served by the hub.

A camera page runs the same pose model the hub runs live (pose_landmarker_full) in its own browser,
on the laptop's GPU, and sends the hub only the landmarks. The page loads everything from the hub, so
it needs no other site: the hub fetches the published npm package once, checks it against the
integrity hash npm publishes for that version, and keeps the three files a page needs in the model
cache beside the .task files. The page's JavaScript is only ever served from that checked copy.
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
import tarfile
import urllib.request
from pathlib import Path

from ..pose import MODEL_URLS, model_path

log = logging.getLogger("rowform.hub.webpose")

VERSION = "1.5.0"
TARBALL = f"https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-{VERSION}.tgz"
# npm's dist.integrity for that version: the tarball is refused unless it matches.
INTEGRITY = "sha512-xO/MMBsBGxJAdFMWOh4B95tPC4sP1p7qIYL3M3Is69r/h7/Vc0dfYAj4+MQRXQDG8TwwPzflgldiH/2FGrX6EQ=="
# name served -> (member in the tarball, content type). The module ("_module_") loader is the one a
# module worker can import; the classic one needs importScripts.
FILES = {
    "vision_bundle.mjs": ("package/vision_bundle.mjs", "text/javascript"),
    "vision_wasm_module_internal.js": ("package/wasm/vision_wasm_module_internal.js", "text/javascript"),
    "vision_wasm_module_internal.wasm": ("package/wasm/vision_wasm_module_internal.wasm", "application/wasm"),
    "LICENSE": ("package/LICENSE", "text/plain"),
}
MODEL_TYPE = "application/octet-stream"


def cache_dir() -> Path:
    base = Path(os.environ.get("ROWFORM_MODEL_DIR", Path.home() / ".cache" / "rowform"))
    return base / f"tasks-vision-{VERSION}"


def check_integrity(blob: bytes, integrity: str = INTEGRITY) -> None:
    algo, _, want = integrity.partition("-")
    got = base64.b64encode(hashlib.new(algo, blob).digest()).decode()
    if got != want:
        raise ValueError(f"tasks-vision {VERSION} tarball does not match its published {algo} integrity")


def unpack(blob: bytes, into: Path) -> None:
    """Writes the served files from a checked tarball; each lands whole or not at all."""
    check_integrity(blob)
    into.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for name, (member, _) in FILES.items():
            data = tar.extractfile(member)
            if data is None:
                raise ValueError(f"{member} is missing from the tarball")
            tmp = into / (name + ".part")
            tmp.write_bytes(data.read())
            os.replace(tmp, into / name)


def ensure(fetch=lambda url: urllib.request.urlopen(url, timeout=60).read()) -> Path:
    """The folder holding the page's files, fetching them the first time."""
    folder = cache_dir()
    if all((folder / name).exists() for name in FILES):
        return folder
    log.info("fetching MediaPipe Tasks for web %s for the camera pages", VERSION)
    unpack(fetch(TARBALL), folder)
    return folder


def asset(name: str) -> tuple[Path, str] | None:
    """The file a page asked for under /pose/, and its content type; None for anything else."""
    if name in FILES:
        path = cache_dir() / name
        return (path, FILES[name][1]) if path.exists() else None
    for variant in MODEL_URLS:
        if name == f"pose_landmarker_{variant}.task":
            return model_path(variant), MODEL_TYPE
    return None
