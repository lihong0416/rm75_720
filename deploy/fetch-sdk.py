"""Fetch the pinned vendor wheels for Ubuntu 24.04 aarch64 and verify PyPI hashes."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
for slug, filename in [
    ("Robotic_Arm/1.1.6", "robotic_arm-1.1.6-py3-none-any.whl"),
    (
        "pyrealsense2/2.58.4.10922",
        "pyrealsense2-2.58.4.10922-cp312-cp312-manylinux2014_aarch64.whl",
    ),
]:
    with urllib.request.urlopen(
        "https://pypi.org/pypi/" + slug + "/json", timeout=25
    ) as reply:
        info = json.load(reply)
    asset = next(f for f in info["urls"] if f["filename"] == filename)
    path = dest / filename
    if (
        not path.exists()
        or hashlib.sha256(path.read_bytes()).hexdigest() != asset["digests"]["sha256"]
    ):
        with urllib.request.urlopen(asset["url"], timeout=45) as reply:
            contents = reply.read()
        if hashlib.sha256(contents).hexdigest() != asset["digests"]["sha256"]:
            raise SystemExit(f"SDK checksum failed: {filename}")
        path.write_bytes(contents)
    print(filename, asset["digests"]["sha256"], flush=True)
