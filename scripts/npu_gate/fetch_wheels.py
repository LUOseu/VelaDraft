"""Download aarch64/cp310 wheels with curl (pip stalls on large files here)."""

import hashlib
import html
import re
import subprocess
import sys
from pathlib import Path

INDEX = "https://mirrors.aliyun.com/pypi/simple/{name}/"
DEST = Path(sys.argv[1])
TARGETS = [(item.split("==") + [None])[:2] for item in sys.argv[2:]]


def version_key(text):
    stable = not re.search(r"[a-zA-Z]", text)
    return (stable, tuple(int(part) for part in re.findall(r"\d+", text)))


def fetch_index(name):
    page = subprocess.run(["curl", "-sf", "--max-time", "30", INDEX.format(name=name)],
                          capture_output=True, text=True, check=True).stdout
    return re.findall(r'href="([^"#]+)#sha256=([0-9a-f]+)"', page)


def wheel_ok(filename, wanted):
    stem = re.sub(r"\.whl$", "", filename)
    parts = stem.split("-")
    if len(parts) < 5:
        return False
    version, python, abi, platform = parts[-4], parts[-3], parts[-2], parts[-1]
    if wanted and version != wanted:
        return False
    if not ("aarch64" in platform or platform == "any"):
        return False
    if "musllinux" in platform or "x86_64" in platform:
        return False
    if not (python.startswith("cp310") or python.startswith("py3") or python == "py2.py3"):
        return False
    return True


def pick(name, wanted):
    candidates = []
    for href, digest in fetch_index(name):
        filename = href.rsplit("/", 1)[-1]
        if not filename.startswith(name.replace("-", "_") + "-") or not filename.endswith(".whl"):
            continue
        if not wheel_ok(filename, wanted):
            continue
        version = re.sub(r"\.whl$", "", filename).split("-")[-4]
        candidates.append((version, filename, href, digest))
    if not candidates:
        raise SystemExit(f"no cp310/aarch64 wheel for {name}=={wanted}")
    if wanted:
        chosen = candidates[0]
    else:
        chosen = max(candidates, key=lambda item: version_key(item[0]))
    return chosen


DEST.mkdir(parents=True, exist_ok=True)
for name, wanted in TARGETS:
    version, filename, href, digest = pick(name, wanted)
    out = DEST / filename
    if not out.exists():
        url = "https://mirrors.aliyun.com/pypi/" + href.lstrip("./")
        subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(out), url], check=True)
    actual = hashlib.sha256(out.read_bytes()).hexdigest()
    if actual != digest:
        raise SystemExit(f"sha256 mismatch for {filename}")
    print(f"{name}=={version} {filename} {out.stat().st_size} bytes")
