"""Fetch the pinned public NVIDIA weights locally, verify and resume partial files."""

import hashlib
import json
import time
import urllib.request
from pathlib import Path

REVISION = "b92b6aa326bd3e2235db28f248ad5a30b5890e64"
REPO = "nvidia/Alpamayo2-Edge"
DEST = Path(__file__).resolve().parents[1] / ".artifacts" / "Alpamayo2-Edge-model"


def fetch(item):
    name = item["rfilename"]
    if not name or Path(name).name != name or name.startswith("."):
        raise ValueError(f"Unexpected checkpoint path: {name!r}")
    path = DEST / name
    temp = DEST / (name + ".part")
    size = int(item["size"])
    expected = item.get("lfs", {}).get("sha256")
    if not path.exists():
        for attempt in range(4):
            start = temp.stat().st_size if temp.exists() else 0
            if start == size:
                break
            request = urllib.request.Request(
                f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}",
                headers={"Range": f"bytes={start}-"} if start else {},
            )
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    resume = start and response.status == 206
                    if resume and not response.headers["Content-Range"].startswith(
                        f"bytes {start}-"
                    ):
                        raise ValueError(f"Unexpected range for {name}")
                    with temp.open("ab" if resume else "wb") as stream:
                        while block := response.read(4 << 20):
                            stream.write(block)
                if temp.stat().st_size != size:
                    raise OSError("Incomplete download")
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    candidate = path if path.exists() else temp
    if candidate.stat().st_size != size:
        raise ValueError(f"Incorrect size for {candidate}")
    if expected:
        with candidate.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA256 mismatch for {candidate}")
    if candidate == temp:
        temp.rename(path)
    print(f"{name}: {size} bytes", flush=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true", timeout=30
    ) as response:
        metadata = json.load(response)
    if metadata["sha"] != REVISION:
        raise ValueError("Unexpected checkpoint revision")
    for item in sorted(metadata["siblings"], key=lambda f: f["size"]):
        if item["rfilename"] != ".gitattributes":
            fetch(item)


if __name__ == "__main__":
    main()
