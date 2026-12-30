"""Fetch only the published safetensors, processor files and license for CPU assistance."""

import hashlib
import json
import urllib.request
from pathlib import Path

REPO = "Qwen/Qwen3.5-0.8B"
REV = "2fc06364715b967f1860aea9cf38778875588b17"
DEST = Path(__file__).resolve().parents[1] / ".artifacts" / "Qwen3.5-0.8B"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true", timeout=60
    ) as f:
        manifest = json.load(f)
    if manifest["sha"] != REV:
        raise ValueError("Revision mismatch")
    for item in manifest["siblings"]:
        k = item["rfilename"]
        if Path(k).name != k or not (
            k.endswith((".safetensors", ".json", ".jinja", ".txt")) or k == "LICENSE"
        ):
            continue
        dest, temp = DEST / k, DEST / (k + ".part")
        if not dest.exists():
            with urllib.request.urlopen(
                f"https://huggingface.co/{REPO}/resolve/{REV}/{k}", timeout=120
            ) as f:
                with temp.open("wb") as stream:
                    while buf := f.read(4 << 20):
                        stream.write(buf)
        p = dest if dest.exists() else temp
        if p.stat().st_size != item["size"]:
            raise ValueError(k)
        if "lfs" in item:
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != item["lfs"]["sha256"]:
                    raise ValueError(k)
        if p == temp:
            temp.replace(dest)
        print(k, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
