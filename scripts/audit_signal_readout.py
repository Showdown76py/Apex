"""Audit RGB-only signal annotations on fixed, visually reviewed intervals.

Key the review intervals by run ID (YYYYMMDD-HHMMSS-drive). Older reports
can use HHMMSS when only one recording has that start time.
"""

import json
import re
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from apex.vision import classify
from scripts.survey_lamps import Survey


def _run_folder(root, src):
    if re.fullmatch(r"[0-9]{8}-[0-9]{6}-drive", src):
        return root / src
    if not re.fullmatch(r"[0-9]{6}", src):
        raise ValueError(f"Invalid drive ID {src!r}")

    matches = [p for p in root.glob(f"????????-{src}-drive") if p.name[:8].isdigit() and p.is_dir()]
    if not matches:
        raise FileNotFoundError(f"No drive at {src} in {root}")
    if len(matches) > 1:
        raise ValueError(f"Several drives start at {src}. Use a full run ID in the review file.")
    return matches[0]


def audit(root, reviews, features):
    mapped = {item["id"]: np.array(item["lamp"]) for item in features if "lamp" in item}
    for src, windows in reviews.items():
        survey = Survey(_run_folder(root, src))
        for key, spans in windows.items():
            pos = mapped[f"trafficLight {key}"]
            for start, end, expected in spans:
                counts = Counter(correct=0, unknown=0, other=0)
                for stamp in survey.times[(survey.times >= start) & (survey.times <= end)]:
                    path, eye, rotation = survey.frame(stamp)
                    with Image.open(path) as image:
                        guess, _ = classify(
                            np.asarray(image.convert("RGB")), (pos - eye) @ rotation
                        )
                    counts[
                        "correct"
                        if expected == guess
                        else "unknown"
                        if guess == "unknown"
                        else "other"
                    ] += 1
                if not sum(counts.values()):
                    raise ValueError(f"Séquence non enregistrée {src}, {start:g}–{end:g} s")
                yield dict(src=src, light=key, start=start, end=end, expected=expected, **counts)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--map", type=Path, default=Path("configs/maps/west_coast_usa.json"))
    p.add_argument("--intervals", type=Path, default=Path("reports/lamp-checks-70.json"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    args = p.parse_args()
    features = json.loads(args.map.read_text(encoding="utf-8"))["features"]
    for group, windows in json.loads(args.intervals.read_text(encoding="utf-8")).items():
        total = Counter()
        for result in audit(args.runs, windows, features):
            print(json.dumps(result))
            total.update({key: result[key] for key in ["correct", "unknown", "other"]})
        print(group, dict(total))
