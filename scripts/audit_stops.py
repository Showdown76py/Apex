"""Review visible STOP lettering on saved wide frames. Offline, no sim access."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _template():
    # Match the word rather than a red blob, traffic light or no-entry disc.
    text = np.zeros((60, 180), np.uint8)
    cv2.putText(text, "STOP", (2, 48), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 5, cv2.LINE_AA)
    yy, xx = np.nonzero(text)
    ink = text[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    out = np.zeros((32, 32), np.float32)
    out[10:22, 2:30] = cv2.resize(ink, (28, 12)) / 255.0
    return cv2.GaussianBlur(out, (5, 5), 1.0)


_TEMPLATE = _template()
_BAR = np.repeat(_TEMPLATE.mean(axis=1, keepdims=True), 32, axis=1)
_CLOSE = np.ones((3, 3), np.uint8)


def boards(rgb):
    """Yield visible red panels and normalized text confidence in the wide RGB view."""
    if rgb.shape != (256, 512, 3) or rgb.dtype != np.uint8:
        return
    r, g, b = cv2.split(rgb)
    red = cv2.bitwise_and(
        cv2.compare(r, cv2.addWeighted(g, 1.35, g, 0.0, 0), cv2.CMP_GT),
        cv2.compare(r, cv2.addWeighted(b, 1.09, b, 0.0, 0), cv2.CMP_GT),
    )
    red = cv2.bitwise_and(red, cv2.threshold(r, 15, 255, cv2.THRESH_BINARY)[1])
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, _CLOSE)
    for c in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        # Reject clipped boxes. A partial height gives a biased range.
        if min(w, h) < 11 or not 0.72 < w / h < 1.24 or not x * y or x + w >= 512 or y + h >= 256:
            continue
        if not 0.48 < cv2.contourArea(c) / (w * h) < 0.92:
            continue
        crop = cv2.resize(g[y : y + h, x : x + w], (32, 32), interpolation=cv2.INTER_LINEAR).astype(
            np.float32
        )
        core = cv2.GaussianBlur(crop, (3, 3), 0.75)[5:27, 3:29]
        score = float(cv2.matchTemplate(_TEMPLATE, core, cv2.TM_CCOEFF_NORMED)[3:8, 1:6].max())
        # A plain white stripe can correlate with the overall text band.
        # Require the individual letters to explain the image better.
        if (
            score >= 0.68
            and score > cv2.matchTemplate(_BAR, core, cv2.TM_CCOEFF_NORMED)[3:8, 1:6].max()
        ):
            yield x, y, w, h, score


def detections(folder):
    with (folder / "drive.jsonl").open(encoding="utf-8") as stream:
        first = next(
            row["sensor"]["t"] for row in map(json.loads, stream) if row.get("event") == "tick"
        )
    for frame in sorted((folder / "frames").glob("*-wide.jpg")):
        bgr = cv2.imread(str(frame))
        if bgr is None:
            continue
        hits = list(boards(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if hits:
            yield dict(
                t=round(int(frame.stem.split("-")[0]) / 1e6 - first, 3),
                frame=frame.name,
                boxes=hits,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    for result in detections(parser.parse_args().folder):
        print(json.dumps(result))
