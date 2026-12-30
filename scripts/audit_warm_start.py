"""Compare active and passive Springbok histories on identical archived frames.

Only past images prime vision. The warm branch has no command history.
Neither branch contributes a command to BeamNG.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image

from apex.spring import Sample, Springbok
from scripts._audit_log import drive_events
from scripts.audit_policy70 import CpuRuntime


def arc(folder, at):
    cfg = first = None
    stamps, velocities, desires = [], [], {}
    for r in drive_events(folder / "drive.jsonl", complete_only=True):
        if r["event"] == "config":
            cfg = r["config"]
        if r["event"] == "tick":
            s = r["sensor"]
            if first is None:
                first = s["t"]
            if s["t"] > first + at + 1.5:
                break
            stamps.append(s["t"])
            velocities.append(np.dot(s["forward"], s["vel"]))
        elif r["event"] == "plan" and r.get("details"):
            if r["details"]["pulse"]:
                desires[round(r["t"] * 1e6)] = int(r["details"]["pulse"])
    if first is None or not cfg or first + at > stamps[-1]:
        raise ValueError("Instant hors enregistrement")
    delay = cfg["beam"]["image_delay_s"]
    target = first + at
    frames = []
    for path in (folder / "frames").glob("*-wide.jpg"):
        stamp = int(path.name.split("-")[0])
        t = stamp * 1.0e-6 - delay
        if not target - 2.0 <= t <= target + 1.0:
            continue
        images = {}
        for v in ("wide", "narrow"):
            with Image.open(path.parent / f"{stamp}-{v}.jpg") as im:
                images[v] = np.asarray(im.convert("RGB"))
        frames.append((t, images, desires.get(round(t * 1.0e6), 0)))
    frames.sort(key=lambda item: item[0])
    if not frames or max(np.diff([t for t, _, _ in frames]), default=0.0) > 0.25:
        raise ValueError("Historique discontinu")
    return cfg, frames, target, stamps, velocities


def comparison(folder, at, runtime):
    cfg, frames, target, stamps, velocities = arc(folder, at)
    data = []
    for warm in (False, True):
        model = Springbok(runtime=runtime, **dict(cfg["model"], realtime=True))
        stats = []
        for t, images, pulse in frames:
            if not warm and t < target:
                continue
            pred = model.predict(Sample(t, images, 1, pulse if t >= target else 0))
            if t < target:
                continue
            expected = np.interp(t, stamps, velocities)
            stats.append(
                [
                    t - target,
                    expected,
                    pred.details["speed"][0],
                    *pred.action,
                    pred.xyz[16, 0],
                    pred.xyz[16, 1],
                    pred.details["history"],
                ]
            )
        data.append(np.asarray(stats))
    return data


def summary(data):
    t, velocity, estimate, lat, lon, x, y, n = data.T
    start = t <= 0.25
    return dict(
        n0=int(n[0]),
        velocity=round(float(velocity[0]), 2),
        v0=round(float(estimate[0]), 2),
        mae=round(float(np.mean(abs(velocity[start] - estimate[start]))), 3),
        lat=round(float(np.mean(lat[start])), 3),
        accel=round(float(np.mean(lon[start])), 3),
        distance=round(float(np.mean(x[start])), 2),
        left=round(float(np.mean(y[start])), 2),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seconds", nargs="+", type=float)
    args = parser.parse_args()
    runtime = CpuRuntime()
    for at in args.seconds:
        data = comparison(args.folder, at, runtime)
        print(at, json.dumps(list(map(summary, data))), flush=True)
