"""Compare ETK and model arcs offline. Run python -m scripts.inspect_tracking RUN T0 T1."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apex.control import Rejected, Tracker
from apex.types import Pose
from scripts._audit_log import drive_events
from scripts.replay_steering import recorded_plan


def inspect(log, start, end, cfg, distance=5.0, steering_lock=510.0):
    """Fixed-distance reference independent of the preview horizon used in control."""
    tracker = Tracker(**cfg["tracker"])
    tracker.rate = cfg["steering_deg_s"] / steering_lock
    origin = last = plan = None
    samples, positions = [], []
    for item in drive_events(log):
        if item["event"] == "plan" and item["accepted"]:
            plan = recorded_plan(item)
        if item["event"] != "tick":
            continue
        sensor = SimpleNamespace(**item["sensor"])
        p = Pose.from_sensor(sensor)
        if origin is None:
            origin = p.t
        t = p.t - origin
        # Keep future poses for the measured path even after the last command.
        positions.append(p.pos)
        if t > end:
            continue
        if not plan or not item["cmd"]:
            last = None
            continue
        if last is None:
            tracker.reset()
            tracker.steering = sensor.steering_deg / steering_lock
        dt = p.t - last if last is not None else 0.02
        last = p.t
        try:
            cmd = tracker.update(p, plan, dt, cfg["realtime_max_age"])
            _, near, local = plan.check(p, cfg["realtime_max_age"])
        except Rejected:
            last = None
            continue
        if t < start:
            continue
        path = local[near:, :2]
        d = np.linalg.norm(path, axis=1)
        crossing = np.flatnonzero(d >= distance)
        if not len(crossing) or crossing[0] == 0:
            continue
        j = crossing[0]
        if path[j, 0] <= 0 or np.any(np.diff(d[: j + 1]) < 0):
            continue
        y = np.interp(distance, d[: j + 1], path[: j + 1, 1])
        k = 2.0 * y / distance**2
        reference = np.arctan(tracker.wheelbase * k) / tracker.lock
        samples.append((len(positions) - 1, p, y, reference, item["cmd"]["steering"], cmd.steering))
    positions = np.asarray(positions)
    if not samples:
        raise ValueError("No usable forward plan in the requested interval")
    errors, lateral = [], []
    for i, p, y, ref, old, new in samples:
        errors.append(np.abs(np.array([old, new]) - ref) * steering_lock)
        path = p.local(positions[i:])[:, :2]
        d = np.linalg.norm(path, axis=1)
        hits = np.flatnonzero(d >= distance)
        if len(hits):
            j = hits[0]
            lateral.append(abs(np.interp(distance, d[j - 1 : j + 1], path[j - 1 : j + 1, 1]) - y))
    before, after = np.median(errors, axis=0)
    return dict(
        log=str(log),
        seconds=[start, end],
        samples=len(samples),
        chord_m=distance,
        median_recorded_error_deg=round(float(before), 2),
        median_recomputed_error_deg=round(float(after), 2),
        measured_samples=len(lateral),
        median_recorded_lateral_error_m=round(float(np.median(lateral)), 3) if lateral else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("start", type=float)
    parser.add_argument("end", type=float)
    parser.add_argument("--config", type=Path, default=Path("configs/city.json"))
    parser.add_argument("--distance", type=float, default=5.0)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    print(
        json.dumps(
            inspect(args.run / "drive.jsonl", args.start, args.end, settings, args.distance),
            ensure_ascii=False,
            indent=2,
        )
    )
