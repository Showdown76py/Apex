"""What if the driver asked for the current destination again at this pose?

Compare independent starts to the remaining distance displayed during each
successful drive. No inputs from a later pose or the stored instructions
are passed into the search. Only the current odometry and goal are reused.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apex.navigation import Navigator
from apex.replays import rows
from apex.types import Pose
from scripts.replay_steering import recorded_map


def sampled_poses(folder, interval=0.25):
    goal = start = None
    last = -np.inf
    for r in rows(folder):
        if r["event"] == "destination":
            goal = int(r["value"])
        if r["event"] != "tick":
            continue
        sensor = r["sensor"]
        now = sensor["t"]
        if start is None:
            start = now
        if (
            goal is None
            or r.get("remaining") is None
            or now - last < interval
            or r["mode"] != "Autonome"
        ):
            continue
        pose = Pose.from_sensor(SimpleNamespace(**sensor))
        if pose.speed > 1.0:
            yield now - start, pose, goal, float(r["remaining"])
            last = now


def audit(folder, interval=0.25, *, maneuver_cost=False):
    road = recorded_map(folder)
    for t, pose, goal, original in sampled_poses(folder, interval):
        nav = Navigator(road, maneuver_cost=maneuver_cost)
        try:
            nav.go(pose, goal)
            planned = round(nav.remaining, 2)
            section = [int(nav.previous), int(nav.route[0])]
        except ValueError:
            section = planned = None
        yield dict(
            t=round(t, 3), goal=goal, actual=round(original, 2), planned=planned, section=section
        )


def stats(samples):
    diffs = np.array([s["planned"] - s["actual"] for s in samples if s["planned"] is not None])
    result = dict(poses=len(samples), unreachable=len(samples) - len(diffs))
    if diffs.size:
        result.update(
            over100=int(np.sum(diffs > 100.0)),
            under100=int(np.sum(diffs < -100.0)),
            worst=round(float(diffs.max()), 2),
            p95=round(float(np.percentile(abs(diffs), 95)), 2),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="+", type=Path)
    p.add_argument("--interval", type=float, default=0.25)
    p.add_argument("--save", type=Path)
    p.add_argument("--maneuver-cost", action="store_true")
    args = p.parse_args()
    result = {}
    for folder in args.folder:
        samples = list(audit(folder, args.interval, maneuver_cost=args.maneuver_cost))
        result[folder.name] = samples
        print(folder.name, stats(samples), flush=True)
    if args.save:
        args.save.write_text(json.dumps(result), encoding="utf-8")
