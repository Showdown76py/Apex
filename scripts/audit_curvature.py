"""Identify steering references lost on tight turns, using a fixed recorded ego trace.

The fit uses only recorded Springbok predictions and odometry. This is not a
closed-loop estimate of lane position. Confirm the result with city_trials.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apex.control import Rejected, Tracker, preview_curvature
from apex.replays import rows
from apex.types import Pose
from scripts.replay_steering import recorded_plan


def samples(folder, start=0.0, end=float("inf")):
    initial = plan = None
    for row in rows(folder):
        kind = row["event"]
        if kind == "config":
            config = row["config"]
            tracker = Tracker(**config["tracker"])
            age = config.get("realtime_max_age", config["max_age"])
        elif kind == "plan" and row.get("accepted") and row.get("action") is not None:
            plan = recorded_plan(row)
        elif kind == "tick":
            sensor = SimpleNamespace(**row["sensor"])
            if initial is None:
                initial = sensor.t
            t = sensor.t - initial
            if t > end:
                break
            if (
                t < start
                or not plan
                or row["mode"] != "Autonome"
                or not row["cmd"]
                or row["cmd"].get("intervention", "").startswith("G29 actif")
                or (row.get("wheel") or {}).get("manual_steer")
            ):
                continue
            pose = Pose.from_sensor(sensor)
            try:
                _, near, local = plan.check(pose, age)
            except Rejected:
                continue
            args = local, near, max(0.0, pose.speed), tracker.wheelbase
            old = preview_curvature(*args)
            new = preview_curvature(*args, follow_arcs=True) if old is None else old
            action = -plan.action[0] / max(2.5, pose.speed) ** 2

            def degrees(k):
                if k is None:
                    return None
                return float(
                    510.0 * np.clip(np.arctan(k * tracker.wheelbase) / tracker.lock, -1.0, 1.0)
                )

            yield dict(
                t=t,
                speed=pose.speed * 3.6,
                old=degrees(old),
                new=degrees(new),
                action=degrees(action),
                measured=sensor.steering_deg,
                command=row["cmd"]["steering"] * 510.0,
                plan=plan.t - initial,
            )


def audit(folder, start=0.0, end=float("inf")):
    count = missing = 0
    intervals = []
    restored = []
    for row in samples(folder, start, end):
        count += 1
        if row["old"] is not None:
            continue
        missing += 1
        if row["new"] is None:
            continue
        t = row["t"]
        if not intervals or t - intervals[-1][-1]["t"] > 0.15:
            intervals.append([])
        intervals[-1].append(row)
        restored.append(row)
    result = []
    for group in intervals:
        values = {
            k: round(float(np.median([r[k] for r in group])), 1)
            for k in ("speed", "action", "new", "command", "measured")
        }
        result.append(
            dict(window=[round(group[i]["t"], 3) for i in (0, -1)], count=len(group), **values)
        )
    return dict(
        id=folder.name,
        samples=count,
        missing=missing,
        restored=len(restored),
        plans=len({r["plan"] for r in restored}),
        intervals=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--start", default=0.0, type=float)
    parser.add_argument("--end", default=float("inf"), type=float)
    options = parser.parse_args()
    for folder in options.folders:
        print(json.dumps(audit(folder, options.start, options.end)))
