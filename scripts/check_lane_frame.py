"""Check lane coordinate conventions using the motion between actual RGB plans.

No map or simulator access. Compare lateral positions of the same two lines
predicted in a pair of views after expressing them in the earlier image.
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np

from apex.replays import rows
from apex.spring import X


def pairs(folder, spacing, confidence=0.6):
    history = deque()
    for r in rows(folder):
        if r["event"] != "plan" or not r.get("accepted"):
            continue
        d = r.get("details") or {}
        if "lanes" not in d or min(d["probs"][1:3]) < confidence:
            continue
        lanes = np.array(d["lanes"])[1:3]
        width = lanes[0, :8] - lanes[1, :8]
        if not np.all((width > 2.35) & (width < 4.6)):
            continue
        t = r["t"]
        while len(history) > 1 and t - history[1][0] >= spacing:
            history.popleft()
        rb = np.array(r["rotation"])
        pb = np.array(r["origin"])
        if history and spacing <= t - history[0][0] < spacing + 0.073:
            _, pa, ra, prev = history[0]
            displacement = ra.T @ (pb - pa)
            motion = ra.T @ rb
            if 0.5 < displacement[0] < 22.0 and motion[0, 0] > 0.82:
                yield displacement, motion, prev, lanes
        history.append((t, pb, rb, lanes))


def residual(pair, lever):
    delta, rot, old, new = pair
    j = 4
    if lever is None:
        return abs(float(np.mean(old[:, j] - new[:, j])))
    # Both line estimates refer to the same static road. Transform two
    # points at one camera station back to the first camera's coordinates.
    x = X[j] + lever
    xx = delta[0] + x * rot[0, 0] + new[:, j] * rot[0, 1] - lever
    yy = delta[1] + x * rot[1, 0] + new[:, j] * rot[1, 1]
    return abs(0.5 * sum(np.interp(x0, X, line) - y0 for x0, y0, line in zip(xx, yy, old)))


def evaluate(folders, spacing, levers):
    data = [p for f in folders for p in pairs(f, spacing)]
    if not data:
        return
    yaw = np.array([abs(p[1][1, 0]) for p in data])
    turning = yaw > np.quantile(yaw, 0.85)
    print("spacing", spacing, "count", len(data), "higher yaw", int(turning.sum()))
    for lever in (None, *levers):
        err = np.array([residual(p, lever) for p in data])
        subset = err[turning] if turning.any() else err
        print(
            lever,
            "all / higher yaw (p50,p95) cm",
            np.round(100.0 * np.percentile(err, [50, 95]), 2),
            np.round(100.0 * np.percentile(subset, [50, 95]), 2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="+", type=Path)
    parser.add_argument("--interval", nargs="+", type=float, default=[0.1, 0.5])
    parser.add_argument("--levers", nargs="+", type=float, default=[0.0, 1.0, 1.85, 2.81])
    args = parser.parse_args()
    for t in args.interval:
        evaluate(args.folder, t, args.levers)
