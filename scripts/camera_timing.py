"""Offline optical timing estimate. No scene queries, game process or wheel I/O."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from apex.types import Pose


def correspondences(folder, start, end, view):
    # A wider temporal baseline gives more parallax. Use a round-trip
    # check to discard mismatched corners and changing occlusions.
    paths = sorted(folder.glob(f"*-{view}.jpg"))
    stamps = np.array([int(f.name.split("-")[0]) / 1e6 for f in paths])
    indices = np.flatnonzero((stamps > start) & (stamps < end))
    matches = []
    for i in indices[::3]:
        j = i + 3
        if j >= len(paths) or stamps[j] - stamps[i] > 0.25:
            continue
        a, b = [cv2.imread(str(paths[k]), cv2.IMREAD_GRAYSCALE) for k in (i, j)]
        first = cv2.goodFeaturesToTrack(a, 120, 0.01, 7.0)
        if first is None:
            continue
        last, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, first, None)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, last, None)
        keep = (ok[:, 0] & valid[:, 0]).astype(bool) & (
            np.linalg.norm(back - first, axis=2)[:, 0] < 0.7
        )
        if keep.sum() < 10:
            continue
        matches.append((stamps[i], stamps[j], first[keep, 0], last[keep, 0]))
    return matches


def optical_error(pairs, position, rotation, view, offset, lever, height):
    # Distance of the second observation from the epipolar line in pixels.
    # Moving objects can disagree with the rigid camera motion.
    focal, cy = (455.0, 151.8) if view == "wide" else (910.0, 47.6)

    def rays(x):
        return np.column_stack((np.ones(len(x)), (256.0 - x[:, 0]) / focal, (cy - x[:, 1]) / focal))

    times = np.array([row[:2] for row in pairs]).ravel() - offset
    rot = rotation(times).as_matrix()
    centre = position(times) + rot @ np.array([lever, 0.0, height])
    errors = []
    for i, (_, _, before, after) in enumerate(pairs):
        a, b = 2 * i, 2 * i + 1
        delta = (centre[b] - centre[a]) @ rot[b]
        if np.linalg.norm(delta) < 0.1:
            continue
        ray = rays(before) @ rot[a].T @ rot[b]
        lines = np.cross(ray, delta)
        residual = np.sum(lines * rays(after), axis=1)
        error = focal * np.abs(residual) / np.maximum(1e-10, np.linalg.norm(lines[:, 1:], axis=1))
        errors.append(float(np.median(error)))
    if not errors:
        raise ValueError("No matching moving images")
    return float(np.median(errors))


def measure(run, start, end, view="wide"):
    ticks, plans = [], []
    mount = (1.85, 0.0, 1.65)
    lock = 510.0  # Older ETK recordings predate the trial geometry.
    for line in (run / "drive.jsonl").open(encoding="utf-8"):
        if not line.endswith("}\n"):
            continue
        row = json.loads(line)
        if row["event"] == "config":
            mount = row["config"]["beam"].get("spring_mount", mount)
        if row["event"] in ("initial", "trial") and row.get("steering_lock"):
            lock = float(row["steering_lock"])
        if row["event"] == "tick":
            ticks.append(row)
        if row["event"] == "plan" and row["accepted"]:
            plans.append(row)
    samples = [Pose.from_sensor(SimpleNamespace(**r["sensor"])) for r in ticks]
    t = np.array([p.t for p in samples])
    lo, hi = t[0] + start, t[0] + end
    speed = np.array([p.speed for p in samples])
    position = interp1d(t, np.array([p.pos for p in samples]), axis=0)
    rotation = Slerp(t, Rotation.from_matrix([p.rotation for p in samples]))
    pairs = correspondences(run / "frames", max(lo, t[0] + 0.2), min(hi, t[-1] - 0.3), view)
    offsets = np.arange(-40, 181, 5)
    scores = [
        optical_error(pairs, position, rotation, view, lag / 1000.0, mount[0], mount[2])
        for lag in offsets
    ]
    idx = np.argmin(scores)
    p = [r for r in plans if lo < r["t"] < hi]
    st = np.array([r["t"] for r in p])
    estimated = np.array([r["details"]["speed"][0] for r in p])
    actual = np.interp(st, t, speed)
    steer = np.array([r["sensor"]["steering_deg"] for r in ticks])
    command = np.array([(r["cmd"] or {}).get("steering", 0) * lock for r in ticks])
    mask = (t > lo) & (t < hi)
    loss = [
        np.mean((steer[mask] - np.interp(t[mask] - s / 1000.0, t, command)) ** 2)
        for s in range(151)
    ]
    return dict(
        run=run.name,
        view=view,
        window_s=[start, end],
        pairs=len(pairs),
        mount=mount,
        optical_delay_estimate_ms=int(offsets[idx]),
        median_residual_px=round(scores[idx], 3),
        no_lag_residual_px=round(scores[8], 3),
        steering_delay_estimate_ms=int(np.argmin(loss)),
        predicted_speed_med_error_m_s=round(float(np.median(estimated - actual)), 3),
        predicted_speed_med_abs_error_m_s=round(float(np.median(abs(estimated - actual))), 3),
        plans=len(st),
        plan_hz=round((len(st) - 1) / (st[-1] - st[0]), 2),
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("start", type=float)
    parser.add_argument("end", type=float)
    parser.add_argument("--view", choices=["wide", "narrow"], default="wide")
    args = parser.parse_args()
    print(json.dumps(measure(args.run, args.start, args.end, args.view), indent=2))
