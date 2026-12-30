"""Audit comparable near-field lane and edge evidence in recorded RGB plans.

A line probability is not a physical sensor. The clearance estimates are
proxies for reviewing the images, not ground truth or collision statistics.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from apex.replays import rows
from apex.spring import X


def samples(folder, confidence=0.6):
    first = state = None
    wheelbase, lever = 2.81, 0.0
    for event in rows(folder):
        if event["event"] == "config":
            lever = (event["config"].get("model") or {}).get("camera_lever", 0.0)
        if event["event"] in ("trial", "initial"):
            wheelbase = event.get("wheelbase", wheelbase)
        if event["event"] == "tick":
            state = event
            if first is None:
                first = event["sensor"]["t"]
        if event["event"] != "plan" or first is None or not event.get("accepted"):
            continue
        if state.get("mode") != "Autonome" or np.linalg.norm(state["sensor"]["vel"]) < 0.5:
            continue
        details = event.get("details") or {}
        lines = np.asarray(details.get("lanes", ()), float)
        probs = np.asarray(details.get("probs", ()), float)
        edges = np.asarray(details.get("edges", ()), float)
        if lines.shape != (4, 33) or probs.shape != (4,) or edges.shape != (2, 33):
            continue
        # The model's X stations start at the camera. Sample at the front
        # axle, not a second wheelbase ahead of the sensor.
        station = wheelbase - details.get("camera_lever", lever)
        if not 0.0 <= station <= X[-1]:
            continue
        left, right = (np.interp(station, X, line) for line in lines[1:3])
        ok = min(probs[1:3]) >= confidence and 2.35 < left - right < 4.6
        margin = min(np.interp(station, X, edges[0]), -np.interp(station, X, edges[1])) - 0.95
        yield [
            event["t"] - first,
            0.5 * (left + right) if ok else np.nan,
            min(left, -right) - 0.95 if ok else np.nan,
            margin,
        ]


def groups(data, col, gap=0.20):
    bad = data[data[:, col] < 0.0]
    if not len(bad):
        return []
    parts = np.split(bad, np.flatnonzero(np.diff(bad[:, 0]) > gap) + 1)
    return [
        (round(a[0, 0], 2), round(a[-1, 0], 2), round(a[:, col].min(), 2))
        for a in parts
        if a[-1, 0] - a[0, 0] > 0.25
    ]


def evaluate(folder):
    samples_ = np.array(list(samples(folder)))
    if not len(samples_):
        return {}
    offsets = samples_[:, 1]
    measured = abs(offsets[np.isfinite(offsets)])
    return dict(
        valid=len(samples_),
        confident=len(measured),
        error_m=np.percentile(measured, [50, 95]).round(3).tolist() if len(measured) else [],
        crossing=int(sum(samples_[:, 2] < 0.0)),
        intervals=groups(samples_, 2),
        edge_intervals=groups(samples_, 3),
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("folder", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.folder:
        print(folder.name, json.dumps(evaluate(folder)), flush=True)
