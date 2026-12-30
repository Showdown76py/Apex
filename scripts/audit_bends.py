"""Measure an ETK footprint against a finite one-way corridor in saved runs.

This uses only the intended map and measured ego motion. The road widths
are estimates. A negative margin is not proof of hitting a curb. Crossing
planes select the measured interval independently of the turn controller.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from apex.navigation import Navigator
from scripts.audit_turns import footprint, legs
from scripts.replay_steering import recorded_map


def clearance(points, edges):
    """Signed margin within the union of closed finite road segments."""
    margins = np.full(points.shape[:-1], -np.inf)
    for edge in edges:
        delta = points - edge.start
        along = np.clip(delta @ edge.direction, 0.0, edge.length)
        residual = delta - along[..., None] * edge.direction
        margins = np.maximum(margins, edge.radius - np.hypot(residual[..., 0], residual[..., 1]))
    return margins


def plane(samples, edge, altitude, *, after=-np.inf):
    """Index of the first rear axle sample past a directed midsection."""
    delta = samples[:, 1:3] - edge.start
    progress = delta @ edge.direction - 0.5 * edge.length
    offset = abs(delta @ np.array([-edge.direction[1], edge.direction[0]]))
    matches = np.flatnonzero(
        (progress[:-1] <= 0.0)
        & (progress[1:] > 0.0)
        & (samples[1:, 0] > after)
        & (abs(samples[1:, 3] - altitude) < 4.0)
        & (offset[1:] <= 2.0 * edge.radius)
        & (samples[1:, 4:6] @ edge.direction > 0.5)
    )
    return int(matches[0] + 1) if matches.size else None


def window(roads, route, samples, node, span):
    """Include actual segments either side of the requested station."""
    if node not in route or span <= 0.0:
        return None
    i = route.index(node)
    edges = [roads.section(a, b) for a, b in zip(route, route[1:])]
    a = b = i
    for direction in (-1, 1):
        reach = 0.0
        while reach < span:
            j = a - 1 if direction < 0 else b
            if j < 0 or j >= len(edges):
                break
            edge = edges[j]
            if edge is None or edge.two_way or edge.lanes != (1, 0):
                break
            reach += edge.length
            if direction < 0:
                a -= 1
            else:
                b += 1
    if a == i or i == b:
        return None
    z = roads.points[route, 2]
    first = plane(samples, edges[a], 0.5 * (z[a] + z[a + 1]))
    if first is None:
        return None
    last = plane(samples, edges[b - 1], 0.5 * (z[b - 1] + z[b]), after=samples[first, 0])
    if last is None or np.any(np.diff(samples[first : last + 1, 0]) > 0.25):
        return None
    return samples[first : last + 1], edges[a:b]


def measure(samples, edges, wheelbase):
    corners = footprint(samples, wheelbase)
    margin = clearance(corners, edges)
    worst = margin.min(axis=(1, 2))
    t = samples[:, 0]
    speeds = samples[:, 7] * 3.6
    dt = np.diff(t)
    if len(samples) < 2 or np.any(dt <= 0) or not np.isfinite(margin).all():
        raise ValueError("Missing or discontinuous trajectory")
    outside = np.minimum(worst, 0.0)
    return dict(
        start=t[0],
        end=t[-1],
        kmh_min=speeds.min(),
        kmh_max=speeds.max(),
        kmh_mean=(np.sum(dt * (speeds[1:] + speeds[:-1])) * 0.5 / (t[-1] - t[0])),
        worst_at=t[worst.argmin()],
        margin=worst.min(),
        left=margin[:, :, 0].min(),
        right=margin[:, :, 1].min(),
        outside_s=dt[worst[:-1] < 0.0].sum(),
        area=-np.sum(dt * (outside[1:] + outside[:-1])) * 0.5,
        auto=bool(samples[:, 8].all()),
    )


def audit(folder, node, span=22.0):
    roads = recorded_map(folder)
    for first, goal, base, left, mode, samples in legs(folder):
        nav = Navigator(roads, left_traffic=left, maneuver_cost=mode)
        if base:
            nav.wheelbase = base
        nav.go(first, goal)
        route = [nav.previous, *nav.route] if nav.previous is not None else nav.route
        pair = window(roads, route, samples, node, span)
        if pair:
            values = measure(*pair, nav.wheelbase)
            yield {
                k: round(float(v), 3) if not isinstance(v, bool) else v for k, v in values.items()
            }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument(
        "--span", type=float, default=22.0, help="Metres before and after the station"
    )
    args = parser.parse_args()
    for folder in args.folders:
        print(
            json.dumps(
                dict(
                    id=folder.name,
                    node=args.through,
                    passages=list(audit(folder, args.through, args.span)),
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
