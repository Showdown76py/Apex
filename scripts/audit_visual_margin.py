"""Compare measured tyre-plane positions with earlier Springbok road edges.

Only accepted RGB predictions and recorded vehicle motion are used. Points
outside the calibrated wide view, behind the camera or on a different drive
leg have no score. A camera edge is a model estimate, not a measured kerb.
"""

import json
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apex.replays import rows
from apex.spring import X
from apex.types import BODY_HALF_WIDTH, Pose


def body(pose, base, half=BODY_HALF_WIDTH):
    offsets = np.array([[0.0, half, 0.0], [0.0, -half, 0.0], [base, half, 0.0], [base, -half, 0.0]])
    return pose.world(offsets)


def project(points, origins, rotations, mount):
    """World to the rectified wide view. Return FLU points, pixels and FOV."""
    if (
        points.shape != (4, 3)
        or origins.ndim != 2
        or origins.shape[1] != 3
        or rotations.shape != (len(origins), 3, 3)
        or np.shape(mount) != (3,)
    ):
        raise ValueError("Géométrie de projection invalide")
    local = (points[None, :, :] - origins[:, None, :]) @ rotations - np.asarray(mount)
    x, y, z = local.transpose(2, 0, 1)
    f = 455.0 / np.where(x > 0.0, x, 1.0)
    u, v = 256.0 - f * y, 151.8 - f * z
    visible = (x > 0.0) & (u >= 0.0) & (u < 512.0) & (v >= 0.0) & (v < 256.0) & (x <= X[-1])
    return local, np.stack((u, v), axis=-1), visible


def residual(points, origins, rotations, mount, boundaries):
    """Signed lateral gap on each side in the old camera frame, in metres."""
    coords, _, valid = project(points, origins, rotations, mount)
    if boundaries.shape != (len(origins), 2, len(X)):
        raise ValueError("Bords de chaussée invalides")
    x, y = coords[:, :, :2].transpose(2, 0, 1)
    index = np.clip(np.searchsorted(X, x, side="right"), 1, len(X) - 1)
    ratio = (x - X[index - 1]) / (X[index] - X[index - 1])

    def at(j):
        return boundaries[np.arange(len(origins))[:, None], :, j]

    gap = at(index - 1) * (1.0 - ratio[:, :, None]) + at(index) * ratio[:, :, None]
    left, right = gap.transpose(2, 0, 1)
    margin = np.where(np.arange(4) % 2 == 0, left - y, y - right)
    return np.where(valid & (left > right) & np.isfinite(gap).all(axis=2), margin, np.nan)


def compare(t, points, views, mount):
    if not views:
        return None
    stamps, origins, rotations, edges = zip(*views)
    scores = residual(points, np.stack(origins), np.stack(rotations), mount, np.stack(edges))
    result = {}
    for label, values in zip(("rear_l", "rear_r", "front_l", "front_r"), scores.T):
        hits = np.flatnonzero(np.isfinite(values))
        if not len(hits):
            continue
        j = hits[-1]
        q = np.percentile(values[hits], [25, 50, 75])
        result[label] = dict(
            n=len(hits),
            latest=round(t - stamps[j], 3),
            p25=round(float(q[0]), 3),
            median=round(float(q[1]), 3),
            p75=round(float(q[2]), 3),
        )
    return result or None


def audit(folder, start, end, history=3.0, step=0.2):
    if not (
        np.isfinite([start, end, history, step]).all()
        and 0.0 <= start < end
        and min(history, step) > 0.0
    ):
        raise ValueError("Fenêtre invalide")
    views = []
    first = last = base = mount = None
    next_at = start
    for row in rows(folder):
        kind = row["event"]
        if kind == "config":
            cfg = row["config"].get("beam", {})
            mount = cfg.get("spring_mount")
            if (
                cfg.get("camera_profile") != "springbok"
                or not cfg.get("spring_single")
                or not mount
            ):
                raise ValueError("La caméra combinée Springbok est requise")
        if kind in ("trial", "initial"):
            base = row.get("wheelbase")
        if kind in ("destination", "interruption"):
            views = []
        if kind == "plan" and row.get("accepted") and first is not None:
            t = row["t"] - first
            if t < start - history:
                continue
            d = row.get("details") or {}
            edges = np.asarray(d.get("edges", ()), float)
            if edges.shape == (2, len(X)):
                views.append((t, np.asarray(row["origin"]), np.asarray(row["rotation"]), edges))
        if kind != "tick":
            continue
        sensor = row["sensor"]
        if first is None:
            first = sensor["t"]
        t = sensor["t"] - first
        if t > end:
            return
        if last is not None and not 0.0 < t - last <= 0.25:
            views = []
        last = t
        if t < next_at or row["mode"] != "Autonome":
            continue
        if not base or not mount:
            raise ValueError("Étalonnage du véhicule manquant")
        next_at = t + step
        pose = Pose.from_sensor(SimpleNamespace(**sensor))
        views = [view for view in views if t - history <= view[0] <= t]
        yield dict(at=round(float(t), 3), margins=compare(t, body(pose, base), views, mount))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--start", type=float, required=True)
    cli.add_argument("--end", type=float, required=True)
    cli.add_argument("--history", type=float, default=3.0)
    cli.add_argument("--step", type=float, default=0.2)
    print(json.dumps(list(audit(**vars(cli.parse_args()))), allow_nan=False))
