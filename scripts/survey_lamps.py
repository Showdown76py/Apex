"""Survey static signal housing centres from archived RGB frames and odometry.

The annotations are points on the middle of a signal housing, regardless of
which bulb is lit. Use at least three views with parallax. No simulator
interface, dynamic map, colour information or control outputs are used.
"""

import json
from argparse import ArgumentParser
from bisect import bisect_left
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apex.replays import rows
from apex.types import Pose


def triangulate(observations):
    """Minimise 2D reprojection residuals in the 512 x 256 wide camera."""
    origins, rays, rotations, pixels = [], [], [], []
    for origin, rotation, u, v in observations:
        if not (0 <= u < 512 and 0 <= v < 256):
            raise ValueError("Point hors image")
        ray = rotation @ np.array([455.0, 256.0 - u, 151.8 - v])
        origins.append(origin)
        rotations.append(rotation)
        rays.append(ray / np.linalg.norm(ray))
        pixels.append([u, v])
    if len(origins) < 3:
        raise ValueError("Trois vues au minimum")
    origins, rays, rotations = map(np.asarray, (origins, rays, rotations))
    projector = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    if np.linalg.cond(projector.sum(axis=0)) > 1.0e4:
        raise ValueError("Parallaxe insuffisante")
    weight = np.ones(len(rays))
    for _ in range(4):
        p = projector * weight[:, None, None]
        head = np.linalg.solve(p.sum(axis=0), np.einsum("ijk,ik->j", p, origins))
        local = np.einsum("ij,ijk->ik", head - origins, rotations)
        if not np.all(np.isfinite(local)) or np.any(local[:, 0] < 3.0):
            raise ValueError("Géométrie de projection invalide")
        weight = 1.0 / local[:, 0] ** 2
    uv = [256.0, 151.8] - 455.0 * local[:, 1:] / local[:, :1]
    return head, np.linalg.norm(uv - pixels, axis=1)


class Survey:
    def __init__(self, folder):
        self.stamps = []
        self.sensors = []
        for r in rows(folder):
            if r["event"] == "config":
                b = r["config"]["beam"]
                self.delay = b["image_delay_s"]
                self.mount = np.array(b["spring_mount"])
            if r["event"] == "tick":
                s = r["sensor"]
                self.stamps.append(s["t"])
                self.sensors.append(s)
        if not self.stamps or np.any(np.diff(self.stamps) < 0.0):
            raise ValueError("Pas de télémétrie continue")
        self.paths = sorted(
            (folder / "frames").glob("*-wide.jpg"), key=lambda p: int(p.name.split("-")[0])
        )
        self.times = (
            np.array([int(p.name.split("-")[0]) / 1.0e6 for p in self.paths]) - self.stamps[0]
        )

    def frame(self, at):
        index = int(np.argmin(abs(self.times - at)))
        if abs(self.times[index] - at) > 0.05:
            raise ValueError(f"Image absente à {at:g} s")
        origin, rotation = self.pose(self.times[index] - self.delay)
        return self.paths[index], origin + rotation @ self.mount, rotation

    def pose(self, at):
        t = self.stamps[0] + at
        j = bisect_left(self.stamps, t)
        if j == 0 or j >= len(self.stamps) or self.stamps[j] - self.stamps[j - 1] > 0.10:
            raise ValueError("Horodatage hors projection")
        a, b = [Pose.from_sensor(SimpleNamespace(**s)) for s in self.sensors[j - 1 : j + 1]]
        u = (t - a.t) / (b.t - a.t)
        left, _, right = np.linalg.svd(a.rotation + u * (b.rotation - a.rotation))
        rotation = left @ right
        return a.pos + u * (b.pos - a.pos), rotation

    def solve(self, points):
        return triangulate([(*self.frame(t)[1:], u, v) for t, u, v in points])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path, help="Relevés de pixels sur les images grand angle")
    args = p.parse_args()
    samples = {}
    for folder, ids in json.loads(args.observations.read_text(encoding="utf-8")).items():
        survey = Survey(Path(folder))
        for key, points in ids.items():
            samples.setdefault(key, []).extend((*survey.frame(t)[1:], u, v) for t, u, v in points)
    for key, points in samples.items():
        pos, err = triangulate(points)
        print(key, pos.round(3).tolist(), "px", err.round(2).tolist())
