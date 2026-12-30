"""Cross-check a suspected double-yellow crossing with RGB and odometry.

Reproject the wheel contact plane into *earlier* images where the axle
location was still visible. No model lane, route, or simulator map is read.
This offline estimate requires a pair of yellow stripes on the left.
"""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.survey_lamps import Survey


@lru_cache(maxsize=60)
def image(path):
    with Image.open(path) as rgb:
        return np.asarray(rgb.convert("RGB"))


def double_yellow(pixels, valid):
    """Return the inner edge in a transect sampled every centimetre.

    Reject solid objects, thin specular flecks and ambiguous pairs. Leave
    the measurement missing when the two stripes cannot be distinguished.
    """
    r, g, b = np.asarray(pixels, dtype=np.int16).T
    # The unpainted brown flangeways also form parallel stripes. Their
    # red-green and green-blue differences are close, unlike yellow paint.
    yellow = (
        valid
        & (r >= 85)
        & (r >= g - 3)
        & (r - b >= 33)
        & (g - b >= 22)
        & (3 * (g - b) > 4 * (r - g))
    )
    transitions = np.flatnonzero(np.diff(np.r_[False, yellow, False]))
    runs = transitions.reshape(-1, 2)
    bands = [(a, b) for a, b in runs if 5 <= b - a <= 23]
    pairs = [
        a
        for (a, b), (c, d) in zip(bands, bands[1:])
        if 3 <= c - b <= 22 and 18 <= d - a <= 49 and max(d - c, b - a) < 2.5 * min(d - c, b - a)
    ]
    if len(pairs) == 1:
        return pairs[0]
    return None


def pixel_path(points, view):
    """Project FLU points into the calibrated image and mask off-screen samples."""
    f, cy = {"narrow": (910.0, 47.6), "wide": (455.0, 151.8)}[view]
    x, y, z = points.T
    scale = f / np.maximum(0.01, x)
    u, v = np.rint(256.0 - scale * y).astype(int), np.rint(cy - scale * z).astype(int)
    valid = (x > 0.0) & (u >= 0) & (u < 512) & (v >= 0) & (v < 256)
    return u.clip(0, 511), v.clip(0, 255), valid


def transects(survey, when, axle, half=0.95, elevation=0.0):
    origin, orientation = survey.pose(when)
    target = origin + axle * orientation[:, 0] + elevation * orientation[:, 2]
    offsets = np.arange(-180, 460) * 0.01
    points = target + offsets[:, None] * orientation[:, 1]
    result = []
    # Only use images captured before the queried instant.
    for stamp in survey.times[(survey.times < when) & (survey.times > when - 3.0)]:
        file, eye, rotation = survey.frame(stamp)
        distance = (target - eye) @ rotation[:, 0]
        if distance < 5.0 or distance > 13.0:
            continue
        local = (points - eye) @ rotation
        for view, path in (
            ("wide", file),
            ("narrow", file.with_name(file.name.replace("-wide", "-narrow"))),
        ):
            x, y, ok = pixel_path(local, view)
            if np.count_nonzero(ok) < 40 or not path.is_file():
                continue
            idx = double_yellow(image(path)[y, x], ok)
            if idx is not None:
                result.append((float(stamp), view, round(float(offsets[idx] - half), 3)))
    return result


def estimate(measurements):
    """Median of valid views. The cameras share an exposure."""
    times = {t for t, _, _ in measurements}
    if len(times) < 3:
        return {}
    values = np.array([np.median([x for k, _, x in measurements if k == t]) for t in times])
    med = np.median(values)
    mad = np.median(abs(values - med))
    if mad > 0.08:
        return {}
    return dict(n=len(times), margin=np.percentile(values, [10, 50, 90]).round(3).tolist())


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("times", type=float, nargs="+")
    p.add_argument("--wheelbase", type=float, default=2.81)
    p.add_argument("--elevation", type=float, default=0.0)
    args = p.parse_args()
    survey = Survey(args.folder)
    for t in args.times:
        print(
            t,
            *[
                estimate(transects(survey, t, a, elevation=args.elevation))
                for a in (0.0, args.wheelbase)
            ],
        )
