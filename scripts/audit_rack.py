"""Identify the simulated ETK rack and yaw response from ego telemetry.

No steering commands are sent. Angles in the report are steering-wheel or
equivalent bicycle angles, not the physical Logitech encoder's position.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from apex.replays import rows


def segments(folder, geometry=None):
    """Use recorded geometry, or an explicit fallback for older cockpits."""
    samples = []
    base, lock = geometry or (None, None)
    previous = None
    for row in rows(folder):
        kind = row["event"]
        if kind in ("initial", "trial"):
            if samples:
                yield np.array(samples), base, lock
                samples = []
            base = row.get("wheelbase") or (geometry or (None, None))[0]
            lock = row.get("steering_lock") or (geometry or (None, None))[1]
        if kind in ("initial", "trial", "destination", "interruption"):
            previous = None
        if kind != "tick":
            continue
        s = row["sensor"]
        cmd = row.get("cmd")
        speed = np.dot(s["vel"], s["forward"])
        ok = (
            row["mode"] == "Autonome"
            and cmd
            and base
            and lock
            and speed > 1.0
            and not (row.get("wheel") or {}).get("manual_steer")
        )
        if not (
            ok
            and previous
            and previous["reset_id"] == s["reset_id"]
            and 0.0 < s["t"] - previous["t"] <= 0.1
        ):
            if samples:
                yield np.array(samples), base, lock
                samples = []
        if ok:
            samples.append(
                [s["t"], speed, lock * cmd["steering"], s["steering_deg"], *s["forward"], *s["up"]]
            )
        previous = s
    if samples:
        yield np.array(samples), base, lock


def pairs(segment, base, lock, step=0.02, span=0.12, lag=0.24):
    """Fixed-rate pairs and past wheel angles with no interpolation over breaks."""
    if (
        len(segment) < 2
        or not np.isfinite(segment).all()
        or base <= 0.0
        or lock <= 0.0
        or min(step, span) <= 0.0
        or lag < 0.0
        or np.any(segment[:, 1] <= 0.0)
        or not np.isfinite([step, span, lag, base, lock]).all()
    ):
        return None
    stamps = segment[:, 0]
    if np.any(np.diff(stamps) <= 0.0) or np.max(np.diff(stamps)) > 0.1:
        return None
    t = np.arange(stamps[0] + max(span / 2, lag), stamps[-1] - span / 2, step)
    if not len(t):
        return None

    def column(x, k):
        return np.interp(x, stamps, segment[:, k])

    def vector(x, k):
        v = np.stack([column(x, j) for j in range(k, k + 3)], axis=1)
        lengths = np.linalg.norm(v, axis=1)
        if np.any(lengths < 1.0e-6):
            return None
        return v / lengths[:, None]

    before, after = t - span / 2, t + span / 2
    f0, f1 = vector(before, 4), vector(after, 4)
    up = vector(t, 7)
    if f0 is None or f1 is None or up is None:
        return None
    dyaw = np.arctan2((np.cross(f0, f1) * up).sum(axis=1), (f0 * f1).sum(axis=1))
    v = (column(before, 1) + 4.0 * column(t, 1) + column(after, 1)) / 6.0
    equivalent = np.degrees(np.arctan(base * dyaw / (v * span)))
    delays = np.arange(0.0, lag + 0.000001, 0.005)
    shifted = t[:, None] - delays[None]
    cmd = column(shifted, 2) / lock
    rack = column(shifted, 3) / lock
    return delays, v, equivalent, cmd, rack


def best(x, measured):
    """Delay from the highest cosine similarity, allowing a constant gain."""
    norm = np.linalg.norm(x, axis=0) * np.linalg.norm(measured)
    score = np.divide(measured @ x, norm, out=np.zeros_like(norm), where=norm > 0.0)
    i = int(score.argmax())
    return i, round(float(score[i]), 6)


def identify(sets):
    if not sets:
        raise ValueError("Aucune séquence de braquage disponible")
    delays = sets[0][0]
    v, angle, cmd, rack = [np.concatenate(values) for values in list(zip(*sets))[1:]]
    if not np.all(np.isfinite(angle)) or not np.any(abs(angle) > 0.2):
        raise ValueError("Pas de courbure mesurable")
    report = {"samples": len(v)}
    for name, x, y in (
        ("command_rack", cmd, rack[:, 0]),
        ("rack_yaw", rack, angle),
        ("command_yaw", cmd, angle),
    ):
        i, similarity = best(x, y)
        report[name] = dict(ms=round(delays[i] * 1e3), similarity=similarity)
    x = rack[:, best(rack, angle)[0]]

    def fit(mask):
        z = x[mask]
        if len(z) < 3 or not z @ z:
            return None
        a = angle[mask]
        gain = float(z @ a / (z @ z))
        return dict(
            n=len(z),
            equivalent=round(gain, 3),
            p90_error=round(float(np.percentile(abs(a - gain * z), 90)), 3),
        )

    def groups(var, cuts):
        return [fit((var >= lo) & (var < hi)) for lo, hi in zip(cuts, cuts[1:])]

    report["by_rack"] = groups(abs(x), [0.02, 0.08, 0.2, 0.4, 0.6, 0.8, 0.95, 1.05])
    report["by_speed"] = groups(
        np.where(abs(x) > 0.02, v, -1.0), [1.0, 3.0, 5.0, 8.0, 12.0, 16.0, 22.0, 40.0]
    )
    report["sides"] = [fit(x < -0.02), fit(x > 0.02)]
    return report


def audit(folder, geometry=None):
    return identify(
        [
            q
            for block, base, lock in segments(folder, geometry)
            if (q := pairs(block, base, lock)) is not None
        ]
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folders", nargs="+", type=Path)
    cli.add_argument(
        "--geometry",
        nargs=2,
        type=float,
        metavar=("WHEELBASE_M", "LOCK_DEG"),
        help="Only when missing in older recordings of the same vehicle",
    )
    args = cli.parse_args()
    for folder in args.folders:
        print(json.dumps(dict(id=folder.name, **audit(folder, args.geometry)), allow_nan=False))
