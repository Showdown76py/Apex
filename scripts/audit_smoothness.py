"""Audit moving control inputs from a completed Replay. No device access.

Sampling at 20 Hz compares runs independent of the control and USB rates.
Time spent at rest is not rewarded as smoother driving. Use matched approaches
and check speed, trajectory and stopping behaviour alongside these measures.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from apex.replays import rows


def segments(folder, start=0.0, end=float("inf")):
    samples, t0, lock = [], None, 510.0
    virtual = False
    for r in rows(folder):
        if r["event"] == "config":
            virtual = bool(r["config"].get("virtual_rim"))
        if r["event"] in ("trial", "initial"):
            lock = r.get("steering_lock", lock)
        if r["event"] != "tick":
            continue
        s, c, w = r["sensor"], r.get("cmd"), r.get("wheel") or {}
        if t0 is None:
            t0 = s["t"]
        t = s["t"] - t0
        if not start <= t <= end:
            continue
        speed = float(np.dot(s["forward"], s["vel"]))
        use = (
            r["mode"] == "Autonome"
            and c
            and speed > 0.3
            and not w.get("manual_steer")
            and c.get("intervention") != "Accélérateur G29"
        )
        if samples and (not use or not 0 < t - samples[-1][0] <= 0.1):
            if len(samples) > 2:
                yield np.asarray(samples, dtype=float)
            samples = []
        if use:
            rim = (
                w.get("steering_deg")
                if w.get("armed") and (virtual or w.get("connected"))
                else np.nan
            )
            samples.append(
                (
                    t,
                    c["steering"] * lock,
                    s["steering_deg"],
                    rim,
                    100.0 * c["throttle"],
                    100.0 * s["throttle"],
                    100.0 * s["brake"],
                    speed,
                    w.get("sample_time", np.nan),
                )
            )
    if len(samples) > 2:
        yield np.asarray(samples, dtype=float)


def windows(time, values, step=0.05):
    """Absolute slope over 50 ms, its change, and reversal distance.

    When two consecutive 100 ms moves have opposite signs the shorter
    movement was undone. Monotonic travel, even fast, counts as zero.
    """
    t = np.arange(time[0], time[-1], step)
    if len(t) < 5:
        return np.empty((0, 5))
    x = np.interp(t, time, values)
    velocity = np.diff(x) / step
    prev, nxt = x[2:-2] - x[:-4], x[4:] - x[2:-2]
    undone = np.where(prev * nxt < 0.0, np.minimum(abs(prev), abs(nxt)), 0.0)
    return np.column_stack(
        (t[2:-2], x[2:-2], abs(velocity[1:-2]), abs(np.diff(velocity)[1:-1]) / step, undone)
    )


def stats(series, index):
    parts = []
    for s in series:
        if index != 3:
            parts.append(windows(s[:, 0], s[:, index]))
            continue
        # The host clock determines the motor response. Dividing a USB
        # interval by simulation time produces false speed spikes on hitches.
        u = s[np.isfinite(s[:, 3]) & np.isfinite(s[:, 8])]
        if len(u) < 2:
            continue
        u = u[np.r_[True, np.diff(u[:, 8]) != 0.0]]
        dt = np.diff(u[:, 8])
        for r in np.split(u, np.flatnonzero((dt <= 0.0) | (dt > 0.1)) + 1):
            values = windows(r[:, 8] - r[0, 8], r[:, 3])
            values[:, 0] = np.interp(values[:, 0], r[:, 8] - r[0, 8], r[:, 0])
            parts.append(values)
    if not parts or not any(a.size for a in parts):
        return None
    t, position, rate, change, back = np.vstack(parts).T
    return {
        k: round(float(v), 3)
        for k, v in dict(
            seconds=0.05 * len(t),
            mean_abs=np.mean(abs(position)),
            tv_s=rate.mean(),
            rate_p95=np.percentile(rate, 95),
            rate_max=max(rate),
            change_rms=np.sqrt(np.mean(change**2)),
            undo_mean=back.mean(),
            undo_max=back.max(),
            undo_time=t[np.argmax(back)],
        ).items()
    }


def audit(folder, start=0.0, end=float("inf")):
    drives = list(segments(folder, start, end))
    keys = ("steer_cmd", "steer_game", "rim", "gas_cmd", "gas_game", "brake_game", "speed")
    return {name: stats(drives, j + 1) for j, name in enumerate(keys)}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=float("inf"))
    args = p.parse_args()
    for folder in args.folders:
        print(
            json.dumps(dict(id=folder.name, **audit(folder, args.start, args.end)), allow_nan=False)
        )
