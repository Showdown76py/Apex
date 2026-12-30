"""Cross-validate brake disturbance observers against driven ETK telemetry.

Compare the bias estimated at each tick with the next 75 ms of measured
velocity change after accounting for the actual pedal. No control imports.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from apex.replays import rows


def trace(folder):
    samples = []
    gain = None
    for r in rows(folder):
        if r["event"] == "config":
            gain = r["config"].get("tracker", {}).get("brake_gain")
        if r["event"] != "tick":
            continue
        s = r["sensor"]
        cmd = r.get("cmd") or {}
        v = float(np.dot(s["forward"], s["vel"]))
        samples.append(
            [
                s["t"],
                v,
                s["brake"],
                s["throttle"],
                r.get("brake_bias_m_s2") or 0.0,
                float(
                    r["mode"] == "Autonome"
                    and cmd.get("target", v) < v
                    and not cmd.get("throttle")
                    and v > 0.0
                ),
            ]
        )
    data = np.array(samples)
    if not gain or len(samples) < 3 or not (np.diff(data[:, 0]) >= 0.0).all():
        raise ValueError(f"Télémétrie non exploitable {folder}")
    return data, gain


def estimate(data, gain, taus, window=0.075, *, cascade=False):
    """Causal estimate at t versus future bias over [t,t+window]."""
    taus = np.asarray(taus, dtype=float)
    if (
        taus.ndim != 1
        or not taus.size
        or not np.all(np.isfinite(taus))
        or np.any(taus <= 0.0)
        or not 0.0 < window < np.inf
    ):
        raise ValueError("Échelle temporelle invalide")
    t, v, pedal, throttle, baseline, active = data.T
    dt = np.diff(t, prepend=t[0])
    acceleration = np.diff(v, prepend=v[0]) / np.maximum(1.0e-6, dt)
    observed = acceleration + gain * pedal
    ok = (active > 0) & (throttle < 0.001) & (dt > 0.0) & (dt <= 0.10)
    ratio = dt[:, None] / taus[None, :]
    decay = np.exp(-ratio)
    continuous = ok & np.roll(ok, 1)
    continuous[0] = False
    history = np.zeros_like(decay)
    for i in np.flatnonzero(continuous):
        history[i] = decay[i] * history[i - 1] + (1.0 - decay[i]) * observed[i]
    if cascade:
        # Exact response of the two stages to a constant disturbance over dt.
        mid = history
        history = np.zeros_like(mid)
        coupling = decay * ratio
        for i in np.flatnonzero(continuous):
            history[i] = (
                decay[i] * history[i - 1]
                + (1.0 - decay[i]) * observed[i]
                + coupling[i] * (mid[i - 1] - observed[i])
            )
    # Restrict scoring to active runs with a continuous past and future.
    x = np.linspace(0.0, window, 7)[:, None] + t
    bias = (np.interp(t + window, t, v) - v) / window
    bias += gain * np.mean(np.interp(x, t, pedal), axis=0)
    since = np.maximum.accumulate(np.where(continuous, -np.inf, t))
    keep = np.min(np.interp(x, t, continuous.astype(float)), axis=0) > 0.99
    keep &= (
        (t >= since + window)
        & (t + window < t[-1])
        & (np.min(np.interp(x, t, pedal), axis=0) > 0.001)
    )
    pred = np.column_stack((baseline, history))
    return dict(
        speed=v[keep],
        bias=bias[keep],
        prediction=pred[keep],
        delta=np.diff(pred, axis=0, prepend=pred[:1])[keep],
    )


def scores(data, low, high):
    speed = np.concatenate([d["speed"] for d in data])
    keep = (speed >= low) & (speed < high)
    if not np.any(keep):
        return 0, []
    pred = np.vstack([d["prediction"] for d in data])[keep]
    measured = np.concatenate([d["bias"] for d in data])[keep]
    delta = np.vstack([d["delta"] for d in data])[keep]
    err = abs(pred - measured[:, None])
    return len(err), np.column_stack(
        (
            np.mean(err, axis=0),
            np.percentile(err, 95, axis=0),
            np.percentile(abs(delta), 95, axis=0),
        )
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="+")
    p.add_argument(
        "--tau", type=float, nargs="+", default=[0.30, 0.15, 0.10, 0.075, 0.05, 0.035, 0.02]
    )
    p.add_argument("--cascade", action="store_true")
    args = p.parse_args()
    data = [estimate(*trace(folder), args.tau, cascade=args.cascade) for folder in args.folder]
    for lo, hi in ((0.35, 2.5), (2.5, 50.0), (0.35, 50.0)):
        n, vals = scores(data, lo, hi)
        print(f"{lo:g} to {hi:g} m/s | {n} | mean, p95 absolute error, p95 tick delta")
        for t, v in zip(["recorded", *args.tau], vals):
            print(t, *v.round(3))
