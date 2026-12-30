"""Identify a virtual G29 from completed bench CSVs. No hardware I/O.

Use only for offline controller stress tests. Coefficients describe aggregate
inertia and friction while moving. This is not a measurement of hand torque.
"""

import json
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from math import copysign
from pathlib import Path

import numpy as np

TTL = 0.010


@dataclass(frozen=True)
class Motor:
    drive: float
    friction: float
    drag: float
    spring: float
    bias: float
    delay: float

    def advance(self, position, velocity, level, dt):
        """Integrate a damped axle with dry friction and no velocity reversal
        unless the applied torque overcomes friction in the other direction.
        Level is in hundredths of one percent, like g29_position_step.
        """
        force = self.drive * level * 0.01 - self.spring * position + self.bias
        momentum = velocity + dt * (force - self.drag * velocity)
        end = copysign(max(0.0, abs(momentum) - dt * self.friction), momentum)
        return position + 0.5 * (velocity + end) * dt, end


def load_bench(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if (
        data.shape[1] != 7
        or len(data) < 2
        or not np.isfinite(data).all()
        or np.any(np.diff(data[:, 0]) <= 0)
    ):
        raise ValueError(f"Tracé non exploitable {path}")
    t, x, _, _, _, level, count = data.T
    fired = np.diff(count, prepend=count[0]) > 0
    return t, x, np.where(fired, level, 0.0)


def effective(t, level):
    """Apply the independent finite attack of the driver, including restart."""
    idx = np.nonzero(level)[0]
    if not len(idx):
        raise ValueError("Aucune commande mesurée")
    stamp = t[idx]
    actual = np.zeros(len(idx))
    last, prior = -np.inf, 0.0
    for j, (s, demand) in enumerate(zip(stamp, level[idx])):
        if s - last >= TTL:
            prior = 0.0
        if prior * demand < 0:
            prior = 0.0
        else:
            prior = copysign(min(abs(prior) + 2.2, abs(demand)), demand)
        last, actual[j] = s, prior
    until = np.minimum(stamp + TTL, np.r_[stamp[1:], t[-1]])
    return stamp, until, actual


def average_torque(data):
    t, _, level = data
    stamp, until, actual = effective(t, level)
    area = np.r_[0.0, np.cumsum(actual * (until - stamp))]

    def integral(s):
        j = np.searchsorted(stamp, s, side="right") - 1
        return np.where(j < 0, 0.0, area[j] + actual[j] * (np.minimum(s, until[j]) - stamp[j]))

    return integral


def moving(data, *, delay, step=0.024, window=0.075, half=0.015):
    """Integral acceleration balance over moving, non-reversing windows."""
    t, x, _ = data
    # Compare identical encoder windows for each candidate delay.
    begin = np.arange(t[0] + max(0.04, delay) + half, t[-1] - window - half, step)
    end = begin + window

    def pos(s):
        return np.interp(s, t, x)

    def rate(s):
        return (pos(s + half) - pos(s - half)) / (2 * half)

    enter, leave = rate(begin), rate(end)
    velocity = (pos(end) - pos(begin)) / window
    good = (abs(velocity) > 25) & (enter * leave > 0) & (abs(enter) > 5) & (abs(leave) > 5)
    integral = average_torque(data)
    effort = (integral(end - delay) - integral(begin - delay)) / window
    centre = (pos(end) + pos(begin)) * 0.5
    return np.stack(
        (
            effort,
            -np.sign(velocity),
            -velocity,
            -centre,
            np.ones_like(velocity),
            (leave - enter) / window,
        ),
        axis=1,
    )[good]


def estimate(rows, delay):
    from scipy.optimize import least_squares

    if len(rows) < 100 or np.linalg.matrix_rank(rows[:, :-1]) < 5:
        raise ValueError("Mesures trop peu variées pour identifier le moteur")
    a, b = rows[:, :-1], rows[:, -1]
    result = least_squares(
        lambda p: a @ p - b,
        [50.0, 500.0, 3.0, 1.0, 0.0],
        bounds=([0.0, 0.0, 0.0, 0.0, -np.inf], np.inf),
        loss="soft_l1",
        f_scale=180.0,
    )
    if not result.success:
        raise ValueError(result.message)
    return Motor(*map(float, result.x), float(delay))


def fit(data):
    """Select delay using only the supplied training strokes."""
    best = None
    for delay in np.arange(0.0, 0.031, 0.002):
        rows = np.concatenate([moving(log, delay=delay) for log in data])
        motor = estimate(rows, delay)
        coeffs = np.array(list(asdict(motor).values())[:-1])
        residual = abs(rows[:, :-1] @ coeffs - rows[:, -1])
        score = np.mean(np.minimum(residual, np.percentile(residual, 95)))
        if best is None or score < best[0]:
            best = score, motor
    return best[1]


def validate(data, motor, duration=0.100):
    """Prediction from a measured moving state under held-out commands."""
    t, x, _ = data
    stamp, until, actual = effective(data[0], data[2])
    sample = np.arange(t[0] + 0.06, t[-1] - duration, duration)
    # Use only positions available at the start to initialize both predictors.
    speed = (np.interp(sample, t, x) - np.interp(sample - 0.02, t, x)) / 0.02
    keep = abs(speed) > 25.0
    if not keep.any():
        return dict(n=0)
    sample, speed = sample[keep], speed[keep]

    def command(s):
        idx = np.searchsorted(stamp, s, side="right") - 1
        return np.where((idx >= 0) & (s < until[idx]), actual[idx], 0.0)

    position = np.interp(sample, t, x)
    result = np.interp(sample + duration, t, x)
    rows = dict(n=len(sample))
    for name in ("inertia", "previous"):
        pos, v = position.copy(), speed.copy()
        steps = max(1, round(duration / 0.002))
        dt = duration / steps
        for offset in (np.arange(steps) + 0.5) * dt:
            if name == "inertia":
                u = command(sample + offset - motor.delay)
                force = u * motor.drive - motor.spring * pos + motor.bias
                momentum = v + dt * (force - motor.drag * v)
                end = np.sign(momentum) * np.maximum(0.0, abs(momentum) - dt * motor.friction)
                pos += 0.5 * (v + end) * dt
                v = end
            else:
                u = command(sample + offset)
                v += dt / 0.031 * (np.sign(u) * np.maximum(abs(u) - 15.4, 0.0) * 16.0 - v)
                pos += dt * v
        rows[name] = np.percentile(abs(pos - result), [50, 95]).round(3).tolist()
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bench", nargs="+", type=Path)
    parser.add_argument("--check", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    if {p.resolve() for p in args.check} & {p.resolve() for p in args.bench}:
        parser.error("Réserver des mesures distinctes à la validation")
    motor = fit([load_bench(path) for path in args.bench])
    print(json.dumps(asdict(motor)))
    for path in args.check:
        data = load_bench(path)
        for seconds in (0.055, 0.100, 0.200):
            print(path.name, seconds, json.dumps(validate(data, motor, seconds)))
