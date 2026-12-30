"""Offline comparison of the two longitudinal readouts in openpilot's modeld.

Use archived pixels and past desire pulses only. There is deliberately no
vehicle interface. The session profile selects which output is applied.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from apex.spring import Sample, Springbok, T, from_plan
from scripts.audit_policy70 import CpuRuntime
from scripts.audit_warm_start import arc


class PlanProbe:
    def __init__(self, parser):
        self.parser = parser

    def parse_outputs(self, tensors):
        data = self.parser.parse_outputs(tensors)
        self.accel = float(data["plan"][0][0, 6])
        return data


def comparison(folder, at, runtime, *, delays=None):
    cfg, frames, target, stamps, velocities = arc(folder, at)
    for delay in delays or [cfg["model"]["longitudinal_delay"]]:
        model = Springbok(
            runtime=runtime, **dict(cfg["model"], longitudinal_delay=delay, realtime=True)
        )
        model.parser = probe = PlanProbe(model.parser)
        for t, images, pulse in frames:
            pred = model.predict(Sample(t, images, 1, pulse))
            if t < target:
                continue
            speeds = pred.details["speed"]
            action_t = float(model.delays[0, 1])
            yield dict(
                t=round(t - stamps[0], 4),
                delay=float(delay),
                speed=float(np.interp(t, stamps, velocities)),
                direct=pred.details["direct_long_accel"],
                plan=from_plan(speeds, probe.accel, action_t),
                a0=probe.accel,
                v0=float(speeds[0]),
                v1=float(np.interp(1.0, T, speeds)),
                v3=float(np.interp(3.0, T, speeds)),
                forecast=pred.details["forecast_x"],
            )


def summary(rows):
    result = {}
    for key in ("direct", "plan", "v1", "v3", "forecast"):
        v = np.array([r[key] for r in rows])
        result[key] = [*np.percentile(v, [5, 50, 95]).round(3).tolist(), int(np.sum(v >= 0.1))]
    return result


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("seconds", type=float, nargs="+")
    args.add_argument("--delay", type=float, nargs="+")
    opt = args.parse_args()
    cpu = CpuRuntime()
    for at in opt.seconds:
        batch = list(comparison(opt.folder, at, cpu, delays=opt.delay))
        for d in sorted({r["delay"] for r in batch}):
            values = [r for r in batch if r["delay"] == d]
            print(
                json.dumps(dict(offset=at, delay=d, n=len(values), **summary(values))), flush=True
            )
