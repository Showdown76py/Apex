"""Cross-check predicted velocities, direct acceleration and actual pedal response.

Read-only. Signal annotations are joined afterwards for stratifying results.
All times are simulated exposure times. Nothing here issues driving commands.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from apex.replays import rows
from apex.spring import T


def collect(folder):
    samples, frames, forecast = [], [], []
    for r in rows(folder):
        if r["event"] == "tick":
            s = r["sensor"]
            sig = r.get("signal") or {}
            cmd = r.get("cmd") or {}
            lamp = sig.get("id", "")
            visible = sig.get("source") == "camera" and lamp.startswith("trafficLight ")
            label = {"stop": -1, "go": 1}.get(sig.get("action"), 0) if visible else 0
            samples.append(
                (
                    s["t"],
                    np.dot(s["forward"], s["vel"]),
                    s["throttle"],
                    s["brake"],
                    cmd.get("throttle", 0.0),
                    cmd.get("brake", 0.0),
                    s["forward"][2],
                    label,
                    int(lamp.split()[-1]) if visible else -1,
                    r["mode"] == "Autonome",
                    s["steering_deg"],
                )
            )
        if r["event"] != "plan" or not r["accepted"] or not r.get("details"):
            continue
        d = r["details"]
        if len(d.get("speed", ())) != len(T):
            continue
        frames.append(
            (
                r["t"],
                d.get("direct_long_accel", r["action"][1]),
                d.get("plan_long_accel", np.nan),
                r["age"],
                d["history"],
                d.get("lead_prob", [np.nan])[0],
                d.get("pulse", 0),
            )
        )
        forecast.append(d["speed"])
    if not samples or not forecast:
        raise ValueError(f"No usable plans in {folder}")
    tick = np.asarray(samples, dtype=float)
    plans = np.asarray(frames, dtype=float)
    if np.any(np.diff(tick[:, 0]) < 0.0):
        raise ValueError(f"Clock reset in {folder}")
    # Locate exposure, not inference completion. Do not mix future images.
    prior = np.searchsorted(tick[:, 0], plans[:, 0], side="right") - 1
    keep = (prior >= 0) & (plans[:, 0] <= tick[-1, 0])
    x = tick[prior[keep]]
    exposure = plans[keep]
    x[:, 1] = np.interp(exposure[:, 0], tick[:, 0], tick[:, 1])
    start = tick[0, 0]
    exposure[:, 0] -= start
    tick[:, 0] -= start
    speed = np.asarray(forecast, dtype=float)[keep]
    return np.column_stack((exposure, x[:, 1:], speed)), tick


def part(data):
    (
        t,
        direct,
        plan,
        age,
        history,
        lead,
        pulse,
        v,
        gas,
        brake,
        request_gas,
        request_brake,
        grade,
        label,
        lamp,
        auto,
        steer,
    ) = data[:, : -len(T)].T
    return (
        t,
        direct,
        plan,
        age,
        history,
        lead,
        pulse,
        v,
        gas,
        brake,
        request_gas,
        request_brake,
        grade,
        label,
        lamp,
        auto,
        steer,
        data[:, -len(T) :],
    )


def v_at(speed, seconds):
    i = np.clip(np.searchsorted(T, seconds), 1, len(T) - 1)
    w = np.clip((seconds - T[i - 1]) / (T[i] - T[i - 1]), 0.0, 1.0)
    return (1.0 - w) * speed[:, i - 1] + w * speed[:, i]


def summary(data):
    t, direct, plan, age, h, lead, pulse, v, g, b, u, w, grade, label, lamp, auto, steer, speed = (
        part(data)
    )
    valid = (auto > 0) & (h >= 36)
    moving = valid & (v >= 2.5)
    result = dict(valid=int(np.sum(valid)))
    if np.any(moving):
        diff = abs(v - speed[:, 0])
        result.update(
            ratio=round(float(np.median((speed[moving, 0] / v[moving]))), 3),
            errors=np.percentile(diff[moving], [50, 95]).round(3).tolist(),
        )
    for name, color in (("red", -1), ("green", 1)):
        mask = valid & (v >= -0.05) & (v < 0.3) & (label == color)
        if np.any(mask):
            result[name] = dict(
                n=int(mask.sum()),
                direct=int((direct[mask] >= 0.1).sum()),
                plan=int((plan[mask] >= 0.1).sum()),
            )
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="+")
    p.add_argument("--save", type=Path)
    opt = p.parse_args()
    outputs = {}
    for folder in opt.folder:
        data, tick = collect(folder)
        print(folder.name, summary(data))
        outputs[folder.name] = data
        outputs[folder.name + "-ticks"] = tick
    if opt.save:
        np.savez(opt.save, **outputs)
