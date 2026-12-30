"""Replay car steering targets with the coupled state machine on a virtual motor.

No DirectInput client, hardware access or OS keyboard state. The plant is an
approximation, not a reconstruction of user input or a hardware test.
"""

import argparse
import json
from collections import deque
from math import copysign
from pathlib import Path
from statistics import median

import numpy as np

from apex.wheel import Wheel
from scripts._audit_log import drive_events
from scripts.replay_wheel import VirtualWheel


def intervals(folder, *, preview_lock=None, wall=False):
    start = None
    samples = []
    for row in drive_events(folder / "drive.jsonl", complete_only=True):
        if row["event"] != "tick":
            continue
        t = row["wall"] if wall else row["sensor"]["t"]
        if start is None:
            start = t
        if row["mode"] == "Autonome":
            sample = t - start, row["sensor"]["steering_deg"]
            if preview_lock is not None:
                cmd = row.get("cmd")
                sample += (cmd["steering"] * preview_lock if cmd else None,)
            samples.append(sample)
        elif samples:
            yield samples
            samples = []
    if samples:
        yield samples


def virtual(samples, *, gain=0.16, friction=1540.0, dt=0.005, lag=0.031, trace=None, motor=None):
    if not samples or not 0.001 <= dt < lag or min(gain, friction) < 0.0:
        raise ValueError("Invalid motor replay")
    start = samples[0][0]
    dev = VirtualWheel()
    errors, stops, packets = [], [], []
    now = -1.0
    cfg = dict(
        allow_ffb=True,
        position_pulses=True,
        sync_on_arm=True,
        driver_override=True,
        smooth_force=True,
        independent_follow=True,
        velocity_deg_s=240,
        velocity_servo=True,
        high_rate_drive=True,
        coupled_l3=True,
    )
    wheel = Wheel(cfg, stops.append, backend=dev, clock=lambda: now, emergency=lambda: False)
    wheel._connected = True

    def write(target, level):
        assert dev.armed and not dev.sample.buttons and abs(level) <= 3000.0
        assert abs(target - dev.sample.steering * 450.0) <= 8.0
        if motor is not None:
            # Mirror the finite attack in the low-level driver.
            previous = packets[-1][1] if packets and now - packets[-1][0] < 0.010 else 0.0
            assert previous * level >= 0.0
            level = copysign(min(abs(level), abs(previous) + 220), level)
        packets.append((now, level))
        return True

    dev.position_step = write
    speed = 0.0
    cursor = 0
    peak = 0.0
    delivered = -1
    goal = max(-410.0, min(410.0, samples[0][1]))
    dev.sample.steering = goal / 450.0
    wheel._poll()
    # Synthetic L3 press and release for the virtual device only.
    for i in range(1, int((samples[-1][0] - start + 1.0) / dt) + 1):
        now = -1.0 + dt * i
        dev.sample.buttons = (1 << 11) if -0.95 <= now < -0.80 else 0
        if motor is None:
            level = packets[-1][1] if packets and now - packets[-1][0] < 0.010 else 0.0
            desired = copysign(max(0.0, abs(level) - friction) * gain, level)
            speed += dt / lag * (desired - speed)
            dev.sample.steering += dt * speed / 450.0
        else:
            # Integrate the delayed finite effects, including passive runout.
            t = now - motor.delay - 0.5 * dt
            while delivered + 1 < len(packets) and packets[delivered + 1][0] <= t:
                delivered += 1
            level = (
                packets[delivered][1]
                if delivered >= 0 and t - packets[delivered][0] < 0.010
                else 0.0
            )
            angle, speed = motor.advance(dev.sample.steering * 450.0, speed, level, dt)
            dev.sample.steering = angle / 450.0
        if now < 0.0:
            wheel.heartbeat(goal, waiting=True)
        while cursor < len(samples) and samples[cursor][0] <= start + now:
            sample = samples[cursor]
            goal = sample[1]
            wheel.heartbeat(goal, command_deg=sample[2] if len(sample) > 2 else None)
            cursor += 1
        wheel._poll()
        state = wheel.snapshot()
        if trace is not None:
            trace.append(
                dict(
                    time=round(start + now, 4),
                    car=round(goal, 2),
                    request=round(wheel._car_velocity, 1),
                    target=round(state.target_deg, 2),
                    angle=round(state.steering_deg, 2),
                    speed=speed,
                    filtered=round(state.velocity_deg_s, 1),
                    demand=round(state.demand_deg_s, 1),
                    ramp=round(wheel._profile_rate, 1),
                    # A poll with no new write can still have torque.
                    # Use the force actually integrated, including lag and expiry.
                    torque=level * 0.01,
                    skips=state.skipped_speed_samples,
                )
            )
        peak = max(peak, abs(speed))
        if now >= 0.0:
            errors.append(abs(goal - state.steering_deg))
        if stops:
            break
    return dict(
        begin=round(start, 3),
        end=round(start + now, 3),
        goal=round(samples[-1][0], 3),
        armed=state.armed,
        peak=round(peak, 1),
        reason=stops[-1] if stops else "",
        p95=round(float(np.percentile(errors, 95)), 2) if errors else None,
        median=round(median(errors), 2) if errors else None,
        packets=len(packets),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="+", type=Path)
    parser.add_argument("--gain", default=[0.13, 0.16, 0.205], nargs="+", type=float)
    parser.add_argument(
        "--tail", type=int, default=0, help="Display last N simulated polls on interruption"
    )
    parser.add_argument(
        "--bench", nargs="+", type=Path, help="Fit inertia from completed G29 bench logs"
    )
    parser.add_argument(
        "--preview-lock",
        type=float,
        help="Recorded full steering angle in degrees for the command veto",
    )
    parser.add_argument(
        "--wall", action="store_true", help="Use recorded host time including scheduling gaps"
    )
    args = parser.parse_args()
    motor = None
    if args.bench:
        from scripts.identify_g29 import fit, load_bench

        motor = fit([load_bench(path) for path in args.bench])
    for folder in args.folder:
        for s in intervals(folder, preview_lock=args.preview_lock, wall=args.wall):
            for gain in [0.16] if motor else args.gain:
                trace = deque(maxlen=args.tail) if args.tail else None
                result = virtual(s, gain=gain, trace=trace, motor=motor)
                print(
                    folder.name,
                    "inertie" if motor else gain,
                    json.dumps(result, ensure_ascii=False),
                    flush=True,
                )
                if trace and result["reason"]:
                    print(*trace[0].keys())
                    for row in trace:
                        print(*row.values())
