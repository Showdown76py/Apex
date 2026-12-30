"""Offline only. Run with python -m scripts.replay_wheel [drive.jsonl]."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

from apex.wheel import Wheel
from scripts._audit_log import drive_events

LOG = Path("drive.jsonl")
POLL = 0.004


class VirtualWheel:
    """First-order test plant. No DirectInput, OS key reads or physical effects."""

    def __init__(self):
        self.sample = SimpleNamespace(steering=0.0, throttle=0.0, brake=0.0, buttons=0)
        self.armed = False
        self.lost = False
        self.pulses = []
        self.closed = False

    def open(self):
        return True

    def read(self):
        if self.lost:
            raise OSError("débranché")
        return self.sample

    def arm(self):
        assert not self.armed
        self.armed = True

    def disarm(self):
        self.armed = False

    def pulse(self, value, limit):
        assert self.armed
        assert 0 < limit <= 0.06
        assert abs(value) <= 1
        self.pulses.append(value)
        self.sample.steering += 0.11 * (value - self.sample.steering)

    def close(self):
        self.disarm()
        self.closed = True


def load_drive(path):
    """Keep the first uninterrupted interval with actual model control."""
    samples = []
    for row in drive_events(path):
        if row["event"] != "tick":
            continue
        if row["mode"] != "Autonome":
            if samples:
                break
            continue
        t, angle = float(row["wall"]), float(row["sensor"]["steering_deg"])
        if not math.isfinite(t) or not math.isfinite(angle) or (samples and t <= samples[-1][0]):
            raise ValueError("Horodatage ou angle invalide")
        samples.append((t, angle))
    if len(samples) < 2:
        raise ValueError("Séquence autonome insuffisante")
    return [(t - samples[0][0], angle) for t, angle in samples]


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        k: round(v, 4)
        for k, v in (
            ("mean", mean(values)),
            ("median", median(values)),
            ("p95", ordered[math.ceil(0.95 * len(values)) - 1]),
            ("max", ordered[-1]),
        )
    }


def replay(samples, *, prearm=True, suspend=False, brake_at=None):
    """Replay with a fixed 4 ms input clock. One button press, no automatic retries."""
    dev, reasons = VirtualWheel(), []
    now = -1.6 if prearm else 0.0
    wheel = Wheel(
        {"allow_ffb": True}, reasons.append, backend=dev, emergency=lambda: False, clock=lambda: now
    )
    wheel._connected = dev.open()
    wheel._poll(now - POLL)
    dev.sample.buttons = 1 << 7
    if prearm:
        # A purely synthetic neutral lead-in isolates tracking from arm availability.
        for i in range(-400, 0):
            now = i * POLL
            if i % 5 == 0:
                wheel.heartbeat(0.0)
            wheel._poll()
        assert dev.armed
        dev.sample.buttons = 0
    times, angles = zip(*samples)
    error, servo = [], []
    cursor, pauses = 0, 0
    total = math.ceil(times[-1] / POLL - 1e-8) + 1
    armed_at = stopped_at = None
    for i in range(total):
        poll = i * POLL
        if poll >= 1.6:
            dev.sample.buttons = 0
        while cursor < len(samples) and times[cursor] <= poll + 1e-10:
            now = times[cursor]
            wheel.resume()
            wheel.heartbeat(angles[cursor])
            cursor += 1
            # Counterfactual upper bound. The recorded log cannot distinguish
            # camera stalls from inference waits. Assume each gap was announced.
            if suspend and cursor < len(samples) and times[cursor] - now > wheel._timeout:
                wheel.suspend()
                pauses += 1
        now = poll
        if brake_at is not None and poll >= brake_at:
            dev.sample.brake = 0.7
        wheel._poll()
        state = wheel.snapshot()
        if state.armed:
            if armed_at is None:
                armed_at = now
            error.append(abs(angles[cursor - 1] - state.steering_deg))
            servo.append(abs(state.target_deg - state.steering_deg))
        if reasons:
            stopped_at = round(now, 6)
            break
    dev.close()
    if brake_at is not None:
        assert reasons == ["Frein G29"] and not state.armed and armed_at is not None
        return (stopped_at - brake_at) * 1000
    return dict(
        armed_at_s=armed_at,
        active_percent=round(100 * len(error) / total, 2),
        takeover_at_s=stopped_at,
        reason=reasons[0] if reasons else None,
        pauses=pauses,
        tracking_deg=stats(error),
        servo_deg=stats(servo),
    )


def benchmark(samples):
    result = {}
    for hz in (None, 50, 20, 10):
        seq = samples if hz is None else [(i / hz, a) for i, (_, a) in enumerate(samples)]
        gaps = [b[0] - a[0] for a, b in zip(seq, seq[1:])]
        speeds = [abs(b[1] - a[1]) / dt for a, b, dt in zip(seq, seq[1:], gaps)]
        over = sum(dt > 0.14 for dt in gaps)
        run = dict(
            commands=len(seq),
            gaps_over_140ms=over,
            gap_percent=round(100 * over / len(gaps), 2),
            over_40_deg_s=sum(v > 40 for v in speeds),
            peak_deg_s=round(max(speeds), 2),
            from_rest=replay(seq, prearm=False),
            prearmed=replay(seq),
        )
        cutoff = run["prearmed"]["takeover_at_s"]
        if seq[-1][0] > 0.61 and (cutoff is None or cutoff > 0.61):
            run["brake_callback_ms"] = stats(
                [replay(seq, brake_at=0.6 + (i + 0.5) * POLL / 32) for i in range(32)]
            )
        if hz is None:
            run["announced_gaps"] = replay(seq, suspend=True)
        result["recorded" if hz is None else f"{hz}_hz"] = run
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log",
        nargs="?",
        type=Path,
        default=LOG,
        help="Recorded drive log (default: %(default)s in the current directory)",
    )
    args = parser.parse_args()
    if not args.log.is_file():
        parser.error(f"Cannot find {args.log}. Pass the path to a recorded drive.jsonl file.")
    print(json.dumps(benchmark(load_drive(args.log)), indent=2, ensure_ascii=False))
