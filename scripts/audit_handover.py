"""Audit L3 and manual steering from an existing drive, without any device I/O."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from apex.replays import rows
from apex.supervision import Mode


def speed(event):
    obs = event["sensor"]
    return round(3.6 * float(np.dot(obs["vel"], obs["forward"])), 2)


def _handover(window, result, lock, start):
    first = window[0]
    t0 = first["sensor"]["t"]
    last = result if result is not None else window[-1]
    fresh = all(x["wheel"].get("sample_time") is not None for x in window)
    # A pulse count can still refer to the prior engagement before the
    # device is reacquired. An armed sample resets the counter.
    armed = [e["wheel"] for e in window if e["wheel"]["armed"]]
    entry = dict(
        at=round(t0 - start, 3),
        request_kmh=speed(first),
        duration_ms=round((last["sensor"]["t"] - t0) * 1000),
        pending_commands=sum(e.get("cmd") is not None for e in window),
        pending_brake=max(e["sensor"]["brake"] for e in window),
        pending_pulses=max((w.get("pulse_count", 0) for w in armed), default=0),
        pending_armed=bool(armed),
        timestamped=fresh,
        virtual=bool(first["wheel"].get("virtual")),
        result=last["mode"] if result else "Incomplet",
    )
    if result and result["mode"] == Mode.AUTO and result.get("cmd"):
        w = result["wheel"]
        entry.update(
            kmh=speed(result),
            at_engaged=round(result["sensor"]["t"] - start, 3),
            armed=w["armed"],
            synchronizing=w.get("synchronizing"),
            angle_step=round(
                result["cmd"]["steering"] * lock - result["sensor"]["steering_deg"], 2
            ),
            brake=round(result["cmd"]["brake"], 4),
        )
    elif result:
        entry.update(reason=result.get("status", ""))
    return entry


def _manual(window, start):
    # Median and span compare live axes on the same interval. They do
    # not infer human torque or prove either source is physically blocked.
    t = np.array([e["sensor"]["t"] for e in window])
    rim = np.array([e["wheel"]["steering_deg"] for e in window])
    game = np.array([e["sensor"]["steering_deg"] for e in window])
    return dict(
        at=round(t[0] - start, 3),
        duration=round(t[-1] - t[0], 3),
        kmh=[speed(window[0]), speed(window[-1])],
        rim_span=round(float(np.ptp(rim)), 2),
        game_span=round(float(np.ptp(game)), 2),
        median_gap=round(float(median(abs(game - rim))), 2),
        brake_max=max(e["sensor"]["brake"] for e in window),
        throttle_max=max(e["sensor"]["throttle"] for e in window),
    )


def summarize(events, lock=510.0):
    start = last = None
    windows = {"rolling": [], "manual": []}
    request, active = [], []

    def flush_manual():
        if len(active) > 1:
            windows["manual"].append(_manual(active, start))
        active.clear()

    def flush_rolling(result=None):
        if request:
            windows["rolling"].append(_handover(request, result, lock, start))
            request.clear()

    for e in events:
        kind = e["event"]
        if kind in ("trial", "initial") and e.get("steering_lock"):
            lock = e["steering_lock"]
        if kind == "interruption":
            flush_rolling()
            flush_manual()
        if kind != "tick":
            continue
        t = e["sensor"]["t"]
        if start is None:
            start = t
        if last is not None and not 0.0 < t - last <= 0.25:
            flush_rolling()
            flush_manual()
        last = t
        if e["mode"] == Mode.STANDBY and e.get("status", "").startswith("Activation en roulant"):
            request.append(e)
        else:
            flush_rolling(e)
        w = e["wheel"]
        if (
            e["mode"] in (Mode.MANUAL, Mode.TAKEOVER)
            and w["connected"]
            and not w["armed"]
            and not w.get("virtual")
            and not w.get("fault")
            and not e.get("cmd")
        ):
            active.append(e)
        else:
            flush_manual()
    flush_rolling()
    flush_manual()
    return windows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--lock", type=float, default=510.0)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(rows(args.folder), args.lock), indent=2, ensure_ascii=False, allow_nan=False
        )
    )
