"""Audit turns in saved drives using independent transverse map sections.

Recompute a route only at each recorded destination request. A mismatch or
a short section stays unscored. No inference, signal data or live simulator.
Positive lateral errors are on the left in the direction of travel.
"""

import json
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apex.navigation import Navigator, turn
from apex.replays import rows
from apex.types import BODY_HALF_WIDTH, Pose
from scripts.replay_steering import recorded_map


def legs(folder):
    """Split at destination changes and clock discontinuities."""
    t0 = goal = first = None
    wheelbase = None
    samples = []
    left = maneuver_cost = False
    for row in rows(folder):
        kind = row["event"]
        if kind == "config":
            left = bool(row["config"].get("model", {}).get("right_hand_drive", False))
            maneuver_cost = row["config"].get("maneuver_cost", False)
        if kind in ("trial", "initial"):
            wheelbase = row.get("wheelbase")
        if kind in ("destination", "interruption"):
            if samples:
                yield first, goal, wheelbase, left, maneuver_cost, np.array(samples)
            first = None
            samples = []
            goal = int(row["value"]) if kind == "destination" else None
        if kind != "tick":
            continue
        sensor = row["sensor"]
        t0 = sensor["t"] if t0 is None else t0
        if goal is None:
            continue
        if first is None:
            first = Pose.from_sensor(SimpleNamespace(**sensor))
        f = sensor["forward"]
        samples.append(
            [
                sensor["t"] - t0,
                *sensor["pos"],
                *f,
                np.dot(sensor["vel"], f),
                row["mode"] == "Autonome",
            ]
        )
    if samples:
        yield first, goal, wheelbase, left, maneuver_cost, np.array(samples)


def crossing(
    samples,
    section,
    side,
    station,
    wheelbase,
    left=False,
    *,
    after=-np.inf,
    altitude=None,
    brackets=None,
):
    """Interpolate the two axles passing one plane, independently.

    Restrict the search to this directed section and reject jumps and
    nearby overpasses. The road half width is a map estimate, not a curb.
    """
    goal = section.lane_offset(side, left)
    if goal is None or not 0.0 <= station <= section.length or len(samples) < 2:
        return None
    along, opposing = section.lanes
    width = 2.0 * section.radius / (along + opposing)
    axis = section.direction
    normal = np.array([-axis[1], axis[0]])
    base = section.start + axis * station
    t = samples[:, 0]
    f = samples[:, 4:6]
    data = {}
    last = after
    for axle, lever in (("front", wheelbase), ("rear", 0.0)):
        relative = samples[:, 1:3] + lever * f - base
        distance = relative @ axis
        indices = np.flatnonzero((distance[:-1] <= 0.0) & (distance[1:] > 0.0) & (t[1:] >= last))
        for i in indices:
            if not (0.0 < t[i + 1] - t[i] < 0.25) or f[i] @ axis <= 0.5:
                continue
            frac = -distance[i] / (distance[i + 1] - distance[i])
            stamp = t[i] + frac * (t[i + 1] - t[i])
            if stamp < last or (axle == "rear" and stamp - last > 10.0):
                continue
            if altitude is not None and abs(samples[i, 3] - altitude) > 4.0:
                continue
            lateral = (relative[i] + frac * (relative[i + 1] - relative[i])) @ normal
            if abs(lateral) > 2.0 * section.radius:
                continue
            if brackets is not None:
                brackets[axle] = int(i if axle == "front" or frac == 0.0 else i + 1)
            data[axle] = float(lateral - goal)
            data["auto"] = bool(data.get("auto", True) and samples[i, 8] and samples[i + 1, 8])
            data["at"] = float(stamp)
            data["yaw"] = float(turn(axis, f[i]))
            data["kmh"] = float(samples[i, 7] * 3.6)
            last = stamp
            break
        if axle not in data:
            return None
    errors = np.array([data["front"], data["rear"]])
    centre = (0.5 if left else -0.5) * opposing * width
    data["lane"] = float(width * 0.5 - BODY_HALF_WIDTH - max(abs(errors)))
    data["side"] = float(along * width * 0.5 - BODY_HALF_WIDTH - max(abs(errors + goal - centre)))
    data["width"] = float(width)
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in data.items()}


def footprint(samples, wheelbase, half=BODY_HALF_WIDTH):
    """Three cross-sections, including the two axles. No bumper overhang."""
    heading = samples[:, 4:6]
    norm = np.linalg.norm(heading, axis=1)
    if not np.all(np.isfinite(samples)) or np.any(norm <= 0.0) or wheelbase <= 0.0 or half <= 0.0:
        raise ValueError("Invalid vehicle pose or dimensions")
    normal = np.column_stack((-heading[:, 1], heading[:, 0])) / norm[:, None]
    centres = (
        samples[:, None, 1:3]
        + heading[:, None, :] * (wheelbase * np.linspace(0.0, 1.0, 3))[None, :, None]
    )
    return np.stack((centres + half * normal[:, None], centres - half * normal[:, None]), axis=2)


def corner_margins(points, junction, left=False):
    """Signed clearances of a vehicle footprint at a simple crossing.

    The inside of either road is usable inside the crossing. Where the
    opposite stream begins or ends, only the directed carriageway is.
    Keep each constraint separate so a wide exit and a cut across the
    inside corner never compensate for one another.
    """
    a, b, side = junction.incoming, junction.outgoing, junction.side
    if (
        any(e.lanes[0] <= 0 or e.lanes[1] < 0 or e.radius <= 0.0 for e in (a, b))
        or side not in (-1, 1)
        or not 35.0 < side * turn(a.direction, b.direction) < 145.0
        or np.linalg.norm(a.start + a.direction * a.length - b.start) > 1.0e-4
    ):
        return None
    d = points - b.start
    y, z = (d @ np.array([-e.direction[1], e.direction[0]]) for e in (a, b))
    # Do not extend measurements across a neighbouring junction or ramp.
    if np.any(d @ a.direction < -a.length) or np.any(d @ b.direction > b.length):
        return None

    def opposite(e, lateral, near):
        along, against = e.lanes
        if not (against and e.two_way):
            return None
        median = e.radius * (along - against) / (along + against)
        return np.maximum(near, median + (lateral if left else -lateral))

    return dict(
        road=np.maximum(a.radius - abs(y), b.radius - abs(z)),
        incoming=opposite(a, y, b.radius - side * z),
        outgoing=opposite(b, z, a.radius - side * y),
    )


def swept(samples, junction, base, left, entry, exit_):
    """Follow both sides between the entry and exit planes."""
    if not entry or not exit_ or not (entry["auto"] and exit_["auto"]):
        return None
    lo, hi = entry["at"], exit_["at"]
    ss = samples[(samples[:, 0] >= lo) & (samples[:, 0] <= hi)]
    if len(ss) < 2 or not np.isfinite(ss).all() or not ss[:, 8].all():
        return None
    dt = np.diff(ss[:, 0])
    step = np.linalg.norm(np.diff(ss[:, 1:4], axis=0), axis=1)
    speed = np.maximum(abs(ss[1:, 7]), abs(ss[:-1, 7]))
    if (
        np.any(dt <= 0.0)
        or np.any(dt >= 0.25)
        or np.any(step > speed * dt + base)
        or ss[0, 0] - lo >= 0.25
        or hi - ss[-1, 0] >= 0.25
    ):
        return None
    margins = corner_margins(footprint(ss, base), junction, left)
    if not margins:
        return None
    result = {}
    for name, value in margins.items():
        if value is None:
            continue
        i, j, k = np.unravel_index(value.argmin(), value.shape)
        result[name] = dict(
            margin=round(float(value[i, j, k]), 3),
            at=round(float(ss[i, 0]), 3),
            part=("rear", "middle", "front")[j],
            side=("left", "right")[k],
        )
    return result


def next_section(roads, route, i, e):
    """Continue only across sampling points of the same carriageway."""
    if i + 2 >= len(route):
        return None
    a, b, c = route[i : i + 3]
    if set(roads.links[b]) - {a} != {c}:
        return None
    nxt = roads.section(b, c)
    if (
        not nxt
        or nxt.two_way != e.two_way
        or nxt.lanes != e.lanes
        or abs(turn(e.direction, nxt.direction)) >= 35.0
    ):
        return None
    return nxt


def exit_section(roads, route, junction, station):
    """Locate a transverse probe at a travelled distance, never on a tangent extension."""
    e = junction.outgoing
    for i, (a, b) in enumerate(zip(route, route[1:])):
        if not e or e.length <= 0.0 or station < 0.0:
            break
        if station <= e.length:
            z = roads.points[a, 2] + station / e.length * (roads.points[b, 2] - roads.points[a, 2])
            return e, station, z
        station -= e.length
        e = next_section(roads, route, i, e)
    return None


def follow_through(roads, route, junction, base, left, samples, *, after=-np.inf, spacing=0.5):
    """Check both axles over the exit up to the next junction.

    Follow only unambiguous single receiving lanes. Keep partial coverage
    visible, never fill a missing section from a later lap. Measure each
    half metre independently from a transverse plane. A positive first
    exit measurement does not establish that the turn was completed.
    """
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("Espacement des sections invalide")
    checks = 0
    worst = None
    peak = 0.0
    distance = 0.0
    previous = None
    mask = samples[:, 0] >= after
    samples = samples[mask]
    # Mark discontinuities once. A missing plane must not be completed
    # using the next lap, a teleport or a later automatic engagement.
    dt = np.diff(samples[:, 0])
    step = np.linalg.norm(np.diff(samples[:, 1:4], axis=0), axis=1)
    speed = np.maximum(abs(samples[:-1, 7]), abs(samples[1:, 7]))
    gap = (
        (dt <= 0.0)
        | (dt >= 0.25)
        | (step > speed * dt + base)
        | (samples[:-1, 8] == 0)
        | (samples[1:, 8] == 0)
    )
    gaps = np.r_[0, np.cumsum(gap)]
    start = last_front = None
    finished = False
    for i, (a, b) in enumerate(zip(route, route[1:])):
        e = roads.section(a, b)
        if not e or e.lanes != (1, 1) or not e.two_way:
            break
        if previous is not None and abs(turn(previous, e.direction)) >= 35.0:
            break
        previous = e.direction
        decision = next_section(roads, route, i, e) is None
        limit = e.length - (roads.widths[b] if decision else 0.0)
        first = max(0.0, junction.incoming.radius + base - distance)
        for station in np.arange(first, limit, spacing):
            z = roads.points[a, 2] + station / e.length * (roads.points[b, 2] - roads.points[a, 2])
            brackets = {}
            point = crossing(
                samples, e, junction.side, station, base, left, altitude=z, brackets=brackets
            )
            if not point or not point["auto"]:
                break
            if start is None:
                start = last_front = brackets["front"]
            end = brackets["rear"]
            if (
                brackets["front"] < start
                or gaps[end] != gaps[start]
                or np.any(samples[last_front : end + 1, 4:6] @ e.direction <= 0.0)
            ):
                break
            last_front = brackets["front"]
            if worst is None or point["lane"] < worst["lane"]:
                worst = dict(point, distance=round(float(distance + station), 3))
            peak = max(peak, abs(point["yaw"]))
            checks += 1
        else:
            if decision:
                finished = True
                break
            distance += e.length
            continue
        break
    if not checks:
        return None
    return dict(complete=finished, sections=checks, peak_yaw=peak, worst=worst)


def audit(folder, *, follow=False):
    roads = recorded_map(folder)
    for first, goal, base, left, mode, samples in legs(folder):
        nav = Navigator(roads, left_traffic=left, maneuver_cost=mode)
        if base:
            nav.wheelbase = base
        nav.go(first, goal)
        after = -np.inf
        for node in nav.route:
            j = nav.junctions.get(node)
            if j is None:
                continue
            a, b = j.incoming, j.outgoing
            # One wheelbase clear of the intersection footprint. The two
            # probes lie on the incoming and outgoing straights, never on a
            # tangent extrapolated outside the actual map sections.
            sta = a.length - (b.radius + nav.wheelbase)
            stb = a.radius + nav.wheelbase
            n = nav.route.index(node)
            probe = exit_section(roads, nav.route[n:], j, stb)
            entry = crossing(samples, a, j.side, sta, nav.wheelbase, left, after=after)
            exit_ = None
            if probe is not None:
                section, station, z = probe
                exit_ = crossing(
                    samples,
                    section,
                    j.side,
                    station,
                    nav.wheelbase,
                    left,
                    altitude=z,
                    after=entry["at"] if entry else after,
                )
            result = dict(
                destination=int(goal),
                node=int(node),
                angle=round(float(turn(a.direction, b.direction)), 1),
                entry=entry,
                exit=exit_,
            )
            if follow:
                result["swept"] = swept(samples, j, nav.wheelbase, left, entry, exit_)
                result["follow"] = None
                if exit_ and exit_["auto"]:
                    result["follow"] = follow_through(
                        roads,
                        nav.route[n:],
                        j,
                        nav.wheelbase,
                        left,
                        samples,
                        after=entry["at"] if entry else after,
                    )
            if exit_:
                after = exit_["at"]
            yield result


def stats(records):
    out = [x["exit"] for x in records if x["exit"] and x["exit"]["auto"]]
    result = dict(planned=len(records), scored=len(out))
    if out:
        err = [max(abs(z["front"]), abs(z["rear"])) for z in out]
        result.update(
            median=round(float(np.median(err)), 3),
            worst=round(max(err), 3),
            outside_lane=sum(z["lane"] < 0.0 for z in out),
            outside_side=sum(z["side"] < 0.0 for z in out),
        )
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument(
        "--follow", action="store_true", help="Mesurer la voie de sortie jusqu’au carrefour suivant"
    )
    args = parser.parse_args()
    output = {}
    for folder in args.folders:
        records = list(audit(folder, follow=args.follow))
        print(folder.name, stats(records), flush=True)
        output[folder.name] = records
    if args.save:
        args.save.write_text(json.dumps(output, indent=2), encoding="utf-8")
