"""Replay static navigation on logged poses. No image inference or simulator access.

Run with python -m scripts.nav_inspect70 RUN [--lanes-from RUN] [--at SECONDS ...].
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apex.navigation import Navigator, turn
from apex.types import Pose
from scripts.replay_steering import recorded_map


def load_map(folder, lanes_from=None):
    roads = recorded_map(folder)
    if lanes_from:
        other = recorded_map(lanes_from)
        if not (
            np.array_equal(roads.points, other.points)
            and np.array_equal(roads.widths, other.widths)
            and set(map(tuple, roads.edges)) == set(map(tuple, other.edges))
        ):
            raise ValueError("Géométrie ou liaisons différentes entre les deux cartes")
        return other
    return roads


def snapshot(t, pose, nav):
    sample = dict(t=round(t, 2), km_h=round(pose.speed * 3.6, 1), guidance=nav.direction)
    split = nav.fork(pose)
    if split:
        sample["fork"] = dict(
            m=round(split.distance, 1),
            side=int(split.side),
            chosen_deg=round(turn(split.incoming.direction, split.outgoing.direction), 1),
            alternative_deg=round(turn(split.incoming.direction, split.alternative.direction), 1),
        )
    lane = nav.approach_lane(pose)
    if lane:
        sample["approach"] = dict(**lane, m=round(nav.approach(pose).distance, 1))
    sections = nav.sections()
    if sections:
        edge = sections[0]
        center = edge.lane_offset(0)
        if center is not None and edge.lanes[0] == 1:
            axis = edge.direction
            left = np.array([-axis[1], axis[0]])
            sample["offset_m"] = round(float((pose.pos[:2] - edge.start) @ left - center), 2)
    return sample


def inspect(folder, lanes_from=None, at=()):
    nav = Navigator(load_map(folder, lanes_from))
    targets = sorted(at, reverse=True)
    result = dict(
        starts=[], recorded_jumps=[], recorded_pulses=[], reroutes=[], requests=[], samples=[]
    )
    first = dest = old = last_key = None
    last_map = -np.inf
    with (folder / "drive.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "destination":
                dest = int(row["value"])
            elif row["event"] == "plan" and first is not None:
                pulse = (row.get("details") or {}).get("pulse")
                if pulse:
                    result["recorded_pulses"].append([round(row["t"] - first, 2), int(pulse)])
            elif row["event"] == "tick":
                clock = row["sensor"]["t"]
                if first is None:
                    first = clock
                t = clock - first
                distance = row.get("remaining")
                if (
                    dest is None
                    and old is not None
                    and distance is not None
                    and abs(distance - old) > 20.0
                ):
                    result["recorded_jumps"].append([round(t, 2), round(distance - old, 1)])
                old = distance
                if dest is None and clock - last_map < 0.10:
                    continue
                pose = Pose.from_sensor(SimpleNamespace(**row["sensor"]))
                if dest is not None:
                    nav.go(pose, dest)
                    result["starts"].append(
                        [round(t, 2), distance and round(distance, 1), round(nav.remaining, 1)]
                    )
                    dest = None
                before = nav.reroutes
                nav.update(pose)
                last_map = clock
                if nav.reroutes != before:
                    result["reroutes"].append([round(t, 2), round(nav.remaining, 1)])
                desire = nav.desire(pose)
                key = nav.route_version, nav.turn_node, desire
                if desire and key != last_key:
                    result["requests"].append([round(t, 2), desire, round(nav.turn_distance, 1)])
                    last_key = key
                while targets and t >= targets[-1]:
                    result["samples"].append(snapshot(t, pose, nav))
                    targets.pop()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--lanes-from", type=Path)
    parser.add_argument("--at", nargs="*", type=float, default=[])
    args = parser.parse_args()
    print(json.dumps(inspect(args.run, args.lanes_from, args.at), ensure_ascii=False))
