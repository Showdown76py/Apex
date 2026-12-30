"""Replay a recorded route against the current steering law without hardware.

Uses the original ego poses, predictions and destination changes. Does not
simulate the vehicle's response to the new commands. Wheel angles are in
degrees at the recorded vehicle's steering wheel.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apex.cockpit import lane_change_finished
from apex.control import Plan, Rejected, Tracker
from apex.guidance import RouteIntent
from apex.navigation import Navigator, RoadMap
from apex.types import Pose, Prediction
from scripts._audit_log import drive_events


def recorded_plan(row):
    """Reconstruct a plan in the vehicle frame at capture time."""
    origin = Pose(row["t"], np.asarray(row["origin"]), np.asarray(row["rotation"]), 0.0)
    prediction = Prediction(np.asarray(row["xyz"]), action=row["action"], details=row["details"])
    return Plan(origin, prediction)


def recorded_map(folder):
    with np.load(folder / "roads.npz") as graph:
        # Node IDs in the logs are the sorted integer indices, not JBeam names.
        nodes = {
            f"{i:09}": [point, radius, [], []]
            for i, (point, radius) in enumerate(zip(graph["points"], graph["widths"]))
        }
        counts = graph.get("lane_counts")
        for i, (a, b) in enumerate(graph["edges"]):
            nodes[f"{a:09}"][2].append(f"{b:09}")
            if counts is not None:
                nodes[f"{a:09}"][3].append(counts[i])
    return RoadMap(nodes)


def replay(folder, end, lock=None, *, tracker_overrides=None):
    """Use recorded actuator geometry by default. Older ETK sessions lack it."""
    roads = recorded_map(folder)
    override = lock
    lock = 510.0 if override is None else override
    if not np.isfinite(lock) or lock <= 0:
        raise ValueError("Invalid steering lock")
    last_map = -np.inf
    first = last = plan = destination = None
    changing = None
    for row in drive_events(folder / "drive.jsonl", complete_only=True):
        if row["event"] == "config":
            cfg = row["config"]
            tracker = Tracker(**(cfg["tracker"] | (tracker_overrides or {})))
            wheel = cfg.get("wheel", {})
            tracker.virtual_rack = bool(
                tracker.model_path
                and wheel.get("enabled") is False
                and not wheel.get("required")
                and not wheel.get("allow_ffb")
                and (cfg.get("web_drive") or cfg.get("virtual_demo"))
            )
            left = cfg["model"].get("right_hand_drive", False)
            nav = Navigator(
                roads,
                left_traffic=left,
                wheelbase=tracker.wheelbase,
                maneuver_cost=cfg.get("maneuver_cost", False),
                release_exits=cfg.get("release_exits", False)
                and cfg.get("beam", {}).get("traffic") == 0,
            )
            intent = RouteIntent(cfg)
            if cfg.get("steering_deg_s"):
                tracker.rate = cfg["steering_deg_s"] / lock
        elif row["event"] in ("initial", "trial"):
            if override is None and row.get("steering_lock") is not None:
                lock = float(row["steering_lock"])
                if not np.isfinite(lock) or lock <= 0:
                    raise ValueError("Invalid recorded steering lock")
            if row.get("wheelbase") is not None:
                base = float(row["wheelbase"])
                if not np.isfinite(base) or base <= 0:
                    raise ValueError("Invalid recorded wheelbase")
                nav.wheelbase = tracker.wheelbase = base
            if cfg.get("steering_deg_s"):
                tracker.rate = cfg["steering_deg_s"] / lock
        elif row["event"] == "interruption":
            changing = None
            last_map, last, plan = -np.inf, None, None
            intent = RouteIntent(cfg)
        elif row["event"] == "destination":
            # The dashboard also logs failed clicks. They leave the previous route intact.
            if row.get("answer") in (None, "Destination mise à jour"):
                destination = int(row["value"])
        elif row["event"] == "plan" and row["accepted"]:
            plan = recorded_plan(row)
            if plan.details.get("pulse") in (3, 4):
                changing = plan.t
        elif row["event"] == "tick":
            sensor = SimpleNamespace(**row["sensor"])
            pose = Pose.from_sensor(sensor)
            if changing is not None:
                probs = plan.details.get("desire_state", ())
                elapsed = pose.t - changing
                if row["mode"] != "Autonome" or lane_change_finished(elapsed, probs):
                    changing = None
            if first is None:
                first = pose.t
            t = pose.t - first
            if t > end:
                break
            if destination is not None:
                nav.go(pose, destination)
                destination = None
            if pose.t - last_map >= 0.10:
                nav.update(pose)
                last_map = pose.t
            if (
                plan is None
                or row["mode"] != "Autonome"
                or not row["cmd"]
                or row["wheel"]["manual_steer"]
            ):
                last = None
                continue
            intent.request(nav, pose, plan, left, tracker.wheelbase)
            if last is None:
                tracker.reset()
                tracker.match_steering(sensor.steering_deg / lock, pose.speed)
            dt = pose.t - last if last is not None else 0.02
            last = pose.t
            try:
                sections = nav.sections() if tracker.path_feedback else ()
                corridor = intent.corridor(nav, pose, tracker.wheelbase, left) if sections else None
                previous = nav.preceding_junction() if sections and intent.linked_turns else None
                cmd = tracker.update(
                    pose,
                    plan,
                    dt,
                    cfg["max_age"],
                    sections=sections,
                    road=nav.road_ahead() if tracker.route_fit_enabled else (),
                    junction=nav.junction() if sections else None,
                    corridor=corridor,
                    previous_junction=previous,
                    left_traffic=left,
                    changing_lane=changing is not None,
                    measured_rack=sensor.steering_deg / lock,
                )
            except Rejected:
                last = None
                continue
            mix = row.get("visual_mix") or {}

            def angle(key):
                k = mix.get(key)
                return (
                    None
                    if k is None
                    else float(
                        lock * np.arctan(tracker.wheelbase * k) / tracker.effective_lock(pose.speed)
                    )
                )

            yield dict(
                t=t,
                speed=pose.speed,
                recorded=lock * row["cmd"]["steering"],
                candidate=lock * cmd.steering,
                measured=sensor.steering_deg,
                direct=angle("action_k"),
                geometric=angle("path_k"),
                lane_adjusted=angle("lane_k"),
                lane_error_m=mix.get("lane_error"),
                recorded_weight=mix.get("path_weight"),
                candidate_weight=(tracker.visual_mix or {}).get("path_weight"),
                visual_weight=(tracker.visual_mix or {}).get("visual_weight"),
                next_turn_m=nav.turn_distance,
                desire=plan.details.get("desire"),
            )


def compare(rows, lo, hi):
    data = [r for r in rows if lo <= r["t"] < hi]
    if not data:
        raise ValueError("No autonomous samples in this interval")
    out = dict(seconds=[lo, hi], samples=len(data))
    for k in (
        "direct",
        "geometric",
        "lane_adjusted",
        "lane_error_m",
        "recorded",
        "candidate",
        "measured",
        "candidate_weight",
    ):
        values = [r[k] for r in data if r[k] is not None]
        if values:
            out[k] = dict(
                zip(
                    ("min", "median", "max"),
                    np.round(np.percentile(values, [0, 50, 100]), 3).tolist(),
                )
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("start", type=float)
    parser.add_argument("end", type=float)
    parser.add_argument(
        "--tracker-config",
        type=Path,
        help="Apply a different tracker calibration while retaining the recorded vehicle",
    )
    args = parser.parse_args()
    settings = None
    if args.tracker_config:
        settings = json.loads(args.tracker_config.read_text(encoding="utf-8"))["tracker"]
    print(
        json.dumps(
            compare(replay(args.run, args.end, tracker_overrides=settings), args.start, args.end),
            indent=2,
        )
    )
