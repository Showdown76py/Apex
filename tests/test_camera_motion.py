"""Round-trip camera/rear-axle odometry in the controller and replay."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from apex.control import Plan, lane_adjustment
from apex.guidance import TurnExit, inside_camera
from apex.navigation import Section
from apex.replays import timeline
from apex.spring import X
from apex.types import Pose, Prediction
from scripts.lane_audit import samples


def flat(heading=0.0):
    c, s = np.cos(heading), np.sin(heading)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def meta():
    return dict(
        speed=[10.0] * 33,
        camera_lever=1.85,
        probs=[0.95] * 4,
        lanes=np.broadcast_to(np.array([5.4, 1.8, -1.8, -5.4])[:, None], (4, 33)).copy(),
        edges=np.tile([[4.0], [-4.0]], (1, 33)),
    )


@pytest.mark.parametrize("heading", [0.0, -1.6, 2.1])
def test_odometry_in_old_camera_coordinates(heading):
    old = Pose(0.0, np.array([2.0, -3.0, 3.0]), flat(heading), 10.0)
    path = np.c_[np.arange(33.0), np.zeros((33, 2))]
    plan = Plan(old, Prediction(path, action=(0.2, 0.1), details=meta()))
    now = Pose(0.1, old.world(np.array([1.0, 0.15, 0.0])), flat(heading + 0.05), 10.0)
    plan.check(now, 0.2)
    shift, rotation = plan.camera_motion
    assert np.allclose(shift, [-0.85, 0.15])
    assert np.allclose(rotation, flat(0.05)[:2, :2])
    # A formerly centred image no longer represents the car heading.
    assert lane_adjustment(plan.details, 10.0, plan.camera_motion) < 0.0
    assert lane_adjustment(plan.details, 10.0) == 0.0


@pytest.mark.parametrize("side", [-1, 1])
def test_edge_accounting_handles_signed_station_change_and_bounds(side):
    cfg = meta()
    # Left edge y=3+.15x, or its mirror. The shifted point is at
    # (8 - .6*s, .5 + .8*s) in the image for positive shift s.
    cfg["edges"][0 if side > 0 else 1] = side * (3.0 + 0.15 * X)
    rot = flat(side * np.arcsin(0.6))[:2, :2]
    shift = np.array([0.0, -5.5 * side])
    p = SimpleNamespace(details=cfg, camera_motion=(shift, rot))
    point = np.array([10.0, 0.0])
    want = (3.0 + 0.15 * 8.0 - 0.5 - 0.95) / (0.8 + 0.15 * 0.6)
    assert inside_camera(p, point, side * 7.0, 0.95) == pytest.approx(side * want)
    assert inside_camera(p, point, side * 0.5, 0.95) == pytest.approx(side * 0.5)
    assert inside_camera(p, np.array([-3.0, 0.0]), side, 0.95) is None


@pytest.mark.parametrize("side", [1, -1])
def test_finish_turn_compensates_front_axle_reaching_lane_boundary_before_rear(side):
    road = Section(np.array([8.0, 0.0]), np.array([1.0, 0.0]), 50.0, 4.0, False, (2, 0))
    pose = Pose(0.1, np.array([0.0, 1.2 * side, 0.0]), np.eye(3), 7.0)
    c = TurnExit({1}, road, side).at(pose, 1, 10.0, False)
    plan = SimpleNamespace(details=meta())
    path = np.c_[np.arange(33.0), np.zeros((33, 2))]
    assert c.adjust(pose, plan, 0, path, 2.8, 0.01) is None
    path[:, 1] = -0.2 * side * (path[:, 0] - 10.0)
    out = c.adjust(pose, plan, 0, path, 2.8, 0.01)
    assert 0.0 < side * out["route_shift"] < 0.8


def test_audit_and_replay_recover_baseline_from_old_config(tmp_path):
    data = meta()
    del data["camera_lever"]
    data["lanes"] = (data["lanes"] + 0.15 * X).tolist()
    data["edges"] = data["edges"].tolist()
    events = [
        dict(event="config", config=dict(model=dict(camera_lever=1.85))),
        dict(event="initial", wheelbase=2.85),
        dict(
            event="tick",
            sensor=dict(
                t=0.0,
                pos=[0] * 3,
                forward=[1.0, 0.0, 0.0],
                vel=[10.0, 0.0, 0.0],
                steering_deg=0.0,
                throttle=0.2,
                brake=0.0,
                damage=0.0,
            ),
            mode="Autonome",
        ),
        dict(
            event="plan",
            t=0.1,
            accepted=True,
            details=data,
            age=0.1,
            xyz=None,
            origin=[0.0] * 3,
            rotation=flat().tolist(),
            error="",
            reasoning="",
            metrics={},
        ),
    ]
    (tmp_path / "drive.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in events), encoding="utf-8"
    )
    assert timeline(tmp_path)["plans"][0]["details"]["camera_lever"] == 1.85
    assert next(samples(tmp_path))[1] == pytest.approx(0.15)
