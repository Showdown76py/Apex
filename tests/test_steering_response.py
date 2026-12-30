"""Calibrated yaw response of the simulated car, independent of any wheel driver."""

import math

import pytest

from apex.control import Tracker

CALIBRATION = [[0.0, 31.0], [10.0, 29.0], [30.0, 16.0]]


@pytest.mark.parametrize(
    "curve",
    [
        [],
        [1.0, 2.0],
        [[0.0, 31.0]],
        [[0.0, 31.0], [20.0, 0.0]],
        [[0.0, 31.0], [10.0, 91.0]],
        [[0.0, 31.0], [15.0, 20.0], [14.0, 23.0]],
        [[0.0, 31.0], [0.0, 16.0]],
        [[0.0, 31.0], [float("inf"), 21.0]],
        [[0.0, 31.0], [10.0, float("nan")]],
        [[1.0, 31.0], [25.0, 19.0]],
        [[0.0, 32.0], [30.0, 22.0]],
    ],
)
def test_invalid_calibration_rejected(curve):
    with pytest.raises(ValueError):
        Tracker(lock_deg=31.0, steering_response=curve)


@pytest.mark.parametrize(
    "v,equivalent", [(5.0, 30.0), (10.0, 29.0), (20.0, 22.5), (30.0, 16.0), (37.0, 16.0)]
)
@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_recover_yaw_in_both_directions(v, equivalent, side):
    tau = Tracker(
        lock_deg=31.0,
        wheelbase=2.68,
        steering_response=CALIBRATION,
        steering_rate=4.0,
        lane_feedback=True,
    )
    desired = side * 1.6
    for _ in range(60):
        out = tau.spring_control(v, (-desired, 0.0), 0.025, 50.0, None)
    assert out.steering == pytest.approx(
        math.atan(desired * 2.68 / v**2) / math.radians(equivalent)
    )
    seeded = Tracker(
        lock_deg=31.0,
        wheelbase=2.68,
        steering_response=CALIBRATION,
        steering_rate=4.0,
        lane_feedback=True,
    )
    seeded.match_steering(out.steering, v)
    assert seeded.curvature == pytest.approx(desired / v**2)
    assert seeded.spring_control(v, (-desired, 0.0), 0.025, 50.0, None).steering == pytest.approx(
        out.steering
    )


def test_calibration_leaves_actuator_rate_unchanged():
    tau = Tracker(
        lock_deg=31.0, steering_response=CALIBRATION, steering_rate=0.1, lateral_jerk_m_s3=100.0
    )
    assert tau.spring_control(20.0, (-2.0, 0.0), 0.02, 50.0, None).steering == pytest.approx(0.002)
    legacy = Tracker(lock_deg=34.0, lane_feedback=True)
    assert legacy.effective_lock(30.0) == math.radians(34.0)
    for _ in range(60):
        out = legacy.spring_control(30.0, (-2.0, 0.0), 0.025, 50.0, None)
    assert out.steering == pytest.approx(1.2 * math.atan(2.0 * 2.81 / 900.0) / math.radians(34.0))


@pytest.mark.parametrize("event", ["trial", "initial"])
def test_offline_analysis_uses_recorded_steering_and_wheelbase(tmp_path, event):
    import json

    import numpy as np

    from scripts.replay_steering import replay

    np.savez(
        tmp_path / "roads.npz",
        points=[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]],
        widths=[3.5, 3.5],
        edges=[[0, 1], [1, 0]],
        lane_counts=[[1, 1], [1, 1]],
    )
    cfg = dict(
        steering_deg_s=240.0,
        max_age=0.2,
        model={},
        tracker=dict(lock_deg=31.0, steering_response=CALIBRATION),
    )
    sensor = dict(
        t=2.0,
        forward=[1.0, 0.0, 0.0],
        up=[0.0, 0.0, 1.0],
        vel=[30.0, 0.0, 0.0],
        pos=[0.0, 0.0, 0.0],
        steering_deg=0.0,
    )
    xyz = [[float(i), 0.0, 0.0] for i in range(33)]
    k = 1.0 / 900.0
    records = [
        dict(event="config", config=cfg),
        dict(event=event, wheelbase=2.68, steering_lock=560.0),
        dict(event="destination", value=42, answer="Aucun itinéraire praticable"),
        dict(
            event="plan",
            t=2.0,
            accepted=True,
            origin=sensor["pos"],
            rotation=np.eye(3).tolist(),
            xyz=xyz,
            action=[-1.0, 0.0],
            details=dict(speed=[30.0] * 33, desire="none"),
        ),
        dict(
            event="tick",
            mode="Autonome",
            sensor=sensor,
            wheel=dict(manual_steer=False),
            cmd=dict(steering=0.025),
            visual_mix=dict(action_k=k),
        ),
    ]
    (tmp_path / "drive.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (row,) = list(replay(tmp_path, 1.0))
    assert row["recorded"] == pytest.approx(14.0)
    assert row["direct"] == pytest.approx(560.0 * math.atan(2.68 * k) / math.radians(16.0))
    assert row["candidate"] == pytest.approx(560.0 * math.atan(2.68 * 0.1 * k) / math.radians(16.0))
    # Explicit archive override still takes priority over a wheel range.
    (row,) = list(replay(tmp_path, 1.0, lock=400.0))
    assert row["recorded"] == pytest.approx(10.0)
