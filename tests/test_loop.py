"""Deterministic controller checks on analytic paths. No model or BeamNG results."""

import json
from math import cos, radians, sin, tan
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from apex.control import Plan, Tracker
from apex.supervision import Supervisor
from apex.types import Pose, Prediction
from apex.ui import Dashboard


@pytest.mark.parametrize("radius", [0, -55, 55, 80])
def test_control_at_speed(radius):
    tracker = Tracker()
    x, y, yaw, v = 0.0, 0.45, 0.01, 7.0
    errors = []
    for i in range(500):
        p = Pose(i * 0.02, np.array([x, y, 0.0]), Rotation.from_euler("z", yaw).as_matrix(), v)
        if i % 25 == 0:
            s = (i * 0.02 + np.arange(1, 65) * 0.1) * 7
            xx = radius * np.sin(s / radius) if radius else s
            yy = radius * (1 - np.cos(s / radius)) if radius else s * 0
            xy = p.local(np.stack([xx, yy, s * 0], axis=1))
            # Gradually return from the initial offset, like a physically feasible rollout.
            xy[:, 1] -= xy[0, 1] * np.exp(-np.arange(64) / 5.0)
            plan = Plan(p, Prediction(xy))
        cmd = tracker.update(p, plan, 0.02, 1.5)
        assert not cmd.throttle * cmd.brake and abs(cmd.steering) <= 1.0
        x += 0.02 * v * cos(yaw)
        y += 0.02 * v * sin(yaw)
        yaw += 0.02 * v / tracker.wheelbase * tan(radians(34) * cmd.steering)
        v += 0.02 * (4 * cmd.throttle - 8 * cmd.brake - 0.16)
        errors.append(abs(np.hypot(x, y - radius) - abs(radius)) if radius else abs(y))
    assert np.max(errors[250:]) < 0.25
    assert abs(v - 7) < 0.3


def test_ui_and_input():
    sup = Supervisor({})
    ui = Dashboard(sup, 0)
    try:
        base = "http://" + ui.server.address
        page = urlopen(base).read().decode()
        session = page.split("'X-Session':'")[1].split("'")[0]

        def send(key, action):
            return urlopen(
                Request(
                    base + "/command",
                    json.dumps({"kind": action}).encode(),
                    headers={"X-Session": key},
                )
            ).read()

        with pytest.raises(HTTPError):
            send("nope", "engage")
        assert not sup.engage_requested.is_set()
        send(session, "engage")
        assert sup.engage_requested.is_set()
        send(session, "takeover")
        assert sup.revoked.is_set() and not sup.engage_requested.is_set()
        with pytest.raises(HTTPError):
            send(session, "arm")
    finally:
        ui.close()
