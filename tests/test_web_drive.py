"""An explicitly software-only, user-started cockpit."""

import json
import re
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.request import Request, urlopen

import pytest

from apex.__main__ import configure_web_drive, read_inputs
from apex.continuous import wait_for_driver
from apex.supervision import Supervisor
from apex.ui import Dashboard
from apex.wheel import NoDevice, Wheel


def web_config(**changes):
    cfg = json.loads((Path(__file__).parents[1] / "configs/italy.json").read_text())
    args = SimpleNamespace(
        web_drive=True,
        auto=False,
        demo=False,
        series=None,
        no_ui=False,
        follow_g29=False,
        wait_g29=False,
        smooth_g29=False,
        probe=False,
        realtime=True,
    )
    vars(args).update(changes)
    configure_web_drive(args, cfg, ArgumentParser())
    return args, cfg


@pytest.mark.parametrize(
    "flag",
    [
        "auto",
        "demo",
        "series",
        "no_ui",
        "follow_g29",
        "wait_g29",
        "smooth_g29",
        "probe",
        "realtime",
    ],
)
def test_web_drive_never_combines_automatic_or_hardware_control(flag):
    with pytest.raises(SystemExit):
        web_config(**{flag: flag != "realtime"})


def test_web_drive_does_not_change_physical_l3():
    _, cfg = web_config(web_drive=False)
    assert cfg["coupled_l3"] and cfg["wheel"]["required"]
    assert cfg["wheel"]["enabled"] and not cfg["web_drive"]


def test_web_start_waits_for_user_and_releases_without_opening_a_device(monkeypatch):
    args, cfg = web_config()
    sup = Supervisor(cfg)
    assert not (sup.coupled or sup.follow_g29 or sup.require_follow or sup.rolling_engage)
    monkeypatch.setattr("apex.wheel.DirectInput", Mock(side_effect=AssertionError))
    sensor = SimpleNamespace(
        t=2.0,
        pos=(0.0, 0.0, 0.0),
        forward=(1.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
        vel=(0.0, 0.0, 0.0),
        reset_id=0,
        steering_deg=0.0,
        brake=0.0,
        throttle=0.0,
    )
    beam = SimpleNamespace(read=lambda: sensor, release=Mock(), _raw_frame=lambda: None)
    init, record = Mock(), Mock()
    record.fps = record.gpu = []
    record.rates.return_value = {}
    dash = Dashboard(sup, 0, web_drive=True)
    try:
        base = "http://" + dash.server.address
        page = urlopen(base, timeout=3).read().decode()
        assert 'id="apexCar"' in page and "function drawRoadMap(" in page
        assert "__SCENE_JS__" not in page and "__CAR_SVG__" not in page
        token = re.search(r"'X-Session':'([^']+)'", page)[1]

        def post(kind):
            with urlopen(
                Request(
                    base + "/command",
                    data=json.dumps({"kind": kind}).encode(),
                    headers={"X-Session": token},
                ),
                timeout=3,
            ) as resp:
                assert resp.status == 200

        def process(ui, sup, beam, wheel, pose, record):
            if dash.latest:
                view = json.load(urlopen(base + "/state", timeout=3))
                assert view["web_drive"] and view["web_waiting"] and not view["owned"]
                assert not view["wheel"]["connected"] and not view["wheel"]["armed"]
                assert not view["manual_start"] and not view["coupled_l3"]
                assert not sup.engage_requested.is_set()
                post("engage")
            read_inputs(ui, sup, beam, wheel, pose, record)

        with Wheel(cfg["wheel"], backend=NoDevice(), emergency=lambda: False) as wheel:
            assert wait_for_driver(beam, wheel, sup, args, record, dash, init, process)
            assert not dash.web_waiting and sup.planning and sup.owned
            init.assert_called_once()
            assert not wheel.snapshot().connected and not wheel.snapshot().pulse_count
            post("takeover")
            sup.service(beam, wheel)
            assert not sup.owned and not sup.planning
            beam.release.assert_called_once()
            post("engage")
            sup.service(beam, wheel)
            assert sup.planning and sup.interventions == 1
            sup.arrived = True
            sup.nav.finish = Mock()
            post("exit")
            assert dash.done.is_set() and sup.revoked.is_set()
            sup.service(beam, wheel)
            assert not sup.owned and beam.release.call_count == 2
            assert sup.interventions == 1 and sup.arrived
            sup.nav.finish.assert_not_called()
    finally:
        dash.close()


def test_web_mode_waits_for_a_new_plan_under_braking_without_extending_validity():
    from time import perf_counter

    import numpy as np

    from apex.control import T
    from apex.planner import Result
    from apex.supervision import Mode
    from apex.types import Pose, Prediction

    _, cfg = web_config()
    sup = Supervisor(dict(cfg, realtime=True, max_age=0.205, timeout=0.5))
    sup.owned, sup.mode = True, Mode.STANDBY

    def pose(t):
        return Pose(t, np.array([10.0 * t, 0.0, 0.0]), np.eye(3), 10.0)

    def plan(t):
        pred = Prediction(
            np.column_stack((T * 10, T * 0, T * 0)),
            action=(0.0, 1.0),
            details={"speed": [10.0] * 33},
        )
        return Result(sup.epoch, pose(t), perf_counter(), pred, {})

    assert sup.accept(plan(0.0), pose(0.10))
    assert sup.tick(pose(0.10), 0.01).throttle > 0.0
    for t in (0.21, 0.28, 0.32):
        cmd = sup.tick(pose(t), 0.01)
        assert not cmd.throttle and cmd.brake and sup.plan is None
        assert sup.mode == Mode.STANDBY
    assert not sup.accept(plan(0.10), pose(0.33))
    assert sup.plan is None
    assert sup.accept(plan(0.27), pose(0.34))
    assert sup.mode == Mode.AUTO
    sup.tick(pose(0.50), 0.01)
    sup.tick(pose(0.71), 0.01)
    assert sup.mode == Mode.STOP and not sup.planning


def test_web_bridges_only_a_fresh_pending_image_without_a_brake_pulse():
    from time import perf_counter

    import numpy as np

    from apex.control import T
    from apex.planner import Result
    from apex.supervision import Mode
    from apex.types import Pose, Prediction

    _, cfg = web_config()
    sup = Supervisor(dict(cfg, realtime=True, max_age=0.205, timeout=0.5))
    sup.owned, sup.mode = True, Mode.STANDBY

    def pose(t):
        return Pose(t, np.array([10.0 * t, 0.0, 0.0]), np.eye(3), 10.0)

    def plan(t):
        pred = Prediction(
            np.column_stack((T * 10, T * 0, T * 0)),
            action=(0.0, 1.0),
            details={"speed": [10.0] * 33},
        )
        return Result(sup.epoch, pose(t), perf_counter(), pred, {})

    assert sup.accept(plan(0.0), pose(0.15))
    assert sup.tick(pose(0.15), 0.017).throttle > 0.0
    sup.pedal_request = 1.0
    for t in (0.21, 0.24, 0.26):
        cmd = sup.tick(pose(t), 0.017, pending_frame=(sup.epoch, 0.09))
        assert not cmd.throttle and not cmd.brake and sup.plan is None
        assert sup.mode == Mode.STANDBY and sup.tracker.pedal == 0.0
    assert sup.accept(plan(0.09), pose(0.265))
    sup.pedal_request = 0.0
    assert sup.tick(pose(0.265), 0.017).throttle > 0.0
    sup.tracker.pedal = -0.21
    cmd = sup.tick(pose(0.30), 0.017, pending_frame=(sup.epoch, 0.19))
    assert cmd.brake == 0.21 and not cmd.throttle
    assert sup.gap_count == 2


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "expired",
        "epoch",
        "future",
        "rejected",
        "after_gap",
        "hold",
        "hardware",
        "idle",
        "conflict",
        "reverse",
        "rolling",
    ],
)
def test_frame_wait_falls_back_to_braking_except_while_rolling_with_new_image(kind):
    _, cfg = web_config(web_drive=kind != "hardware")
    sup = Supervisor(dict(cfg, realtime=True, max_age=0.205))
    sup.gap_since = 0.25
    sup.failures = int(kind == "rejected")
    if kind == "conflict":
        sup.nav = SimpleNamespace(conflict="unknown", remaining=100.0)
    if kind == "hold":
        sup.advice = SimpleNamespace(waiting=True)
    pending = {
        "missing": None,
        "expired": (0, 0.01),
        "epoch": (1, 0.2),
        "future": (0, 0.45),
        "after_gap": (0, 0.28),
    }.get(kind, (0, 0.2))
    pose = SimpleNamespace(t=0.30, speed={"idle": 0.0, "reverse": -2.0}.get(kind, 8.0))
    sup.tracker.pedal = 0.21
    cmd = sup._wait_for_frame(pose, pending)
    assert not cmd.throttle
    assert (cmd.brake == 0.0) == (kind == "rolling")
    if kind == "idle":
        assert cmd.brake >= 0.35 and sup.tracker.pedal == 0.0


def test_render_pacing_reserves_time_for_vision_and_recovers_without_chatter():
    from apex.continuous import RenderPacing

    pacing = RenderPacing(75, 20)
    assert pacing.update([25.0] * 19 + [88.0]) is None
    assert pacing.update([75.0] * 12) == 40
    assert pacing.update([70.0] * 11) is None
    for _ in range(5):
        assert pacing.update([28.0] * 18, gpu_percent=73) is None
    assert pacing.rate == 40
    assert pacing.update([32.0] * 18) is None
    assert pacing.update([]) is None
    assert pacing.update([34.0] * 18) is None
    assert pacing.update([34.0] * 18) is None
    assert pacing.update([44.0] * 18) is None
    for _ in range(2):
        assert pacing.update([29.0] * 20) is None
    assert pacing.update([29.0] * 20) == 75
    assert pacing.update([29.0] * 20) is None
    assert RenderPacing(30, 20).update([91.0] * 10) is None


def test_render_stats_applies_limit_only_on_the_graphics_connection():
    from apex.continuous import RenderPacing, RenderStats

    done = Mock()
    done.is_set.side_effect = [False, False, True]
    monitor = object.__new__(RenderStats)
    monitor.done = done
    monitor.pacing = RenderPacing(75, 20)
    record = SimpleNamespace(inferences=[22.0], fps=[], gpu=[(8710, 95)], write=Mock())
    beam = Mock()

    def sample():
        record.inferences.extend([76.0] * 9)
        return 63.0

    beam.fps.side_effect = sample
    monitor._run(beam, record)
    assert record.fps == [63.0]
    beam.bng.settings.set_steps_per_second.assert_called_once_with(40)
    beam.vehicle.assert_not_called()
    record.write.assert_called_once_with(
        "render_rate", fps=40, sample_count=9, inference_p90_ms=76.0
    )


def test_road_frame_moves_camera_samples_into_the_displayed_plan():
    import numpy as np

    from apex.types import Pose
    from apex.ui import _road_frame

    captured = Pose(0, np.array([4.0, 5.0, 0.0]), np.eye(3), 5)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    now = Pose(1, np.array([5.0, 7.0, 0.0]), rotation, 5)
    plan = SimpleNamespace(origin=captured, details={"camera_lever": 1.85, "lanes": []})

    camera, forward, left = np.asarray(_road_frame(plan, now))
    sample = captured.world(np.array([1.85 + 9.0, 1.7, 0.0]))
    np.testing.assert_allclose(camera + forward * 9.0 + left * 1.7, now.local(sample)[:2])
    plan.details = {}
    assert _road_frame(plan, now) is None
    assert _road_frame(None, now) is None
