from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from apex.control import Plan, Rejected, Tracker
from apex.navigation import Navigator
from apex.spring import Sample, Springbok, T, X, calibrated, decode, pack
from apex.supervision import Supervisor
from apex.types import Pose, Prediction


def images():
    a = np.broadcast_to(np.arange(420, dtype=np.uint8)[:, None, None], (420, 512, 3)).copy()
    return dict(narrow=a, wide=a.copy())


def test_calibrated_camera_contract():
    views = calibrated(images())
    assert views["narrow"][0, 0, 0] == 162
    assert views["wide"][0, 0, 0] == 58
    assert calibrated(views)["wide"] is views["wide"]
    views["narrow"][:2, :2, :] = np.arange(12).reshape(2, 2, 3) * 20
    yuv = pack(views)
    assert yuv.shape == (2, 6, 128, 256) and yuv.dtype == np.uint8
    raw = cv2.cvtColor(views["narrow"], cv2.COLOR_RGB2YUV_I420)
    assert np.array_equal(yuv[0, :4, 0, 0], raw[:2, :2].T.flatten())
    assert np.array_equal(yuv[0, 4], raw[256:320].reshape(128, 256))
    assert np.array_equal(yuv[0, 5], raw[320:].reshape(128, 256))


def test_units_and_direction():
    plan = np.zeros((1, 33, 15))
    plan[0, :, 0], plan[0, :, 1], plan[0, :, 3] = 5 * T, 0.1 * T, 5
    raw = dict(
        plan=plan,
        action=np.array([[0.4, 0.7, 1.0, 2.0]]),
        lane_lines=np.zeros((1, 4, 33, 2)),
        lane_lines_prob=np.arange(8)[None, :],
        road_edges=np.zeros((1, 2, 33, 2)),
        lead_prob=np.zeros((1, 3)),
        desire_state=np.zeros((1, 8)),
    )
    raw["lead"] = np.zeros((1, 3, 6, 4))
    raw["lead"][0, 0, 0] = [8.0, -1.0, 2.0, 3.0]
    raw["lead_stds"] = np.full((1, 3, 6, 4), 0.25)
    pred = decode(raw, 1, 1, 35, 1.85)
    assert pred.details["lead_xy"] == [8.0, -1.0]
    assert pred.details["lead_xy_std"] == [0.25, 0.25]
    assert pred.details["leads"][0] == dict(x=8, v=2, a=[3, 0, 0, 0, 0, 0])
    assert len(pred.details["leads"]) == 2
    assert pred.xyz[-1].tolist() == [50.0, -1.0, 0.0]
    assert pred.details["probs"] == [1, 3, 5, 7]
    assert T[16] == 2.5 and X[-1] == 192 and T[-1] == 10
    p = Pose(0.0, np.zeros(3), np.eye(3), 5.0)
    trajectory = Plan(p, pred)
    tracker = Tracker()
    cmd = tracker.update(p, trajectory, 0.05, 0.16)
    assert cmd.steering < 0 and cmd.throttle > 0 and not cmd.brake
    assert tracker.update(p, trajectory, 0.05, 0.16, gap=1.0).brake == 1
    with pytest.raises(Rejected):
        trajectory.check(Pose(0.2, p.pos, p.rotation, 5.0), 0.16)
    with pytest.raises(Rejected):
        Plan(p, Prediction(pred.xyz, action=(0.5, np.nan), details=pred.details))


@pytest.mark.usefixtures("openpilot_checkout")
def test_recurrence_and_desire_edges():
    from apex.spring_runtime import SpringRuntime

    widths = dict(
        lane_lines=528,
        lane_lines_prob=8,
        road_edges=264,
        meta=55,
        desire_pred=32,
        pose=12,
        wide_from_device_euler=6,
        road_transform=12,
        plan=990,
        lead=144,
        lead_prob=3,
        desire_state=8,
        action=4,
        hidden_state=16384,
        pad=2,
    )
    offsets = {}
    i = 0
    for name, n in widths.items():
        offsets[name] = slice(i, i + n)
        i += n
    assert i == 18452
    seen = []

    def run(feed):
        seen.append((feed["desire"].copy(), feed["state_feat_q"].flat[0]))
        assert np.allclose(feed["action_t"], [[0.175, 0.575]])
        assert np.array_equal(feed["traffic_convention"], [[1, 0]])
        out = {v: feed[k].copy() for k, v in SpringRuntime.state_pairs.items()}
        out["next_state_feat_q"].flat[0] += 1
        return dict(outputs=np.zeros((1, i), np.float32), **out)

    model = Springbok(
        runtime=SimpleNamespace(
            input_shapes=SpringRuntime.input_shapes,
            input_dtypes=SpringRuntime.input_dtypes,
            state_pairs=SpringRuntime.state_pairs,
            output_slices=offsets,
            run=run,
        )
    )
    frames = calibrated(images())
    for i_frame, d in enumerate([1, 1, 0, 1]):
        model.predict(Sample(i_frame * 0.05, frames, 1, d))
    model.predict(Sample(13.0, frames, 2, 2))
    assert [int(a.argmax()) for a, _ in seen] == [1, 0, 0, 1, 2]
    assert [int(b) for _, b in seen] == [0, 1, 2, 3, 0]
    for frame, node in enumerate([8, None, 8, 9], 1):
        model.predict(
            Sample(
                13.0 + 0.05 * frame,
                frames,
                2,
                int(node is not None),
                (1, node, 1) if node else None,
            )
        )
    assert [int(a.argmax()) for a, _ in seen[-4:]] == [1, 0, 0, 1]
    with pytest.raises(ValueError):
        model.predict(Sample(13.4, frames, 2, 2))
    assert model.count == 0


@pytest.mark.parametrize("longitudinal", [-0.6, -0.06, 0.0, 0.4])
def test_signal_annotations_do_not_override_model_action(longitudinal):
    from time import perf_counter

    from apex.supervision import Mode

    sup = Supervisor({})
    sup.owned, sup.mode, sup.last_good = True, Mode.AUTO, perf_counter()
    p = Pose(1.0, np.zeros(3), np.eye(3), 0.0)
    sup.plan = Plan(
        p,
        Prediction(
            np.zeros((33, 3)),
            action=(0.0, longitudinal),
            details=dict(speed=np.linspace(0, 6, 33), history=40, lead_prob=[0.05]),
        ),
    )
    for action in ("stop", "alert", "unknown", "go", "stop"):
        sup.signals.observed = dict(id="lamp", source="camera", action=action, pos=[5.0, 0.0, 0.0])
        cmd = sup.tick(p, 0.05)
        assert (cmd.throttle > 0) == (longitudinal > 0)
        assert (cmd.brake > 0) == (longitudinal <= 0)


def test_turn_conditioning():
    nav = Navigator()
    nav.route = [1, 2]
    nav.turn_distance = 15.0
    nav.next_turn = "left"
    assert nav.desire(SimpleNamespace(speed=2.0)) == 1
    nav.turn_distance = 50.0
    assert nav.desire(SimpleNamespace(speed=5.0)) == 0
    s = Supervisor({})
    p = Pose(0.0, np.zeros(3), np.eye(3), 10.0)
    assert "Blind spots" in s.instruction("change lane left", p)
    assert not s.nav.route


def test_springbok_braking_and_curvature_limits():
    tracker = Tracker()
    tracker.pedal = 0.5
    cmd = tracker.spring_control(10.0, (0.0, 1.5), 0.05, 9.0, None)
    assert cmd.throttle == 0 and cmd.brake > 0
    prev = 0.0
    for lat in [10.0] * 30 + [-10.0] * 30:
        tracker.spring_control(20.0, (lat, 0.1), 0.05, 30.0, None)
        assert abs(tracker.curvature) * 400 <= 3.0 + 1e-6
        assert abs(tracker.curvature - prev) * 400 <= 5.0 * 0.05 + 1e-6
        prev = tracker.curvature


def test_replan_preserves_history_until_disengagement():
    from apex.supervision import Mode

    sup = Supervisor({})
    sup.owned, sup.mode = True, Mode.AUTO
    sup.instruction("Ralentis un peu", Pose(0.0, np.zeros(3), np.eye(3), 8.0))
    assert sup.epoch == 1 and sup.history_epoch == 0
    sup.halt(Mode.HELP, "Test")
    assert sup.epoch == 2 and sup.history_epoch == 1


def test_springbok_feedback_only_for_plausible_lines():
    from apex.control import lane_adjustment

    meta = dict(
        desire="none",
        probs=[0, 0.9, 0.9, 0],
        lanes=np.array([X * 0, X * 0 + 2.1, X * 0 - 1.3, X * 0]),
    )
    assert lane_adjustment(meta, 15.0) == pytest.approx(0.74 * 0.4)
    assert lane_adjustment(meta, 4.0) == 0.0
    # Navigation may condition the network. The tracker sees its output
    # geometry identically regardless of the requested maneuver.
    assert lane_adjustment(dict(meta, desire="turnLeft"), 15.0) == pytest.approx(0.74 * 0.4)
    assert lane_adjustment(dict(meta, probs=[0, 0.2, 0.9, 0]), 15.0) == 0.0
    meta["lanes"][1] = 4.0
    assert lane_adjustment(meta, 15.0) == 0.0


def test_speed_steering_and_wait():
    s = Supervisor(dict(tracker={"speed_limit": 70 / 3.6}))
    pose = Pose(0.0, np.zeros(3), np.eye(3), 5.0)
    s.instruction("limite à 50 km/h", pose)
    assert s.advice.cap == pytest.approx(50 / 3.6)
    s.instruction("speed limit 65 km/h", pose)
    assert s.advice.cap == pytest.approx(65 / 3.6)
    s.instruction("80 km/h", pose)
    assert s.advice.cap == pytest.approx(65 / 3.6)
    s.instruction("annule", pose)
    assert s.advice.cap == pytest.approx(50 / 3.6)
    s.instruction("Attends", pose)
    s.instruction("limite à 70 km/h", pose)
    assert s.advice.cap == 0.0


def test_automatic_descent_coasts_below_limit():
    tracker = Tracker(speed_limit=19.44, grade_compensation=True)
    for i in range(10):
        slow = tracker.spring_control(3.0, (0.0, 0.45), 0.02, 14.5, None, grade=-0.15)
    assert slow.throttle > 0 and slow.brake == 0
    fast = tracker.spring_control(15.0, (0.0, 0.5), 0.02, 14.5, None, grade=-0.15)
    assert not fast.throttle and fast.brake > 0


def test_live_late_plan_never_keeps_throttle_or_tracks_expired_path():
    from time import perf_counter

    from apex.planner import Result
    from apex.supervision import Mode

    sup = Supervisor(dict(realtime=True, max_age=0.205, timeout=0.5))
    sup.owned, sup.mode = True, Mode.STANDBY

    def pose(t):
        return Pose(t, np.array([10 * t, 0.0, 0.0]), np.eye(3), 10.0)

    def plan(t):
        pred = Prediction(
            np.column_stack((T * 10, T * 0, T * 0)),
            action=(0.0, 1.0),
            details={"speed": [10.0] * 33},
        )
        return Result(sup.epoch, pose(t), perf_counter(), pred, {})

    assert sup.accept(plan(0.0), pose(0.1))
    assert sup.tick(pose(0.1), 0.01).throttle > 0
    sup.tracker.braking_speed, sup.tracker.brake_bias = 10.0, 0.7
    limited = sup.tick(pose(0.21), 0.01)
    assert sup.tracker.braking_speed is None and sup.tracker.brake_bias == 0.0
    assert sup.plan is None and not limited.throttle and limited.brake > 0
    assert sup.accept(plan(0.14), pose(0.22))
    assert sup.mode == Mode.AUTO and sup.gap_count == 1
    sup.tick(pose(0.35), 0.01)
    sup.tick(pose(0.46), 0.01)
    assert sup.mode == Mode.STOP and not sup.planning
    assert not sup.accept(plan(0.46), pose(0.46))


@pytest.mark.parametrize("a", [-1.2, 0.0, 0.4, 1.3])
def test_longitudinal_readouts_are_separate_and_keep_the_same_lateral_action(a):
    plan = np.zeros((1, 33, 15), float)
    plan[0, :, 3] = 12.0 + a * T
    plan[0, 0, 6] = a
    raw = dict(
        plan=plan,
        action=np.array([[0.6, -0.4]]),
        lane_lines=np.zeros((1, 4, 33, 2)),
        lane_lines_prob=np.zeros((1, 8)),
        road_edges=np.zeros((1, 2, 33, 2)),
        lead_prob=np.zeros((1, 3)),
        desire_state=np.zeros((1, 8)),
    )
    initial = decode(raw, 0, 0, 5, 1.85, action_t=0.575)
    alt = decode(raw, 0, 0, 5, 1.85, action_t=0.575, longitudinal_source="trajectory")
    assert initial.action == (0.6, -0.4)
    assert alt.action == pytest.approx((0.6, a))
    assert np.array_equal(initial.xyz, alt.xyz)
    assert alt.details["direct_long_accel"] == initial.details["direct_long_accel"] == -0.4
    assert initial.details["plan_long_accel"] == pytest.approx(a)
    assert initial.details["longitudinal_source"] == "action"
    assert np.array_equal(raw["action"], [[0.6, -0.4]])
    with pytest.raises(ValueError):
        decode(raw, 0, 0, 5, 1.85, longitudinal_source="trajectory")
    with pytest.raises(ValueError):
        Springbok(longitudinal_source="inconnu")


@pytest.mark.parametrize("a", [-3.0, 0.0, 1.4])
def test_integrated_acceleration_blend_is_independent_of_speed_offset(a):
    from apex.spring import mean_acceleration

    plan = np.zeros((1, 33, 15), float)
    raw = dict(
        plan=plan,
        action=np.array([[0.4, -0.6]]),
        lane_lines=np.zeros((1, 4, 33, 2)),
        lane_lines_prob=np.zeros((1, 8)),
        road_edges=np.zeros((1, 2, 33, 2)),
        lead_prob=np.zeros((1, 3)),
        desire_state=np.zeros((1, 8)),
    )
    for offset in (0.0, 5.0, 15.0):
        plan[0, :, 3] = offset + a * T
        result = decode(raw, 0, 0, 5, 1.85, action_t=0.575, longitudinal_source="mean")
        assert result.action == pytest.approx((0.4, (a - 0.6) / 2.0))
        assert result.details["mean_long_accel"] == pytest.approx(a)
        assert result.details["direct_long_accel"] == -0.6
        assert np.array_equal(raw["action"], [[0.4, -0.6]])
    with pytest.raises(ValueError):
        mean_acceleration(T, 0.0)
