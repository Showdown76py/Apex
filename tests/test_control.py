import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from apex.control import Plan, Rejected, Tracker
from apex.history import OFFSETS, History, Reset
from apex.navigation import RoadMap
from apex.planner import Planner, Result
from apex.record import load_obs, save_obs
from apex.supervision import Mode, Supervisor
from apex.types import Pose, Prediction


def pose(t=0.0, x=0.0, y=0.0, speed=5.0, angle=0.0):
    return Pose(t, np.array([x, y, 0.0]), Rotation.from_euler("z", angle).as_matrix(), speed)


def forecast(speed=5.0, sign=0):
    distance = speed * np.arange(1, 65) * 0.1
    return Prediction(np.stack([distance, sign * distance**2 / 70, distance * 0], axis=1), "test")


def test_history(tmp_path):
    h = History()
    for i in range(101):
        h.push(pose(t=i / 50, y=i / 10, angle=np.pi / 2))
        if i % 5 == 0:
            h.capture({k: np.full((2, 4, 3), i, dtype=np.uint8) for k in OFFSETS})
    obs = h.build("Continue straight")
    assert obs.images["front_wide"][:, 0, 0, 0].tolist() == [0, 50, 75, 95, 100]
    assert obs.images["rear_right"][:, 0, 0, 0].tolist() == [50, 95, 100]
    assert sum(map(len, obs.images.values())) == 22
    assert np.allclose(obs.xyz[:, 0], np.arange(-19, 1) * 0.5)
    assert np.allclose(obs.xyz[:, 1:], 0) and np.allclose(obs.rotations, np.eye(3))
    save_obs(tmp_path / "test.npz", obs)
    assert np.array_equal(load_obs(tmp_path / "test.npz").xyz, obs.xyz)
    with pytest.raises(Reset):
        h.push(pose(0.5))


def test_pose():
    s = SimpleNamespace(t=2.0, pos=(1, 1, 2), forward=(1, 0, 0.1), up=(0, 0, 1), vel=(1, 0, 0))
    p = Pose.from_sensor(s)
    assert np.allclose(p.local(p.world(np.eye(3))), np.eye(3))
    assert np.allclose(p.rotation[:, 1], [0, 1, 0])


def test_plan():
    tracker = Tracker()
    for _ in range(500):
        assert 0 < tracker.stop(0.02, "hold").brake <= 0.62
    plan = Plan(pose(), forecast(sign=1))
    assert tracker.update(pose(), plan, 0.02, 1.5).brake <= 1
    assert tracker.update(pose(0.4, 2.0), plan, 0.02, 1.5).steering > 0
    assert tracker.update(pose(0.8, 4.0), plan, 0.02, 1.5, gap=1.0).brake == 1
    for p in (pose(1.51), pose(-1), pose(0, y=8)):
        with pytest.raises(Rejected):
            plan.check(p, 1.5)
    for xyz in (np.zeros((63, 3)), np.full((64, 3), np.nan), forecast(30.0).xyz):
        with pytest.raises(Rejected):
            Plan(pose(), Prediction(xyz))
    reverse = forecast(0.4).xyz
    reverse[20:, 0] = 0.8 - np.arange(44) * 0.04
    with pytest.raises(Rejected):
        Plan(pose(speed=0), Prediction(reverse))


def test_navigation_assistance():
    graph = RoadMap(
        {
            "a": [[0, 0, 0], 4, ["b"]],
            "b": [[20, 0, 0], 4, ["a", "c", "d"]],
            "c": [[20, 20, 0], 4, ["e"]],
            "d": [[40, 0, 0], 4, ["e"]],
            "e": [[40, 20, 0], 4, []],
        }
    )
    sup = Supervisor({}, graph)
    p = pose(x=2)
    sup.nav.go(p, 4)
    assert sup.nav.direction == "Turn left in 18m"
    sup.instruction("La route est bloquée, cherche un autre itinéraire.", p)
    assert sup.nav.route == [1, 3, 4]
    sup.instruction("Annule ma dernière instruction", p)
    assert sup.nav.route == [1, 2, 4]
    sup.instruction("Wait for the truck", p)
    assert sup.advice.cap == 0
    sup.instruction("Cancel", p)
    assert not sup.advice.waiting
    sup.instruction("Ralentis un peu", p)
    assert sup.advice.cap < p.speed
    sup.instruction("Cette voiture est stationnée", p)
    assert sup.nav.direction == "Turn left in 18m"
    assert sup.instruction("Where are you going?", p).startswith("Turn left")
    with pytest.raises(ValueError):
        graph.path(4, 1)


def test_takeover_and_oom():
    events = []
    beam = SimpleNamespace(
        release=lambda: events.append("released"), control=lambda *a: events.append("drive")
    )
    wheel = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(connected=False, fault="", throttle=0, brake=0),
        disarm=lambda: events.append("disarmed"),
    )
    s = Supervisor({})
    s.engage()
    s.service(beam, wheel)
    result = Result(s.epoch, pose(), time.perf_counter(), forecast(), {})
    assert s.accept(result, pose())
    cmd = s.tick(pose(), 0.02)
    s.takeover("F12")
    s.apply(beam, wheel, cmd, 0)
    assert events == ["disarmed", "released"]
    assert s.mode == Mode.TAKEOVER and s.tick(pose(), 0.02) is None
    s.engage()
    s.service(beam, wheel)
    assert not s.accept(result, pose())
    s.accept(Result(s.epoch, pose(), time.perf_counter(), None, {}, "CUDA out of memory"), pose())
    assert s.mode == Mode.FAULT and s.tick(pose(), 0.02).brake == 1


def test_planner():
    class Fake:
        def predict(self, obs):
            raise RuntimeError("test")

    worker = Planner(Fake())
    assert worker.submit(1, pose(), None)
    assert not worker.submit(1, pose(), None)
    assert worker.pending_frame == (1, pose().t)
    worker.close()
    assert "test" in worker.poll().error
    assert worker.pending_frame is None


@pytest.mark.parametrize("hz", [50, 100])
@pytest.mark.parametrize("interval", [0.5, 1.0])
def test_sparse_window_rollover(hz, interval):
    history = History()
    builds = 0
    for i in range(12 * hz + 1):
        t = 1.72 + i / hz
        history.push(pose(t=t, x=t * 5))
        capture, slot = history.schedule(t, True, interval)
        if capture:
            history.capture({k: np.zeros((2, 4, 3), np.uint8) for k in OFFSETS})
        if slot and history.ready():
            obs = history.build("Continue straight")
            for name, offsets in OFFSETS.items():
                assert np.allclose(obs.timestamps[name] - t, offsets, atol=1e-6)
            builds += 1
    assert builds == 1 + 10 / interval


def test_steering_velocity():
    tracker = Tracker()
    left, right = [Plan(pose(), forecast(sign=s)) for s in (1, -1)]
    previous = 0.0
    for plan in [left] * 20 + [right] * 50:
        cmd = tracker.update(pose(), plan, 0.02, 1.5)
        assert abs(cmd.steering - previous) <= 0.34 * 0.02 + 1e-8
        previous = cmd.steering
    assert previous < 0


def test_stop_unwinds_continuously():
    sup = Supervisor({})
    sup.owned = True
    sup.mode = Mode.AUTO
    sup.tracker.steering = 0.6
    sup.halt(Mode.HELP, "Assistance")
    cmd = sup.tick(pose(), 0.02)
    assert cmd.steering == pytest.approx(0.6 - 0.34 * 0.02)
    assert cmd.brake > 0 and not cmd.throttle


@pytest.mark.parametrize(
    "word", ["go", "Repartir", "vas-y !", "repars", "Reprends", "resume", "continue"]
)
def test_resume_clears_only_the_explicit_hold(word):
    s = Supervisor({})
    p = pose(speed=12.0)
    s.instruction("Limite à 50 km/h", p)
    s.instruction("Attends", p)
    s.instruction("Attends", p)
    s.instruction("Ralentis", p)
    assert s.advice.waiting and s.advice.cap == 0.0
    s.instruction(word, p)
    assert not s.advice.waiting and s.advice.cap == pytest.approx(0.7 * 12.0)
    version = s.advice.version
    s.instruction(word, p)
    assert s.advice.version == version and s.advice.cap == pytest.approx(0.7 * 12.0)
    assert not s.owned and not s.planning and s.pedal_request == 0.0
    s.instruction("Annule", p)
    assert s.advice.cap == pytest.approx(50.0 / 3.6)


@pytest.mark.parametrize(
    "word",
    ["don't go", "ne repars pas", "ne continue pas", "ne reprends pas", "go? wait", "why stop"],
)
def test_negated_or_ambiguous_resume_keeps_hold(word):
    s = Supervisor({})
    p = pose()
    s.instruction("Attends", p)
    s.instruction(word, p)
    assert s.advice.waiting and not s.owned
