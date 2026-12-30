"""An idle camera cannot give the controller or wheel an engagement."""

from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from apex.__main__ import update_result
from apex.planner import Planner, Result
from apex.supervision import Mode, Supervisor
from apex.types import Pose, Prediction


def pose(t=10.0):
    return Pose(t, np.zeros(3), np.eye(3), 0.0)


def passive(s, *, age=0.08, elapsed=0.04, error=""):
    start = perf_counter() - elapsed
    return Result(s.epoch, pose(10.0 - age), start, None, {"frames": 12}, error, start, True)


def setup_cockpit():
    s = Supervisor(
        dict(
            warm_vision=True,
            realtime=True,
            max_age=0.205,
            wheel=dict(
                allow_ffb=True,
                position_pulses=True,
                sync_on_arm=True,
                driver_override=True,
                coupled_l3=True,
            ),
        )
    )
    assert s.coupled and s.observing and not s.planning
    beam, wheel = Mock(), Mock()
    wheel.snapshot.return_value = SimpleNamespace(
        fault="", interlock="", armed=False, connected=True, brake=0.0, throttle=0.0
    )
    s.stop_force = wheel.disarm
    return s, beam, wheel


def test_planner_discards_passive_output():
    model = Mock(last_metrics={"frames": 2})
    model.predict.return_value = object()
    planner = Planner(model)
    assert planner.submit(1, pose(), "frame", observing=True)
    assert planner.pending_frame is None
    planner.close()
    model.predict.assert_called_once_with("frame")
    result = planner.poll()
    assert result.observing and result.prediction is None and not result.error


def test_passive_camera_does_not_transfer_a_command():
    s, beam, wheel = setup_cockpit()
    job = passive(s)
    planner, record = Mock(), Mock()
    planner.poll.return_value = job
    update_result(planner, s, pose(), record, beam, {})
    assert record.write.call_args.args[0] == "vision" and record.write.call_args.kwargs["primed"]
    assert s.plan is None and s.accepted == 0 and not s.owned
    assert s.tick(pose(), 0.02) is None
    s.apply(beam, wheel, None, 0.0)
    beam.control.assert_not_called()
    wheel.heartbeat.assert_not_called()
    initial, memory = s.epoch, s.history_epoch
    s.engage()
    s.service(beam, wheel)
    assert s.planning and not s.observing and s.epoch != initial and s.history_epoch == memory
    assert s.wait_follow and s.mode == Mode.STANDBY and s.plan is None
    assert not s.accept(job, pose()) and not s.observe(job, pose())
    assert not s.accept(passive(s), pose()) and s.failures == 0
    assert s.tick(pose(), 0.02).brake > 0.0
    wheel.disarm.assert_not_called()
    fresh = Prediction(
        np.zeros((33, 3)), action=(0.0, 0.1), details=dict(history=14, speed=np.zeros(33))
    )
    assert s.accept(Result(s.epoch, pose(), perf_counter(), fresh, {}), pose())
    assert s.wait_follow and s.mode == Mode.STANDBY
    assert s.tick(pose(), 0.02).throttle == 0.0
    s.takeover("Frein")
    assert not s.observing
    s.service(beam, wheel)
    beam.release.assert_called_once()
    assert s.observing and s.history_epoch != memory and s.plan is None
    assert s.tick(pose(), 0.02) is None and not s.engage_requested.is_set()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"age": 0.21},
        {"age": -0.01},
        {"age": np.nan},
        {"elapsed": 0.30},
        {"elapsed": -0.1},
        {"error": "bad camera"},
    ],
)
def test_unusable_passive_results_are_isolated(kwargs):
    s, beam, wheel = setup_cockpit()
    memory = s.history_epoch
    assert s.observe(passive(s), pose())
    assert not s.observe(passive(s, **kwargs), pose())
    assert s.observing == ("error" not in kwargs)
    assert s.mode == Mode.MANUAL and s.failures == s.interventions == 0
    s.engage()
    s.service(beam, wheel)
    assert s.planning and s.history_epoch != memory and s.plan is None


def test_stale_passive_evidence_after_gap_or_clock_reset(monkeypatch):
    s, beam, wheel = setup_cockpit()
    assert s.observe(passive(s), pose())
    s.reset_history()
    assert s.primed is None
    job = passive(s)
    assert s.observe(job, pose())
    memory = s.history_epoch
    monkeypatch.setattr("apex.supervision.perf_counter", lambda: job.captured + 0.30)
    s.engage()
    s.service(beam, wheel)
    assert s.history_epoch != memory


def test_no_observation_after_a_fault_or_supervisory_stop():
    assert not Supervisor({}).observing
    s, beam, wheel = setup_cockpit()
    for stop in (Mode.FAULT, Mode.STOP, Mode.HELP):
        s.halt(stop, "test")
        assert not s.observing
    s.arrived = True
    s.halt(Mode.STOP, "destination")
    assert s.observing and s.observe(passive(s), pose())
    s.arrived = False  # user has selected another destination
    assert s.observing
    wheel.snapshot.return_value.brake = 0.6
    s.engage()
    s.service(beam, wheel)
    assert s.observing and not s.planning
    wheel.heartbeat.assert_not_called()


def test_no_active_prediction_is_reclassified_as_passive():
    s, beam, wheel = setup_cockpit()
    previous = passive(s)
    previous.observing = False
    assert not s.observe(previous, pose())
    previous.observing = True
    s.takeover("hand")
    s.service(beam, wheel)
    assert s.observing and not s.observe(previous, pose()) and s.primed is None


def test_incomplete_plan_after_reengagement_is_rejected_without_exception():
    s, beam, wheel = setup_cockpit()
    s.engage()
    s.service(beam, wheel)
    bad = Prediction(np.zeros((33, 3)), action=(0.0, 0.1), details=dict(history=14))
    assert not s.accept(Result(s.epoch, pose(), perf_counter(), bad, {}), pose())
    assert s.plan is None and s.failures == 1 and s.tick(pose(), 0.02).brake


def test_arrival_can_keep_camera_samples_only_until_next_fresh_observation():
    s, beam, wheel = setup_cockpit()
    s.arrival_vision = True
    s.mode = Mode.AUTO
    s.owned = s.arrived = True
    s.plan = object()
    s.intent.pending_turn = ("old", "left")
    old = s.history_epoch
    stale = passive(s)
    s.halt(Mode.STOP, "Destination atteinte")
    assert s.history_epoch == old and s.epoch != stale.epoch
    assert s.observing and s.plan is None and s.intent.pending_turn is None
    assert not s.observe(stale, pose())
    wheel.disarm.assert_called_once()
    frame = s.model_sample(pose(), {}, observing=True)
    assert frame.observing and not frame.desire
    assert s.observe(passive(s), pose())
    s.engage()
    s.service(beam, wheel)
    assert s.planning and s.history_epoch == old and s.plan is None
    s.arrived = False
    s.halt(Mode.FAULT, "Fault")
    assert s.history_epoch != old and not s.observing
