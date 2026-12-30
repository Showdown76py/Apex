"""Run the virtual itinerary client without connecting to any device."""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apex.supervision import Mode
from apex.wheel import Observer, WheelState
from scripts.city_trials import TrialStages, parse_stage


def stage_setup():
    wheel = SimpleNamespace(_device=object.__new__(Observer), _allow=False)
    stages = TrialStages([parse_stage("2,3")], wheel)
    sup = SimpleNamespace(
        revoked=Event(),
        coupled=False,
        mode=Mode.STOP,
        engage=Mock(),
        nav=SimpleNamespace(destination=1, remaining=4.9),
        arrived=True,
    )

    def tick(speed=0.0, **state):
        stages.publish(
            None,
            SimpleNamespace(t=2.0, speed=speed),
            None,
            sup,
            WheelState(connected=True, **state),
            Mock(),
            None,
        )

    return stages, sup, tick


def test_stage_client_requires_a_read_only_backend():
    with pytest.raises(ValueError):
        TrialStages([], SimpleNamespace(_device=object(), _allow=False))
    with pytest.raises(ValueError):
        TrialStages([], SimpleNamespace(_device=object.__new__(Observer), _allow=True))


def test_stage_commands_change_destinations_only_after_arrival():
    stages, sup, tick = stage_setup()
    tick(speed=1.0)
    assert stages.commands.empty()
    tick()
    assert stages.completed == [1]
    assert [stages.commands.get_nowait() for _ in range(2)] == [
        ("destination", 2),
        ("destination", 3),
    ]
    sup.engage.assert_not_called()
    sup.nav.destination, sup.arrived = 3, False
    tick()
    sup.engage.assert_called_once()
    sup.mode = Mode.AUTO
    tick()
    assert not stages.done.is_set()
    sup.mode, sup.arrived = Mode.STOP, True
    tick()
    assert stages.done.is_set() and stages.completed == [1, 3]
    sup.engage.assert_called_once()


@pytest.mark.parametrize(
    "event",
    [
        "reject",
        "coupled",
        "revoked",
        "armed",
        "interlock",
        Mode.MANUAL,
        Mode.FAULT,
        Mode.TAKEOVER,
        Mode.HELP,
    ],
)
def test_stage_client_does_not_restart_after_interruption(event):
    stages, sup, tick = stage_setup()
    tick()
    while not stages.commands.empty():
        stages.commands.get_nowait()
    sup.nav.destination, sup.arrived = 3, False
    if isinstance(event, Mode):
        sup.mode = event
    elif event == "reject":
        sup.nav.destination = 1
    elif event == "revoked":
        sup.revoked.set()
    elif event == "coupled":
        sup.coupled = True
    tick(armed=event == "armed", interlock="Arrêt" if event == "interlock" else "")
    sup.engage.assert_not_called()
    assert stages.done.is_set()


@pytest.mark.parametrize("s", ["", "0,-1", "3.4", "1,2,3,4,5,6,7,8,9"])
def test_invalid_stages(s):
    with pytest.raises(ValueError):
        parse_stage(s)


def test_virtual_observation_waits_and_cannot_rearm():
    stages, sup, _ = stage_setup()
    sup.mode, sup.epoch, sup.owned, sup.primed = Mode.MANUAL, 0, False, (0, 1.5)
    stages = TrialStages([], SimpleNamespace(_device=object.__new__(Observer), _allow=False), 1.0)
    record = Mock()

    def tick(t, **state):
        stages.publish(
            None,
            SimpleNamespace(t=t, speed=0.0),
            None,
            sup,
            WheelState(connected=True, **state),
            record,
            None,
        )

    tick(1.0)
    tick(1.99)
    sup.engage.assert_not_called()
    tick(2.0)
    sup.engage.assert_called_once()
    record.write.assert_called_once_with("observation_end", t=2.0, primed=True)
    tick(3.0)
    assert stages.done.is_set()
    sup.engage.assert_called_once()


@pytest.mark.parametrize("event", ["cut", "takeover", "armed", "epoch", "cmd", "owned"])
def test_virtual_observation_stops_on_activity(event):
    _, sup, _ = stage_setup()
    sup.mode = Mode.TAKEOVER if event == "takeover" else Mode.MANUAL
    sup.epoch = int(event == "epoch")
    sup.owned = event == "owned"
    if event == "cut":
        sup.revoked.set()
    stages = TrialStages([], SimpleNamespace(_device=object.__new__(Observer), _allow=False), 0.5)
    stages.first = 0.0
    stages.publish(
        None,
        SimpleNamespace(t=1.0, speed=0.0),
        object() if event == "cmd" else None,
        sup,
        WheelState(connected=True, armed=event == "armed"),
        Mock(),
        None,
    )
    assert stages.done.is_set()
    sup.engage.assert_not_called()


def test_speed_placement_is_only_possible_before_driving_and_without_force():
    from scripts.city_trials import prepare

    switch = SimpleNamespace(
        _device=object.__new__(Observer), _allow=False, snapshot=lambda: WheelState(connected=True)
    )
    beam = Mock(cfg={"traffic": 0}, _paused=True, hz=20, realtime=False)
    beam.read.return_value = SimpleNamespace(
        vel=[4.0, 0.0, 0.0], forward=[1.0, 0.0, 0.0], damage=0, up=[0.0, 0.0, 1.0]
    )
    beam.vehicle.queue_lua_command.return_value = "ok"
    case = SimpleNamespace(speed=4.0)
    assert prepare(beam, case, switch) is beam.read.return_value
    assert beam.step.call_count == 20
    assert all(c.args == (0.0, 0.0, 0.0) for c in beam.control.call_args_list)
    assert beam.vehicle.set_velocity.call_count == 6
    beam.release.assert_called_once()
    request = beam.vehicle.queue_lua_command
    request.assert_called_once()
    assert "not apexBridge.owners" in request.call_args.args[0]
    assert 'input.event("parkingbrake",0' in request.call_args.args[0]
    assert request.call_args.kwargs == {"response": True}
    for active, allow, paused in [(True, False, True), (False, True, True), (False, False, False)]:
        beam.realtime, switch._allow, beam._paused = active, allow, paused
        with pytest.raises(ValueError):
            prepare(beam, case, switch)
    assert beam.vehicle.set_velocity.call_count == 6
    request.assert_called_once()


def test_standing_trial_retains_parking_brake_and_a_bad_rolling_setup_aborts():
    from scripts.city_trials import prepare

    switch = SimpleNamespace(
        _device=object.__new__(Observer), _allow=False, snapshot=lambda: WheelState(connected=True)
    )
    beam = Mock(cfg={"traffic": 0}, _paused=True, hz=20, realtime=False)
    beam.read.return_value = SimpleNamespace(
        vel=[4.0, 0.0, 0.0], forward=[1.0, 0.0, 0.0], damage=0, up=[0.0, 0.0, 1.0]
    )
    prepare(beam, SimpleNamespace(speed=0.0), switch)
    beam.vehicle.queue_lua_command.assert_not_called()
    beam.vehicle.queue_lua_command.return_value = None
    with pytest.raises(RuntimeError, match="Départ lancé"):
        prepare(beam, SimpleNamespace(speed=5.0), switch)
    beam.release.assert_called_once()


def test_speed_placement_releases_on_activity():
    from scripts.city_trials import prepare

    switch = SimpleNamespace(
        _device=object.__new__(Observer),
        _allow=False,
        snapshot=Mock(
            side_effect=[WheelState(connected=True), WheelState(connected=True, interlock="F12")]
        ),
    )
    beam = Mock(cfg={"traffic": 0}, _paused=True, hz=20, realtime=False)
    with pytest.raises(RuntimeError, match="F12"):
        prepare(beam, SimpleNamespace(speed=5.0), switch)
    beam.control.assert_not_called()
    beam.step.assert_not_called()
    beam.release.assert_called_once()
    beam.vehicle.queue_lua_command.assert_not_called()


def test_timeout_only_ends_an_immobile_bench_without_giving_an_instruction():
    from scripts.city_trials import TrialTimer

    client, sup, _ = stage_setup()
    timer = TrialTimer(client)
    sup.arrived = False
    sup.mode = Mode.AUTO
    log = Mock()

    def sample(t, v):
        timer.publish(
            None, SimpleNamespace(t=t, speed=v), None, sup, WheelState(connected=True), log, None
        )

    sample(0, 0.0)
    sample(89, 0.0)
    sample(90, 1.0)
    sample(97, 0.0)
    sample(181, -0.03)
    assert not timer.expired and not timer.done.is_set()
    sample(187, 0.0)
    assert timer.expired and timer.done.is_set()
    log.write.assert_called_once()
    assert client.commands.empty() and client.completed == []
    sup.engage.assert_not_called()


def test_input_loss_keeps_the_final_measurement_and_blocks_the_next_trial():
    from scripts.city_trials import finish_observation

    wheel = SimpleNamespace(_device=object.__new__(Observer), _allow=False, snapshot=Mock())
    record = Mock()
    wheel.snapshot.return_value = WheelState(connected=True)
    assert not finish_observation(wheel, record)
    wheel.snapshot.return_value = WheelState(fault="Lecture G29 bloquée")
    assert finish_observation(wheel, record) == "Lecture G29 bloquée"
    record.write.assert_called_once_with("end", value="Lecture G29 bloquée")
    wheel._allow = True
    with pytest.raises(ValueError):
        finish_observation(wheel, record)


def test_dashboard_stop_ends_client_before_any_new_stage():
    from scripts.city_trials import TrialTimer

    client, sup, _ = stage_setup()
    view = SimpleNamespace(done=Event(), publish=Mock())
    timer = TrialTimer(client, display=view)
    state = WheelState(connected=True)
    view.done.set()
    timer.publish(None, SimpleNamespace(t=2.0, speed=0.0), None, sup, state, Mock(), None)
    assert timer.done.is_set() and client.commands.empty()
    sup.engage.assert_not_called()
    view.publish.assert_not_called()


def test_bench_reader_has_no_driving_commands_even_with_session_token():
    import json
    import re
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from apex.ui import Dashboard

    sup = SimpleNamespace(
        nav=SimpleNamespace(roads=None), coupled=False, takeover=Mock(), engage=Mock()
    )
    with pytest.raises(ValueError):
        Dashboard(sup, 0, virtual_rim=True)
    dash = Dashboard(sup, 0, bench=True, virtual_rim=True)
    try:
        base = "http://" + dash.server.address
        page = urlopen(base, timeout=3).read().decode()
        token = re.search(r"'X-Session':'([^']+)'", page)[1]
        assert 'id="handwheel"' in page and "G29 simulé" in page

        def post(kind, value):
            body = json.dumps(dict(kind=kind, value=value)).encode()
            return urlopen(
                Request(base + "/command", data=body, headers={"X-Session": token}), timeout=3
            )

        for k, v in [
            ("engage", None),
            ("manual_start", None),
            ("message", "Ralentis"),
            ("destination", 23),
            ("web_manual", None),
            ("indicator", 1),
            ("pad", {"action": "boost"}),
        ]:
            with pytest.raises(HTTPError) as err:
                post(k, v)
            assert err.value.code == 403
        sup.engage.assert_not_called()
        assert dash.commands.empty() and not dash.done.is_set()
        assert post("exit", None).status == 200
        sup.takeover.assert_called_once_with("Fermeture", closing=True)
        assert dash.done.is_set()
    finally:
        dash.close()
