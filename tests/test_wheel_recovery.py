"""Exercise the paused cockpit with disconnected, blocked and returning inputs."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apex import continuous
from apex.supervision import Supervisor
from apex.wheel import WheelState


class Input:
    def __init__(self, *, present=True, blocked=False):
        self.present = present
        self.blocked = blocked
        self.closed = False
        self.disarm = Mock()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = not self.blocked

    def snapshot(self):
        return WheelState(connected=self.present, fault="" if self.present else "absent")


def cockpit():
    sensor = SimpleNamespace(
        t=2.0,
        pos=(0.0, 0.0, 0.0),
        forward=(1.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
        vel=(0.0, 0.0, 0.0),
        reset_id=0,
    )
    beam = SimpleNamespace(
        realtime=False, _paused=True, read=lambda: sensor, release=Mock(), _raw_frame=lambda: None
    )
    cfg = dict(
        wheel=dict(
            allow_ffb=True,
            position_pulses=True,
            sync_on_arm=True,
            driver_override=True,
            coupled_l3=True,
        )
    )
    args = SimpleNamespace(follow_g29=True, auto=False)
    sup = Supervisor(cfg)
    record = Mock()
    ui = Mock()
    ui.done.is_set.return_value = ui.done.wait.return_value = False
    return beam, None, sup, cfg, args, record, ui, Mock(), Mock(), Mock()


def test_preserves_destination_and_invalidates_every_old_engagement(monkeypatch):
    context = cockpit()
    beam, _, sup, _, _, record, ui, init, _, _ = context
    a, b, c = Input(blocked=True), Input(present=False), Input()
    devices = [a, b, c]
    opened = []

    def factory():
        assert all(w.closed for w in opened)
        opened.append(devices.pop(0))
        return opened[-1]

    def wait(t):
        if not a.closed:
            assert t == 0.1 and opened == [a]
            a.closed = True
        return False

    def drive(bridge, _, wheel, supervisor, cfg, args, log, dashboard, initialize, *unused):
        initialize(args, supervisor, bridge.read(), None, log)
        if wheel is a:
            supervisor.nav.destination = 19
            supervisor.nav.last_pulse = (27, 1)
            supervisor.owned = supervisor.follow_ready = True
            supervisor.engage_requested.set()
            supervisor.plan = object()
            raise continuous.WheelUnavailable("Lecture bloquée")
        if wheel is b:
            raise continuous.WheelUnavailable("absent")
        assert wheel is c and a.closed and b.closed
        assert supervisor.nav.destination == 19 and supervisor.nav.last_pulse is None
        assert not supervisor.owned and not supervisor.engage_requested.is_set()
        assert not supervisor.follow_ready and not supervisor.wait_follow
        assert not supervisor.planning and supervisor.plan is None
        assert log.pending_command is None

    ui.done.wait.side_effect = wait
    monkeypatch.setattr(continuous, "drive_live", drive)
    continuous.drive_cockpit(*context, factory=factory)
    init.assert_called_once()
    record.write.assert_called_once_with(
        "interruption", t=2.0, reason="wheel", status="Lecture bloquée"
    )
    assert ui.publish.call_count == 2 and a.disarm.called and b.disarm.called
    assert opened == [a, b, c] and c.closed


def test_disconnected_while_paused_can_quit_without_opening_a_second_owner():
    context = cockpit()
    wheel = Input(present=False, blocked=True)
    factory = Mock(return_value=wheel)
    context[6].done.wait.return_value = True
    continuous.drive_cockpit(*context, factory=factory)
    assert factory.call_count == 1 and not wheel.closed
    assert context[6].publish.called and not context[2].planning


def test_recovery_refuses_to_reopen_while_physics_still_live(monkeypatch):
    context = cockpit()
    context[0].realtime = True
    monkeypatch.setattr(
        continuous, "drive_live", Mock(side_effect=continuous.WheelUnavailable("absent"))
    )
    with pytest.raises(RuntimeError, match="Pause non confirmée"):
        continuous.drive_cockpit(*context, factory=Input)


def test_rpc_timeouts_do_not_trigger_wheel_retries(monkeypatch):
    context = cockpit()
    monkeypatch.setattr(continuous, "drive_live", Mock(side_effect=TimeoutError("rpc")))
    with pytest.raises(TimeoutError, match="rpc"):
        continuous.drive_cockpit(*context, factory=Input)


def test_no_automatic_drive_or_uncoupled_entry():
    context = cockpit()
    context[4].auto = True
    with pytest.raises(ValueError):
        continuous.drive_cockpit(*context, factory=Input)


def test_manual_start_keeps_driver_in_control_and_button_expires_with_pause():
    beam, _, sup, _, args, rec, ui, init, read, _ = cockpit()
    sup.rolling_engage = True
    events = []

    def select(*_):
        assert ui.manual_start is not None
        events.append(ui.manual_start)
        ui.manual_start.set()

    read.side_effect = select
    wheel = Input()
    assert continuous.wait_for_driver(beam, wheel, sup, args, rec, ui, init, read)
    assert ui.manual_start is None and not sup.owned and not sup.planning
    assert not sup.engage_requested.is_set() and not wheel.disarm.called
    rec.write.assert_called_once_with("manual_start", t=2.0)
    events[0].set()

    def no_start(*_):
        assert ui.manual_start is not events[0] and not ui.manual_start.is_set()
        ui.done.is_set.return_value = True

    read.side_effect = no_start
    assert not continuous.wait_for_driver(beam, wheel, sup, args, rec, ui, init, read)
    assert ui.manual_start is None and not sup.engage_requested.is_set()


def test_manual_start_endpoint_has_no_path_to_physical_engagement():
    import re
    from threading import Event
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from apex.ui import Dashboard

    sup = cockpit()[2]
    sup.rolling_engage = True
    dash = Dashboard(sup, 0)
    try:
        base = "http://" + dash.server.address
        page = urlopen(base, timeout=3).read().decode()
        token = re.search(r"'X-Session':'([^']+)'", page)[1]
        assert "Conduire en manuel" in page and "Activation en roulant" in page

        def post(kind):
            return urlopen(
                Request(
                    base + "/command",
                    data=('{"kind":"' + kind + '"}').encode(),
                    headers={"X-Session": token},
                ),
                timeout=3,
            )

        with pytest.raises(HTTPError) as err:
            post("manual_start")
        assert err.value.code == 409
        dash.manual_start = Event()
        with pytest.raises(HTTPError) as err:
            post("engage")
        assert err.value.code == 403
        assert not dash.manual_start.is_set()
        with post("manual_start") as resp:
            assert resp.status == 200
        assert dash.manual_start.is_set() and not sup.engage_requested.is_set() and not sup.owned
        assert dash.commands.empty()
    finally:
        dash.close()


@pytest.mark.parametrize(
    "index,name",
    [
        (12, "1ʳᵉ"),
        (13, "2ᵉ"),
        (14, "3ᵉ"),
        (15, "4ᵉ"),
        (16, "5ᵉ"),
        (17, "6ᵉ"),
        (18, "Marche arrière"),
    ],
)
def test_shifter_explains_blocked_engagement_even_with_l3(index, name):
    from apex.ui import engagement_hint

    for extra in (0, 1 << 11):
        state = WheelState(connected=True, buttons=(1 << index) | extra)
        assert engagement_hint(state).startswith(name + " engagée")
        assert "point mort" in engagement_hint(state)


def test_engagement_prompts_are_only_for_idle_hardware():
    from apex.ui import engagement_hint

    def hint(mask, **kwargs):
        return engagement_hint(WheelState(connected=True, buttons=mask, **kwargs))

    assert hint(0) == ""
    assert hint(1 << 11).startswith("Relâche L3")
    assert "L3 seul" in hint((1 << 11) | (1 << 19))
    assert not hint(1 << 13, interlock="Frein G29")
    assert not hint(1 << 13, fault="Lecture interrompue")
    assert not hint(1 << 13, armed=True)
    assert not engagement_hint(WheelState(buttons=1 << 13))
