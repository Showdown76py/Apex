"""Inputs to simulated vehicles only. The physical wheel is never opened."""

import json
import re
from time import time
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from apex.cockpit import Indicators, TouchPad, adjacent_lane
from apex.cues import CockpitCues
from apex.navigation import Section
from apex.supervision import Mode, Supervisor
from apex.types import Pose
from apex.ui import Dashboard
from apex.wheel import WheelState


def packet(kind="joystick", seq=0, **params):
    now = int(time() * 1000)
    return dict({"action": kind, "id": now, "seq": seq, "sent": now}, **params)


def test_sequencing_and_lost_connection(monkeypatch):
    pad = TouchPad()
    clock = [1.0]
    monkeypatch.setattr("apex.cockpit.perf_counter", lambda: clock[0])
    old = packet(x=0.65, y=0.22)
    assert pad.receive(old)
    assert pad.sample().steer == -0.65
    assert pad.receive(dict(old, seq=2, y=0.77))
    assert not pad.receive(dict(old, seq=1))
    assert pad.sample().drive == 0.77
    clock[0] += 0.3
    assert pad.sample().kind == "release"
    assert not pad.receive(dict(old, seq=3))
    assert not pad.receive(dict(old, seq=9, sent=old["sent"] - 1000))


@pytest.mark.parametrize(
    "change",
    [
        dict(x=float("nan")),
        dict(y=2),
        dict(x=True),
        dict(action="lua"),
        dict(action="boost", x=0.7),
        dict(seq=-1),
    ],
)
def test_bad_event(change):
    with pytest.raises(ValueError):
        TouchPad().receive(packet(**change))


def manual():
    sup = Supervisor({"web_drive": True})
    sup.touchpad = TouchPad()
    sup.owned = True
    sup.mode = Mode.AUTO
    return sup, Mock(), Mock(), SimpleNamespace(speed=4.0), SimpleNamespace(gear=1)


def test_boost_does_not_take_over_or_keep_accelerating():
    sup, beam, w, p, s = manual()
    pad = sup.touchpad
    start = packet("boost")
    assert pad.receive(start)
    assert pad.read(sup, beam, w, p, s) is None
    assert sup.planning and sup.pedal_request == 1.0
    assert pad.receive(dict(start, action="release", seq=1))
    assert not pad.receive(dict(start, seq=2))
    sup.driver_inputs(WheelState())
    assert pad.read(sup, beam, w, p, s) is None and not sup.pedal_request
    assert sup.planning
    beam.control.assert_not_called()


def test_manual_can_brake_but_cannot_shift_during_the_same_gesture():
    sup, beam, w, p, s = manual()
    pad = sup.touchpad
    start = packet(y=-0.6, x=-0.5)
    assert pad.receive(start)
    cmd = pad.read(sup, beam, w, p, s)
    assert (cmd.steering, cmd.throttle, cmd.brake) == (0.5, 0.0, 0.6)
    assert not sup.owned and sup.interventions == 1
    p.speed = 0.0
    assert pad.read(sup, beam, w, p, s).brake == 0.6 and pad.direction == 1
    assert pad.receive(dict(start, action="release", seq=1, x=0, y=0))
    assert pad.read(sup, beam, w, p, s) is None
    assert beam.release.call_count == 2
    assert not sup.owned and not sup.engage_requested.is_set()


def test_reverse_and_emergency_cancel():
    sup, beam, w, p, s = manual()
    p.speed = 0.0
    start = packet(y=-0.4)
    assert sup.touchpad.receive(start)
    assert sup.touchpad.read(sup, beam, w, p, s).throttle == 0.4
    assert sup.touchpad.direction == -1
    sup.takeover("F12")
    assert not sup.touchpad.receive(dict(start, seq=2))
    assert sup.touchpad.read(sup, beam, w, p, s) is None
    assert not sup.touchpad.manual


def road(along=2):
    edge = Section(np.zeros(2), np.array([1.0, 0.0]), 100.0, 3.5, False, (along, 0))
    nav = SimpleNamespace(sections=lambda: (edge,), conflict="", route_version=1, route=[])
    pose = Pose(10.0, np.array([0.0, -1.75, 0.0]), np.eye(3), 14.0)
    plan = SimpleNamespace(
        details=dict(
            probs=[0.9] * 4,
            lanes=[[v] * 33 for v in [5.25, 1.75, -1.75, -5.25]],
            desire_state=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
    )
    sup = SimpleNamespace(plan=plan, nav=nav, planning=True, left_traffic=False, max_age=0.205)
    return sup, pose, SimpleNamespace(indicators=0), Mock()


def test_requested_lane_needs_map_and_image_and_only_one_pulse():
    sup, pose, s, beam = road()
    assert adjacent_lane(sup.nav, pose, sup.plan, 1)
    assert not adjacent_lane(sup.nav, pose, sup.plan, -1)
    b = Indicators()
    b.select(1, s, pose, sup, beam)
    assert b.request(sup, pose, 0, None) == (3, ("touch", 1))
    assert b.request(sup, pose, 0, None) == (3, ("touch", 1))
    s.indicators = 1
    b.update(sup, s, Pose(10.7, pose.pos, pose.rotation, 14.0), beam)
    assert b.manual == 0
    assert b.request(sup, pose, 0, None) == (0, None)
    beam.indicate.assert_called_with(0)
    s.indicators = 0
    sup.plan.details["probs"][0] = 0.01
    b.select(1, s, pose, sup, beam)
    assert b.manual == 1 and not b.pending
    assert b.request(sup, pose, 0, None) == (0, None)
    sup, pose, s, beam = road(1)
    b.select(1, s, pose, sup, beam)
    assert b.manual == 1 and not b.pending


def test_turn_has_priority_and_hazard_lamps_are_preserved():
    sup, pose, s, beam = road()
    b = Indicators()
    b.select(1, s, pose, sup, beam)
    assert b.request(sup, pose, 2, ("map",)) == (2, ("map",))
    s.indicators = 3
    b.select(1, s, pose, sup, beam)
    assert beam.indicate.call_count == 1


def test_automatic_switch_can_be_cancelled_by_driver():
    sup, pose, s, beam = road()
    b = Indicators()
    sup.plan.details["desire"] = "turnRight"
    b.update(sup, s, pose, beam)
    beam.indicate.assert_called_once_with(-1, automatic=True)
    s.indicators = 2
    b.select(0, s, pose, sup, beam)
    s.indicators = 0
    b.update(sup, s, Pose(11.0, pose.pos, pose.rotation, 14.0), beam)
    assert b.auto == 0 and beam.indicate.call_count == 2


def test_model_can_signal_without_map_request():
    sup, pose, s, beam = road()
    b = Indicators()
    sup.plan.details["desire_state"] = [0.1, 0.01, 0.01, 0.83, 0.01, 0.01, 0.01, 0.02]
    b.update(sup, s, pose, beam)
    beam.indicate.assert_not_called()
    b.update(sup, s, Pose(10.2, pose.pos, pose.rotation, 14.0), beam)
    beam.indicate.assert_called_once_with(1, automatic=True)
    s.indicators = 1
    sup.planning = False
    b.update(sup, s, Pose(10.4, pose.pos, pose.rotation, 14.0), beam)
    beam.indicate.assert_called_with(0, automatic=True)


def test_web_cues_are_tied_to_real_engagements():
    a = []
    cues = CockpitCues(a.append)
    sup = Supervisor({})
    for mode in [Mode.MANUAL, Mode.STANDBY, Mode.AUTO, Mode.STANDBY, Mode.AUTO, Mode.TAKEOVER]:
        sup.owned = mode not in (Mode.MANUAL, Mode.TAKEOVER)
        sup.mode = mode
        cues.update(sup, WheelState(), web=True)
    cues.close()
    assert [p.name for p in a] == ["ap-engage.wav", "ap-disengage.wav"]


@pytest.mark.parametrize("web,bench", [(False, False), (False, True), (True, False)])
def test_http_pad_cannot_control_bench_ordinary_or_paused_sessions(web, bench):
    sup = Supervisor(dict(web_drive=web))
    dash = Dashboard(sup, 0, bench=bench, web_drive=web)
    try:
        base = "http://" + dash.server.address
        page = urlopen(base, timeout=2).read().decode()
        assert "__PAD_JS__" not in page and "function updatePad" in page
        token = re.search(r"'X-Session':'([^']+)'", page)[1]

        def post(kind, value):
            with urlopen(
                Request(
                    base + "/command",
                    data=json.dumps(dict(kind=kind, value=value)).encode(),
                    headers={"X-Session": token, "Content-Type": "application/json"},
                ),
                timeout=3,
            ) as reply:
                return reply.status

        dash.latest = {"mode": "Manuel"}
        dash.web_waiting = True
        for kind, value in [("pad", packet()), ("indicator", -1)]:
            with pytest.raises(HTTPError) as err:
                post(kind, value)
            assert err.value.code == (409 if web else 403)
        if web:
            assert post("web_manual", 0) == 200 and dash.web_manual.is_set()
            dash.web_waiting = False
            assert post("pad", packet("boost")) == 200
            assert post("indicator", 1) == 200 and dash.commands.get_nowait() == ("indicator", 1)
    finally:
        dash.close()


def test_remote_panel_requires_pairing_and_does_not_disclose_the_code():
    from http.client import HTTPConnection

    sup = Supervisor({"web_drive": True})
    with pytest.raises(ValueError):
        Dashboard(sup, 0, host="0.0.0.0")
    ui = Dashboard(sup, 0, web_drive=True, host="0.0.0.0")
    try:
        assert ui.server.server_address[0] == "0.0.0.0"
        port = ui.server.server_port
        code = json.load(urlopen(f"http://127.0.0.1:{port}/network", timeout=3))["code"]

        def request(path, method="GET", body=None, **headers):
            c = HTTPConnection("127.0.0.2", port, timeout=3)
            try:
                c.request(method, path, body, headers)
                r = c.getresponse()
                return r.status, r.read(), r.getheader("Set-Cookie")
            finally:
                c.close()

        status, page, _ = request("/")
        assert status == 200 and b"Connecter cet appareil" in page and code.encode() not in page
        for path in ("/state", "/graph", "/network", "/camera/wide", "/replay/list"):
            assert request(path)[0] == 403
        assert request("/network", Host=f"127.0.0.1:{port}")[0] == 403
        assert request("/command", "POST", "{}")[0] == 403
        headers = {"X-Apex-Pair": "1", "Content-Type": "application/json"}
        result, _, cookie = request("/pair", "POST", json.dumps({"code": code}), **headers)
        assert result == 200 and "HttpOnly" in cookie and "SameSite=Strict" in cookie
        cookie = cookie.split(";")[0]
        assert request("/state", Cookie=cookie)[0] == 200
        assert request("/network", Cookie=cookie)[0] == 404
        assert request("/state", Cookie=cookie, Host="example.org")[0] == 403
        assert request("/command", "POST", "{}", Cookie=cookie)[0] == 403
    finally:
        ui.close()


def test_lane_change_does_not_fight_to_recentre_the_departure_lane():
    from apex.control import Plan, Tracker
    from apex.spring import T
    from apex.types import Prediction

    sup, pose, _, _ = road()
    d = sup.plan.details
    d["lanes"] = (np.array(d["lanes"]) - 0.5).tolist()
    d["speed"] = [14.0] * 33
    line = Plan(
        pose, Prediction(np.column_stack((T * 14, T * 0, T * 0)), action=(-0.5, 0.0), details=d)
    )

    def correction(changing):
        tracker = Tracker(lane_feedback=True, path_feedback=True)
        for _ in range(10):
            tracker.update(pose, line, 0.02, 0.205, changing_lane=changing, sections=())
        return tracker.correction

    assert correction(False) < -0.1
    assert correction(True) == 0.0


@pytest.mark.parametrize("sign", [1, -1])
def test_joystick_limits_both_directions_and_keeps_steering(sign):
    sup, beam, wheel, pose, sensor = manual()
    pad = sup.touchpad
    packet_0 = packet(y=sign, x=-0.45)
    assert pad.receive(packet_0)
    pose.speed = 0.0
    assert pad.read(sup, beam, wheel, pose, sensor).throttle == 1
    pose.speed = sign * 19.0 / 3.6
    approaching = pad.read(sup, beam, wheel, pose, sensor)
    assert 0 < approaching.throttle < 1 and not approaching.brake
    pose.speed = sign * 20.0 / 3.6
    assert not pad.read(sup, beam, wheel, pose, sensor).throttle
    pose.speed = sign * 60.0 / 3.6
    over = pad.read(sup, beam, wheel, pose, sensor)
    assert not over.throttle and 0 < over.brake < 1
    assert over.target == 20.0 / 3.6 and over.steering == 0.45
    assert pad.receive(dict(packet_0, seq=1, y=-sign))
    assert pad.read(sup, beam, wheel, pose, sensor).brake == 1


@pytest.mark.parametrize("sign", [1, -1])
def test_joystick_brakes_on_a_descent_without_adding_unrequested_gas(sign):
    from apex.control import ElectricDrive

    sup, beam, wheel, pose, sensor = manual()
    sup.tracker.drive = ElectricDrive(force=4.0, power=70, rolling=0.16, aero=0.00025)
    sup.tracker.grade_compensation = True
    pose.speed = sign * 20 / 3.6
    pose.rotation = np.eye(3)
    pose.rotation[2, 0] = -sign * 0.12
    start = packet(y=sign)
    pad = sup.touchpad
    assert pad.receive(start)
    downhill = pad.read(sup, beam, wheel, pose, sensor)
    assert not downhill.throttle and downhill.brake > 0
    pose.rotation[2, 0] *= -1
    pose.speed = sign * 15 / 3.6
    assert pad.receive(dict(start, seq=1, y=0))
    assert not pad.read(sup, beam, wheel, pose, sensor).throttle
