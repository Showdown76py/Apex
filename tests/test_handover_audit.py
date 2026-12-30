"""Event ordering in real and simulated rolling handover reports."""

from apex.supervision import Mode
from scripts.audit_handover import summarize


def tick(t, mode=Mode.STANDBY, angle=0.0, speed=10.0, **kw):
    w = dict(
        steering_deg=angle,
        connected=True,
        armed=mode in (Mode.STANDBY, Mode.AUTO),
        synchronizing=mode == Mode.STANDBY,
        sample_time=t,
        pulse_count=0,
    )
    w.update(kw)
    return dict(
        event="tick",
        sensor=dict(
            t=t,
            vel=[speed, 0.0, 0.0],
            forward=[1.0, 0.0, 0.0],
            steering_deg=angle,
            throttle=0.0,
            brake=0.0,
        ),
        mode=mode,
        wheel=w,
        status="Activation en roulant · conduite manuelle",
        cmd=dict(steering=0.1, brake=0.0) if mode == Mode.AUTO else None,
    )


def test_roll_report_distinguishes_acquisition_from_old_armed_counter():
    report = summarize(
        [
            dict(event="initial", steering_lock=450.0),
            tick(4.0, Mode.MANUAL, 5.0),
            tick(4.05, Mode.MANUAL, 40.0),
            tick(4.1, armed=False, pulse_count=17),
            tick(4.3),
            tick(4.5, Mode.AUTO, 44.0, 9.0),
        ]
    )
    (r,) = report["rolling"]
    assert r["duration_ms"] == 400 and r["request_kmh"] == 36.0 and r["kmh"] == 32.4
    assert r["pending_armed"] and not r["pending_commands"] and not r["pending_pulses"]
    assert r["armed"] and not r["synchronizing"] and not r["virtual"]
    assert r["angle_step"] == 1.0 and r["at"] == 0.1
    assert report["manual"][0]["game_span"] == 35.0


def test_rejected_button_and_recording_gap_cannot_be_scored_as_success():
    report = summarize(
        [
            tick(0.0),
            tick(0.05, Mode.TAKEOVER),
            tick(0.1),
            tick(0.4, Mode.AUTO),
            tick(0.5),
            {"event": "interruption"},
            tick(0.51, Mode.AUTO),
            tick(0.6),
        ]
    )
    assert [r["result"] for r in report["rolling"]] == [
        Mode.TAKEOVER,
        "Incomplet",
        "Incomplet",
        "Incomplet",
    ]
    assert all("kmh" not in r for r in report["rolling"])


def test_simulated_wheel_and_preparation_commands_are_marked():
    start = tick(0.0, virtual=True, pulse_count=1)
    start["cmd"] = dict(steering=0.0, brake=0.2)
    start["sensor"]["brake"] = 0.1
    report = summarize(
        [
            start,
            tick(0.1, Mode.AUTO, virtual=True),
            tick(0.2, Mode.MANUAL, virtual=True),
            tick(0.25, Mode.MANUAL, virtual=True),
        ]
    )
    (r,) = report["rolling"]
    assert r["pending_commands"] == r["pending_pulses"] == 1 and r["pending_brake"] == 0.1
    assert r["virtual"] and not report["manual"]
