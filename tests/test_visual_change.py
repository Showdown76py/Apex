"""Offline visual-response comparisons. Uses no device and no model weights."""

import json
from copy import deepcopy

import pytest

from scripts.audit_visual_change import Exposure, compare, recorded


class Memory:
    def __init__(self):
        self.value = 0
        self.conditions = []

    def observe(self, entry, images):
        self.value += 10 * images["wide"] + images["narrow"]
        self.conditions.append((entry.t, entry.pulse))
        return self.value

    def branch(self):
        return deepcopy(self)


def test_same_history_and_independent_camera_comparisons():
    before = [Exposure(1, 0.0, 0.0, 1, 1, -1.0), Exposure(2, 0.05, 0.05, 1, 0, -0.8)]
    after = [Exposure(3, 0.1, 0.1, 1, 0, 0.2), Exposure(4, 0.15, 0.15, 1, 0, 0.5)]
    model = Memory()
    r = compare(model, before, after, lambda q: dict(wide=q.stamp, narrow=q.stamp))
    assert model.value == 33 and model.conditions == [(0.0, 1), (0.05, 0)]
    assert r["preceding"]["replay"] == 33
    a, b = r["samples"]
    assert a["live"] == 66 and b["live"] == 110
    assert a["hold_wide"] == 56 and b["hold_wide"] == 80
    assert a["hold_narrow"] == 65 and b["hold_narrow"] == 107
    assert a["hold_both"] == 55 and b["hold_both"] == 77
    assert b["logged"] == 0.5 and b["desire"] == "turnLeft" and b["pulse"] == 0


@pytest.mark.parametrize("missing", ["", "wide", "narrow", "gap"])
def test_match_exposure_to_recorded_camera_time(tmp_path, missing):
    base = tmp_path / "frames"
    base.mkdir()
    events = [
        dict(event="config", config=dict(beam=dict(image_delay_s=0.06), model=dict(realtime=True))),
        dict(event="tick", sensor=dict(t=10.0)),
    ]
    for i in range(12):
        if missing == "gap" and 2 <= i <= 7:
            continue
        for key in ("narrow", "wide"):
            if i != 6 or missing != key:
                (base / f"{10000000 + i * 50000}-{key}.jpg").touch()
        events.append(
            dict(
                event="plan",
                t=10.0 + 0.05 * i - 0.06,
                accepted=True,
                action=[0.0, 0.1 * i],
                details=dict(desire="turnLeft", pulse=int(i == 1)),
            )
        )
    (tmp_path / "drive.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    if missing:
        with pytest.raises(ValueError):
            recorded(tmp_path, 0.29, 0.26, 0.26)
        return
    cfg, b, a = recorded(tmp_path, 0.29, 0.26, 0.26)
    assert cfg == {"realtime": True}
    assert b[-1].stamp == 10250000 and b[0].pulse == 1
    assert a[0].at == pytest.approx(0.3)
    assert a[0].t == pytest.approx(10.24)


@pytest.mark.parametrize("side", [1, 2])
def test_turn_requests_replay_same_images_on_independent_clocks(side):
    from types import SimpleNamespace

    from scripts.audit_visual_change import compare_turn

    class Probe:
        def __init__(self):
            self.inputs = []

        def predict(self, sample):
            self.inputs.append(sample)
            return SimpleNamespace(
                action=(0.0, sample.desire + sample.images["wide"] * 0.01),
                details=dict(direct_long_accel=sample.desire, pulse=int(sample.desire != 0)),
            )

    engines = {k: Probe() for k in ("neutral", "early", "late")}
    entries = [Exposure(i, i / 4.0, i / 4.0 - 0.06, 0, 0, -1.0) for i in range(7)]
    r = compare_turn(
        engines,
        entries[:4],
        entries[4:],
        lambda e: dict(wide=e.stamp, narrow=-e.stamp),
        1.0,
        side,
        0.5,
    )
    assert r["maximum"]["before"]["neutral"] == 0.03
    assert r["maximum"]["after"]["late"] == side + 0.06
    assert [s.desire for s in engines["early"].inputs] == [side] * 7
    assert [s.desire for s in engines["late"].inputs] == [0] * 2 + [side] * 5
    assert all(not s.desire and s.maneuver is None for s in engines["neutral"].inputs)
    for i, rec in enumerate(r["samples"]):
        assert rec["logged"] == -1.0
        assert rec["late"]["pulse"] == int(i >= 2)
        assert all(
            v.inputs[i].images is engines["neutral"].inputs[i].images
            and v.inputs[i].t == entries[i].t
            for v in engines.values()
        )
    for bad_side, lead in ((0, 0.5), (side, 1.0), (side, 0.0)):
        with pytest.raises(ValueError):
            compare_turn(engines, entries[:4], entries[4:], None, 1.0, bad_side, lead)
