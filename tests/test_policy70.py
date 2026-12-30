"""Tests CPU de l'audit hors ligne, sans télémétrie active ni pilote matériel."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from apex.spring_runtime import SpringRuntime
from scripts import audit_policy70 as audit


@pytest.mark.skipif(os.environ.get("APEX_TEST_SPRING_CPU") != "1", reason="opt-in full CPU model")
def test_full_onnx_queues():
    audit.marked_queues(audit.CpuRuntime(), 16)


def shifted(feed, y, hidden):
    return dict(
        outputs=y,
        next_state_img_q=np.concatenate(
            (feed["state_img_q"][:, 1:], feed["new_img"][:, None]), axis=1
        ),
        next_state_feat_q=np.concatenate((feed["state_feat_q"][1:], y[None, :, hidden])),
        next_state_desire_q=np.concatenate(
            (feed["state_desire_q"][1:], feed["desire"][None, None])
        ),
    )


@pytest.mark.parametrize("corruption", ["none", "alias", "mutation", 119, 31, 95])
def test_probe_catches_overwrites(monkeypatch, corruption):
    # Conserver la longueur des files et utiliser de petites images factices.
    specs = dict(
        audit.INPUTS,
        new_img=((2, 1, 1, 1), np.uint8),
        state_img_q=((2, 5, 1, 1, 1), np.uint8),
        state_feat_q=((128, 1, 2), np.float32),
    )
    monkeypatch.setattr(audit, "INPUTS", specs)
    hidden = slice(0, 2)

    def simulate(feed):
        out = shifted(feed, np.array([[0.1, 0.2]], np.float32), hidden)
        if corruption == "alias":
            out["next_state_desire_q"] = feed["state_desire_q"]
        elif corruption == "mutation":
            feed["state_desire_q"][0] = 0.0
        elif isinstance(corruption, int):
            key = "next_state_feat_q" if corruption == 95 else "next_state_desire_q"
            out[key][corruption] = out[key][corruption + 1]
        return out

    runtime = SimpleNamespace(
        state_pairs=SpringRuntime.state_pairs, run=simulate, output_slices={"hidden_state": hidden}
    )
    if corruption == "none":
        audit.marked_queues(runtime, 3)
    else:
        with pytest.raises(AssertionError):
            audit.marked_queues(runtime, 1)


def plans(n, pulse_at=0):
    return [
        dict(
            t=i * 0.05,
            metrics=dict(frames=i + 1),
            details=dict(pulse=int(i == pulse_at), probs=[]),
            action=[0.0, 0.0],
        )
        for i in range(n)
    ]


def test_window_includes_old_desires_and_respects_resets():
    seq = plans(200, 15)
    assert audit.window(seq, 6.0, 0.11) == (15, 120, 123)
    seq[122]["metrics"]["frames"] = 1
    assert audit.window(seq, 6.0, 0.11) == (15, 120, 122)
    assert audit.window(seq, 7.0, 0.11)[0] >= 122
    with pytest.raises(ValueError):
        audit.window(seq, 20.0, 0.1)


def test_lag_wrap_and_inactive_intervals():
    t = np.arange(1000) * 0.01
    signal = np.sin(2 * t) * np.sin(0.8 * t)
    omega = np.roll(signal, 9)
    yaw = 3.13 + np.r_[0.0, np.cumsum((omega[1:] + omega[:-1]) * 0.005)]
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    auto = (t < 4.0) | (t > 6.0)
    ticks = np.column_stack((t, t * 0 + 10.0, yaw, np.where(auto, signal, np.nan), auto))
    assert audit.motion_lag(ticks)["lag_ms"] == 90
    ticks[:, -1] = 0.0
    assert audit.motion_lag(ticks) is None


def test_epipolar_error_selects_synchronised_observations():
    points = np.array([[16.0, 3.0, 1.0], [22.0, -2.0, -2.0], [12.0, -3.0, 0.5]])
    eye = np.repeat(np.eye(3)[None], 2, axis=0)
    first = np.zeros((2, 3)), eye
    second = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]), eye

    def project(xyz):
        return [256.0, 151.8] - 455 * xyz[:, 1:] / xyz[:, :1]

    error = audit.bearing_error(first, second, project(points), project(points - [1.0, 0.0, 0.0]))
    assert error[0] < 1e-8 and error[1] > 1.0


def test_rgb_crops_match_warping_full_yuv_planes():
    """Projection et ordre des six plans selon tinygrad 9ae5c0b."""
    import cv2

    from apex.beam import spring_crops

    rgb = np.random.default_rng(42).integers(256, size=(608, 1024, 3), dtype=np.uint8)
    packed = audit.pack(spring_crops(rgb))
    yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)
    for i, (focal, cy) in enumerate(((910.0, 47.6), (455.0, 151.8))):
        y, x = np.indices((256, 512))
        u = 512 + (x - 256) * 910 / focal
        v = 304 + (y - cy) * 910 / focal
        luma = yuv[np.rint(v).astype(int), np.rint(u).astype(int)]
        chroma = yuv[608:].reshape(2, 304, 512)
        uv = chroma[:, np.rint(v[::2, ::2] / 2).astype(int), np.rint(u[::2, ::2] / 2).astype(int)]
        expected = np.stack(
            [luma[::2, ::2], luma[1::2, ::2], luma[::2, 1::2], luma[1::2, 1::2], *uv]
        )
        np.testing.assert_array_equal(packed[i], expected)


@pytest.mark.usefixtures("openpilot_checkout")
def test_replay_removes_exactly_one_pulse_and_keeps_visual_history(monkeypatch):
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
    offsets = np.cumsum([0, *widths.values()])
    slices = {key: slice(offsets[i], offsets[i + 1]) for i, key in enumerate(widths)}

    class Fake(SpringRuntime):
        def __init__(self):
            self.output_slices = slices

        def run(self, feed):
            y = np.zeros((1, offsets[-1]), np.float32)
            y[0, slices["hidden_state"]] = feed["new_img"][0, 0, 0, 0]
            y[0, slices["action"].start] = feed["state_desire_q"].sum() + feed["desire"].sum()
            return shifted(feed, y, slices["hidden_state"])

    def frame(folder, t, delay):
        assert delay == 0.06
        return np.full(audit.INPUTS["new_img"][0], round(20 * t), np.uint8)

    monkeypatch.setattr(audit, "frame", frame)
    seq = plans(8, 1)
    seq[4]["details"]["pulse"] = 2
    cfg = dict(model=dict(realtime=True), beam=dict(image_delay_s=0.06))
    rows = list(audit.replay(None, cfg, np.zeros((2, 1)), seq, Fake(), 0.2, 0.15, [0, 3], step=0.1))
    assert [r["A"][0] for r in rows] == [2.0, 2.0]
    assert [r["B"][0] for r in rows] == [1.0, 1.0]
    assert [r["C"][0] for r in rows] == [2.0, 2.0]


@pytest.mark.parametrize("code", range(1, 7))
def test_persistent_direction_lives_in_the_real_desire_window(code):
    from apex.cadence import Cadence
    from apex.spring import Sample, Springbok
    from apex.spring_runtime import INPUTS

    model = object.__new__(Springbok)
    model.retain_turn = True
    model.last_maneuver = None
    model.prev_desire = 0
    key = (9, 41, code)
    cadence = Cadence()
    # Do not assume a frame rate or invent a timer. Model input shape
    # determines when a pending turn has left the policy's view.
    frames = INPUTS["state_desire_q"][0][0]
    sent = []
    for i in [*range(frames + 1), frames + 3, frames + 4]:
        s = Sample(i / 20, {}, 1, code, key) if i != 20 else Sample(i / 20, {}, 1)
        state = cadence.inputs(s.t)
        pulse = model._pulse(s, state)
        if pulse:
            assert not state["state_desire_q"][:, 0, code].any()
            model.last_maneuver = s.maneuver
            sent.append(i)
        model.prev_desire = s.desire
        raw = {"next_" + k: v for k, v in state.items()}
        raw["next_state_desire_q"] = state["state_desire_q"].copy()
        raw["next_state_desire_q"][-1] = 0.0
        if pulse:
            raw["next_state_desire_q"][-1, 0, pulse] = 1.0
        cadence.push(s.t, raw)
    assert sent == ([0, frames + 3] if code in (1, 2) else [0])
    assert model._pulse(Sample(10.0, {}, 1, code, (9, 42, code)), state) == code
    assert model._pulse(Sample(10.0, {}, 1), state) == 0
    model.retain_turn = False
    assert model._pulse(Sample(10.0, {}, 1, code, key), {}) == 0


@pytest.mark.parametrize("code", range(1, 7))
def test_held_turn_can_be_renewed_if_stopped_but_not_while_taking_it(code):
    from apex.spring import Sample, Springbok

    model = object.__new__(Springbok)
    model.retain_turn = "standstill"
    model.prev_desire = code
    key = (3, 49, code)
    model.last_maneuver = key
    state = {"state_desire_q": np.zeros((132, 1, 8))}
    assert model._pulse(Sample(0.0, {}, 1, code, key), state) == 0
    assert model._pulse(Sample(1.0, {}, 1, code, key, True), state) == (
        code if code in (1, 2) else 0
    )
    state["state_desire_q"][0, 0, code] = 1.0
    assert not model._pulse(Sample(2.0, {}, 1, code, key, True), state)
    assert model._pulse(Sample(3.0, {}, 1, code, (3, 73, code)), state) == code


def test_invalid_turn_mode_cannot_silently_repeat():
    from apex.spring import Springbok

    with pytest.raises(ValueError, match="rappel"):
        Springbok(retain_turn="false")


@pytest.mark.parametrize("code", [1, 2])
def test_turn_renewal_uses_geometry_without_revoking_a_new_turn(code):
    from apex.spring import Sample, Springbok

    m = object.__new__(Springbok)
    m.retain_turn = "approach"
    m.prev_desire = code
    key = m.last_maneuver = (4, 9, code)
    queues = {"state_desire_q": np.zeros((132, 1, 8))}
    assert m._pulse(Sample(0.0, {}, 2, code, key, False, True), queues) == code
    assert m._pulse(Sample(0.1, {}, 2, code, key, True, True), queues) == code
    assert not m._pulse(Sample(0.2, {}, 2, code, key, True, False), queues)
    assert not m._pulse(Sample(0.3, {}, 2, code, key, False, False), queues)
    assert m._pulse(Sample(0.4, {}, 2, code, (4, 8, code)), queues) == code
