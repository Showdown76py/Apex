import numpy as np
import pytest

from apex.cadence import Cadence
from apex.spring_runtime import INPUTS, STATE_PAIRS


def raw(number, desire=0):
    """Only queue tails are fresh observations. Prefixes are deliberately invalid."""
    images = np.zeros((2, 5, 1, 1, 1), np.uint8)
    images[:, -1, 0, 0, 0] = (number, 255 - number)
    features = np.full((128, 1, 1), np.nan, np.float32)
    features[-1] = number
    desires = np.zeros((132, 1, 8), np.float32)
    if desire:
        desires[-1, 0, desire] = 1.0
    return dict(
        next_state_img_q=np.broadcast_to(images, INPUTS["state_img_q"][0]),
        next_state_feat_q=np.broadcast_to(features, INPUTS["state_feat_q"][0]),
        next_state_desire_q=desires,
    )


def test_native_20hz_matches_shift_and_append_even_after_wrap():
    cadence = Cadence()
    initial = cadence.inputs(3.0)
    assert initial.keys() == STATE_PAIRS.keys()
    assert cadence.history_count == 0
    for key, value in initial.items():
        assert (value.shape, value.dtype) == INPUTS[key]
        assert value.flags.c_contiguous and not value.any()
    for i in range(1, 151):
        t = 3.0 + (i - 1) * 0.0500000024
        if i in (2, 5, 6, 12, 100, 150):
            state = cadence.inputs(t)
            for name, length in (("state_img_q", 5), ("state_feat_q", 128)):
                expected = np.maximum(0, np.arange(i - length, i))
                data = state[name]
                if name == "state_img_q":
                    np.testing.assert_array_equal(data[0, :, 3, 32, 54], expected)
                    np.testing.assert_array_equal(
                        data[1, :, 4, 17, 61], np.where(expected, 255 - expected, 0)
                    )
                else:
                    np.testing.assert_array_equal(data[:, 0, -1], expected)
            expected = np.zeros_like(state["state_desire_q"])
            for index in (1, 15, 135, 146):
                if 0 < i - index <= 132:
                    expected[index - i, 0, 2] = 1.0
            np.testing.assert_array_equal(state["state_desire_q"], expected)
        cadence.push(t, raw(i, 2 if i in (1, 15, 135, 146) else 0))
        assert cadence.history_count == i


def test_8hz_has_no_drift_and_preserves_four_frame_visual_interval():
    cadence = Cadence()
    for index in range(64):
        cadence.push(20 + index / 8, raw(index + 1, 1 if index == 60 else 0))
    state = cadence.inputs(28.0)
    # t-200ms = 27.8, nearest t=27.75, two real frames ago.
    assert state["state_img_q"][0, 1, 0, 0, 0] == 63
    assert state["state_feat_q"][-4, 0, 0] == 63
    # t-6.4s = 21.6, nearest t=21.625.
    assert state["state_feat_q"][0, 0, 0] == 14
    assert state["state_desire_q"].sum() == 1
    assert state["state_desire_q"][-10, 0, 1] == 1
    cadence.push(28.0, raw(65))
    assert cadence.history_count == 161


def test_irregular_input_chooses_real_neighbors_and_never_repeats_a_pulse():
    cadence = Cadence()
    for i, t in enumerate([0.0, 0.09, 0.16, 0.29, 0.41, 0.5]):
        cadence.push(t, raw(i + 1, 4 if t == 0.29 else 0))
    state = cadence.inputs(0.55)
    assert state["state_img_q"][0, :, 0, 0, 0].tolist() == [4, 4, 5, 5, 6]
    assert state["state_feat_q"][-5:, 0, 0].tolist() == [4, 4, 5, 5, 6]
    assert not state["state_feat_q"][:-11].any()
    assert state["state_desire_q"].sum() == 1
    assert state["state_desire_q"][-5, 0, 4] == 1
    # Committing a sample must not mutate the buffers used for that inference.
    cadence.push(0.55, raw(7))
    assert state["state_desire_q"][-5, 0, 4] == 1
    assert cadence.inputs(0.6)["state_desire_q"][-6, 0, 4] == 1


@pytest.mark.parametrize("bad_t", [1.0, 0.99, 1.251, np.nan, np.inf])
def test_discontinuity_resets_without_emitting_stale_state(bad_t):
    cadence = Cadence(max_gap=0.25)
    cadence.push(1.0, raw(1, 3))
    with pytest.raises(ValueError, match="discontinue"):
        cadence.inputs(bad_t)
    assert cadence.history_count == 0
    assert not any(arr.any() for arr in cadence.inputs(8.0).values())
    cadence.push(8.0, raw(2))
    assert cadence.history_count == 1
    cadence.reset()
    assert cadence.history_count == 0


def test_max_gap_inclusive_and_invalid_results_are_not_stored():
    cadence = Cadence(max_gap=0.25)
    cadence.push(1.0, raw(2, 1))
    assert cadence.inputs(1.25)["state_img_q"][0, 1, 0, 0, 0] == 2
    broken = raw(3)
    broken["next_state_desire_q"][-1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non fini"):
        cadence.push(1.25, broken)
    assert cadence.history_count == 0
    with pytest.raises(ValueError, match="file"):
        cadence.push(2.0, {})
    assert cadence.history_count == 0
    with pytest.raises(ValueError):
        Cadence(max_gap=0.0)


@pytest.mark.usefixtures("openpilot_checkout")
def test_realtime_adapter_calls_model_only_once_per_actual_image():
    from apex.spring import Sample, Springbok
    from apex.spring_runtime import SpringRuntime

    class CPUStub(SpringRuntime):
        def __init__(self):
            self.seen = []
            # All-zero logits suffice to exercise the actual openpilot parser.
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
            )
            self.output_slices = {key: slice(0, width) for key, width in widths.items()}

        def run(self, inputs):
            self.seen.append(inputs["state_feat_q"][-4, 0, 0])
            return dict(outputs=np.zeros((1, 18452), np.float32), **raw(len(self.seen)))

    runtime = CPUStub()
    model = Springbok(runtime=runtime, realtime=True)
    images = dict.fromkeys(("narrow", "wide"), np.zeros((256, 512, 3), np.uint8))
    for t in (1.0, 1.1, 1.2, 1.325):
        prediction = model.predict(Sample(t, images, 1))
    assert runtime.seen == [0, 0, 1, 2]
    assert prediction.details["history"] == 8
    assert model.count == 4
    with pytest.raises(ValueError, match="discontinue"):
        model.predict(Sample(1.7, images, 1))
    assert model.cadence.history_count == 0 and len(runtime.seen) == 4
    assert model.predict(Sample(1.8, images, 1)).details["history"] == 1
    assert model.predict(Sample(1.9, images, 2)).details["history"] == 1


def test_current_samples_match_recurrent_outputs_at_nonuniform_times():
    full, compact = Cadence(), Cadence()
    for i, t in enumerate((0.0, 0.045, 0.12, 0.17, 0.228, 0.299, 0.341, 0.39)):
        packet = raw(i, 2 if i in (0, 5) else 0)
        full.push(t, packet)
        tails = [
            packet["next_state_img_q"][:, -1].copy(),
            packet["next_state_feat_q"][-1].copy(),
            packet["next_state_desire_q"][-1].copy(),
        ]
        compact.push_current(t, *tails)
        for array in tails:
            array.fill(0)
        a, b = full.inputs(t + 0.04), compact.inputs(t + 0.04)
        for name in STATE_PAIRS:
            np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize("bad", ["feature", "pulse", "image", "nan"])
def test_invalid_current_entry_clears_history(bad):
    compact = Cadence()
    packet = raw(4)
    compact.push(0.0, packet)
    image = packet["next_state_img_q"][:, -1]
    feature = packet["next_state_feat_q"][-1].copy()
    pulse = packet["next_state_desire_q"][-1]
    if bad == "nan":
        feature.fill(np.nan)
    with pytest.raises(ValueError):
        compact.push_current(
            0.05,
            image[1:] if bad == "image" else image,
            feature[0] if bad == "feature" else feature,
            pulse.astype(np.float64) if bad == "pulse" else pulse,
        )
    assert compact.history_count == 0


def test_compact_inputs_equal_the_exact_onnx_gathers_with_jitter_and_gaps():
    from apex.spring_runtime import COMPACT_INPUTS

    ref = Cadence()
    opt = Cadence(compact=True)
    t = 15000.0
    for i in range(165):
        if i == 8:
            ref.reset()
            opt.reset()
        t += (0.050000002, 0.032, 0.049, 0.090, 0.037, 0.040, 0.082, 0.2)[i % 8]
        if i < 19 or i % 11 == 0 or i > 160:
            a, b = ref.inputs(t), opt.inputs(t)
            assert all(
                (v.shape, v.dtype) == COMPACT_INPUTS[k] and v.flags.c_contiguous
                for k, v in b.items()
            )
            np.testing.assert_array_equal(a["state_img_q"][:, 1:2], b["state_img_q"])
            np.testing.assert_array_equal(a["state_feat_q"][::4], b["state_feat_q"])
            np.testing.assert_array_equal(a["state_desire_q"], b["state_desire_q"])
            assert ref.history_count == opt.history_count
        packet = raw(i + 1, 1 + i % 6 if i % 17 == 0 else 0)
        ref.push(t, packet)
        opt.push_current(
            t,
            packet["next_state_img_q"][:, -1],
            packet["next_state_feat_q"][-1],
            packet["next_state_desire_q"][-1],
        )


@pytest.mark.parametrize("compact", [False, True])
def test_forgetting_a_route_keeps_only_the_visual_inputs(compact):
    q = Cadence(compact=compact)
    for i in range(10):
        q.push(i * 0.05, raw(i + 1, 2 if i == 8 else 0))
    before = {k: v.copy() for k, v in q.inputs(0.5).items()}
    assert before["state_desire_q"].any()
    q.forget_desires()
    after = q.inputs(0.5)
    assert not after["state_desire_q"].any() and q.history_count == 10
    for name in ("state_img_q", "state_feat_q"):
        assert after[name].any() and np.array_equal(before[name], after[name])
