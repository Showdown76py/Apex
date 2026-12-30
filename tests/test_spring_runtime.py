import base64
import hashlib
import os
import pickle

import numpy as np
import pytest

from apex.spring_runtime import (
    CHECKPOINT,
    INPUTS,
    OUTPUTS,
    SpringRuntime,
    _read_slices,
    verify_file,
)


def zeros(specs):
    return {name: np.zeros(shape, dtype) for name, (shape, dtype) in specs.items()}


def metadata(slices):
    encoded = base64.b64encode(pickle.dumps(slices)).decode()
    return dict(model_checkpoint=CHECKPOINT, output_slices=encoded)


def test_springbok_file_validation_rejects_lfs_pointer(tmp_path):
    path = tmp_path / "weights.onnx"
    expected = hashlib.sha256(b"onnx").hexdigest()
    with pytest.raises(FileNotFoundError):
        verify_file(path, expected)
    path.write_bytes(b"version https://git-lfs.github.com/spec/v1")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_file(path, expected)
    path.write_bytes(b"onnx")
    verify_file(path, expected)


def test_checkpoint_and_slices_are_checked():
    slices = dict(prefix=slice(0, 2062), action=slice(2062, 2066), rest=slice(2066, 18452))
    assert _read_slices(metadata(slices)) == slices
    with pytest.raises(ValueError, match="checkpoint"):
        _read_slices({**metadata(slices), "model_checkpoint": "unrelated"})
    with pytest.raises(ValueError, match="slice"):
        _read_slices(metadata({**slices, "action": slice(2061, 2066)}))
    with pytest.raises(ValueError, match="type"):
        _read_slices(metadata({"action": complex(1, 2)}))


def test_runtime_contract_and_nonfinite_guard():
    class FakeSession:
        bad = False

        def run(self, names, feed, options=None):
            assert feed.keys() == INPUTS.keys()
            if options is not None:
                assert names == ["outputs"]
            result = zeros(OUTPUTS)
            if self.bad:
                result["outputs"][0, 2062] = np.nan
            return [result[name] for name in names]

    rt = SpringRuntime.__new__(SpringRuntime)
    rt.session = FakeSession()
    rt._current_options = object()
    assert rt.warmup() is None
    inputs = zeros(INPUTS)
    assert rt.run(inputs)["outputs"].shape == (1, 18452)
    assert rt.current(inputs).shape == (1, 18452)
    with pytest.raises(ValueError, match="inputs"):
        rt.current({})
    with pytest.raises(ValueError, match="inputs"):
        rt.run({})
    with pytest.raises(ValueError, match="action_t"):
        rt.run({**inputs, "action_t": np.zeros((1, 2), np.float64)})
    with pytest.raises(ValueError, match="desire"):
        rt.run({**inputs, "desire": np.zeros((1, 8), np.float32)})
    rt.session.bad = True
    with pytest.raises(FloatingPointError):
        rt.run(inputs)
    with pytest.raises(FloatingPointError):
        rt.current(inputs)


def test_desire_replay_isolates_each_recurrent_branch():
    from apex.spring import Sample
    from apex.types import Prediction
    from scripts.bench_springbok_desires import compare, measurements

    class Fake:
        prev_desire = 0
        state = {"history": np.array([0])}

        def predict(self, sample):
            self.state["history"] += 1 + sample.desire
            return Prediction(
                np.zeros((33, 3)),
                action=(float(self.state["history"][0]), 0.0),
                details={"pulse": sample.desire},
            )

    model = Fake()
    seq = [Sample(i / 20, {}, 1) for i in range(43)]
    results = compare(model, seq[:2], seq[2:])
    assert model.state["history"][0] == 2
    np.testing.assert_array_equal(results["none"][0], results["repeat_none"][0])
    assert measurements(results)["laneChangeRight"]["peak_abs_delta_action_mps2"] == [4.0, 0.0]


@pytest.mark.skipif(
    os.environ.get("APEX_TEST_SPRING_CUDA") != "1", reason="opt-in CUDA integration"
)
def test_cuda_recurrent_contract():
    rt = SpringRuntime()
    inputs = zeros(INPUTS)
    inputs["traffic_convention"][:] = [1, 0]
    inputs["action_t"][:] = [0.175, 0.575]
    for i in range(6):
        inputs["new_img"].fill(90 + i)
        inputs["desire"][3] = float(i == 1)
        outputs = rt.run(inputs)
        np.testing.assert_array_equal(rt.current(inputs), outputs["outputs"])
        for key, name in rt.state_pairs.items():
            axis = 1 if key == "state_img_q" else 0
            old, new = inputs[key], outputs[name]
            assert new.dtype == old.dtype and new.shape == old.shape
            np.testing.assert_array_equal(
                np.moveaxis(old, axis, 0)[1:], np.moveaxis(new, axis, 0)[:-1]
            )
            inputs[key] = new
        np.testing.assert_array_equal(inputs["state_img_q"][:, -1], inputs["new_img"])
        np.testing.assert_array_equal(inputs["state_desire_q"][-1, 0], inputs["desire"])
        np.testing.assert_array_equal(
            inputs["state_feat_q"][-1], outputs["outputs"][:, rt.output_slices["hidden_state"]]
        )


def test_compact_rejects_an_unsampled_queue_and_full_state_output():
    from apex.spring import Springbok
    from apex.spring_runtime import COMPACT_INPUTS

    rt = SpringRuntime.__new__(SpringRuntime)
    rt.compact = True
    with pytest.raises(ValueError, match="state_img_q"):
        rt.current(zeros(INPUTS))
    with pytest.raises(RuntimeError, match="current"):
        rt.run(zeros(COMPACT_INPUTS))
    for options in (
        dict(realtime=False, current_only=True),
        dict(realtime=True, current_only=False),
    ):
        with pytest.raises(ValueError, match="current_only"):
            Springbok(runtime=rt, **options)


@pytest.mark.skipif(
    os.environ.get("APEX_TEST_SPRING_CUDA") != "1", reason="opt-in CUDA integration"
)
def test_compact_current_matches_full_state_including_hidden_on_cuda():
    from apex.spring_runtime import COMPACT_MODEL

    if not COMPACT_MODEL.exists():
        pytest.skip("Optional compact model not installed")
    full = SpringRuntime()
    compact = SpringRuntime(compact=True)
    assert compact.output_slices == full.output_slices
    x = zeros(INPUTS)
    rng = np.random.default_rng(430)
    x["action_t"][:] = [0.175, 0.575]
    x["traffic_convention"][0, 0] = 1.0
    x["state_feat_q"][:] = rng.standard_normal(x["state_feat_q"].shape, dtype=np.float32)
    for k in ("state_img_q", "new_img"):
        x[k][:] = rng.integers(0, 256, x[k].shape, dtype=np.uint8)
    x["state_desire_q"][::19, 0, 1] = 1.0
    x["desire"][3] = 1.0
    y = full.current(x)
    sampled = dict(
        x, state_img_q=x["state_img_q"][:, 1:2].copy(), state_feat_q=x["state_feat_q"][::4].copy()
    )
    np.testing.assert_array_equal(y, compact.current(sampled))


def test_pool_after_appending_the_current_direction_without_mutating_history():
    from apex.spring_runtime import COMPACT_INPUTS, POOLED_INPUTS, pooled_inputs

    feed = zeros(COMPACT_INPUTS)
    q = feed["state_desire_q"]
    q[0, 0, 1] = 1.0
    q[4, 0, 3] = 1.0
    q[5, 0, 2] = 1.0
    q[131, 0, 6] = 1.0
    feed["desire"][5] = 1.0
    old = q.copy()
    sampled = pooled_inputs(feed)
    assert set(sampled) == set(POOLED_INPUTS)
    assert np.argwhere(sampled["amax"]).tolist() == [[0, 0, 3], [1, 0, 2], [32, 0, 5], [32, 0, 6]]
    np.testing.assert_array_equal(q, old)
    assert sampled["new_img"] is feed["new_img"]


@pytest.mark.skipif(
    os.environ.get("APEX_TEST_SPRING_CUDA") != "1", reason="opt-in CUDA integration"
)
def test_bound_cuda_buffers_match_compact_for_changing_desires_and_all_predictions():
    from apex.spring_runtime import COMPACT_INPUTS, POOLED_MODEL

    if not POOLED_MODEL.exists():
        pytest.skip("Optional model with pooled history not installed")
    base = SpringRuntime(compact=True)
    tested = SpringRuntime(compact=True, pooled=True)
    tested.warmup()
    rng = np.random.default_rng(349)
    x = zeros(COMPACT_INPUTS)
    x["action_t"][:] = [0.175, 0.575]
    x["traffic_convention"][0, 0] = 1.0
    x["state_feat_q"][:] = rng.standard_normal(x["state_feat_q"].shape, dtype=np.float32)
    previous = None
    for i in range(8):
        x["state_img_q"][:, 0] = x["new_img"]
        x["new_img"][:] = rng.integers(0, 256, x["new_img"].shape, dtype=np.uint8)
        x["state_desire_q"][i::9, 0, i] = 1.0
        x["desire"][:] = np.eye(8, dtype=np.float32)[i]
        expected = base.current(x)
        actual = tested.current(x)
        np.testing.assert_array_equal(actual, expected)
        if previous is not None:
            np.testing.assert_array_equal(*previous)
        previous = actual, expected
