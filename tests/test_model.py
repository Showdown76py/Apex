from dataclasses import replace

import numpy as np
import pytest

from apex.history import OFFSETS, History
from apex.model import CAMERAS, CHECKPOINT, limit_allocator, pack_sample, pack_vqa
from apex.types import Observation, Pose, Prediction

torch = pytest.importorskip("torch")
pytest.importorskip("alpamayo2_edge")
NVLABS_FIXTURE = CHECKPOINT.parent / "alpamayo2-edge/tests/test_physical_aiavdataset.py"


def observation():
    images = {}
    timestamps = {}
    for camera_id, name in CAMERAS.items():
        offsets = OFFSETS[name]
        images[name] = np.full((len(offsets), 32, 64, 3), camera_id, np.uint8)
        images[name][:, :, :, 1] = np.arange(len(offsets))[:, None, None]
        timestamps[name] = 4 + np.array(offsets)
    timestamps["cross_right"][0] -= 0.017
    return Observation(
        4.0,
        images,
        np.zeros((20, 3)),
        np.repeat(np.eye(3)[None], 20, axis=0),
        "Turn right in 30m",
        timestamps,
    )


def test_official_edge_contract_and_real_capture_times():
    from alpamayo2_edge.sample import validate_sample

    sample = pack_sample(observation())
    validate_sample(sample)
    frames = sample["image_frames"]
    assert frames.shape == (22, 1, 3, 32, 64)
    assert frames.is_contiguous()
    assert (
        sample["camera_indices"].tolist()
        == [0] * 3 + [1] * 5 + [2] * 3 + [3] * 3 + [5] * 3 + [6] * 5
    )
    assert frames[:, 0, 0, 0, 0].tolist() == sample["camera_indices"].tolist()
    assert frames[3:8, 0, 1, 0, 0].tolist() == list(range(5))
    assert sample["absolute_timestamps"][8].item() == 2_983_000
    assert sample["absolute_timestamps"][-5:].tolist() == [
        2000000,
        3000000,
        3500000,
        3900000,
        4000000,
    ]
    assert sample["nav_text"] == ["Turn right in 30m"]
    assert pack_sample(replace(observation(), navigation=None))["nav_text"] == ["Continue straight"]


@pytest.mark.parametrize("failure", ["time", "corrupt", "reflection", "ego", "nav", "camera"])
def test_bad_input_rejected_before_sampling(failure):
    obs = observation()
    if failure == "time":
        obs.timestamps["rear_right"][0] += 0.2
    elif failure == "corrupt":
        obs.xyz[0, 1] = np.nan
    elif failure == "reflection":
        obs.rotations[3, 0, 0] = -1
    elif failure == "ego":
        obs.xyz[-1, 0] = 10
    elif failure == "nav":
        obs = replace(obs, navigation="<|traj_history|>")
    else:
        obs.images["front_tele"] = obs.images["front_tele"][:-1]
    with pytest.raises(ValueError):
        pack_sample(obs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_grouped_sdpa_matches_per_frame_attention(dtype):
    from types import SimpleNamespace

    from transformers.models.cosmos3_edge.modeling_cosmos3_edge import Cosmos3EdgeVisionAttention

    from apex.vision_sdpa import batch_vision

    cfg = SimpleNamespace(
        hidden_size=64, num_attention_heads=4, attention_dropout=0.0, _attn_implementation="sdpa"
    )
    layer = Cosmos3EdgeVisionAttention(cfg).eval().to(dtype=dtype)
    model = SimpleNamespace(vlm=SimpleNamespace(model=SimpleNamespace(visual=layer)))
    raw = layer.forward
    restore = batch_vision(model)
    with torch.inference_mode():
        for lengths in [[8] * 3 + [16] * 5 + [8] * 9 + [16] * 5, [3, 5, 1, 3], [4] * 24]:
            cu = torch.tensor([0] + lengths).cumsum(0)
            data = torch.randn(sum(lengths), 64, dtype=dtype)
            expected = raw(data, cu)
            torch.testing.assert_close(layer(data, cu), expected)
            torch.testing.assert_close(layer(-data, cu), raw(-data, cu))
            # A perturbation to one frame must not leak into another batch lane.
            before = layer(data, cu)
            data[: lengths[0]] += 1
            after = layer(data, cu)
            assert torch.equal(before[lengths[0] :], after[lengths[0] :])
            assert not torch.equal(before[: lengths[0]], after[: lengths[0]])
    restore()
    assert layer.forward == raw


@pytest.mark.skipif(
    not CHECKPOINT.is_dir() or not NVLABS_FIXTURE.is_file(),
    reason="Local Edge tokenizer and NVlabs fixture required",
)
def test_moving_fixture_and_cached_processor_match_nvlabs():
    from scripts.benchmark_model import compare_inputs, fixture

    source = fixture()
    ids = source["camera_indices"].numpy()
    images = source["image_frames"][:, 0].permute(0, 2, 3, 1).numpy()
    stamps = source["absolute_timestamps"].numpy() / 1e6
    obs = Observation(
        source["t0_us"] / 1e6,
        {name: images[ids == key] for key, name in CAMERAS.items()},
        source["ego_history_xyz"][0].numpy(),
        source["ego_history_rot"][0].numpy(),
        source["nav_text"][0],
        {name: stamps[ids == key] for key, name in CAMERAS.items()},
    )
    packed = pack_sample(obs)
    assert packed["nav_text"] == source["nav_text"]
    for key in packed.keys() - {"nav_text"}:
        torch.testing.assert_close(packed[key], source[key], rtol=0, atol=0)

    comparison = compare_inputs(packed)
    assert comparison["image_count"] == 22
    assert comparison["ego_poses"] == 20


@pytest.mark.skipif(not NVLABS_FIXTURE.is_file(), reason="NVlabs pose fixture required")
def test_world_to_ego_history_matches_nvlabs_on_rotated_inclined_vehicle():
    import runpy

    from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset

    dataset = runpy.run_path(str(NVLABS_FIXTURE))["Dataset"]()
    expected = load_physical_aiavdataset("clip-123", nav_text="Turn left", avdi=dataset)
    times = np.arange(3_100_000, 5_100_001, 20_000)
    world = dataset.ego(times).pose
    history = History()
    frames = {name: np.zeros((4, 8, 3), np.uint8) for name in CAMERAS.values()}
    for index, timestamp in enumerate(times):
        pose = Pose(
            timestamp / 1e6, world.translation[index], world.rotation[index].as_matrix(), 0.0
        )
        history.push(pose)
        if index % 5 == 0:
            history.capture(frames)
    actual = pack_sample(history.build("Turn left"))
    for field in ("ego_history_xyz", "ego_history_rot"):
        torch.testing.assert_close(actual[field], expected[field], atol=1e-6, rtol=0)


def test_benchmark_reports_displacement_in_metres():
    from scripts.benchmark_model import compare_predictions

    clean = Prediction(np.zeros((64, 3)))
    shifted = Prediction(clean.xyz.copy(), "other")
    shifted.xyz[-1] = [3, 4, 0]
    assert compare_predictions(clean, shifted) == {
        "same_text": False,
        "same_xyz": False,
        "mean_delta_m": 5 / 64,
        "max_delta_m": 5.0,
        "final_delta_m": 5.0,
    }


def test_allocator_limit_in_mib(monkeypatch):
    from types import SimpleNamespace

    calls = []
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=16 * 2**30)
    )
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device: calls.append((fraction, device)),
    )
    limit_allocator(8192)
    limit_allocator(20000)
    for bad in (False, 0, -1, 0.1, "8000"):
        with pytest.raises(ValueError):
            limit_allocator(bad)
    assert calls == [(0.5, 0), (1.0, 0)]


@pytest.mark.parametrize("causal", [True, False])
def test_expanded_prefill_respects_prefix_mask_and_cache(causal):
    from types import SimpleNamespace

    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import sdpa_mask

    from apex.vision_sdpa import expand_prefill

    config = SimpleNamespace(_attn_implementation="sdpa")
    text = SimpleNamespace(config=config)
    model = SimpleNamespace(vlm=SimpleNamespace(model=SimpleNamespace(language_model=text)))
    expand_prefill(model)
    layer = SimpleNamespace(num_key_value_groups=2, is_causal=True, training=False)
    actual = AttentionInterface()[config._attn_implementation]
    assert AttentionMaskInterface()[config._attn_implementation] is sdpa_mask
    assert AttentionInterface()["sdpa"] is sdpa_attention_forward
    with torch.inference_mode():
        for length, seen, masked in [(24, 0, False), (2, 8, True), (1, 16, False)]:
            query = torch.randn(1, 4, length, 32)
            key, value = torch.randn(2, 1, 2, length + seen, 32)
            mask = (
                torch.ones(length, length + seen, dtype=torch.bool).tril(seen) if masked else None
            )
            args = (layer, query, key, value, mask)
            expected = sdpa_attention_forward(*args, scaling=0.25, is_causal=causal)
            test = actual(*args, scaling=0.25, is_causal=causal)
            torch.testing.assert_close(test, expected)


def test_vqa_profile_is_separate_from_driving():
    from alpamayo2_edge.sample import validate_vqa_sample

    stamps = np.array([3.70, 3.80, 3.90, 4.00])
    images = {name: np.zeros((4, 32, 64, 3), np.uint8) for name in CAMERAS.values()}
    raw = pack_vqa(images, stamps)
    validate_vqa_sample(raw)
    assert raw["absolute_timestamps"].tolist() == [3700000, 3800000, 3900000, 4000000] * 6
    assert "nav_text" not in raw and "ego_history_xyz" not in raw
    with pytest.raises(ValueError):
        pack_vqa(observation().images, stamps)
    with pytest.raises(ValueError):
        pack_vqa(images, stamps[:3])
