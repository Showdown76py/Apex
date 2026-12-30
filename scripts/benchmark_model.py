"""Local Edge benchmark. Run with python -m scripts.benchmark_model."""

import argparse
import json
import runpy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from apex.history import OFFSETS
from apex.model import CHECKPOINT, Alpamayo, pack_sample
from apex.types import Observation

SOURCE = CHECKPOINT.parent / "alpamayo2-edge"


def synthetic():
    return Observation(
        2.0,
        {
            name: np.zeros((len(offsets), 320, 576, 3), np.uint8)
            for name, offsets in OFFSETS.items()
        },
        np.zeros((20, 3)),
        np.repeat(np.eye(3)[None], 20, axis=0),
        "Continue straight",
    )


def compare_predictions(reference, candidate):
    """Differences versus the same model on the same input, never road accuracy."""
    delta = np.asarray(reference.xyz, dtype=np.float64) - candidate.xyz
    if delta.shape != (64, 3) or not np.isfinite(delta).all():
        raise ValueError("Invalid prediction")
    distances = np.linalg.norm(delta, axis=1)
    return {
        "same_text": reference.reasoning == candidate.reasoning,
        "same_xyz": np.array_equal(reference.xyz, candidate.xyz),
        "mean_delta_m": float(distances.mean()),
        "max_delta_m": float(distances.max()),
        "final_delta_m": float(distances[-1]),
    }


def fixture():
    """Public NVlabs mock cameras, decoded times and moving 6-DoF ego poses."""
    from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset

    dataset = runpy.run_path(str(SOURCE / "tests/test_physical_aiavdataset.py"))["Dataset"]()
    return load_physical_aiavdataset("clip-123", nav_text="Turn left", avdi=dataset)


def compare_inputs(sample):
    """Compare every prepared tensor against NVlabs on CPU, without loading model weights."""
    from alpamayo2_edge.config import build_alpamayo2_edge_tokenizer
    from alpamayo2_edge.helper import get_processor, prepare_model_inputs
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(CHECKPOINT, local_files_only=True)
    tokenizer = build_alpamayo2_edge_tokenizer(str(CHECKPOINT))
    cached = SimpleNamespace(
        model=SimpleNamespace(config=config), processor=get_processor(tokenizer, config)
    )
    expected = prepare_model_inputs(sample, config, tokenizer)
    prepared = Alpamayo.prepare(cached, sample)
    torch.testing.assert_close(prepared, expected, rtol=0, atol=0)
    tokens = prepared["tokenized_data"]
    return {
        "same_tensors": True,
        "image_count": len(tokens["image_grid_thw"]),
        "prompt_tokens": tokens["input_ids"].shape[-1],
        "grid_thw": tokens["image_grid_thw"].tolist(),
        "image_patches": tokens["pixel_values"].shape[0],
        "ego_poses": prepared["ego_history_xyz"].shape[2],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--accel", choices=["off", "compile", "tuned"], default="off")
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument(
        "--batch-vision", action="store_true", help="Test grouped image SDPA against reference"
    )
    p.add_argument(
        "--expand-prefill",
        action="store_true",
        help="Experimental SDPA with explicit KV repetition",
    )
    p.add_argument("--max-vram-mib", type=int, help="PyTorch allocator limit in MiB")
    p.add_argument("--profile", action="store_true", help="Record phase durations with CUDA events")
    p.add_argument(
        "--prepare-only", action="store_true", help="Verify model inputs on CPU, no inference"
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--clip", action="store_true", help="PhysicalAI example (requires SDK and HF access)"
    )
    source.add_argument(
        "--fixture", action="store_true", help="NVlabs mock camera/pose loader (offline)"
    )
    source.add_argument("--replay", type=Path, help="BeamNG recorded .npz observation")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.runs < 1 or (args.max_vram_mib is not None and args.max_vram_mib < 1):
        p.error("--runs and --max-vram-mib must be positive")
    if args.expand_prefill and args.accel != "off":
        p.error("--expand-prefill is only for standard PyTorch SDPA")
    obs = None
    if args.clip:
        from alpamayo2_edge.inference import load_clip_manifest
        from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset

        sample = load_physical_aiavdataset(
            **load_clip_manifest(SOURCE / "examples/nav_samples.json")
        )
        label = "PhysicalAI-AV / NVlabs/examples/nav_samples.json"
    elif args.fixture:
        sample = fixture()
        label = "NVlabs/tests/test_physical_aiavdataset.py Dataset (synthetic)"
    elif args.replay:
        from apex.record import load_obs

        obs = load_obs(args.replay)
        sample = pack_sample(obs)
        label = str(args.replay)
    else:
        obs = synthetic()
        sample = runpy.run_path(str(SOURCE / "tests/test_inputs.py"))["raw_sample"]()
        label = "NVlabs/tests/test_inputs.py raw_sample (synthetic black)"
    standalone_fixture = obs is not None and not args.replay
    if args.prepare_only:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        checks = {label: compare_inputs(sample)}
        if standalone_fixture:
            checks["synthetic black 576x320"] = compare_inputs(pack_sample(obs))
        data = json.dumps(checks, indent=2)
        print(data)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(data, encoding="utf-8")
        return
    if not args.output:
        args.output = Path("reports/nvidia-benchmark.json")
    device = torch.cuda.get_device_name()
    report = {
        "device": device,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "dtype": args.dtype,
        "accel": args.accel,
        "batch_vision": args.batch_vision,
        "reference_source": label,
        "timed_source": "synthetic black 576x320" if standalone_fixture else label,
        "allocator_limit_mib": args.max_vram_mib,
        "torch_has_flash": torch.backends.cuda.is_flash_attention_available(),
        "free_before_mib": torch.cuda.mem_get_info()[0] / 2**20,
    }
    print(json.dumps(report), flush=True)
    started = perf_counter()
    planner = Alpamayo(accel=args.accel, dtype=args.dtype, max_vram_mib=args.max_vram_mib)
    torch.cuda.synchronize()
    report["load_s"] = perf_counter() - started
    report["weights_mib"] = torch.cuda.memory_allocated() / 2**20
    report["settings"] = planner.settings
    print(f"Loaded in {report['load_s']:.2f}s", flush=True)
    original = planner.predict_data(sample, reference=True)
    report["reference"] = {
        **planner.last_metrics,
        "xyz": original.xyz.tolist(),
        "reasoning": original.reasoning,
    }
    print("Reference OK", planner.last_metrics, flush=True)
    # The tiny NVlabs fixture and the timed synthetic tensors have different aspect ratios.
    # Rebuild a matching reference before changing the implementation.
    timed_reference = (
        planner.predict_data(pack_sample(obs), reference=True) if standalone_fixture else original
    )
    if args.batch_vision:
        from apex.vision_sdpa import batch_vision

        batch_vision(planner.model)
    if args.expand_prefill:
        from apex.vision_sdpa import expand_prefill

        expand_prefill(planner.model)
        report["expand_prefill"] = True
    cached = planner.predict_data(sample)
    report["reference_comparison"] = compare_predictions(original, cached)

    def run():
        return planner.predict_data(sample) if obs is None else planner.predict(obs)

    run()
    torch.cuda.reset_peak_memory_stats()
    metrics = []
    events = []
    if args.profile:

        def mark(name):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.append((name, event))

        vlm = planner.model.vlm.model
        for label, module in (
            ("vision", vlm.visual),
            ("text", vlm.language_model),
            ("expert", planner.model.expert.expert),
        ):
            module.register_forward_pre_hook(lambda *_, name=label: mark(name))
            module.register_forward_hook(lambda *_, name=label: mark(name))
    for _ in range(args.runs):
        events.clear()
        started = perf_counter()
        prediction = run()
        torch.cuda.synchronize()
        row = dict(e2e_ms=(perf_counter() - started) * 1000, **planner.last_metrics)
        row["comparison"] = compare_predictions(timed_reference, prediction)
        for (start_label, begin), (end_label, end) in zip(events[::2], events[1::2], strict=True):
            if start_label != end_label:
                raise RuntimeError("Nested profiling events")
            key = start_label + "_ms"
            row[key] = row.get(key, 0) + begin.elapsed_time(end)
        metrics.append(row)
        print(json.dumps(row), flush=True)
    report.update(
        runs=metrics,
        median_ms=float(np.median([r["e2e_ms"] for r in metrics])),
        p95_ms=float(np.percentile([r["e2e_ms"] for r in metrics], 95)),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        last_reasoning=prediction.reasoning,
        last_xyz=prediction.xyz.tolist(),
    )
    if planner.acceleration:
        report["acceleration"] = planner.acceleration.describe()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(args.output, f"{report['median_ms']:.1f} ms median, {report['p95_ms']:.1f} ms p95")
    comparisons = [report["reference_comparison"], *(m["comparison"] for m in metrics)]
    if any(not c["same_text"] or c["max_delta_m"] > 1e-4 for c in comparisons):
        raise SystemExit(f"Reference mismatch (text or >0.1 mm), see {args.output}")


if __name__ == "__main__":
    main()
