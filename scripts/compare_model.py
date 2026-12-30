"""Compare stock and grouped vision SDPA on several BeamNG observations with one resident model."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from alpamayo2_edge.helper import prepare_model_inputs, to_device
from alpamayo2_edge.inference import predict, validate_predictions

from apex.model import Alpamayo, pack_sample
from apex.record import load_obs
from apex.types import Prediction
from apex.vision_sdpa import batch_vision
from scripts.benchmark_model import compare_predictions


@torch.inference_mode()
def paired(planner, path, reverse):
    obs = load_obs(path)
    sample = pack_sample(obs)
    model = planner.model
    standard = prepare_model_inputs(sample, model.config, model.tokenizer)
    cached = planner.prepare(sample)
    torch.testing.assert_close(standard, cached, rtol=0, atol=0)
    row = {"file": str(path), "navigation": obs.navigation, "same_inputs": True}
    results = {}
    for mode in ("grouped", "stock") if reverse else ("stock", "grouped"):
        grouped = mode == "grouped"
        data = to_device(cached if grouped else standard, device="cuda")
        restore = batch_vision(model) if grouped else None
        try:
            torch.cuda.synchronize()
            start = perf_counter()
            xyz, rot, extra = predict(model, data, planner.settings, "cuda")
            torch.cuda.synchronize()
            row[mode + "_ms"] = (perf_counter() - start) * 1000
            validate_predictions(xyz, rot, 1, 1)
            pred = Prediction(xyz[0, 0, 0].float().cpu().numpy(), str(extra["cot"][0, 0, 0]))
            results[mode] = (pred, rot.float().cpu(), extra["generated_ids"].cpu())
        finally:
            if restore:
                restore()
    a, r, ids = results["stock"]
    b, s, tokens = results["grouped"]
    row.update(
        compare_predictions(a, b),
        same_rotations=torch.equal(r, s),
        max_rotation_component_delta=(r - s).abs().max().item(),
        same_tokens=torch.equal(ids, tokens),
        generated_tokens=int((ids >= 0).sum()),
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--max-vram-mib", type=int, default=9000)
    parser.add_argument("--output", type=Path, default=Path("reports/nvidia-paired.json"))
    args = parser.parse_args()
    if args.max_vram_mib < 1 or not all(path.is_file() for path in args.captures):
        parser.error("Provide valid observation files and a positive allocator limit")
    planner = Alpamayo(max_vram_mib=args.max_vram_mib)
    # Warm up both paths on the first observation. Measure only inference, in alternating order.
    paired(planner, args.captures[0], False)
    rows = []
    for index, path in enumerate(args.captures):
        row = paired(planner, path, index % 2)
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "dtype": "bfloat16",
        "settings": planner.settings,
        "pairs": rows,
        "stock_median_ms": float(np.median([r["stock_ms"] for r in rows])),
        "grouped_median_ms": float(np.median([r["grouped_ms"] for r in rows])),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if not all(
        r["same_tokens"] and r["same_text"] and r["same_xyz"] and r["same_rotations"] for r in rows
    ):
        raise SystemExit(f"Non-identical model outputs, see {args.output}")


if __name__ == "__main__":
    main()
