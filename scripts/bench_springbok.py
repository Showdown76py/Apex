"""Time sequential Springbok inference on a captured BeamNG sequence or synthetic input."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apex.spring_runtime import INPUTS, MODEL_SHA256, SpringRuntime


def frames(run, count):
    if run is None:
        rng = np.random.default_rng(42)
        return [rng.integers(16, 236, INPUTS["new_img"][0], dtype=np.uint8) for _ in range(count)]
    from apex.spring import calibrated, pack

    paths = sorted(run.glob("obs-*.npz"), key=lambda p: float(p.stem[4:]))[:count]
    if len(paths) < count:
        raise ValueError(f"{run}: found {len(paths)} observations, need {count}")
    result, last = [], None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            now = float(data["t"])
            if not np.isfinite(now) or (last is not None and abs(now - last - 0.05) > 0.001):
                raise ValueError(f"{path}: expected consecutive 20 Hz observations")
            last = now
            result.append(pack(calibrated(data)))
    return result


def summary(values):
    return dict(
        zip(
            ("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]).round(3).tolist()
        )
    )


def run(runtime, images, warmup):
    feed = {name: np.zeros(shape, dtype) for name, (shape, dtype) in INPUTS.items()}
    feed["traffic_convention"][:] = [1, 0]
    feed["action_t"][:] = [0.175, 0.575]
    ms = []
    predictions = []
    for idx, image in enumerate(images):
        feed["new_img"] = image
        start = time.perf_counter_ns()
        out = runtime.run(feed)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if idx >= warmup:
            ms.append(elapsed)
        if idx in (0, len(images) - 1):
            np.testing.assert_array_equal(out["next_state_img_q"][:, -1], image)
            np.testing.assert_array_equal(
                out["next_state_feat_q"][-1],
                out["outputs"][:, runtime.output_slices["hidden_state"]],
            )
            np.testing.assert_array_equal(out["next_state_desire_q"][-1, 0], feed["desire"])
        predictions.append(out["outputs"].copy())
        feed.update({k: out[v] for k, v in runtime.state_pairs.items()})
    return ms, np.concatenate(predictions)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run", type=Path, help="Folder of consecutive obs-*.npz files from Springbok."
    )
    cli.add_argument("--warmup", type=int, default=8)
    cli.add_argument("--count", type=int, default=120)
    cli.add_argument("--report", type=Path)
    args = cli.parse_args()
    if args.warmup < 0 or args.count < 1:
        cli.error("need at least one sample and nonnegative warmup")
    images = frames(args.run, args.count + args.warmup)
    smi = ["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits"]
    gpu = subprocess.check_output(
        smi + ["--query-gpu=name,driver_version,memory.used"], text=True
    ).strip()
    t0 = time.perf_counter()
    runtime = SpringRuntime()
    loaded = time.perf_counter()
    runtime.warmup()
    warm = time.perf_counter()
    monitor = subprocess.Popen(
        smi + ["--query-gpu=memory.used,utilization.gpu", "--loop-ms=100"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        ms, pred = run(runtime, images, args.warmup)
    finally:
        monitor.terminate()
        readings = monitor.communicate(timeout=10)[0]
    telemetry = [list(map(float, s.split(","))) for s in readings.splitlines() if s.count(",") == 1]
    result = dict(
        checkpoint=runtime.checkpoint,
        sha256=MODEL_SHA256,
        providers=runtime.providers,
        input=str(args.run) if args.run else "synthetic seed 42",
        steps=len(ms),
        warmup=args.warmup,
        device_driver_initial_mib=gpu,
        load_s=round(loaded - t0, 3),
        first_s=round(warm - loaded, 3),
        inference_ms=summary(ms),
        inference_hz=round(1000 / float(np.mean(ms)), 3),
        last_action=pred[-1, runtime.output_slices["action"]][:2].tolist(),
    )
    if telemetry:
        result.update(
            total_mib=summary([x[0] for x in telemetry]),
            gpu_percent=summary([x[1] for x in telemetry]),
            samples=len(telemetry),
        )
    payload = json.dumps(result, indent=2, allow_nan=False)
    print(payload)
    if args.report:
        args.report.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
