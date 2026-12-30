"""Headless sensor and timing probe, no inference, DirectInput or force feedback."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from apex.beam import Beam


def run(cfg, count, save, pipeline=False):
    with Beam(cfg, wheel_cfg={"enabled": False, "allow_ffb": False}) as beam:
        last = beam.read()
        print("calibration", beam.calibration, "clock", last.t, "fps", beam.fps(), flush=True)
        if save:
            save.mkdir(exist_ok=True, parents=True)
        modes = ["blocking", "adhoc", "warm"]
        if pipeline:
            modes.append("pipeline")
        for number, mode in enumerate(modes):
            cfg["spring_blocking"] = mode != "adhoc"
            cfg["spring_pipeline"] = mode == "pipeline"
            if number:
                last = beam.reset_trial()
            durations = []
            previous = None
            changed = {"wide": 0, "narrow": 0}
            for idx in range(count + 3):
                begin = time.perf_counter()
                frames = beam.capture()
                pic = time.perf_counter()
                beam.control(0.0, 0.13, 0.0)
                ctrl = time.perf_counter()
                beam.step()
                sensor = beam.read()
                end = time.perf_counter()
                if abs((sensor.t - last.t) * beam.hz - 1.0) > 0.0001:
                    raise ValueError(f"Pas inattendu {sensor.t - last.t}")
                last = sensor
                if idx >= 3:
                    durations.append(
                        [pic - begin + beam.prefetch_ms / 1000, ctrl - pic, end - ctrl, end - begin]
                    )
                if previous:
                    for key in frames:
                        changed[key] += int(not np.array_equal(frames[key], previous[key]))
                previous = frames
                if idx == 3:
                    print(
                        {
                            k: (v.shape, v.mean().round(1), v.std().round(1))
                            for k, v in frames.items()
                        },
                        "sample",
                        durations[0],
                        flush=True,
                    )
                    if save:
                        from PIL import Image

                        for k, v in frames.items():
                            Image.fromarray(v).save(save / f"{mode}-{k}.png")
            print(
                "mode",
                mode,
                "single",
                beam.single,
                "changed",
                changed,
                "fps",
                beam.fps(),
                "telemetry coupled/fallback",
                beam.pipeline_reads,
                beam.pipeline_fallbacks,
                "capture (incl. prefetch)/control/step/total ms p50 p95",
                np.percentile(np.array(durations) * 1000, [50, 95], axis=0).round(2).tolist(),
                flush=True,
            )
            beam.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mesurer la paire Springbok dans BeamNG.tech")
    parser.add_argument("--config", type=Path, default=Path("configs/local.json"))
    parser.add_argument("--single", action="store_true")
    parser.add_argument(
        "--pipeline", action="store_true", help="Ajouter un essai du pas et rendu groupés"
    )
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))["beam"]
    cfg.update(
        camera_profile="springbok",
        headless=True,
        launch=True,
        traffic=0,
        hz=20,
        spring_single=args.single,
        batch_rgb=True,
        fast_step=True,
        low_vram=True,
    )
    if not 1 <= args.count <= 100:
        parser.error("--count doit être compris entre 1 et 100")
    run(cfg, args.count, args.save, args.pipeline)
