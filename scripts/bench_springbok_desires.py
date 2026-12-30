"""Replay a single desire pulse from identical Springbok state, without vehicle actuation."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apex.spring import DESIRES, Sample, Springbok, T, calibrated
from apex.spring_runtime import MODEL_DIR, MODEL_SHA256

OFFSETS = (0, 1, 2, 4, 8, 12, 16, 20, 30, 40)
HORIZONS = (1.0, 2.0, 3.0, 4.0)


def observations(folder, pulse_t):
    paths = sorted(folder.glob("obs-*.npz"), key=lambda p: float(p.stem[4:]))
    samples = []
    digest = hashlib.sha256()
    pulse_index = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            now = float(data["t"])
            if not np.isfinite(now) or (samples and abs(now - samples[-1].t - 0.05) > 0.001):
                raise ValueError(f"{path}: nonconsecutive 20 Hz images")
            if abs(now - pulse_t) < 0.001:
                pulse_index = len(samples)
            images = calibrated(data)
            samples.append(Sample(now, images, epoch=1))
            digest.update(np.float64(now).tobytes())
            for name in ("narrow", "wide"):
                digest.update(images[name].tobytes())
            if pulse_index is not None and len(samples) == pulse_index + OFFSETS[-1] + 1:
                break
    if pulse_index is None or pulse_index < 40 or len(samples) <= pulse_index + OFFSETS[-1]:
        raise ValueError(
            "need a pulse with at least two seconds of history and two seconds after it"
        )
    return samples[:pulse_index], samples[pulse_index:], digest.hexdigest()


def compare(model, history, sequence):
    """Share the read-only runtime and copy all controller state separately for every branch."""
    for sample in history:
        model.predict(sample)
    if model.prev_desire != 0:
        raise ValueError("expected neutral prefix")
    results = {}
    for name, desire in [(DESIRES[i], i) for i in range(5)] + [("repeat_none", 0)]:
        branch = copy.copy(model)
        branch.state = {key: value.copy() for key, value in model.state.items()}
        actions, trajectories = [], []
        for offset, frame in enumerate(sequence):
            impulse = desire if offset == 0 else 0
            prediction = branch.predict(Sample(frame.t, frame.images, frame.epoch, impulse))
            if prediction.details["pulse"] != impulse:
                raise ValueError(f"{name}: unexpected desire pulse")
            actions.append(prediction.action)
            trajectories.append(prediction.xyz)
        results[name] = (np.array(actions), np.array(trajectories))
    return results


def measurements(results):
    reference_actions, reference_xyz = results["none"]
    summary = {}
    for name, (actions, xyz) in results.items():
        delta = actions - reference_actions
        lat = np.array([np.interp(HORIZONS, T, frame[:, 1]) for frame in xyz])
        dlat = np.array([np.interp(HORIZONS, T, frame[:, 1]) for frame in xyz - reference_xyz])
        summary[name] = {
            "peak_abs_delta_action_mps2": np.max(np.abs(delta), axis=0).round(7).tolist(),
            "peak_abs_delta_left_m": np.max(np.abs(dlat), axis=0).round(7).tolist(),
            "samples": [
                dict(
                    offset_s=i / 20,
                    action_mps2=actions[i].round(7).tolist(),
                    delta_action_mps2=delta[i].round(7).tolist(),
                    left_m=lat[i].round(7).tolist(),
                    delta_left_m=dlat[i].round(7).tolist(),
                )
                for i in OFFSETS
            ],
        }
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=Path("runs/20261229-014212-drive"))
    cli.add_argument("--pulse", type=float, default=7.1)
    cli.add_argument("--report", type=Path, default=MODEL_DIR / "desires.json")
    args = cli.parse_args()
    history, sequence, digest = observations(args.run, args.pulse)
    model = Springbok(lateral_delay=0.1, longitudinal_delay=0.2, camera_lever=1.85)
    model.runtime.warmup()
    results = compare(model, history, sequence)
    summary = measurements(results)
    repeat_equal = all(
        np.array_equal(a, b) for a, b in zip(results["none"], results["repeat_none"])
    )
    data = dict(
        run=str(args.run),
        frames_sha256=digest,
        model_sha256=MODEL_SHA256,
        checkpoint=model.runtime.checkpoint,
        pulse_time=sequence[0].t,
        prefix_frames=len(history),
        branch_frames=len(sequence),
        action_t=model.delays.tolist(),
        traffic_convention=model.convention.tolist(),
        actions=["lateral", "longitudinal"],
        rear_axle_lever_m=model.camera_lever,
        horizons_s=HORIZONS,
        repeat_equal=repeat_equal,
        results=summary,
    )
    args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.report.with_suffix(".npz"),
        time_s=[s.t for s in sequence],
        horizons_s=T,
        **{name + "_action": v[0] for name, v in results.items()},
        **{name + "_xyz": v[1] for name, v in results.items()},
    )
    print(f"Pulse {sequence[0].t:.3f}s, neutral repeat identical: {repeat_equal}")
    for name, row in summary.items():
        print(
            name,
            "peak |delta action|",
            row["peak_abs_delta_action_mps2"],
            "peak |delta lateral|",
            row["peak_abs_delta_left_m"],
        )


if __name__ == "__main__":
    main()
