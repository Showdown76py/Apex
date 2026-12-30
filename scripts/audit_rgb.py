"""Offline, matched RGB-to-YUV experiments on Springbok replay images.

Simulation coefficients are from openpilot 1.0, tools/sim/lib/camerad.py,
commit 8773a6b. Compare the pixel transform on the final 512x256 grid.
This does not simulate a physical sensor or remap a logged route. All
branches receive exactly the same recorded pulses at the same timestamps.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from apex.spring import VIEWS, Sample, pack
from scripts.audit_visual_change import RecordedSpringbok, load_pair, recorded


def convert(images, *, full=False):
    """Four luma planes, then U and V. Average each 2x2 block before chroma."""
    result = np.empty((2, 6, 128, 256), np.uint8)
    for out, name in zip(result, VIEWS):
        rgb = images[name]
        if rgb.dtype != np.uint8 or rgb.shape != (256, 512, 3):
            raise ValueError("Format des vues invalide")
        box = cv2.resize(rgb, (256, 128), interpolation=cv2.INTER_AREA)
        if full:
            y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            # BT.601 full excursion is a comparison hypothesis, not a
            # reconstruction of the hardware ISP. OpenCV orders Y,Cr,Cb.
            _, out[5], out[4] = cv2.split(cv2.cvtColor(box, cv2.COLOR_RGB2YCrCb))
        else:
            r, g, b = cv2.split(rgb.astype(np.uint16))
            y = (r * 33 + g * 65 + b * 13 + 64) // 128 + 16
            r, g, b = cv2.split(box.astype(np.uint16))
            out[4] = (32896 + b * 56 - g * 37 - r * 19) // 256
            out[5] = (32896 + r * 56 - g * 47 - b * 9) // 256
        out[0], out[1], out[2], out[3] = y[::2, ::2], y[1::2, ::2], y[::2, 1::2], y[1::2, 1::2]
    return result


ENCODERS = {"opencv": pack, "sim": convert, "full": lambda images: convert(images, full=True)}


def audit(folder, at, seconds=1.0, history=7.0, runtime=None, encoders=ENCODERS):
    cfg, before, after = recorded(folder, at, history, seconds)
    if not cfg.get("realtime"):
        raise ValueError("Historique continu requis")
    engines = {}
    for name, encoder in encoders.items():
        engine = RecordedSpringbok(**cfg, runtime=runtime)
        runtime = engine.runtime
        engine.image_tensor = encoder
        engines[name] = engine
    result = []
    for entry in before + after:
        images = load_pair(folder, entry)
        row = dict(at=round(entry.at, 4), logged=round(entry.action, 4), pulse=entry.pulse)
        for name, engine in engines.items():
            engine.recorded_pulse = entry.pulse
            p = engine.predict(
                Sample(entry.t, images, 0, entry.desire, standstill=entry.standstill)
            )
            d = p.details
            row[name] = dict(
                accel=round(p.action[1], 4),
                lateral=round(p.action[0], 4),
                lead=round(d["lead_prob"][0], 4),
                speed=round(d["speed"][0], 3),
                forecast=round(d["forecast_x"], 2),
            )
        if entry.at >= at:
            result.append(row)
    summary = {}
    for name in engines:
        accel = [x[name]["accel"] for x in result]
        summary[name] = dict(
            min_accel=min(accel),
            max_accel=max(accel),
            mean_lead=round(float(np.mean([x[name]["lead"] for x in result])), 3),
            mean_lateral=round(float(np.mean([x[name]["lateral"] for x in result])), 3),
        )
    return dict(
        run=folder.name, at=at, history_s=history, seconds=seconds, summary=summary, samples=result
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("at", type=float, help="Début de la comparaison en secondes")
    cli.add_argument("--history", type=float, default=7.0)
    cli.add_argument("--seconds", type=float, default=1.0)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(audit(**vars(args)), ensure_ascii=False, allow_nan=False, indent=2))
