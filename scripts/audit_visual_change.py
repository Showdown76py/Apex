"""Replay a recorded visual change with the same Springbok history and turn request.

By default this paired experiment substitutes entire recorded RGB views.
With --turn, vary navigation requests instead and keep all RGB views. No light labels, engine state or decisions from
this diagnostic are available to the live controller. It measures the response
to a whole view, not object recognition or compliance at other intersections.
"""

import json
from argparse import ArgumentParser
from bisect import bisect_left
from copy import copy, deepcopy
from dataclasses import dataclass
from pathlib import Path

import cv2

from apex.replays import rows
from apex.spring import DESIRES, Sample, Springbok


@dataclass(frozen=True)
class Exposure:
    stamp: int
    at: float
    t: float
    desire: int
    pulse: int
    action: float
    standstill: bool = False
    approaching: bool = False


def recorded(folder, transition, history, seconds):
    """Match submitted model samples to JPEG pairs on the capture clock."""
    frames = folder / "frames"
    stamps = sorted(int(p.name.split("-")[0]) for p in frames.glob("*-wide.jpg"))
    start = cfg = None
    observations = []
    if not (0.0 < history <= 60.0 and 0.0 < seconds <= 10.0):
        raise ValueError("Durée de comparaison invalide")
    for e in rows(folder):
        kind = e["event"]
        if kind == "config":
            cfg = e["config"]
        elif kind == "tick" and start is None:
            start = e["sensor"]["t"]
        elif kind == "plan" and start is not None and cfg and e.get("accepted"):
            capture = e["t"] + cfg["beam"].get("image_delay_s", 0.0)
            offset = capture - start
            if offset > transition + seconds:
                break
            if offset < transition - history:
                continue
            stamp = round(capture * 1e6)
            i = bisect_left(stamps, stamp)
            pair = stamps[max(0, i - 1) : i + 1]
            if not pair or min(abs(x - stamp) for x in pair) > 2:
                raise ValueError(f"Paire non synchronisée à {offset:.3f} s")
            stamp = min(pair, key=lambda x: abs(x - stamp))
            if not (frames / f"{stamp}-narrow.jpg").is_file():
                raise ValueError(f"Vue étroite absente à {offset:.3f} s")
            info = e["details"]
            if observations and not 0.0 < e["t"] - observations[-1].t <= 0.25:
                raise ValueError("L’historique comprend une coupure")
            observations.append(
                Exposure(
                    stamp,
                    stamp / 1e6 - start,
                    e["t"],
                    DESIRES.index(info["desire"]),
                    int(info["pulse"]),
                    float(e["action"][1]),
                    bool(info.get("standstill", False)),
                    bool(info.get("approaching", False)),
                )
            )
    before = [o for o in observations if o.at < transition]
    after = [o for o in observations if o.at >= transition]
    if (
        not before
        or not after
        or before[0].at > transition - history + 0.25
        or after[-1].at < transition + seconds - 0.25
    ):
        raise ValueError("Historique insuffisant autour de la transition")
    return cfg["model"], before, after


def load_pair(folder, entry):
    views = {}
    for view in ("narrow", "wide"):
        path = folder / "frames" / f"{entry.stamp}-{view}.jpg"
        bgr = cv2.imread(str(path))
        if bgr is None or bgr.shape != (256, 512, 3):
            raise ValueError(f"Image invalide dans {path.name}")
        views[view] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return views


class RecordedSpringbok(Springbok):
    def _pulse(self, sample, state):
        return self.recorded_pulse

    def observe(self, entry, images):
        self.recorded_pulse = entry.pulse
        result = self.predict(Sample(entry.t, images, 0, entry.desire, standstill=entry.standstill))
        return round(float(result.action[1]), 5)

    def branch(self):
        # The ONNX session is stateless. Only the temporal queues change,
        # and the parser consumes local copies of each output.
        variant = copy(self)
        variant.cadence = deepcopy(self.cadence)
        return variant


def compare(model, before, after, load):
    for entry in before:
        previous = load(entry)
        last = model.observe(entry, previous)
    branches = {name: model.branch() for name in ("live", "hold_wide", "hold_narrow", "hold_both")}
    data = []
    for entry in after:
        current = load(entry)
        record = dict(
            at=round(entry.at, 5),
            logged=round(entry.action, 5),
            desire=DESIRES[entry.desire],
            pulse=entry.pulse,
        )
        for key, engine in branches.items():
            images = {
                v: previous[v] if key in ("hold_both", "hold_" + v) else current[v] for v in current
            }
            record[key] = engine.observe(entry, images)
        data.append(record)
    return dict(
        preceding=dict(at=round(before[-1].at, 5), logged=round(before[-1].action, 5), replay=last),
        samples=data,
    )


def compare_turn(engines, before, after, load, transition, side, lead=0.75):
    """Fixed RGB sequence, three different navigation histories.

    Use the deployed pulse generator on independent histories. A delayed
    request is relative to the *annotated* change in this offline test only.
    All three policies see every frame, including the same warm-up period.
    """
    if side not in (1, 2) or not 0.0 < lead < transition - before[0].at:
        raise ValueError("Direction ou anticipation invalide")
    samples = []
    for entry in [*before, *after]:
        images = load(entry)
        dt = entry.at - transition
        rec = dict(
            at=round(entry.at, 5),
            relative=round(dt, 5),
            logged=round(entry.action, 5),
            desire=DESIRES[entry.desire],
            pulse=entry.pulse,
        )
        for key, code in (("neutral", 0), ("early", side), ("late", side if dt >= -lead else 0)):
            p = engines[key].predict(
                Sample(
                    entry.t,
                    images,
                    0,
                    code,
                    (1, 1, code) if code else None,
                    entry.standstill,
                    entry.approaching,
                )
            )
            rec[key] = dict(
                accel=round(p.action[1], 5),
                direct=round(p.details["direct_long_accel"], 5),
                pulse=int(p.details["pulse"]),
                lateral=round(p.action[0], 5),
            )
        samples.append(rec)
    peak = {}
    for phase, window in (
        ("before", [x for x in samples[: len(before)] if x["relative"] >= -4.0]),
        ("after", samples[len(before) :]),
    ):
        peak[phase] = {name: max(x[name]["accel"] for x in window) for name in engines}
    return dict(turn=DESIRES[side], lead_s=lead, maximum=peak, samples=samples)


def audit(folder, transition, history=8.0, seconds=0.25, turn=None, lead=0.75):
    cfg, before, after = recorded(folder, transition, history, seconds)
    if not cfg.get("realtime"):
        raise ValueError("Ce diagnostic exige un trajet en temps réel")

    def load(entry):
        return load_pair(folder, entry)

    if turn:
        first = Springbok(**cfg)
        engines = dict(
            neutral=first,
            early=Springbok(**cfg, runtime=first.runtime),
            late=Springbok(**cfg, runtime=first.runtime),
        )
        result = compare_turn(
            engines, before, after, load, transition, {"left": 1, "right": 2}[turn], lead
        )
    else:
        result = compare(RecordedSpringbok(**cfg), before, after, load)
    return dict(
        run=folder.name,
        frames=len(before),
        history_s=round(after[0].at - before[0].at, 3),
        units="m/s²",
        **result,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "transition", type=float, help="Temps de la première image après le changement (s)"
    )
    cli.add_argument("--history", type=float, default=8.0)
    cli.add_argument("--seconds", type=float, default=0.25)
    cli.add_argument(
        "--turn",
        choices=("left", "right"),
        help="Conserver les images et comparer trois historiques de navigation",
    )
    cli.add_argument(
        "--lead", type=float, default=0.75, help="Anticipation du dernier essai en secondes"
    )
    args = cli.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(audit(**vars(args)), ensure_ascii=False, allow_nan=False, indent=2))
