"""Audit recorded high-rate G29 samples. Does not open a device.

The snapshot is taken before the next possible write. Counts are successful
controller submissions remembered in the window, not motor current or torque.
Elapsed times inside a cut use the device's monotonic clock. The replay marker
is the simulation tick where the main thread received the event.
"""

import argparse
import json
from math import isfinite
from pathlib import Path


def summarize(event, start, span=0.16):
    if not isfinite(span) or span <= 0.0:
        raise ValueError("Durée d’analyse invalide")
    keys = event["fields"]
    required = {
        "wall",
        "rim",
        "game",
        "target",
        "raw",
        "filtered",
        "writes",
        "age",
        "release_speed",
        "last_percent",
        "brake",
        "buttons",
    }
    if not required.issubset(keys) or len(set(keys)) != len(keys):
        raise ValueError("Description de la capture incomplète")
    rows = [dict(zip(keys, v, strict=True)) for v in event["samples"]]
    if not rows or any(
        not isfinite(row[key]) for row in rows for key in required - {"age", "game"}
    ):
        raise ValueError("Mesures manquantes ou invalides")
    last = rows[-1]
    # The write recorded on one row can be from a previous polling cycle.
    # Neither a repeated value nor a pre-window write is a fresh submission.
    writes = []
    for previous, item in zip(rows, rows[1:]):
        if not (item["wall"] > previous["wall"] and item["writes"] - previous["writes"] in (0, 1)):
            raise ValueError("Chronologie de capture incohérente")
        if item["writes"] != previous["writes"]:
            age = item["age"]
            if age is None or not isfinite(age) or age < 0.0:
                raise ValueError("Horodatage moteur absent")
            when = item["wall"] - age
            if when < previous["wall"] - 1e-6:
                raise ValueError("Commande antérieure à la mesure précédente")
            if last["wall"] - when <= span:
                writes.append((when, item["last_percent"]))
    ticks = [r for r in rows if last["wall"] - r["wall"] <= span]
    angles = [r["rim"] for r in ticks]

    def ms(seconds):
        return None if seconds is None else round(seconds * 1000.0, 3)

    active = [abs(v) for _, v in writes]
    age = last["age"]
    if age is not None and (not isfinite(age) or age < 0.0):
        raise ValueError("Âge moteur invalide")
    game = last["game"]
    if game is not None and not isfinite(game):
        raise ValueError("Angle de jeu invalide")
    return dict(
        at=round(event["t"] - start, 3),
        reason=event["reason"],
        samples=len(rows),
        rim_deg=round(last["rim"], 3),
        target_deg=round(last["target"], 3),
        game_deg=None if game is None else round(game, 3),
        lag_deg=None if game is None else round(game - last["rim"], 3),
        raw_deg_s=round(last["raw"], 3),
        filtered_deg_s=round(last["filtered"], 3),
        release_deg_s=round(last["release_speed"], 3),
        last_write_ms=ms(age),
        buttons=last["buttons"],
        brake=round(last["brake"], 3),
        window=dict(
            requested_ms=ms(span),
            sampled_ms=ms(last["wall"] - ticks[0]["wall"]),
            travel_deg=round(angles[-1] - angles[0], 4),
            spread_deg=round(max(angles) - min(angles), 4),
            writes=len(active),
            min_percent=min(active, default=None),
            max_percent=max(active, default=None),
            max_gap_ms=ms(max((b[0] - a[0] for a, b in zip(writes, writes[1:])), default=None)),
        ),
    )


def audit(folder, span=0.16):
    first = None
    with (folder / "drive.jsonl").open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            if first is None and b'"event": "tick"' in line:
                first = json.loads(line)["sensor"]["t"]
            if b'"event": "wheel_cut"' in line:
                if first is None:
                    raise ValueError("Horloge du trajet absente")
                yield summarize(json.loads(line), first, span)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--span", type=float, default=0.16, help="Fenêtre en secondes")
    args = cli.parse_args()
    print(json.dumps(list(audit(**vars(args))), indent=2, ensure_ascii=False, allow_nan=False))
