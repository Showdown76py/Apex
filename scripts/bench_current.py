"""Paired CUDA timings and bitwise validation on a recorded sequence of RGB pairs."""

import json
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from apex.cadence import Cadence
from apex.replays import rows
from apex.spring import pack
from apex.spring_runtime import OUTPUTS, SpringRuntime


def measure(folder, start=0.0, count=200, discard=12):
    cv2.setNumThreads(1)
    first = next(event["sensor"]["t"] for event in rows(folder) if event["event"] == "tick")
    base = folder / "frames"
    stamps = sorted(int(p.name.split("-")[0]) for p in base.glob("*-wide.jpg"))
    selected = [s for s in stamps if s / 1e6 >= first + start][: count + discard]
    if len(selected) != count + discard:
        raise ValueError("Nombre de paires insuffisant")
    rt = SpringRuntime()
    rt.warmup()
    history = Cadence()
    durations = {"full": [], "current": []}
    for i, stamp in enumerate(selected):
        images = {
            view: cv2.cvtColor(cv2.imread(str(base / f"{stamp}-{view}.jpg")), cv2.COLOR_BGR2RGB)
            for view in ("narrow", "wide")
        }
        t = (stamp - selected[0]) / 1e6
        desire = np.zeros(8, np.float32)
        if i % 50 == 10:
            desire[1 + (i // 50) % 4] = 1.0
        feed = dict(
            history.inputs(t),
            new_img=pack(images),
            desire=desire,
            traffic_convention=np.array([[1.0, 0.0]], np.float32),
            action_t=np.array([[0.175, 0.575]], np.float32),
        )
        for key in ("current", "full") if i % 2 else ("full", "current"):
            before = perf_counter_ns()
            if key == "current":
                y = rt.current(feed)
            else:
                packet = rt.run(feed)
            if i >= discard:
                durations[key].append((perf_counter_ns() - before) / 1e6)
        np.testing.assert_array_equal(y, packet["outputs"])
        feature = y[:, rt.output_slices["hidden_state"]]
        np.testing.assert_array_equal(feed["new_img"], packet["next_state_img_q"][:, -1])
        np.testing.assert_array_equal(desire[None, :], packet["next_state_desire_q"][-1])
        np.testing.assert_array_equal(feature, packet["next_state_feat_q"][-1])
        history.push_current(t, feed["new_img"], feature, desire[None, :])
    sizes = {k: int(np.prod(shape) * dtype.itemsize) for k, (shape, dtype) in OUTPUTS.items()}
    return dict(
        run=folder.name,
        start=start,
        count=count,
        verified=len(selected),
        full_bytes=sum(sizes.values()),
        current_bytes=sizes["outputs"],
        ms={
            name: dict(
                zip(
                    ("p50", "p95", "p99", "max"),
                    np.percentile(seq, [50, 95, 99, 100]).round(3).tolist(),
                )
            )
            for name, seq in durations.items()
        },
    )


def measure_compact(folder, start=0.0, count=200, discard=12):
    """Check all 18,452 values after independently advancing both histories."""
    from apex.spring_runtime import COMPACT_INPUTS, INPUTS

    cv2.setNumThreads(1)
    first = next(event["sensor"]["t"] for event in rows(folder) if event["event"] == "tick")
    base = folder / "frames"
    stamps = sorted(int(p.name.split("-")[0]) for p in base.glob("*-wide.jpg"))
    selected = [s for s in stamps if s / 1e6 >= first + start][: count + discard]
    if count <= 0 or len(selected) != count + discard:
        raise ValueError("Nombre de paires insuffisant")
    sessions = {"current": SpringRuntime(), "compact": SpringRuntime(compact=True)}
    histories = {name: Cadence(compact=rt.compact) for name, rt in sessions.items()}
    for rt in sessions.values():
        rt.warmup()
    metrics = {name: [] for name in sessions}
    pairs = list(sessions)
    for i, stamp in enumerate(selected):
        if i and stamp - selected[i - 1] > 250000:
            for history in histories.values():
                history.reset()
        images = {
            view: cv2.cvtColor(cv2.imread(str(base / f"{stamp}-{view}.jpg")), cv2.COLOR_BGR2RGB)
            for view in ("narrow", "wide")
        }
        t = (stamp - selected[0]) / 1e6
        desire = np.zeros(8, np.float32)
        if i % 50 == 10:
            desire[1 + (i // 50) % 6] = 1.0
        common = dict(
            new_img=pack(images),
            desire=desire,
            traffic_convention=np.array([[1.0, 0.0]], np.float32),
            action_t=np.array([[0.175, 0.575]], np.float32),
        )
        results = {}
        for name in pairs if i % 2 else reversed(pairs):
            h, rt = histories[name], sessions[name]
            before = perf_counter_ns()
            feed = dict(h.inputs(t), **common)
            ready = perf_counter_ns()
            y = results[name] = rt.current(feed)
            done = perf_counter_ns()
            h.push_current(
                t, feed["new_img"], y[:, rt.output_slices["hidden_state"]], desire[None, :]
            )
            if i >= discard:
                metrics[name].append(
                    [(ready - before) / 1e6, (done - ready) / 1e6, (done - before) / 1e6]
                )
        np.testing.assert_array_equal(results["current"], results["compact"], err_msg=f"t={t}")

    def summary(data):
        return {
            key: dict(zip(("p50", "p95", "p99", "max"), col))
            for key, col in zip(
                ("prepare", "gpu", "total"),
                np.percentile(data, [50, 95, 99, 100], axis=0).T.round(3).tolist(),
            )
        }

    def size(spec):
        return int(sum(np.prod(shape) * dtype.itemsize for shape, dtype in spec.values()))

    return dict(
        run=folder.name,
        start=start,
        count=count,
        verified=len(selected),
        current_bytes=size(INPUTS),
        compact_bytes=size(COMPACT_INPUTS),
        ms={name: summary(seq) for name, seq in metrics.items()},
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--start", type=float, default=0.0)
    cli.add_argument("--count", type=int, default=200)
    cli.add_argument(
        "--compact", action="store_true", help="Compare the two projection layouts on CUDA"
    )
    args = cli.parse_args()
    fn = measure_compact if args.compact else measure
    print(json.dumps(fn(args.folder, args.start, args.count)))
