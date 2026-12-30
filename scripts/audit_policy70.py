"""Check Springbok's input queues and turn pulses offline on the CPU."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from apex.spring import DESIRES, Springbok, T, decode, pack  # noqa: E402
from apex.spring_runtime import (  # noqa: E402
    INPUTS,
    MODEL,
    MODEL_SHA256,
    SpringRuntime,
    _read_slices,
    verify_file,
)
from scripts._audit_log import drive_events  # noqa: E402


def read_log(folder):
    """Collect predictions, odometry and steering commands."""
    cfg, ticks, plans = None, [], []
    for row in drive_events(folder / "drive.jsonl"):
        if row["event"] == "config":
            cfg = row["config"]
        elif row["event"] == "tick":
            s = row["sensor"]
            ticks.append(
                (
                    s["t"],
                    np.dot(s["forward"], s["vel"]),
                    np.arctan2(s["forward"][1], s["forward"][0]),
                    (row["cmd"] or {}).get("steering", np.nan),
                    row["mode"] == "Autonome",
                    *s["pos"],
                    *s["forward"],
                    *s["up"],
                )
            )
        elif row["event"] == "plan" and row.get("details"):
            plans.append(row)
    if not cfg or len(ticks) < 2 or len(plans) < 2:
        raise ValueError("Journal Springbok incomplet")
    return cfg, np.asarray(ticks), plans


def motion_lag(ticks):
    """Estimate the lag between steering commands and measured curvature."""
    stamps, speed, yaw, steering, auto = ticks[:, :5].T
    t = np.arange(0.0, stamps[-1] - stamps[0], 0.01) + stamps[0]
    v = np.interp(t, stamps, speed)
    a = np.interp(t, stamps, steering)
    heading = np.unwrap(yaw)
    omega = (np.interp(t + 0.05, stamps, heading) - np.interp(t - 0.05, stamps, heading)) / 0.1
    k = omega / np.maximum(v, 1.0)
    valid = (np.interp(t, stamps, auto) == 1) & np.isfinite(a) & (v > 2.5)
    valid &= (t >= stamps[0] + 0.05) & (t <= stamps[-1] - 0.05)
    # Compare every lag over the same uninterrupted autonomous intervals.
    n = 51
    idx = np.flatnonzero(np.convolve(valid.astype(int), np.ones(n), "valid") == n)
    if len(idx) < 100 or np.std(a[idx]) < 1e-6:
        return None
    corr = [
        np.corrcoef(a[idx], k[idx + j])[0, 1] if np.std(k[idx + j]) > 1e-8 else 0.0
        for j in range(n)
    ]
    return dict(
        lag_ms=int(np.argmax(corr)) * 10,
        correlation=round(float(max(corr)), 5),
        seconds=len(idx) / 100,
    )


def bearing_error(first, second, uv, xy):
    """Return the median Sampson error in pixels for each candidate delay."""
    p1, r1 = first
    p2, r2 = second

    # The rectified wide view uses forward, left and up as its axes.
    def rays(points):
        return np.c_[np.ones(len(points)), (np.array([256.0, 151.8]) - points) / 455.0]

    d1 = rays(uv) @ r1.transpose(0, 2, 1)
    d2 = rays(xy) @ r2.transpose(0, 2, 1)
    base = (p2 - p1)[:, None, :]
    n1, n2 = np.cross(d2, base), np.cross(d1, base)
    residual = np.sum(d1 * n1, axis=-1)
    norm2 = np.sum((n1 @ r1)[:, :, 1:] ** 2 + (n2 @ r2)[:, :, 1:] ** 2, axis=-1)
    return 455 * np.median(abs(residual) / np.sqrt(np.maximum(norm2, 1e-10)), axis=1)


def exposure_lag(folder, cfg, ticks, plans):
    """Estimate exposure delay from feature matches and odometry."""
    import cv2
    from scipy.spatial.transform import Rotation, Slerp

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    stamps = ticks[:, 0]
    forward, up = ticks[:, 8:11], ticks[:, 11:14]
    rotations = np.stack((forward, np.cross(up, forward), up), axis=-1)
    slerp = Slerp(stamps, Rotation.from_matrix(rotations))
    mount = np.asarray(cfg["beam"]["spring_mount"])
    delay = cfg["beam"]["image_delay_s"]
    offsets = np.arange(-25, 151, 5) / 1000.0

    def camera(t):
        q = t + delay - offsets
        pos = np.stack([np.interp(q, stamps, x) for x in ticks[:, 5:8].T], axis=-1)
        rot = slerp(q).as_matrix()
        return pos + rot @ mount, rot

    def image(t):
        path = folder / "frames" / f"{round((t + delay) * 1e6)}-wide.jpg"
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        return gray

    errors = []
    for i in range(10, len(plans) - 9, 12):
        a, b = plans[i]["t"], plans[i + 3]["t"]
        if (
            b - a > 0.25
            or np.interp(a, stamps, ticks[:, 1]) < 3.0
            or a + delay - offsets[-1] < stamps[0]
            or b + delay - offsets[0] > stamps[-1]
        ):
            continue
        left, right = image(a), image(b)
        x = cv2.goodFeaturesToTrack(left, 100, 0.005, 10)
        if x is None:
            continue
        y, st, err = cv2.calcOpticalFlowPyrLK(left, right, x, None)
        z, rev, _ = cv2.calcOpticalFlowPyrLK(right, left, y, None)
        good = (
            (st.ravel() > 0)
            & (rev.ravel() > 0)
            & (np.linalg.norm(z - x, axis=-1).ravel() < 0.5)
            & (err.ravel() < 15)
        )
        if good.sum() >= 10:
            errors.append(bearing_error(camera(a), camera(b), x[good, 0], y[good, 0]))
    if not errors:
        raise ValueError("Aucune correspondance visuelle valide")
    medians = np.median(errors, axis=0)
    return dict(
        pairs=len(errors),
        lag_ms=round(offsets[np.argmin(medians)] * 1000),
        median_px={int(t): float(round(m, 4)) for t, m in zip(offsets * 1000, medians)},
    )


def same_history(a, b):
    return 0 < b["t"] - a["t"] <= 0.250001 and b["metrics"]["frames"] == a["metrics"]["frames"] + 1


def overview(ticks, plans):
    stamps, speed = ticks[:, :2].T
    intervals = [b["t"] - a["t"] for a, b in zip(plans, plans[1:]) if same_history(a, b)]
    if not intervals:
        raise ValueError("Aucune séquence de prédictions continue")
    v = np.interp([p["t"] for p in plans], stamps, speed)
    speed_diff = abs(np.array([p["details"]["speed"][0] for p in plans]) - v)
    pulses = []
    for row in plans:
        d = row["details"]
        code = d["pulse"]
        if code:
            pulses.append(
                dict(
                    t=round(row["t"] - stamps[0], 3),
                    desire=DESIRES[code],
                    v_m_s=round(float(np.interp(row["t"], stamps, speed)), 2),
                    p=round(d["desire_state"][code], 5),
                )
            )
    return dict(
        plans=len(plans),
        sequences=len(plans) - len(intervals),
        hz_in_sequences=round(len(intervals) / sum(intervals), 2),
        period_ms=np.round(np.percentile(intervals, [50, 95, 100]) * 1000, 2).tolist(),
        age_ms=np.round(np.percentile([p["age"] for p in plans], [50, 95, 100]) * 1000, 2).tolist(),
        speed_abs_m_s=np.round(np.percentile(speed_diff, [50, 95, 100]), 3).tolist(),
        vmax_m_s=round(float(speed.max()), 2),
        motion=motion_lag(ticks),
        counts=dict(Counter(p["desire"] for p in pulses)),
        pulses=pulses,
    )


class CpuRuntime(SpringRuntime):
    """Run the full Springbok graph using only the CPU provider."""

    def __init__(self):
        import onnxruntime as ort

        verify_file(MODEL, MODEL_SHA256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(MODEL), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.session.disable_fallback()
        self._current_options = ort.RunOptions()
        self._current_options.only_execute_path_to_fetches = True
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Le banc exige exclusivement le CPU")
        self.output_slices = _read_slices(self.session.get_modelmeta().custom_metadata_map)


def check_queues(runtime, inputs):
    """Check for aliasing, mutations and dropped rows as in openpilot #39534."""
    before = {name: inputs[name].copy() for name in runtime.state_pairs}
    out = runtime.run(inputs)
    for name, result in runtime.state_pairs.items():
        current, after = inputs[name], out[result]
        if np.shares_memory(current, after) or not np.array_equal(before[name], current):
            raise AssertionError(f"Shared or mutated input buffer {name}")
        axis = 1 if name == "state_img_q" else 0
        if not np.array_equal(np.moveaxis(current, axis, 0)[1:], np.moveaxis(after, axis, 0)[:-1]):
            raise AssertionError(f"Incorrect queue shift for {name}")
    np.testing.assert_array_equal(out["next_state_img_q"][:, -1], inputs["new_img"])
    np.testing.assert_array_equal(out["next_state_desire_q"][-1, 0], inputs["desire"])
    np.testing.assert_array_equal(
        out["next_state_feat_q"][-1], out["outputs"][:, runtime.output_slices["hidden_state"]]
    )
    return out


def marked_queues(runtime, repeats):
    feed = {key: np.zeros(shape, dtype) for key, (shape, dtype) in INPUTS.items()}
    feed["traffic_convention"][0, 0] = 1.0
    feed["action_t"][:] = (0.175, 0.575)
    for i in range(repeats):
        feed["new_img"].fill(96 + i % 50)
        feed["desire"].fill(0)
        feed["desire"][3 + i % 2] = 1.0
        for key in runtime.state_pairs:
            arr = feed[key]
            if key == "state_img_q":
                arr = arr.swapaxes(0, 1)
            rows = np.arange(1, len(arr) + 1, dtype=arr.dtype)
            if arr.dtype == np.float32:
                rows = (rows + i / 16) / 256
            arr[:] = rows.reshape((-1,) + (1,) * (arr.ndim - 1))
        check_queues(runtime, feed)


def frame(folder, plan_t, delay):
    from PIL import Image

    # JPEG filenames use readout time. Plans use estimated exposure time.
    stamp = round((plan_t + delay) * 1e6)
    images = {}
    for view in ("narrow", "wide"):
        with Image.open(folder / "frames" / f"{stamp}-{view}.jpg") as im:
            images[view] = np.asarray(im.convert("RGB"))
    return pack(images)


def window(plans, target, duration):
    """Include the visual warm-up and any pulses still in the queue."""
    times = np.array([p["t"] for p in plans])
    pivot = int(np.argmin(abs(times - target)))
    if abs(times[pivot] - target) > 0.05:
        raise ValueError("Aucun plan à moins de 50 ms de l'instant demandé")
    start = pivot
    while (
        start
        and times[pivot] - times[start - 1] <= 6.7
        and same_history(plans[start - 1], plans[start])
    ):
        start -= 1
    # The oldest visual token at t - 1.6 s needs a frame from t - 1.8 s.
    # Turn pulses can remain in the queue for 6.55 s.
    while times[pivot] - times[start] > 2.2 and not plans[start]["details"]["pulse"]:
        start += 1
    end = pivot + 1
    while end < len(plans) and times[end] <= times[pivot] + duration:
        if not same_history(plans[end - 1], plans[end]):
            break
        end += 1
    return start, pivot, end


def pulse_vector(code):
    value = np.zeros(8, np.float32)
    if code:
        value[code] = 1.0
    return value


def measures(model, raw):
    y = raw["outputs"]
    out = model.parser.parse_outputs(
        {k: y[:, part].copy() for k, part in model.runtime.output_slices.items()}
    )
    pred = decode(out, 0, 0, 0, model.camera_lever)
    return np.round(
        [
            *pred.action,
            *np.interp([1.0, 2.0, 3.0, 4.0], T, pred.xyz[:, 1]),
            np.interp(2.0, T, out["plan_stds"][0, :, 1]),
            out["meta"][0, 3],
            *out["desire_state"][0, 1:7],
        ],
        4,
    ).tolist()


def replay(folder, cfg, ticks, plans, runtime, at, duration, replace, lateral_ms=None, step=0.5):
    """Vary the turn pulse or lateral horizon while replaying the same images."""
    from apex.cadence import Cadence

    if not cfg["model"].get("realtime") or step <= 0 or duration < 0:
        raise ValueError("Relecture temps réel requise avec pas strictement positif")
    model = Springbok(runtime=runtime, **cfg["model"])
    alternatives = [(code, Cadence()) for code in replace]
    delay = cfg["beam"]["image_delay_s"]
    t0 = ticks[0, 0]
    begin, pivot, end = window(plans, t0 + at, duration)
    sample_t = plans[pivot]["t"]
    delays = model.delays.copy()
    if lateral_ms is not None:
        delays[0, 0] = lateral_ms / 1000
    for i in range(begin, end):
        row = plans[i]
        t, code = row["t"], row["details"]["pulse"]
        feed = dict(
            model.cadence.inputs(t),
            new_img=frame(folder, t, delay),
            desire=pulse_vector(code),
            traffic_convention=model.convention,
            action_t=model.delays,
        )
        raw = check_queues(runtime, feed)
        model.cadence.push(t, raw)
        measure = i >= pivot and t >= sample_t - 1e-6
        if measure:
            probe = dict(
                t=round(t - t0, 4),
                recorded=row["action"],
                lane_probs=row["details"]["probs"],
                A=measures(model, raw),
            )
            sample_t += step
        for j, (alternative, alternate) in enumerate(alternatives):
            if not measure:
                # Between probes only the newest row matters. The changed pulse
                # always falls on a probe.
                alternate.push(t, raw)
                continue
            # The turn request and horizon must leave visual features unchanged.
            replacement = alternative if i == pivot else code
            alt_feed = dict(
                feed, **alternate.inputs(t), desire=pulse_vector(replacement), action_t=delays
            )
            alt_raw = check_queues(runtime, alt_feed)
            for key in ("next_state_img_q", "next_state_feat_q"):
                np.testing.assert_array_equal(raw[key], alt_raw[key])
            probe[chr(ord("B") + j)] = measures(model, alt_raw)
            alternate.push(t, alt_raw)
        if measure:
            yield probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--camera", action="store_true", help="Comparer les mouvements visuel et odométrique"
    )
    parser.add_argument("--queues", type=int, default=0, help="Nombre de sondes de tampon sur CPU")
    parser.add_argument("--at", type=float, help="Secondes depuis le premier tick")
    parser.add_argument(
        "--replace", choices=DESIRES, nargs="+", help="Une branche par impulsion de remplacement"
    )
    parser.add_argument(
        "--lateral-ms", type=float, help="Horizon total des branches alternatives en ms"
    )
    parser.add_argument("--duration", type=float, default=4.5)
    parser.add_argument("--step", type=float, default=0.5)
    args = parser.parse_args()
    if args.queues < 0 or (
        args.lateral_ms is not None and (not np.isfinite(args.lateral_ms) or args.lateral_ms <= 0)
    ):
        parser.error("Nombre de tests négatif ou horizon hors plage")
    if args.at is not None and (
        not np.isfinite([args.at, args.duration, args.step]).all()
        or args.step <= 0
        or args.duration < 0
    ):
        parser.error("Dates de relecture non valides")
    if args.at is None and (args.replace or args.lateral_ms is not None):
        parser.error("--replace et --lateral-ms nécessitent --at")
    cfg, ticks, plans = read_log(args.folder)
    print(json.dumps(overview(ticks, plans), ensure_ascii=False), flush=True)
    if args.camera:
        print(json.dumps(exposure_lag(args.folder, cfg, ticks, plans)), flush=True)
    if not args.queues and args.at is None:
        return
    runtime = CpuRuntime()
    if args.queues:
        marked_queues(runtime, args.queues)
        print(f"{args.queues} vérifications des trois files réussies sur CPU", flush=True)
    if args.at is not None:
        _, pivot, _ = window(plans, ticks[0, 0] + args.at, args.duration)
        original = plans[pivot]["details"]["pulse"]
        replace = [DESIRES.index(name) for name in args.replace] if args.replace else [original]
        labels = [
            f"{chr(ord('A') + j)} = {DESIRES[code]}" for j, code in enumerate([original, *replace])
        ]
        print(
            " | ".join(labels),
            " | a_lat, a_long, y1, y2, y3, y4, échelle_y2, reprise2,"
            " p_g, p_d, p_voie_g, p_voie_d, p_keep_g, p_keep_d",
            flush=True,
        )
        for probe in replay(
            args.folder,
            cfg,
            ticks,
            plans,
            runtime,
            args.at,
            args.duration,
            replace,
            args.lateral_ms,
            args.step,
        ):
            print(json.dumps(probe, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
