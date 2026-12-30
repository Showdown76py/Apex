"""Read recorded drives for the replay dashboard and clip exporter."""

import io
import json
import os
import re
import stat
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import islice
from math import expm1, hypot, isfinite
from pathlib import Path
from threading import Lock
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np
from PIL import Image

try:
    from pydantic_core import from_json, to_json
except ImportError:
    from_json = to_json = None

NAMES = (
    "front_wide",
    "front_tele",
    "cross_left",
    "cross_right",
    "rear_left",
    "rear_right",
    "narrow",
    "wide",
)
ROOT = Path(__file__).resolve().parents[1] / "runs"
NOTES = ROOT.parent / "reports" / "essais.json"
DASHBOARD = Path(__file__).parent / "dashboard"
ID = re.compile(r"[0-9]{8}-[0-9]{6}-(drive|probe)")


def safe(directory, path):
    return path.resolve().is_relative_to(directory.resolve()) and path.is_file()


def directory_for(name):
    folder = ROOT / name
    if not ID.fullmatch(name) or not folder.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Invalid run")
    return folder


def _progress_report():
    path = NOTES.with_name("suivi.json")
    if safe(path.parent, path):
        return path.read_bytes()
    now = datetime.now()
    return json.dumps(
        {"date": now.date().isoformat(), "time": now.strftime("%H:%M"), "items": []}
    ).encode()


def _event(line):
    data = from_json(line, allow_inf_nan=False) if from_json else json.loads(line)
    if not isinstance(data, dict):
        return None
    return data


def rows(folder):
    log = folder / "drive.jsonl"
    if not safe(folder, log):
        return
    with log.open("rb") as stream:
        for line in stream:
            try:
                event = _event(line)
            except ValueError:
                continue
            if event is not None:
                yield event


def _timed_rows(folder):
    """Keep replay time continuous when the simulator clock resets."""
    offset = 0.0
    for event in rows(folder):
        if event.get("event") == "interruption":
            offset = event.get("replay_offset", offset)
        yield event, offset


@dataclass
class _Progress:
    """Summary counters and the last complete line of a live recording."""

    position: int = 0
    boundary: bytes = b""
    start: float | None = None
    end: float | None = None
    offset: float = 0.0
    attempts: int = 0
    rolling: bool = False
    arrived: bool = False

    def advance(self, folder):
        path = folder / "drive.jsonl"
        if not safe(folder, path):
            return
        with path.open("rb") as stream:
            # A rewritten log may already be larger than the cached version.
            stream.seek(self.position - len(self.boundary))
            if stream.read(len(self.boundary)) != self.boundary:
                self.position, self.boundary = 0, b""
                self.start = self.end = None
                self.attempts, self.offset = 0, 0.0
                self.arrived = self.rolling = False
                stream.seek(0)
            for line in stream:
                try:
                    event = _event(line)
                except ValueError:
                    if not line.endswith(b"\n"):
                        break  # Retry the partial line on the next refresh.
                    event = None
                self.position += len(line)
                self.boundary = line[-128:]
                if event is None:
                    continue
                kind = event.get("event")
                if kind == "interruption":
                    self.offset = event.get("replay_offset", self.offset)
                elif kind == "destination":
                    self.arrived = False
                elif kind == "plan":
                    self.attempts += 1
                    self.end = event["t"] + event.get("age", 0.0) + self.offset
                if "sensor" in event:
                    self.end = event["sensor"]["t"] + self.offset
                    if self.start is None:
                        self.start = self.end
                    status = event.get("status", "")
                    self.rolling |= "départ lancé" in status
                    self.arrived |= status == "Destination atteinte"


def _saved_metrics(folder):
    stats = folder / "summary.json"
    if safe(folder, stats):
        try:
            return json.loads(stats.read_text(encoding="utf8"))
        except json.JSONDecodeError:
            pass
    return {}


def _initial_speed(log):
    """Read the measured spawn speed without scanning telemetry ticks."""
    for row in islice(log, 3):
        if row.get("event") == "trial":
            continue
        if row.get("event") == "initial":
            speed = row.get("forward_speed", row.get("speed"))
            if isinstance(speed, (int, float)) and isfinite(speed):
                return round(speed * 3.6, 1)
        break
    return None


def summary(folder, version=None, *, progress=None):
    """Read a saved summary or advance a live log from the last complete line."""
    values = _saved_metrics(folder)
    log = rows(folder)
    header = next((row for row in islice(log, 3) if row.get("event") == "config"), {})
    config = header.get("config", {})
    beam = config.get("beam", {})
    virtual = bool(config.get("virtual_demo"))
    follow = not virtual and bool((config.get("wheel") or {}).get("allow_ffb"))
    label = header.get("label") or ""
    initial_kmh = None
    if header and values.get("sim_seconds", 0) > 0 and "plans" in values:
        duration = values["sim_seconds"]
        attempts = values["plans"]
        rolling = values.get("rolling", bool(beam.get("start_speed")))
        # A run can reach an intermediate stop and miss the final destination.
        final = values.get("destination_reached")
        arrived = bool(values.get("arrived") if final is None else final)
        if virtual:
            initial_kmh = _initial_speed(log)
            if initial_kmh is not None:
                rolling = initial_kmh >= 1.0
                label = re.sub(
                    r"\bdépart(?: souhaité)? [0-9.]+ km/h\b", f"départ {initial_kmh:g} km/h", label
                )
    else:
        progress = progress or _Progress()
        progress.advance(folder)
        if progress.start is None:
            return None
        duration = max(0.0, progress.end - progress.start)
        attempts = progress.attempts
        rolling, arrived = progress.rolling, progress.arrived
    return dict(
        id=folder.name,
        level=beam.get("level", ""),
        label=label,
        backend=config.get("backend", "Alpamayo 2 Edge"),
        traffic=beam.get("traffic", 0),
        rolling=rolling,
        arrived=arrived,
        virtual=virtual,
        follow=follow,
        initial_kmh=initial_kmh,
        duration=duration,
        attempts=attempts,
        finished=bool(values),
        stats=values,
    )


class _IndexEntry(NamedTuple):
    log: tuple[int, int, int]
    meta: tuple[int, int, int] | None
    info: dict | None
    progress: _Progress


# Share incremental scans between tabs and discard entries for deleted runs.
_index = {}
_index_lock = Lock()


def _signature(path):
    item = path.lstat()
    if not stat.S_ISREG(item.st_mode) or _redirected(item):
        raise ValueError("Invalid archive file")
    return item.st_size, item.st_mtime_ns, item.st_ino


def _redirected(item):
    return bool(getattr(item, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _scan():
    current = {}
    for entry in os.scandir(ROOT):
        if not ID.fullmatch(entry.name) or not entry.is_dir(follow_symlinks=False):
            continue
        path = Path(entry.path)
        try:
            if _redirected(entry.stat(follow_symlinks=False)):
                continue
            log = _signature(path / "drive.jsonl")
            try:
                meta = _signature(path / "summary.json")
            except FileNotFoundError:
                meta = None
            previous = _index.get(path)
            if previous and previous.log == log and previous.meta == meta:
                current[path] = previous
                continue
            progress = _Progress()
            if previous and not meta and not previous.meta:
                size, _, inode = previous.log
                if inode == log[2] and size < log[0]:
                    progress = previous.progress
            info = summary(path, progress=progress)
            current[path] = _IndexEntry(log, meta, info, progress)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            # One removed or incomplete recording cannot hide the others.
            continue
    _index.clear()
    _index.update(current)
    return [entry.info for entry in current.values() if entry.info is not None]


def listing():
    if not ROOT.exists():
        return []
    with _index_lock:
        infos = _scan()
    try:
        notes = json.loads(NOTES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        notes = {}
    result = []
    for info in sorted(infos, key=lambda value: value["id"], reverse=True):
        note = notes.get(info["id"], {})
        result.append(
            dict(
                info,
                label=note.get("label") or info["label"],
                note=note.get("note", ""),
                interrupted=note.get("interrupted", False),
                featured=note.get("featured", False),
                chapters=note.get("chapters", []),
            )
        )
    return result


@lru_cache(4)
def _frames(folder, version):
    cameras = {k: {} for k in NAMES}
    # JPEG filenames provide timestamps without opening the NPZ archives.
    root = folder / "frames"
    if root.is_dir() and root.resolve().is_relative_to(folder.resolve()):
        for path in root.glob("*.jpg"):
            ts, _, k = path.stem.partition("-")
            if k in cameras and ts.isdecimal():
                cameras[k][int(ts) / 1e6] = (path, None)
    if any(cameras.values()):
        return cameras
    # Observation archives can repeat a frame in consecutive windows.
    for path in sorted(folder.glob("*.npz")):
        if path.name != "beam.npz" and not path.name.startswith("obs-"):
            continue
        if not safe(folder, path):
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                if "ts_front_wide" not in data and "narrow" in data and "t" in data:
                    for k in ("narrow", "wide"):
                        if k in data:
                            cameras[k].setdefault(round(float(data["t"]), 6), (path, "single"))
                    continue
                for k in NAMES:
                    for idx, t in enumerate(data["ts_" + k]):
                        cameras[k].setdefault(round(float(t), 6), (path, idx))
        except (BadZipFile, OSError, ValueError, KeyError, EOFError):
            continue
    if folder.name.endswith("-probe"):
        sensors = [e["sensor"]["t"] for e in rows(folder) if e["event"] == "probe"]
        for i in (0, 20):
            for k in NAMES:
                path = folder / f"{k}-{i}.jpg"
                if i < len(sensors) and safe(folder, path):
                    cameras[k][round(sensors[i], 6)] = (path, None)
    return cameras


def frames(folder):
    return _frames(
        folder, ((folder / "drive.jsonl").stat().st_size, (folder / "summary.json").exists())
    )


@lru_cache(240)
def jpeg(path, key, idx):
    if idx is None:
        return path.read_bytes()
    with np.load(path, allow_pickle=False) as a:
        frame = a[key] if idx == "single" else a[key][idx]
    image = io.BytesIO()
    Image.fromarray(frame).save(image, "JPEG", quality=89)
    return image.getvalue()


def _wheel_display(wheel):
    if not wheel:
        return None
    keys = (
        "armed",
        "connected",
        "virtual",
        "synchronizing",
        "tracking_seen",
        "catching_up",
        "steering_deg",
        "velocity_deg_s",
        "manual_steer",
        "trip_raw_deg_s",
        "trip_filtered_deg_s",
    )
    return {k: wheel[k] for k in keys if k in wheel}


def _plan(event, camera_lever):
    # A plan becomes visible when the controller receives it.
    t = event["t"] + event["age"]
    points = []
    if event["xyz"] is not None:
        xyz = np.asarray(event["xyz"])
        if xyz.shape in ((64, 3), (33, 3)) and np.isfinite(xyz).all():
            points = (xyz @ np.array(event["rotation"]).T + event["origin"]).round(4).tolist()
    reject = event.get("rejection") or event["error"] or "Motif non enregistré"
    details = event.get("details")
    if details:
        details = {
            key: details[key]
            for key in ("desire", "pulse", "lanes", "edges", "probs", "camera_lever")
            if key in details
        }
        if "lanes" in details:
            details.setdefault("camera_lever", camera_lever)
        for key in ("lanes", "edges", "probs"):
            if key in details:
                details[key] = np.asarray(details[key], float).round(3).tolist()
    return dict(
        t=t,
        obs=event["t"],
        points=points,
        origin=event["origin"],
        action=event.get("action"),
        details=details,
        rotation=event["rotation"],
        valid=event["accepted"],
        reason=event["reasoning"],
        ms=event["metrics"].get("planner_ms"),
        error="" if event["accepted"] else reject,
    )


def _manual_gas(event, cmd):
    """Keep the driver's input separate from the throttle applied by the car."""
    joystick = event.get("joystick_gas")
    if joystick is not None:
        return joystick
    requested = event.get("pedal_request") or 0.0
    if requested > 0.02:
        return requested
    wheel = event.get("wheel") or {}
    if wheel.get("connected") and not wheel.get("virtual") and wheel.get("throttle", 0) > 0.04:
        return wheel["throttle"]
    # Older joystick recordings have only the command after speed limiting.
    if (cmd.get("intervention") or "").startswith("Joystick"):
        return cmd.get("throttle", 0.0)
    return 0.0


def _map_ranges(ticks, notes):
    """Compute framing once in replay time, independent of seeks, trims and FPS."""
    cuts = iter(note["t"] for note in notes if note["kind"] == "interruption")
    cut = next(cuts, float("inf"))
    previous = None
    for tick in ticks:
        # A stable neighbourhood at rest, roughly four seconds ahead at speed.
        target = min(75.0, hypot(20.0, 4.0 * tick["speed"]))
        dt = tick["t"] - previous if previous is not None else 0.0
        if previous is None or tick["t"] >= cut or dt > 0.55:
            ahead = target
            while cut <= tick["t"]:
                cut = next(cuts, float("inf"))
        elif dt > 0.0:
            # Scale changes are relative, so a change at low speed feels
            # as gradual as one on the motorway.
            change = (target - ahead) * -expm1(-dt / 1.5)
            limit = ahead * 0.18 * dt
            ahead += max(-limit, min(limit, change))
        tick["ahead_m"] = round(ahead, 3)
        previous = tick["t"]


def _tick(event, offset):
    sensor = event["sensor"]
    cmd = event.get("cmd") or {}
    signal = event.get("signal") or {}
    pilot = event.get("mode") == "Autonome"
    accel = (event.get("longitudinal") or {}).get("model") if pilot else None
    # The bar represents signed demand, not measured battery power.
    effort = sensor["throttle"] - sensor["brake"] if accel is None else accel / 3.5
    indicators = sensor.get("indicators", 0)
    manual = _manual_gas(event, cmd)
    return dict(
        t=sensor["t"] + offset,
        pos=sensor["pos"],
        dir=sensor["forward"],
        speed=float(np.dot(sensor["vel"], sensor["forward"])),
        signal=signal.get("action"),
        signal_id=signal.get("id"),
        signal_source=signal.get("source"),
        mode=event.get("mode", "Sonde · commande imposée"),
        status=event.get("status", ""),
        target=cmd.get("target"),
        nav=event.get("nav"),
        wheel=_wheel_display(event.get("wheel")),
        curve_speed_m_s=event.get("curve_speed_m_s"),
        steer=sensor["steering_deg"],
        gas=sensor["throttle"],
        brake=sensor["brake"],
        indicators=indicators,
        lamps=sensor.get("lamps", indicators),
        model_accel=round(accel, 3) if accel is not None else None,
        effort=round(max(-1.0, min(1.0, effort)), 4),
        manual_gas=round(min(1.0, max(0.0, manual)), 3),
        pedal_block=event.get("pedal_block") if manual else None,
        remaining=event.get("remaining"),
        damage=sensor["damage"],
        objects=event.get("objects", []),
    )


def timeline(folder):
    ticks, plans, notes = [], [], []
    camera_lever = 0.0
    virtual_rim = False
    for event, offset in _timed_rows(folder):
        kind = event["event"]
        if offset and "t" in event:
            event = dict(event, t=event["t"] + offset)
        if kind == "config":
            camera_lever = (event["config"].get("model") or {}).get("camera_lever", 0.0)
            virtual_rim = bool(
                event["config"].get("virtual_demo") and event["config"].get("virtual_rim")
            )
        elif kind == "plan":
            plans.append(_plan(event, camera_lever))
        elif kind in ("message", "destination", "end"):
            notes.append(
                dict(
                    t=event.get("t", ticks[-1]["t"] if ticks else 0.0),
                    kind=kind,
                    value=event["value"],
                    answer=event.get("answer", ""),
                )
            )
        elif kind == "stage":
            notes.append(
                dict(t=event["t"], kind=kind, value=f"Étape atteinte · {event['value']}", answer="")
            )
        elif kind == "interruption":
            notes.append(
                dict(t=event["t"], kind=kind, value=event["status"], answer="Passage en manuel")
            )
        elif kind == "reroute":
            before, after = event.get("before"), event.get("after")
            delta = f"{after - before:+.0f} m" if before is not None and after is not None else ""
            notes.append(dict(t=event["t"], kind=kind, value="Itinéraire recalculé", answer=delta))
        elif "sensor" in event:
            ticks.append(_tick(event, offset))
    if not ticks:
        raise ValueError("No timeline")
    _map_ranges(ticks, notes)
    # A decision may be logged just before an aborted command and have no corresponding tick.
    end = max(ticks[-1]["t"], plans[-1]["t"] if plans else ticks[-1]["t"])
    return dict(
        ticks=ticks,
        plans=plans,
        notes=notes,
        end=end,
        virtual_rim=virtual_rim,
        frames={k: sorted(d) for k, d in frames(folder).items()},
    )


@lru_cache(3)
def encoded(folder, version):
    data = timeline(folder)
    if to_json:
        return to_json(data, inf_nan_mode="null")
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()


@lru_cache(12)
def driven_trace(folder, version):
    """Sample by distance or time, keeping both endpoints of the drive."""
    points = []
    first = latest = None
    for event, offset in _timed_rows(folder):
        s = event.get("sensor")
        if not s:
            continue
        stamp = s["t"] + offset
        if first is None:
            first = stamp
        x, y, z = s["pos"]
        dx, dy = s["forward"][:2]
        if not all(map(isfinite, (stamp, x, y, z, dx, dy))):
            continue
        latest = [
            round(stamp - first, 3),
            round(x, 2),
            round(y, 2),
            round(z, 2),
            round(dx, 3),
            round(dy, 3),
        ]
        if (
            not points
            or (points[-1][1] - x) ** 2 + (points[-1][2] - y) ** 2 >= 1.0
            or stamp - first - points[-1][0] >= 0.5
        ):
            points.append(latest)
    if points and points[-1] != latest:
        points.append(latest)
    if len(points) > 6000:
        points = [points[index] for index in np.linspace(0, len(points) - 1, 6000, dtype=int)]
    return json.dumps(points, allow_nan=False, separators=(",", ":")).encode()


def road_geometry(folder):
    """Load an optional static road layer only when the overview is opened."""
    path = folder / "roads.npz"
    if not safe(folder, path):
        return b"{}"
    try:
        with np.load(path, allow_pickle=False) as data:
            points, edges = data["points"], data["edges"]
            if (
                points.ndim != 2
                or points.shape[1] < 2
                or edges.ndim != 2
                or edges.shape[1] != 2
                or points.dtype.kind not in "iuf"
                or edges.dtype.kind not in "iu"
                or not np.isfinite(points[:, :2]).all()
                or np.any(edges < 0)
                or np.any(edges >= len(points))
            ):
                return b"{}"
            layer = dict(points=points[:, :2].round(2).tolist(), edges=edges.tolist())
    except (OSError, BadZipFile, ValueError, TypeError, KeyError, EOFError):
        return b"{}"
    return json.dumps(layer, allow_nan=False, separators=(",", ":")).encode()


def get(path, live):
    parts = path.strip("/").split("/")
    if parts == ["replay"]:
        html = (DASHBOARD / "replay.html").read_text(encoding="utf-8")
        return html.replace(
            "__DIRECT__", "" if live else "hidden"
        ).encode(), "text/html; charset=utf-8"
    if parts == ["replay", "suivi"]:
        return (DASHBOARD / "suivi.html").read_bytes(), "text/html; charset=utf-8"
    if parts == ["replay", "suivi.json"]:
        return _progress_report(), "application/json; charset=utf-8"
    if len(parts) == 2 and parts[0] == "replay" and parts[1] in ("clip.js", "clip.css"):
        mime = "text/javascript" if parts[1].endswith(".js") else "text/css"
        return (DASHBOARD / parts[1]).read_bytes(), mime + "; charset=utf-8"
    if parts == ["replay", "list"]:
        return json.dumps(listing(), allow_nan=False).encode(), "application/json"
    if len(parts) == 3 and parts[:2] == ["replay", "trace"]:
        folder = directory_for(parts[2])
        log = folder / "drive.jsonl"
        if not safe(folder, log):
            raise ValueError("Invalid trace")
        stat = log.stat()
        return driven_trace(folder, (stat.st_size, stat.st_mtime_ns)), "application/json"
    if len(parts) == 3 and parts[:2] == ["replay", "map"]:
        return road_geometry(directory_for(parts[2])), "application/json"
    if len(parts) == 3 and parts[:2] == ["replay", "data"]:
        folder = directory_for(parts[2])
        stat = (folder / "drive.jsonl").stat()
        return encoded(
            folder, (stat.st_size, stat.st_mtime_ns, (folder / "summary.json").exists())
        ), "application/json"
    if len(parts) == 5 and parts[:2] == ["replay", "frame"] and parts[3] in NAMES:
        folder = directory_for(parts[2])
        t = round(float(parts[4]), 6)
        if not 0 <= t < 1e9:
            raise ValueError("Invalid timestamp")
        dest = folder / "frames" / f"{round(t * 1e6)}-{parts[3]}.jpg"
        if safe(folder, dest):
            return jpeg(dest, parts[3], None), "image/jpeg"
        file, index = frames(folder)[parts[3]][t]
        if safe(folder, file):
            return jpeg(file, parts[3], index), "image/jpeg"
    raise ValueError("Unknown replay")


if __name__ == "__main__":
    import argparse

    from .ui import Dashboard

    parser = argparse.ArgumentParser(description="Revoir les sessions Apex hors ligne")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    dashboard = Dashboard(None, args.port)
    try:
        dashboard.done.wait()
    except KeyboardInterrupt:
        pass
    finally:
        dashboard.close()
