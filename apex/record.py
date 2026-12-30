"""Record telemetry, camera frames and summary metrics for each drive."""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from queue import Full, Queue
from threading import Event, Thread
from time import perf_counter, strftime

import numpy as np
from PIL import Image

from .types import Observation


def save_obs(path, obs):
    np.savez(
        path,
        t=obs.t,
        xyz=obs.xyz,
        rotations=obs.rotations,
        navigation=obs.navigation,
        **obs.images,
        **{"ts_" + k: v for k, v in obs.timestamps.items()},
    )


def load_obs(path):
    with np.load(path, allow_pickle=False) as data:
        stamps = {k[3:]: data[k] for k in data if k.startswith("ts_")}
        return Observation(
            float(data["t"]),
            {k: data[k] for k in stamps},
            data["xyz"],
            data["rotations"],
            str(data["navigation"]),
            stamps,
        )


def percentiles(values):
    if not values:
        return None
    return dict(
        zip(("median", "p95", "max"), np.round(np.percentile(values, [50, 95, 100]), 3).tolist())
    )


class Journal:
    """Queue complete log lines so a slow disk cannot block the control loop."""

    def __init__(self, stream, capacity=2048):
        self.stream = stream
        self.lines = Queue(maxsize=capacity)
        self.dropped = self.written = self.failed = self.backlog = 0
        self.error = ""
        self.longest = 0.0
        self.thread = Thread(target=self._run, name="drive-log", daemon=True)
        self.thread.start()

    def write(self, line):
        try:
            self.lines.put_nowait(line)
        except Full:
            self.dropped += 1

    def _run(self):
        while (line := self.lines.get()) is not None:
            if isinstance(line, tuple):
                try:
                    print(*line, flush=True)
                except (OSError, ValueError):
                    pass
                continue
            self.backlog = max(self.backlog, self.lines.qsize())
            start = perf_counter()
            try:
                self.stream.write(line)
                self.written += 1
            except (OSError, ValueError) as exc:
                self.failed += 1
                self.error = str(exc)
            self.longest = max(self.longest, perf_counter() - start)

    def close(self):
        self.lines.put(None)
        self.thread.join()
        try:
            self.stream.close()
        except OSError as exc:
            self.error = str(exc)
        return dict(
            written=self.written,
            dropped=self.dropped,
            failed=self.failed,
            error=self.error,
            max_waiting=self.backlog,
            max_write_ms=round(1000.0 * self.longest, 3),
        )


class Record:
    def __init__(self, mode):
        self.path = Path("runs") / (strftime("%Y%m%d-%H%M%S") + "-" + mode)
        self.path.mkdir(exist_ok=True, parents=True)
        self.journal = Journal((self.path / "drive.jsonl").open("w", encoding="utf-8", buffering=1))
        self.captures, self.inferences, self.planning, self.ages = [], [], [], []
        self.reactions = []
        self.pending_command = None
        self.preparations, self.applied = [], []
        self.gpu, self.stopped = [], Event()
        self.thread = Thread(target=self.monitor, daemon=True)
        self.thread.start()
        self.replay_offset = 0.0
        self.virtual_demo = False
        self.images = Queue(maxsize=6)
        self.dropped = 0
        self.encoder = Thread(target=self.encode, name="replay", daemon=True)
        self.encoder.start()
        self.distance = self.auto_time = self.elapsed = 0.0
        self.collisions = self.departures = self.reversals = 0
        self.damage_total = 0.0
        self.damage_events = 0
        self.damage_origin = self.damage_changed = None
        self.last = self.start = self.last_damage = self.last_steer = self.last_pose = (
            self.last_tick
        ) = None
        self.steer_sign = 0
        self.was_out = False
        self.wheel_error, self.releases, self.fps = [], [], []
        self.ticks = self.auto_ticks = 0
        self.mode = mode
        self.baseline = self.model_mib = self.beam_mib = None
        self.original_distance = self.last_destination = None
        self.arrivals = 0
        self.rolling = self.arrived = False
        self.reroutes, self.previous_remaining = 0, None

    def monitor(self):
        try:
            with subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                    "-lms",
                    "500",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as process:
                try:
                    for line in process.stdout:
                        if self.stopped.is_set():
                            break
                        self.gpu.append(tuple(map(int, line.strip().split(","))))
                finally:
                    process.terminate()
        except (OSError, ValueError):
            return

    def progress(self, *parts):
        # Give telemetry priority over console output.
        if self.journal.lines.qsize() <= 1:
            self.journal.write(parts)

    def gpu_now(self):
        return self.gpu[-1][0] if self.gpu else None

    def frame(self, t, images):
        try:
            self.images.put_nowait((t + self.replay_offset, images))
        except Full:
            self.dropped += 1

    def encode(self):
        folder = self.path / "frames"
        while (item := self.images.get()) is not None:
            t, images = item
            try:
                folder.mkdir(exist_ok=True)
                for key, image in images.items():
                    dest = folder / f"{round(t * 1e6)}-{key}.jpg"
                    temp = dest.with_suffix(".part")
                    Image.fromarray(image).save(temp, format="JPEG", quality=86)
                    temp.replace(dest)
            except OSError:
                self.dropped += 1

    def write(self, event, **values):
        if event == "interruption" and values.get("last_t", 0.0) > values.get("t", 0.0):
            # Separate JPEG timestamps by 1 ms after a reset. Keep raw sensor time.
            self.replay_offset += values["last_t"] - values["t"] + 0.001
            values["replay_offset"] = self.replay_offset
        if event == "config":
            self.virtual_demo = values["config"].get("virtual_demo", False)
        if "sensor" in values:
            status = values.get("status", "")
            self.rolling |= "départ lancé" in status
            if status == "Destination atteinte" and not self.arrived:
                self.arrivals += 1
                self.arrived = True
        self.journal.write(
            json.dumps(
                dict(event=event, wall=perf_counter(), **values),
                ensure_ascii=False,
                allow_nan=False,
                default=float,
            )
            + "\n"
        )

    def record_damage(self, t, damage):
        if self.last_damage is None or damage < self.last_damage:
            self.damage_origin = damage
            self.damage_changed = None
        elif damage > self.last_damage:
            if self.damage_changed is None or t - self.damage_changed > 0.5:
                self.damage_origin = self.last_damage
                self.damage_events += 1
            self.damage_total += damage - self.last_damage
            if self.last_damage <= self.damage_origin + 20 < damage:
                self.collisions += 1
            self.damage_changed = t
        self.last_damage = damage

    def _record_navigation(self, nav, t):
        if nav.offroad and not self.was_out:
            self.departures += 1
        self.was_out = bool(nav.offroad)
        # Keep the original leg distance across reroutes.
        destination = getattr(nav, "destination", None)
        if destination != self.last_destination:
            self.last_destination = destination
            self.arrived = False
            self.original_distance = None
        if self.original_distance is None:
            self.original_distance = nav.remaining
        if nav.reroutes != self.reroutes:
            self.reroutes = nav.reroutes
            self.write(
                "reroute",
                t=t,
                count=self.reroutes,
                before=self.previous_remaining,
                after=nav.remaining,
            )
        self.previous_remaining = nav.remaining

    def tick(self, sensor, pose, cmd, sup, wheel):
        now = perf_counter()
        self.last_tick = now
        if self.start is None:
            self.start = now
        if self.last_pose is not None:
            dt = pose.t - self.last_pose.t
            if 0.0001 < dt <= 0.25:
                self.elapsed += dt
                if self.last == "Autonome":
                    self.auto_time += dt
                    self.auto_ticks += 1
                    self.distance += min(
                        70 * dt, float(np.linalg.norm(pose.pos - self.last_pose.pos))
                    )
        self.last_pose, self.last = pose, sup.mode
        self.ticks += 1
        self.record_damage(pose.t, sensor.damage)
        self._record_navigation(sup.nav, pose.t)
        if wheel.armed and not getattr(wheel, "synchronizing", False):
            self.wheel_error.append(abs(wheel.steering_deg - sensor.steering_deg))
        if sup.release_ms is not None and (
            not self.releases or self.releases[-1] != sup.release_ms
        ):
            self.releases.append(sup.release_ms)
        if cmd:
            if self.last_steer is not None and abs(self.last_steer - cmd.steering) > 0.005:
                sign = np.sign(cmd.steering - self.last_steer)
                self.reversals += int(sign * self.steer_sign < 0)
                self.steer_sign = sign
            self.last_steer = cmd.steering
        wheel_state = asdict(wheel)
        if self.virtual_demo:
            wheel_state.update(virtual=True, connected=False)
        self.write(
            "tick",
            sensor=asdict(sensor),
            cmd=asdict(cmd) if cmd else None,
            mode=sup.mode,
            status=sup.status,
            nav=sup.nav.direction,
            wheel=wheel_state,
            signal=sup.signals.observed,
            remaining=sup.nav.remaining,
            objects=sup.objects,
            plan_age_ms=round(1000.0 * (pose.t - sup.plan.t), 2) if sup.plan else None,
            curve_speed_m_s=sup.tracker.curve_speed if sup.plan else None,
            longitudinal=(
                dict(
                    model=sup.tracker.acceleration,
                    curve=sup.tracker.curve_offset,
                    cruise=sup.tracker.cruise.acceleration,
                    lead=sup.tracker.cruise.lead_target,
                    target=sup.tracker.cruise.target,
                    should_stop=sup.tracker.cruise.stop,
                )
                if sup.plan
                and sup.tracker.cruise is not None
                and sup.tracker.cruise.stamp is not None
                else None
            ),
            visual_mix=sup.tracker.visual_mix if sup.plan else None,
            brake_bias_m_s2=sup.tracker.brake_bias if sup.plan else None,
            accel_delta_m_s2=sup.tracker.accel_delta
            if sup.plan and sup.tracker.standard_accel
            else None,
            pedal_block=sup.pedal_block,
            pedal_request=getattr(sup, "pedal_request", 0.0),
            joystick_gas=getattr(getattr(sup, "touchpad", None), "joystick_gas", None),
            indicator_auto=bool(getattr(sup, "indicators", None) and sup.indicators.auto),
            gpu=self.gpu[-1] if self.gpu else None,
        )

    def rates(self):
        seconds = max(0.001, self.last_tick - self.start) if self.start else 1.0
        return dict(
            control_hz_wall=round(max(0, self.ticks - 1) / seconds, 3),
            control_hz_sim=round((self.ticks - 1) / self.elapsed, 3) if self.elapsed else None,
            plan_hz_wall=round(len(self.planning) / seconds, 3),
            rtf=round(self.elapsed / seconds, 4),
        )

    def close(self, sup=None):
        self.stopped.set()
        self.images.put(None)
        self.encoder.join()
        self.thread.join(1)
        journal = self.journal.close()
        remaining = sup.nav.remaining if sup else None
        summary = dict(
            mode=self.mode,
            **self.rates(),
            sim_seconds=self.elapsed,
            dropped_framesets=self.dropped,
            journal=journal,
            rolling=self.rolling,
            arrived=self.arrived,
            arrivals=self.arrivals,
            reroutes=self.reroutes,
            auto_seconds=self.auto_time,
            auto_m=self.distance,
            destination_reached=sup.arrived if sup and self.original_distance else None,
            remaining_m=remaining,
            route_completion=(
                max(0.0, 1 - remaining / self.original_distance)
                if self.original_distance and remaining is not None
                else None
            ),
            plans=len(self.planning),
            accepted=sup.accepted if sup else 0,
            expired_plans=sup.gap_count if sup else 0,
            interventions=sup.interventions if sup else None,
            per_km=sup.interventions * 1000 / self.distance if self.distance and sup else None,
            damage_spikes=self.collisions,
            damage_events=self.damage_events,
            damage_total=self.damage_total,
            road_exit_estimates=self.departures if sup and sup.nav.roads else None,
            steering_reversals=self.reversals,
            wheel_error_deg=percentiles(self.wheel_error),
            release_ms=percentiles(self.releases),
            fps=percentiles(self.fps),
            camera_ms=percentiles(self.captures),
            inference_ms=percentiles(self.inferences),
            prepare_ms=percentiles(self.preparations),
            capture_to_command_ms=percentiles(self.applied),
            capture_to_plan_ms=percentiles(self.reactions),
            gpu_percent=percentiles([v[1] for v in self.gpu]),
            planning_ms=percentiles(self.planning),
            plan_age_s=percentiles(self.ages),
            initial_mib=self.gpu[0][0] if self.gpu else None,
            after_load_mib=self.model_mib,
            after_beam_mib=self.beam_mib,
            peak_total_mib=max((x for x, _ in self.gpu), default=None),
        )
        data = json.dumps(summary, indent=2, allow_nan=False)
        (self.path / "summary.json").write_text(data, encoding="utf-8")
        print(self.path, data, flush=True)
