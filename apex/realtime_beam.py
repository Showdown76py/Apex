"""Continuous BeamNG simulation with one vehicle exchange per tick.

The simulation thread owns the vehicle connection. A game engine query worker
can run between start_realtime() and stop_realtime(). Streaming frames lack
exposure timestamps, so both views use the time of observation.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections import deque
from typing import NamedTuple

import numpy as np

from .beam import Beam, Telemetry, _drive_args, spring_crops
from .beam_lua import NORMAL_CLOCK as _NORMAL_CLOCK
from .beam_lua import REALTIME_RELEASE as _VE_RELEASE
from .beam_lua import REALTIME_SETUP as _VE_SETUP

_MAX_WALL_AGE = 0.075


class _Command(NamedTuple):
    reply: object
    sample_t: float
    source_t: float
    sent_wall: float


class RealTimeBeam(Beam):
    """Prepare the scenario paused, then run continuously without step RPCs."""

    def __init__(self, cfg, wheel_cfg=None):
        opts = dict(
            cfg,
            camera_profile="springbok",
            spring_single=True,
            spring_pipeline=False,
            spring_interpolate=False,
        )
        super().__init__(opts, wheel_cfg=wheel_cfg)
        self.camera_hz = float(cfg.get("rt_camera_hz", 30.0))
        self.max_source_age = float(cfg.get("rt_max_age", 0.16))
        if not (10 <= self.camera_hz <= 60 and 0.05 <= self.max_source_age <= 0.30):
            raise ValueError("Cadence ou durée de validité temps réel invalide")
        self.realtime = False
        self._pending = None
        self._latest = self._last_frame = self._frame_t = None
        self.source_t = None
        self.last_rejection = ""
        self._read_wall = 0.0
        self._stats = {}
        self._ages = deque(maxlen=8192)

    @property
    def stats(self):
        """Session counts and recent command timings in milliseconds.

        Sample and plan ages use the vehicle clock. Round trips use wall time.
        """
        result = dict(self._stats, age_samples=len(self._ages))
        if self._ages:
            rows = np.percentile(np.asarray(self._ages), [50, 95, 100], axis=0).T
            for name, row in zip(("sample_age_ms", "source_age_ms", "ack_wall_ms"), rows):
                result[name] = dict(zip(("p50", "p95", "max"), np.round(row, 3).tolist()))
        return result

    def _camera_transport(self):
        return dict(
            requested_update_time=1 / self.camera_hz, is_using_shared_memory=True, is_streaming=True
        )

    def start_realtime(self):
        if self.realtime or not (self._paused and self._installed):
            raise RuntimeError("Le passage en temps réel exige un scénario préparé en pause")
        self.release()
        self._next = self._time = self._frame_t = self._latest = None
        self.last_rejection = ""
        self._ages.clear()
        self._stats = dict(
            frames=0,
            duplicate=0,
            unstable=0,
            stale=0,
            empty=0,
            commands=0,
            accepted=0,
            rejected=0,
            extra_reads=0,
        )
        self.cameras["combined"].set_max_pending_requests(1)
        self._last_frame = self._copy_frame()
        script = _VE_SETUP % (self.max_source_age, self.max_source_age)
        if self.vehicle.queue_lua_command(script, response=True) != "ok":
            raise RuntimeError("Initialisation des commandes temps réel refusée")
        try:
            self.bng.settings.set_nondeterministic()
            if self.cfg.get("rt_fps_limit"):
                self.bng.settings.set_steps_per_second(int(self.cfg["rt_fps_limit"]))
            else:
                self.bng.settings.remove_step_limit()
            if self.bng.control.queue_lua_command(_NORMAL_CLOCK, response=True) != "ok":
                raise RuntimeError("Vitesse de simulation ×1 non confirmée")
            self.bng.control.resume()
            self._paused = False
            self.realtime = True
        except BaseException:
            self.bng.control.pause()
            self._configure_rate()
            raise

    def stop_realtime(self):
        if not self.realtime:
            return
        try:
            self.release()
        finally:
            self.bng.control.pause()
            self._paused = True
            self.realtime = False
            self._latest = self._last_frame = self._frame_t = None
            self._next = self._time = None
            self._configure_rate()

    def reset_trial(self, pos=None, rot_quat=None):
        self.stop_realtime()
        return super().reset_trial(pos=pos, rot_quat=rot_quat)

    def step(self, n=1):
        if self.realtime:
            raise RuntimeError("Pas discret interdit en simulation continue")
        super().step(n)

    def resync(self, sample, changed):
        """Discard the last frame and sample after a handover or reset."""
        self.release()
        self._frame_t = sample.t
        self._last_frame = self._copy_frame()
        self._latest = None
        self._stats["interruptions"] = self._stats.get("interruptions", 0) + 1
        if changed:
            return self.vehicle.queue_lua_command(
                'return apexBridge.resetReason or "unknown"', response=True
            )
        return "telemetry"

    def _raw_frame(self):
        # The stream exposes mutable shared memory. Copy any frame we keep.
        raw = self.cameras["combined"].stream_raw().get("colour")
        if raw is None:
            return None
        if len(raw) != math.prod(self.resolution) * 4:
            raise ValueError("Taille du flux RGBA Springbok invalide")
        return raw

    def _copy_frame(self):
        return bytes(self._raw_frame() or b"")

    def _stable(self, frame):
        # Compare the entire frame against shared memory to detect torn reads.
        current = self._raw_frame()
        return current is not None and np.array_equal(
            np.frombuffer(frame, np.uint64), np.frombuffer(current, np.uint64)
        )

    def capture_fresh(self, sensor: Telemetry | None = None):
        """Pair the latest sample with a fresh, stable camera frame if available."""
        if not self.realtime:
            raise RuntimeError("Flux caméra hors session temps réel")
        if sensor is None:
            sensor = self.read()
        if (
            self._latest is not sensor
            or time.perf_counter() - self._read_wall > _MAX_WALL_AGE
            or (self._frame_t is not None and sensor.t <= self._frame_t)
        ):
            self._stats["stale"] += 1
            return None
        frame = self._copy_frame()
        if not frame:
            self._stats["empty"] += 1
            return None
        if frame == self._last_frame:
            self._stats["duplicate"] += 1
            return None
        if not self._stable(frame):
            self._stats["unstable"] += 1
            return None
        width, height = self.resolution
        rgba = np.frombuffer(frame, np.uint8).reshape(height, width, 4)
        if not rgba[::16, ::16, :3].any():
            self._stats["empty"] += 1
            return None
        images = spring_crops(rgba, scale=self.sensor_scale, integrate=self.integrate_wide)
        self._last_frame, self._frame_t = frame, sensor.t
        self._stats["frames"] += 1
        return sensor, images

    def capture(self):
        if not self.realtime:
            return super().capture()
        pair = self.capture_fresh(self._latest)
        return None if pair is None else pair[1]

    def _receive_pending(self):
        pending, self._pending = self._pending, None
        message = pending.reply.recv("ExecutedLuaChunkVE")["resp"]
        elapsed = time.perf_counter() - pending.sent_wall
        status, _, values = message.partition("|")
        sample = self._telemetry(values)
        if status != "ok":
            self.last_rejection = status
            self._stats["rejected"] += 1
            self._owned = False
            return sample  # A reset can repeat the last timestamp.
        self._stats["accepted"] += 1
        self._ages.append(
            (
                1000 * (sample.t - pending.sample_t),
                1000 * (sample.t - pending.source_t),
                1000 * elapsed,
            )
        )
        # Queued replies and commands from the same tick need a fresh read.
        if sample.t == pending.sample_t or elapsed > _MAX_WALL_AGE:
            return None
        return sample

    def read(self):
        if not self.realtime:
            return super().read()
        sample = None
        if self._pending is not None:
            sample = self._receive_pending()
            if sample is None:
                self._stats["extra_reads"] += 1
        if sample is None:
            sample = super().read()
        self._latest = sample
        self._read_wall = time.perf_counter()
        return sample

    def indicate(self, side, *, automatic=False):
        if not self.realtime or side not in (-1, 0, 1):
            raise ValueError("Clignotant invalide")
        name = "left" if side == 1 else "right"
        action = (
            f"electrics.set_{name}_signal(true,{'false' if automatic else 'true'})"
            if side
            else "electrics.stop_turn_signal()"
        )
        self.vehicle.queue_lua_command(
            "local h=electrics.values.hazard_enabled; if h~=1 and h~=true then "
            f"{action}; apexBridge.indicator={'true' if side else 'nil'} end",
            response=False,
        )

    def honk(self, active):
        value = "true" if active else "false"
        self.vehicle.queue_lua_command(
            f"electrics.horn({value}); apexBridge.honking={value}", response=False
        )

    def control(self, steering, throttle, brake, *, source_t=None, reverse=False):
        if not self.realtime:
            return super().control(steering, throttle, brake)
        source = self.source_t if source_t is None else source_t
        self.source_t = None
        if self._pending is not None or self._latest is None:
            raise RuntimeError("Lire la télémétrie avant chaque commande temps réel")
        sample = self._latest
        source = sample.t if source is None else float(source)
        args = _drive_args(steering, throttle, brake) if math.isfinite(source) else None
        if args is None:
            self.release()
            raise ValueError("Commande temps réel invalide")
        extra = ",true" if reverse else ""
        chunk = (
            f"return apexBridge.rtControl({sample.t:.12f},{source:.12f},{sample.reset_id},"
            f"{args}{extra})"
        )
        self._owned = True
        sent = time.perf_counter()
        reply = self.vehicle.connection.send(dict(type="QueueLuaCommandVE", chunk=chunk, resp=True))
        self._pending = _Command(reply, sample.t, source, sent)
        self._stats["commands"] += 1

    def release(self):
        self.source_t = None
        if not self.realtime:
            return super().release()
        if self._owned or self._pending is not None:
            # Release before draining the earlier reply. BeamNGpy routes replies by ID.
            if self.vehicle.queue_lua_command(_VE_RELEASE, response=True) != "ok":
                raise RuntimeError("Reprise manuelle non confirmée")
            self._owned = False
            if self._pending is not None:
                self._receive_pending()

    def close(self):
        if self.realtime:
            with contextlib.suppress(Exception):
                self.release()
            self.realtime = False
        super().close()
