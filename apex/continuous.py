"""Continuous physical time in BeamNG.tech, asynchronous Springbok decisions."""

from collections import deque
from threading import Event, Thread
from time import perf_counter, sleep

import numpy as np

from .cues import CockpitCues
from .driving import pose_jumped, record_applied, stopped, update_navigation
from .supervision import Mode
from .types import Pose


class ExposureHistory:
    """Interpolate recent odometry to the estimated camera exposure time."""

    def __init__(self, delay):
        if not np.isfinite(delay) or delay < 0:
            raise ValueError("Délai de caméra invalide")
        self.delay = delay
        self.poses = deque()

    def push(self, pose):
        self.poses.append(pose)
        stamp = pose.t - self.delay
        while len(self.poses) > 1 and self.poses[1].t <= stamp:
            self.poses.popleft()

    def sample(self):
        a = self.poses[0]
        stamp = self.poses[-1].t - self.delay
        if stamp <= a.t:
            return a
        b = self.poses[1]
        u = (stamp - a.t) / (b.t - a.t)
        # Restore orthonormal axes after interpolation.
        axes = a.rotation + u * (b.rotation - a.rotation)
        left, _, right = np.linalg.svd(axes)
        return Pose(
            stamp, a.pos + u * (b.pos - a.pos), left @ right, a.speed + u * (b.speed - a.speed)
        )


class RenderPacing:
    """Reduce rendering when inference exceeds its budget for a model frame."""

    def __init__(self, maximum, model_hz):
        self.rate = self.maximum = int(maximum)
        self.lower = min(self.maximum, 2 * int(model_hz))
        self.period_ms = 1000.0 / model_hz
        self.spare = 0

    def update(self, measurements, gpu_percent=None):
        if self.maximum == self.lower or not measurements:
            self.spare = 0
            return None
        p90 = float(np.percentile(measurements, 90))
        if self.rate == self.maximum:
            if p90 <= self.period_ms:
                return None
            self.rate = self.lower
        else:
            # Check GPU headroom before restoring the full render rate.
            room = gpu_percent is None or gpu_percent * self.maximum <= 100.0 * self.lower
            self.spare = (
                self.spare + 1 if room and p90 + 1000.0 / self.maximum < self.period_ms else 0
            )
            if self.spare < 3:
                return None
            self.rate = self.maximum
        self.spare = 0
        return self.rate


class RenderStats:
    """Renderer stats and optional GPU pacing on the GE connection only."""

    def __init__(self, beam, record, pacing=None):
        self.pacing = pacing
        self.done = Event()
        self.thread = Thread(
            target=self._run, args=(beam, record), daemon=True, name="render-stats"
        )
        self.thread.start()

    def _run(self, beam, record):
        previous = len(record.inferences)
        while not self.done.is_set():
            try:
                rate = beam.fps()
                if rate:
                    record.fps.append(rate)
                if self.pacing:
                    end = len(record.inferences)
                    samples = record.inferences[previous:end]
                    previous = end
                    # The GPU monitor samples at 2 Hz, this loop at 1 Hz.
                    gpu = max((usage for _, usage in record.gpu[-2:]), default=None)
                    limit = self.pacing.update(samples, gpu)
                    if limit and not self.done.is_set():
                        beam.bng.settings.set_steps_per_second(limit)
                        record.write(
                            "render_rate",
                            fps=limit,
                            sample_count=len(samples),
                            inference_p90_ms=round(float(np.percentile(samples, 90)), 2),
                        )
            except Exception as exc:
                record.write("render_error", error=str(exc)[:180])
                return
            self.done.wait(1.0)

    def close(self):
        self.done.set()
        self.thread.join()


_INTERRUPTIONS = {
    "heartbeat": "Commande expirée dans BeamNG",
    "watchdog": "Commande expirée dans BeamNG",
    "plan": "Plan expiré dans BeamNG",
    "stale": "Plan expiré dans BeamNG",
    "vehicle": "Véhicule réinitialisé",
    "frozen": "Simulation en pause",
    "telemetry": "Télémétrie interrompue",
}


def resynchronize(beam, wheel, sup, record, sensor, last, generation, *, frozen=False):
    """Revoke control and discard pending plans before returning to manual mode."""
    previous = sup.status
    sup.takeover("Télémétrie interrompue")
    sup.service(beam, wheel)
    reason = beam.resync(sensor, sensor.reset_id != generation)
    if frozen:
        reason = "frozen"
    sup.status = _INTERRUPTIONS.get(reason, "Télémétrie interrompue")
    sup.wait_follow = sup.follow_ready = False
    sup.departing = False
    if reason == "vehicle":
        sup.damage_baseline = None
    sup.nav.last_pulse = None
    record.write(
        "interruption",
        t=sensor.t,
        last_t=last.t,
        previous=previous,
        old_generation=generation,
        generation=sensor.reset_id,
        reason=reason,
        status=sup.status,
    )
    print(sup.status, reason, generation, "→", sensor.reset_id, flush=True)


class WheelUnavailable(RuntimeError):
    """The input owner has been revoked. Simulation must be paused."""


def _pause_after_disconnect(beam, wheel, sup, record, ui, reason, failures):
    if beam.realtime or not beam._paused:
        raise RuntimeError("Pause non confirmée après perte du G29")
    sup.takeover(reason)
    sup.service(beam, wheel)
    sup.nav.last_pulse = None
    sup.follow_ready = sup.wait_follow = False
    record.pending_command = None
    sensor = beam.read()
    pose = Pose.from_sensor(sensor)
    if not failures:
        record.write("interruption", t=pose.t, reason="wheel", status=reason)
    print("G29 indisponible · simulation en pause", reason, flush=True)
    sup.status = "En pause · reconnexion du G29"
    snap = wheel.snapshot()
    ui.publish(sensor, pose, None, sup, snap, record, None)
    # Wait for the old input thread to release the wheel before retrying.
    while not wheel.closed:
        if ui.done.wait(0.1):
            return False
    return not ui.done.wait(min(5.0, 1.0 + failures))


def drive_cockpit(
    beam,
    planner,
    sup,
    cfg,
    args,
    record,
    ui,
    set_destination,
    read_inputs,
    update_result,
    *,
    factory,
):
    """Keep the paused scenario and dashboard across G29 disconnects."""
    if not (ui and args.follow_g29 and not args.auto and sup.coupled):
        raise ValueError("Le cockpit requiert un G29 couplé et un engagement manuel")
    initialized = False
    failures = 0

    def initialize(*values):
        nonlocal initialized
        if not initialized:
            set_destination(*values)
            initialized = True

    while not ui.done.is_set():
        wheel = factory()
        entered = False
        had_input = False
        try:
            with wheel:
                entered = True
                had_input = wheel.snapshot().connected
                try:
                    drive_live(
                        beam,
                        planner,
                        wheel,
                        sup,
                        cfg,
                        args,
                        record,
                        ui,
                        initialize,
                        read_inputs,
                        update_result,
                    )
                finally:
                    wheel.disarm()
                    beam.release()
            return
        except WheelUnavailable as exc:
            reason = str(exc)
        except TimeoutError as exc:
            # Only wheel startup timeouts are recoverable here.
            if entered:
                raise
            reason = str(exc)
        if had_input:
            failures = 0
        if not _pause_after_disconnect(beam, wheel, sup, record, ui, reason, failures):
            return
        failures += 1


def _paused_preview(beam, args):
    from .beam import spring_crops

    preview = None
    frame = bytes(beam._raw_frame() or b"")
    if frame:
        preview = spring_crops(np.frombuffer(frame, np.uint8).reshape(608, 1024, 4))
    capture = getattr(beam, "capture", None)
    if (
        callable(capture)
        and (getattr(args, "resume_here", False) or getattr(args, "web_drive", False))
        and (not preview or not preview["wide"].any())
    ):
        # Ask for one render if the shared stream is still blank.
        try:
            preview = capture()
        except (RuntimeError, ValueError, TimeoutError) as exc:
            print("Aperçu disponible au départ ·", exc, flush=True)
            preview = None
    return preview


def _manual_start_requested(ui, sup, snap, manual, web):
    if web:
        if ui.web_manual.is_set() and not sup.owned:
            ui.web_manual.clear()
            return True
        return False

    if snap.fault or not snap.connected:
        raise WheelUnavailable(snap.fault or "G29 absent")
    if manual is None or not manual.is_set():
        return False
    manual.clear()
    return not (snap.armed or snap.buttons or snap.interlock or sup.revoked.is_set() or sup.owned)


def wait_for_driver(beam, wheel, sup, args, record, ui, set_destination, read_inputs):
    """Wait for a local manual start or a physical engagement, never arm via HTTP."""
    sensor = beam.read()
    pose = Pose.from_sensor(sensor)
    set_destination(args, sup, sensor, pose, record)
    preview = _paused_preview(beam, args)
    if preview:
        sup.signals.observed = sup.vision.observe(pose, preview["wide"])
    web = getattr(args, "web_drive", False)
    print(
        "En pause · Démarrer depuis le site"
        if web
        else "En pause · initialiser le G29, puis L3 pour engager",
        flush=True,
    )
    if web:
        sup.status = "En pause · démarrage depuis le site"
        ui.web_waiting = True
    # A manual start request expires when this pause ends.
    manual = Event() if sup.rolling_engage else None
    ui.manual_start = manual
    try:
        while not ui.done.is_set():
            read_inputs(ui, sup, beam, wheel, pose, record)
            if ui.done.is_set():
                break
            if sup.planning:
                return True
            snap = wheel.snapshot()
            if _manual_start_requested(ui, sup, snap, manual, web):
                sup.mode, sup.status = Mode.MANUAL, "Conduite manuelle"
                record.write("manual_start", t=pose.t)
                return True
            if not web:
                sup.status = snap.interlock or (
                    "En pause · L3 pour démarrer"
                    if sup.coupled
                    else "En pause · L3 ou Engager pour démarrer"
                )
            ui.publish(sensor, pose, None, sup, snap, record, preview)
            ui.done.wait(0.05 if web else 0.025)
        return False
    finally:
        ui.manual_start = None
        if web:
            ui.web_waiting = False


def _record_slow_tick(record, sensor, times):
    duration = times[-1] - times[0]
    phases = ("read", "navigation", "result", "capture", "control", "record", "dashboard")
    timings = {
        name: round(1000 * (end - start), 2) for name, start, end in zip(phases, times, times[1:])
    }
    record.write("slow_tick", t=sensor.t, elapsed_ms=round(1000 * duration, 2), ms=timings)


class _LiveLoop:
    """Track sensor progress and camera history for one continuous drive."""

    def __init__(self, beam, planner, wheel, sup, cfg, args, record, ui):
        self.beam = beam
        self.planner = planner
        self.wheel = wheel
        self.sup = sup
        self.cfg = cfg
        self.record = record
        self.ui = ui
        self.args = args
        self.history = ExposureHistory(cfg.get("beam", {}).get("image_delay_s", 0.0))
        self.staged = getattr(args, "follow_g29", False)
        self.web = getattr(args, "web_drive", False)
        self.last = self.start = self.reset = None
        self.frozen = False
        self._clear_frames()

    def _clear_frames(self):
        self.history.poses.clear()
        self.last_img = self.last_map = -1.0e6
        self.images = None

    def _wait_for_progress(self, sensor, now, sounds):
        if now - self.last_progress > 1.0:
            if not self.frozen or self.sup.owned:
                resynchronize(
                    self.beam,
                    self.wheel,
                    self.sup,
                    self.record,
                    sensor,
                    self.last,
                    self.reset,
                    frozen=True,
                )
                if not self.ui:
                    return False
                self.frozen = True
                if sounds:
                    sounds.update(self.sup, self.wheel.snapshot(), web=self.web)
                self._clear_frames()
            self.ui.publish(
                sensor, self.last, None, self.sup, self.wheel.snapshot(), self.record, None
            )
        sleep(0.01 if self.frozen else 0.001)
        return True

    def _advance(self, sensor, now):
        pose = Pose.from_sensor(sensor)
        if self.frozen and self.sup.status == _INTERRUPTIONS["frozen"]:
            self.sup.status = "Simulation reprise"
        self.frozen = False
        self.last_progress = now
        if self.last is None:
            self.start = pose.t
        dt = pose.t - self.last.t if self.last is not None else 0.02
        if self.last is not None and (
            not 0 < dt <= 0.25 or self.reset != sensor.reset_id or pose_jumped(pose, self.last, dt)
        ):
            resynchronize(
                self.beam, self.wheel, self.sup, self.record, sensor, self.last, self.reset
            )
            if not self.ui:
                self.record.write("end", t=self.last.t, value=self.sup.status)
                return None
            self._clear_frames()
            if dt < 0:
                self.start = sensor.t
            dt = 0.02
        self.last, self.reset = pose, sensor.reset_id
        self.history.push(pose)
        return dt

    def _capture(self, sensor, pose, need_sample, observing):
        before = perf_counter()
        pair = self.beam.capture_fresh(sensor)
        if pair is None:
            return
        snap, self.images = pair
        exposure = self.history.sample()
        if need_sample and self.last_img > -1.0e5 and snap.t - self.last_img > 0.25:
            self.sup.reset_history()
        self.last_img = snap.t
        self.record.captures.append((perf_counter() - before) * 1000)
        self.record.frame(snap.t, self.images)
        if need_sample and exposure.t > self.start:
            obs = self.sup.model_sample(pose, self.images, exposure=exposure, observing=observing)
            self.planner.submit(self.sup.epoch, exposure, obs, captured=before, observing=observing)
        self.sup.signals.observed = self.sup.vision.observe(exposure, self.images["wide"])

    def _update_vision(self, sensor, pose, now):
        sup, planner = self.sup, self.planner
        if (
            sup.planning
            and planner.busy_since is not None
            and now - planner.busy_since > sup.timeout
        ):
            sup.halt(Mode.FAULT, "Délai Springbok dépassé")
        observing = self.ui is not None and sup.observing
        infer = sup.planning or observing
        need_sample = infer and planner.busy_since is None
        age = pose.t - self.last_img
        if (need_sample and age >= 0.035) or (not infer and age >= 0.10):
            self._capture(sensor, pose, need_sample, observing)
        if sup.planning and pose.t - max(self.last_img, self.start) > 0.55:
            sup.halt(Mode.HELP, "Aucune image avant récente")
        if pose.t > self.last_img:
            sup.signals.observed = sup.vision.observe(pose)

    def _apply_controls(self, sensor, pose, dt):
        sup, beam, wheel = self.sup, self.beam, self.wheel
        sup.driver_inputs(wheel.snapshot())
        manual = sup.touchpad.read(sup, beam, wheel, pose, sensor) if self.web else None
        if sup.indicators:
            sup.indicators.update(sup, sensor, pose, beam)
        if manual is not None and not sup.owned and not sup.revoked.is_set():
            cmd = manual
            beam.control(
                cmd.steering,
                cmd.throttle,
                cmd.brake,
                source_t=pose.t,
                reverse=sup.touchpad.direction < 0,
            )
        else:
            cmd = sup.tick(
                pose,
                dt,
                applied_brake=sensor.brake,
                steering_deg=sensor.steering_deg,
                pending_frame=self.planner.pending_frame,
            )
            beam.source_t = sup.plan.t if sup.mode == Mode.AUTO and sup.plan else pose.t
            sup.apply(beam, wheel, cmd, sensor.steering_deg)
        record_applied(self.record, sup, cmd)
        return cmd

    def _check_vehicle(self, sensor, pose):
        sup = self.sup
        if sensor.gear < 0 and sup.planning and (not self.web or pose.speed < -0.1):
            sup.halt(Mode.FAULT, "Marche arrière détectée · freinage")
        sup.check_damage(sensor.damage)
        if pose.t - self.last_map >= 0.10:
            self.last_map = pose.t
            update_navigation(sup, pose)

    def run(self, read_inputs, update_result, sounds, poll_trace):
        beam, wheel, sup = self.beam, self.wheel, self.sup
        record, ui, args = self.record, self.ui, self.args
        self.last_progress = perf_counter()
        while not ui or not ui.done.is_set():
            loop_started = perf_counter()
            sup.service(beam, wheel)
            sensor = beam.read()
            now = perf_counter()
            sup.service(beam, wheel)
            if self.last is not None and sensor.t == self.last.t and sensor.reset_id == self.reset:
                if not self._wait_for_progress(sensor, now, sounds):
                    return
                continue
            dt = self._advance(sensor, now)
            if dt is None:
                return
            pose = self.last
            read_inputs(ui, sup, beam, wheel, pose, record)
            self._check_vehicle(sensor, pose)
            map_ready = perf_counter()
            update_result(self.planner, sup, pose, record, beam, self.cfg)
            inference_read = perf_counter()
            self._update_vision(sensor, pose, now)
            captured = perf_counter()
            cmd = self._apply_controls(sensor, pose, dt)
            snapshot = wheel.snapshot()
            if sounds:
                sounds.update(sup, snapshot, web=self.web)
            sent = perf_counter()
            record.tick(sensor, pose, cmd, sup, snapshot)
            if poll_trace:
                trace = poll_trace()
                if isinstance(trace, dict):
                    record.write("wheel_cut", t=sensor.t, **trace)
            logged = perf_counter()
            if ui:
                ui.publish(sensor, pose, cmd, sup, snapshot, record, self.images)
            published = perf_counter()
            if published - loop_started > 0.045:
                _record_slow_tick(
                    record,
                    sensor,
                    (
                        loop_started,
                        now,
                        map_ready,
                        inference_read,
                        captured,
                        sent,
                        logged,
                        published,
                    ),
                )
            if self.staged and (snapshot.fault or not snapshot.connected):
                raise WheelUnavailable(snapshot.fault or "Déconnexion G29")
            if args.seconds and pose.t - self.start >= args.seconds - 1.0e-5:
                return
            if args.auto and not ui and (sup.mode == Mode.TAKEOVER or stopped(sup, pose)):
                print(sup.mode, sup.status, flush=True)
                return


def drive_live(
    beam, planner, wheel, sup, cfg, args, record, ui, set_destination, read_inputs, update_result
):
    sup.stop_force = wheel.disarm
    loop = _LiveLoop(beam, planner, wheel, sup, cfg, args, record, ui)
    staged, web = loop.staged, loop.web
    if web and (staged or args.auto or not ui or not ui.web_drive or sup.coupled or sup.follow_g29):
        raise ValueError("Démarrage web réservé au cockpit sans volant")
    poll_trace = getattr(wheel, "pop_cut_trace", None) if staged else None
    if (staged or web) and not wait_for_driver(
        beam, wheel, sup, args, record, ui, set_destination, read_inputs
    ):
        return
    if not (staged or web):
        # Build the route while paused to avoid expiring the control lease.
        sensor = beam.read()
        set_destination(args, sup, sensor, Pose.from_sensor(sensor), record)
    beam.start_realtime()
    context = None
    sounds = None
    try:
        if web or staged and sup.coupled:
            from .cockpit import Indicators

            sup.indicators = Indicators()
            sounds = CockpitCues()
        graphics = cfg.get("beam", {})
        maximum = graphics.get("rt_fps_limit")
        pacing = (
            RenderPacing(maximum, graphics["hz"])
            if web and maximum and graphics.get("adapt_web_fps")
            else None
        )
        context = RenderStats(beam, record, pacing)
        if args.auto:
            sample = wheel.snapshot()
            if sample.fault or sample.interlock:
                print("Engagement refusé", sample, flush=True)
                return
            sup.engage()
        loop.run(read_inputs, update_result, sounds, poll_trace)
    finally:
        wheel.disarm()
        beam.release()
        if sounds:
            sounds.close()
            sup.indicators = None
        print("Flux continu", beam.stats, beam.last_rejection, flush=True)
        record.write("stream", stats=beam.stats, rejection=beam.last_rejection)
        if context:
            context.close()
        beam.stop_realtime()
