"""Run from the project root using python -m apex."""

import os
import queue
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from .beam import Beam
from .cli import build_parser, load_session
from .cli import configure_web_drive as configure_web_drive
from .driving import pose_jumped, record_applied, stopped, update_navigation
from .navigation import GRAPH, RoadMap, query
from .planner import Planner
from .record import Record
from .supervision import Mode, Supervisor
from .types import Pose

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".artifacts" / "mpl"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def log(*args):
    print(*args, flush=True)


def get_roads(beam):
    try:
        roads = RoadMap(query(beam.bng, GRAPH))
        log("Carte", len(roads.names), "nœuds,", len(roads.edges), "liaisons")
        return roads
    except Exception as exc:
        log("Carte indisponible", repr(exc))
        return None


def fps(beam, record):
    try:
        rate = beam.fps()
        if rate:
            record.fps.append(rate)
    except (ValueError, TypeError):
        pass


def probe(beam, record, hz):
    from .spring import calibrated, pack

    for i in range(21):
        sensor = beam.read()
        images = calibrated(beam.capture())
        record.frame(sensor.t, images)
        record.write("probe", sensor=asdict(sensor))
        if i in (0, 20):
            np.savez(
                record.path / f"obs-{sensor.t:.3f}.npz", t=sensor.t, new_img=pack(images), **images
            )
        beam.control(0.0, 0.0, 0.45)
        beam.step(hz // 20)
    beam.release()


def _handle_input(kind, value, sup, beam, pose):
    if kind == "destination":
        try:
            sup.nav.go(pose, int(value))
            sup.arrived = False
            sup.advice.advice = [a for a in sup.advice.advice if a[0] != "route"]
            sup.replan()
            sup.status = "Destination mise à jour"
        except ValueError as exc:
            sup.status = str(exc)
        return sup.status
    if kind == "indicator" and sup.indicators and sup.touchpad and beam.realtime:
        sup.indicators.select(value, beam._latest, pose, sup, beam)
        return sup.indicators.notice
    if kind == "message":
        return sup.instruction(value, pose)
    return ""


def read_inputs(ui, sup, beam, wheel, pose, record):
    sup.service(beam, wheel)
    if ui is None:
        return
    for _ in range(8):
        try:
            kind, value = ui.commands.get_nowait()
        except queue.Empty:
            break
        answer = _handle_input(kind, value, sup, beam, pose)
        record.write(kind, t=pose.t, value=value, answer=answer)


def show_plan(beam, sup):
    if sup.line is not None:
        beam.bng.debug.remove_polyline(sup.line)
        sup.line = None
    if sup.plan is not None:
        points = sup.plan.world[::2].tolist()
        sup.line = beam.bng.debug.add_polyline(
            points, (0.03, 0.85, 0.95, 0.95), cling=True, offset=0.15
        )


def _record_plan_timing(result, pose, record, accepted):
    elapsed = (perf_counter() - result.submitted) * 1000
    record.planning.append(elapsed)
    record.ages.append(pose.t - result.pose.t)
    if "inference_ms" in result.metrics:
        record.inferences.append(result.metrics["inference_ms"])
        if "prepare_ms" in result.metrics:
            record.preparations.append(result.metrics["prepare_ms"])
        if result.captured is not None:
            result.metrics["capture_to_plan_ms"] = (perf_counter() - result.captured) * 1000
            record.reactions.append(result.metrics["capture_to_plan_ms"])
            if accepted:
                record.pending_command = (result.epoch, result.captured)
    return elapsed


def update_result(planner, sup, pose, record, beam, cfg):
    result = planner.poll()
    if not result:
        return
    if getattr(result, "observing", False):
        primed = sup.observe(result, pose)
        record.write(
            "vision",
            t=result.pose.t,
            age=pose.t - result.pose.t,
            epoch=result.epoch,
            primed=primed,
            frames=result.metrics.get("frames"),
            error=result.error,
        )
        return
    epoch = sup.epoch
    revoked = not sup.planning
    accepted = sup.accept(result, pose)
    rejection = ""
    if not accepted:
        if epoch != result.epoch:
            rejection = "Consigne remplacée ou autonomie interrompue"
        elif revoked:
            rejection = "Autonomie interrompue"
        else:
            rejection = sup.status
    elapsed = _record_plan_timing(result, pose, record, accepted)
    pred = result.prediction
    record.write(
        "plan",
        t=result.pose.t,
        accepted=accepted,
        metrics=result.metrics,
        status=sup.status,
        error=result.error,
        age=pose.t - result.pose.t,
        epoch=result.epoch,
        active_epoch=epoch,
        rejection=rejection,
        origin=result.pose.pos.tolist(),
        rotation=result.pose.rotation.tolist(),
        xyz=pred.xyz.tolist() if pred and np.isfinite(pred.xyz).all() else None,
        reasoning="",
        action=pred.action if pred else None,
        details=pred.details if pred else None,
    )
    if len(record.planning) % 10 == 1 or not accepted:
        progress = getattr(record, "progress", log)
        progress(
            f"t={pose.t:.2f} {sup.mode} · {sup.status} · {elapsed:.0f} ms · {pose.speed * 3.6:.1f} km/h",
            result.error,
            pred.action if pred else "",
        )
    if accepted and cfg.get("draw_path"):
        show_plan(beam, sup)


def set_destination(args, sup, sensor, pose, record):
    log("Départ", sensor)
    node = args.destination
    if args.destination_xy is not None:
        graph = sup.nav.roads
        if graph is None:
            raise ValueError("Carte indisponible")
        node = int(np.linalg.norm(graph.points[:, :2] - args.destination_xy, axis=1).argmin())
    if node is not None:
        sup.nav.go(pose, node)
        log("Destination", node, sup.nav.roads.points[node])
        record.write("destination", t=pose.t, value=node)


class _StepPlanner:
    """Keep the controls responsive while physics waits for Springbok."""

    def __init__(self, beam, planner, wheel, sup, cfg, record, ui):
        self.beam = beam
        self.planner = planner
        self.wheel = wheel
        self.sup = sup
        self.cfg = cfg
        self.record = record
        self.ui = ui
        self.suspended = False

    def _wait(self, sensor, pose, images):
        while self.sup.planning and self.planner.busy_since is not None:
            elapsed = perf_counter() - self.planner.busy_since
            if elapsed > self.sup.timeout:
                self.sup.halt(Mode.FAULT, "Délai Springbok dépassé")
                break
            if elapsed > 0.065 and not self.suspended:
                self.wheel.suspend()
                self.suspended = True
            read_inputs(self.ui, self.sup, self.beam, self.wheel, pose, self.record)
            if self.ui and self.ui.done.is_set():
                return False
            if self.ui and elapsed > 0.075:
                self.ui.publish(
                    sensor, pose, None, self.sup, self.wheel.snapshot(), self.record, images
                )
            update_result(self.planner, self.sup, pose, self.record, self.beam, self.cfg)
            if self.planner.busy_since is not None:
                sleep(0.001)
        return True

    def process_frame(self, sensor, pose, images, captured, period):
        """Return False if the dashboard closes while waiting for a plan."""
        try:
            if not self._wait(sensor, pose, images):
                return False
            if not self.sup.planning:
                return True
            obs = self.sup.model_sample(pose, images)
            if not self.planner.submit(self.sup.epoch, pose, obs, captured=captured):
                self.sup.halt(Mode.FAULT, "File Springbok occupée")
                return True
            if period > 1 and self.sup.plan is not None:
                return True
            return self._wait(sensor, pose, images)
        finally:
            if self.suspended:
                self.wheel.resume()
                self.suspended = False


def drive(beam, planner, wheel, sup, cfg, args, record, ui):
    from .spring import calibrated

    hz = cfg["beam"]["hz"]
    period = hz // 20
    steps = _StepPlanner(beam, planner, wheel, sup, cfg, record, ui)
    last = reset_id = None
    last_map = last_fps = -1e6
    frame_start = perf_counter()
    tick = 0
    sup.stop_force = wheel.disarm
    beam.on_camera_wait = lambda: sup.service(beam, wheel) if sup.revoked.is_set() else None
    images = None
    if args.auto:
        sup.engage()
    while ui is None or not ui.done.is_set():
        sensor = beam.read()
        pose = Pose.from_sensor(sensor)
        if last is None:
            set_destination(args, sup, sensor, pose, record)
        dt = pose.t - last if last is not None else 1 / hz
        if dt <= 0:
            sup.takeover("Horloge réinitialisée")
            sup.service(beam, wheel)
            record.write("end", t=last, value="Horloge réinitialisée · fin de la session")
            return
        last = pose.t
        read_inputs(ui, sup, beam, wheel, pose, record)
        if reset_id is not None and (
            sensor.reset_id != reset_id
            or abs(dt - 1 / hz) > 0.001
            or pose_jumped(pose, record.last_pose, dt)
        ):
            sup.takeover("Réinitialisation ou déplacement BeamNG")
            sup.service(beam, wheel)
            last_map = -1e6
            images = None
        reset_id = sensor.reset_id
        sup.check_damage(sensor.damage)

        if pose.t - last_map >= 0.199:
            last_map = pose.t
            update_navigation(sup, pose)
        if pose.t - last_fps >= 1.0:
            last_fps = pose.t
            fps(beam, record)

        update_result(planner, sup, pose, record, beam, cfg)
        if tick % period == 0 and sup.planning:
            captured = perf_counter()
            images = calibrated(beam.capture())
            record.captures.append(
                (perf_counter() - captured) * 1000 + getattr(beam, "prefetch_ms", 0.0)
            )
            captured = getattr(beam, "prefetch_started", None) or captured
            sup.signals.observed = sup.vision.observe(pose, images["wide"])
            record.frame(pose.t, images)
            read_inputs(ui, sup, beam, wheel, pose, record)
            if args.record:
                np.savez(record.path / f"obs-{pose.t:.3f}.npz", t=pose.t, **images)
            if not steps.process_frame(sensor, pose, images, captured, period):
                return

        sup.driver_inputs(wheel.snapshot())
        cmd = sup.tick(pose, dt)
        sup.apply(beam, wheel, cmd, sensor.steering_deg)
        record_applied(record, sup, cmd)
        snap = wheel.snapshot()
        record.tick(sensor, pose, cmd, sup, snap)
        if ui:
            ui.publish(sensor, pose, cmd, sup, snap, record, images)
        if cfg.get("draw_path") and sup.line is not None and sup.plan is None:
            show_plan(beam, sup)
        if args.seconds and record.elapsed >= args.seconds - 0.0001:
            break
        if (
            args.auto
            and not ui
            and ((sup.mode == Mode.TAKEOVER and cfg["beam"]["headless"]) or stopped(sup, pose))
        ):
            log(sup.mode, sup.status)
            break
        if sup.revoked.is_set():
            sup.service(beam, wheel)
        beam.step()
        tick += 1
        frame_start = max(frame_start + 1 / hz, perf_counter())
        if not args.unpaced:
            sleep(max(0.0, frame_start - perf_counter()))


def request_live_scheduling():
    """Request HighQoS for the current process when Windows supports it."""
    if os.name != "nt":
        return False
    import ctypes

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        # PROCESS_POWER_THROTTLING_STATE stores version, control mask and state mask.
        process_power_throttling = 4
        execution_speed = 1
        state = (ctypes.c_ulong * 3)(1, execution_speed, 0)
        return bool(
            kernel.SetProcessInformation(
                kernel.GetCurrentProcess(),
                process_power_throttling,
                ctypes.byref(state),
                ctypes.sizeof(state),
            )
        )
    except (AttributeError, OSError):
        return False


def _load_model(cfg, record):
    from .spring import Springbok

    log("Chargement Springbok complet · openpilot v1.0…")
    import cv2

    cv2.setNumThreads(1)
    model = Springbok(**cfg["model"])
    model.runtime.warmup()
    record.model_mib = record.gpu_now()
    return model


def _record_trial(record, number, beam, model, roads):
    record.write(
        "trial",
        index=number,
        beam_pid=getattr(beam.bng.process, "pid", None),
        checkpoint=model.runtime.checkpoint,
        wheelbase=beam.wheelbase,
        steering_lock=beam.lock_deg,
    )
    if roads:
        np.savez(
            record.path / "roads.npz",
            points=roads.points,
            edges=roads.edges,
            widths=roads.widths,
            lane_counts=roads.lane_counts,
        )


def _dashboard(args, cfg, sup):
    if args.no_ui:
        return None
    from .ui import Dashboard

    host = "127.0.0.1"
    if args.web_drive:
        host = args.ui_host or cfg.get("web_drive_host", host)
    return Dashboard(sup, cfg["ui_port"], web_drive=args.web_drive, host=host)


def _drive_trial(beam, planner, sup, cfg, trial, record, ui):
    from .wheel import NoDevice, Observer, Wheel

    def new_wheel():
        backend = None
        if trial.web_drive or trial.no_wheel:
            backend = NoDevice()
        elif trial.demo:
            backend = Observer()
        return Wheel(cfg["wheel"], on_takeover=sup.takeover, on_engage=sup.toggle, backend=backend)

    if trial.follow_g29 and sup.coupled:
        from .continuous import drive_cockpit

        drive_cockpit(
            beam,
            planner,
            sup,
            cfg,
            trial,
            record,
            ui,
            set_destination,
            read_inputs,
            update_result,
            factory=new_wheel,
        )
        return

    with new_wheel() as wheel:
        try:
            if trial.realtime:
                from .continuous import drive_live

                drive_live(
                    beam,
                    planner,
                    wheel,
                    sup,
                    cfg,
                    trial,
                    record,
                    ui,
                    set_destination,
                    read_inputs,
                    update_result,
                )
            else:
                drive(beam, planner, wheel, sup, cfg, trial, record, ui)
        finally:
            wheel.disarm()
            beam.release()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = build_parser(ROOT)
    cfg, trials = load_session(parser)
    args = trials[0]
    beam_cfg = cfg["beam"]
    beam_type = Beam
    if args.realtime:
        from .realtime_beam import RealTimeBeam

        beam_type = RealTimeBeam

    if args.realtime and cfg.get("interactive_cpu", False):
        cfg["interactive_cpu_active"] = request_live_scheduling()
    Path(beam_cfg["user"]).mkdir(exist_ok=True, parents=True)
    record = Record("probe" if args.probe else "drive")
    planner = sup = ui = None
    try:
        log("Session", record.path)
        record.write("config", config=cfg, label=args.label)
        if not args.probe:
            model = _load_model(cfg, record)
            planner = Planner(model)
        if args.auto and cfg["wheel"].get("allow_ffb"):
            parser.error("Désactivez allow_ffb ou engagez manuellement sans --auto")
        log("Connexion BeamNG.tech", beam_cfg["level"])
        with beam_type(beam_cfg, wheel_cfg=cfg["wheel"]) as beam:
            record.beam_mib = record.gpu_now()
            if args.probe:
                return probe(beam, record, beam_cfg["hz"])
            roads = get_roads(beam)
            for number, trial in enumerate(trials):
                if number:
                    then = perf_counter()
                    beam_cfg["spring_interpolate"] = trial.interpolate
                    beam.reset_trial()
                    model.reset()
                    record = Record("drive")
                    sup = None
                    record.beam_mib = record.model_mib = None
                    record.write("config", config=cfg, label=trial.label)
                    planner = Planner(model)
                    log(
                        "Nouvelle session",
                        record.path,
                        "réinitialisation",
                        round(perf_counter() - then, 2),
                        "s",
                    )
                _record_trial(record, number, beam, model, roads)
                sup = Supervisor(cfg, roads)
                sup.nav.wheelbase = sup.tracker.wheelbase = beam.wheelbase
                sup.steering_lock = beam.lock_deg
                ui = _dashboard(trial, cfg, sup)
                _drive_trial(beam, planner, sup, cfg, trial, record, ui)
                log(
                    "Rendus groupés",
                    getattr(beam, "pipeline_reads", 0),
                    "relectures",
                    getattr(beam, "pipeline_fallbacks", 0),
                )
                if (
                    sup.mode in (Mode.FAULT, Mode.TAKEOVER)
                    or sup.revoked.is_set()
                    or number + 1 == len(trials)
                ):
                    break
                planner.close()
                planner = None
                record.close(sup)
                record = None
    finally:
        if ui:
            ui.close()
        if planner:
            planner.close()
        if record:
            record.close(sup)


if __name__ == "__main__":
    main()
