"""Run isolated, wheel-read-only city trials in the already paused scenario.

Examples (from the workspace root):
  python -m scripts.city_trials --label A --case 0,95 --case 137,35
  python -m scripts.city_trials --label B --case 0,480
  python -m scripts.city_trials --label C --case 226,45,220,45
  python -m scripts.city_trials --label D --case 0,600,2772 --next 2809 --next 5728 --next 4794,4191

A positive offset approximates the initial pose and forward speed from a
previous run. Only the bench has access to those initial conditions. The
controller cannot read the recording. Actual velocity is logged separately.
"""

import gc
import json
import math
from argparse import ArgumentParser
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import SimpleQueue
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from apex.__main__ import get_roads, read_inputs, set_destination, update_result
from apex.continuous import drive_live
from apex.planner import Planner
from apex.realtime_beam import RealTimeBeam
from apex.record import Record
from apex.supervision import Mode, Supervisor
from apex.wheel import Observer, Wheel


@dataclass(frozen=True)
class Case:
    at: float
    seconds: float
    destination: int
    pos: tuple
    rot_quat: tuple
    speed: float


def cases_from_replay(folder, specs, beam):
    # No recorded control input, steering angle, navigation hint, inferred
    # path or future position enters a new trial.
    if not specs or any(
        not (
            0 <= at
            and math.isfinite(at)
            and 0 < dur <= 900.0
            and (kmh is None or (at > 0 and 0.0 <= kmh <= 130.0))
        )
        for at, dur, _, kmh in specs
    ):
        raise ValueError("Durée ou point de départ invalide")
    todo = list(range(len(specs)))
    result = {}
    t0 = destination = None
    with (folder / "drive.jsonl").open(encoding="utf-8") as log:
        for line in log:
            row = json.loads(line)
            if row["event"] == "destination":
                destination = int(row["value"])
            if row["event"] != "tick":
                continue
            sensor = row["sensor"]
            if t0 is None:
                t0 = sensor["t"]
            for i in todo[:]:
                at, duration, end, kmh = specs[i]
                if sensor["t"] < t0 + at:
                    continue
                if at == 0:
                    pos, rot, speed = tuple(beam["pos"]), tuple(beam["rot_quat"]), 0.0
                else:
                    if beam["model"] != "etk800":
                        raise ValueError("Profil de pose calibré pour ETK 800")
                    front = np.array(sensor["forward"])
                    rear = np.array(sensor["pos"])
                    left = np.cross(sensor["up"], front)
                    half = -0.5 * (math.pi / 2 + math.atan2(front[1], front[0]))
                    rot = (0.0, 0.0, math.sin(half), math.cos(half))
                    speed = max(0.0, float(front @ sensor["vel"])) if kmh is None else kmh / 3.6
                    # ETK chassis origin vs rear axle, plus a small drop onto
                    # the road. The measured travel of the ETK during the
                    # one-second preparation is about 0.70 s * final speed.
                    pos = tuple(
                        rear
                        + (1.66 - 0.70 * speed) * front
                        - 0.34 * left
                        + np.array([0.0, 0.0, 0.56])
                    )
                result[i] = Case(at, duration, destination if end is None else end, pos, rot, speed)
                todo.remove(i)
            if not todo:
                break
    if todo or any(c.destination is None for c in result.values()):
        raise ValueError("Essai hors enregistrement ou sans destination")
    return [result[i] for i in range(len(specs))]


def check_observer(wheel):
    if not isinstance(wheel._device, Observer) or wheel._allow:
        raise ValueError("Le banc exige un observateur sans moteur")
    snap = wheel.snapshot()
    if snap.fault or snap.interlock or not snap.connected or snap.armed:
        raise RuntimeError(snap.fault or snap.interlock or "Observateur absent")


def finish_observation(wheel, record):
    """Retain the interrupted result and stop the batch after an input loss."""
    try:
        check_observer(wheel)
    except RuntimeError as exc:
        record.write("end", value=str(exc))
        return str(exc)
    return ""


def prepare(beam, case, wheel):
    if (
        not beam._paused
        or beam.realtime
        or beam.cfg.get("traffic")
        or beam.hz != 20
        or not 0.0 <= case.speed <= 130.0 / 3.6
    ):
        raise ValueError("Banc réservé au scénario urbain vide, à 20 Hz et en pause")
    check_observer(wheel)
    if case.speed >= 0.3:
        # Settle the tyres and compensate for drag before timing the trial.
        u = case.speed
        previous = None
        trim, sent = 0.0, u
        beam.vehicle.set_velocity(u, 0.5)
        try:
            for i in range(20):
                check_observer(wheel)
                if previous is not None and i >= 10 and i % 2 == 0:
                    actual = float(np.dot(previous.vel, previous.forward))
                    trim = 0.0 if i == 10 else 0.5 * (trim + sent - actual)
                    # In the last two steps remove the transient caused by
                    # wheel slip during launch. Only gravity remains.
                    sent = max(0.0, u + (trim if i <= 14 else 0.10 * 9.81 * previous.forward[2]))
                    beam.vehicle.set_velocity(sent, 0.1)
                beam.control(0.0, 0.0, 0.0)
                beam.step(1)
                previous = beam.read()
        finally:
            beam.release()
        # The scenario reset leaves the local parking-brake latch on. It
        # reappears when the launch controller releases the car (~4.3 m/s²
        # of deceleration even with both pedals up). Model a *rolling*
        # manual start once, while paused. Never clear a driver's input
        # during a live session, on disengagement, or at a standing start.
        check_observer(wheel)
        response = beam.vehicle.queue_lua_command(
            "assert(apexBridge and not apexBridge.owners) "
            'input.event("parkingbrake",0,FILTER_DIRECT,nil,nil,nil,"local") '
            'return "ok"',
            response=True,
        )
        if response != "ok":
            raise RuntimeError("Départ lancé refusé par le simulateur")
    start = beam.read()
    if start.damage > 20 or start.up[2] < 0.8:
        raise ValueError("Pose initiale instable")
    check_observer(wheel)
    return start


class TrialTimer:
    """Stop logging an immobile trial, without sending a command or retrying."""

    def __init__(self, client, stationary_s=90.0, display=None):
        self.client = client
        self.display = display
        self.commands, self.done = client.commands, client.done
        self.stationary_s = stationary_s
        self.idle_since = None
        self.expired = False

    def publish(self, sensor, pose, cmd, sup, snapshot, record, images):
        if self.display is not None:
            if self.display.done.is_set():
                self.done.set()
                return
            self.display.publish(sensor, pose, cmd, sup, snapshot, record, images)
        self.client.publish(sensor, pose, cmd, sup, snapshot, record, images)
        if self.done.is_set() or sup.mode != Mode.AUTO or abs(pose.speed) >= 0.1:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = pose.t
        elif pose.t - self.idle_since >= self.stationary_s:
            self.expired = True
            record.write(
                "end",
                t=pose.t,
                value="Fin du banc pour immobilité",
                stationary_s=pose.t - self.idle_since,
            )
            self.done.set()


class TrialStages:
    """Exercise the cockpit destination queue between completed virtual legs.

    This test client has no physical engagement path. Faults, interruptions,
    rejected instructions and physical activity terminate the trial.
    """

    def __init__(self, stages, wheel, observe=0.0):
        if not 0.0 <= observe <= 5.0:
            raise ValueError("Durée d’observation invalide")
        self.observe = observe
        self.first = None
        if not isinstance(wheel._device, Observer) or wheel._allow:
            raise ValueError("Étapes réservées au lecteur sans commande moteur")
        self.commands = SimpleQueue()
        self.done = Event()
        self.stages = deque(stages)
        self.pending = None
        self.completed = []

    def publish(self, sensor, pose, cmd, sup, snapshot, record, images):
        if (
            sup.coupled
            or snapshot.armed
            or snapshot.fault
            or snapshot.interlock
            or not snapshot.connected
            or sup.revoked.is_set()
            or sup.mode == Mode.TAKEOVER
        ):
            self.done.set()
            return
        if self.observe:
            # Compare a manual camera warm-up with a cold engagement on
            # the same initial coast. Do not send a single driving command
            # before the end of the observation or retry a refused request.
            if sup.mode != Mode.MANUAL or cmd is not None or sup.owned or sup.epoch != 0:
                self.done.set()
                return
            if self.first is None:
                self.first = pose.t
            if pose.t - self.first >= self.observe:
                record.write("observation_end", t=pose.t, primed=sup.primed is not None)
                self.observe = 0.0
                sup.engage()
            return
        if sup.mode == Mode.MANUAL:
            self.done.set()
            return
        if sup.mode in (Mode.FAULT, Mode.HELP):
            if abs(pose.speed) < 0.10:
                self.done.set()
            return
        if sup.mode != Mode.STOP or abs(pose.speed) >= 0.10:
            return
        if self.pending is not None:
            if not sup.arrived and sup.nav.destination == self.pending and self.commands.empty():
                self.pending = None
                sup.engage()
            else:
                self.done.set()
            return
        if not sup.arrived:
            self.done.set()
            return
        node = sup.nav.destination
        self.completed.append(node)
        record.write("stage", t=pose.t, value=node, remaining=sup.nav.remaining)
        if not self.stages:
            self.done.set()
            return
        destinations = self.stages.popleft()
        for target in destinations:
            self.commands.put(("destination", target))
        self.pending = destinations[-1]


def parse_stage(s):
    targets = tuple(map(int, s.split(",")))
    if not 1 <= len(targets) <= 8 or min(targets) < 0:
        raise ValueError("Spécifier entre une et huit destinations")
    return targets


def run(
    label,
    folder,
    specs,
    config,
    *,
    out=None,
    stages=(),
    observe=0.0,
    virtual_rim=(),
    dashboard=False,
):
    import cv2

    from apex.spring import Springbok

    cv2.setNumThreads(1)
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    cfg.update(virtual_demo=True, realtime=True, timeout=0.5, max_age=cfg["realtime_max_age"])
    cfg["model"]["realtime"] = True
    b = cfg["beam"]
    if b["traffic"] or b["headless"] or b["level"] != "west_coast_usa" or b["model"] != "etk800":
        raise ValueError("Scénario incompatible")
    cfg["wheel"].update(
        enabled=True,
        required=True,
        allow_ffb=False,
        driver_override=False,
        coupled_l3=False,
        freewheel=False,
    )
    motor = simulated = None
    if virtual_rim:
        if stages or observe:
            raise ValueError("Le volant simulé teste un seul engagement")
        from scripts.identify_g29 import fit, load_bench
        from scripts.virtual_cockpit import VirtualCockpit, control_config

        motor = fit([load_bench(path) for path in virtual_rim])
        # Do not replace cfg["wheel"]. It belongs exclusively to Observer.
        simulated = control_config(cfg["wheel"])
        cfg["virtual_rim"] = asdict(motor)
    b.update(launch=False, reuse_scenario=True, leave_paused=True, quit_on_close=False)
    cases = cases_from_replay(folder, specs, b)
    b.update(pos=cases[0].pos, rot_quat=cases[0].rot_quat)
    model = Springbok(**cfg["model"])
    model.runtime.warmup()
    with RealTimeBeam(b, wheel_cfg=cfg["wheel"]) as beam:
        roads = get_roads(beam)
        if not roads:
            raise RuntimeError("Carte indisponible")
        if any(
            not 1 <= len(group) <= 8 or any(not 0 <= target < len(roads.points) for target in group)
            for group in stages
        ):
            raise ValueError("Étape invalide ou hors carte")
        for idx, c in enumerate(cases):
            if not 0 <= c.destination < len(roads.points):
                raise ValueError("Destination hors carte")
            if idx:
                beam.reset_trial(c.pos, c.rot_quat)
                model.reset()
            record = Record("drive")
            title = f"{label} · {c.at:g} s → {c.destination} · départ souhaité {3.6 * c.speed:.0f} km/h · virtuel ×1"
            if simulated:
                title += " · G29 simulé"
            if observe:
                title += f" · {observe:g} s en manuel"
            if stages:
                title += " · " + " → ".join(str(group[-1]) for group in stages)
            print("ESSAI", record.path, title, flush=True)
            record.write(
                "config",
                config=cfg | {"beam": b | dict(pos=c.pos, rot_quat=c.rot_quat)},
                label=title,
            )
            record.write(
                "trial",
                index=idx,
                source=folder.name,
                case=asdict(c),
                stages=stages,
                observe=observe,
                checkpoint=model.runtime.checkpoint,
            )
            np.savez(
                record.path / "roads.npz",
                points=roads.points,
                edges=roads.edges,
                widths=roads.widths,
                lane_counts=roads.lane_counts,
            )
            sup = Supervisor(cfg if not simulated else cfg | dict(wheel=simulated), roads)
            sup.nav.wheelbase = sup.tracker.wheelbase = beam.wheelbase
            sup.steering_lock = beam.lock_deg
            args = SimpleNamespace(
                seconds=c.seconds,
                destination=c.destination,
                destination_xy=None,
                follow_g29=False,
                auto=not (observe or simulated),
            )
            durations = []
            starts = {}

            def trace(phase, data):
                g = data["generation"]
                if phase == "start":
                    starts[g] = perf_counter()
                elif g in starts:
                    delta = perf_counter() - starts.pop(g)
                    if delta > 0.002:
                        durations.append((g, perf_counter(), round(delta * 1000.0, 3)))

            planner = Planner(model)
            display = None
            gc.callbacks.append(trace)
            try:
                if dashboard:
                    from apex.ui import Dashboard

                    display = Dashboard(
                        sup, cfg["ui_port"], bench=True, virtual_rim=bool(simulated)
                    )
                with Wheel(cfg["wheel"], on_takeover=sup.takeover, backend=Observer()) as wheel:
                    ui = None if simulated else TrialStages(stages, wheel, observe)
                    initial = prepare(beam, c, wheel)
                    measured = float(np.dot(initial.vel, initial.forward))
                    record.write(
                        "initial",
                        speed=math.hypot(*initial.vel),
                        forward_speed=measured,
                        target_speed=c.speed,
                        steering_lock=beam.lock_deg,
                        wheelbase=beam.wheelbase,
                    )
                    print("DÉPART MESURÉ", round(measured * 3.6, 2), "km/h", flush=True)
                    if simulated:
                        ui = VirtualCockpit(motor, wheel, simulated, sup)
                    timer = TrialTimer(ui, display=display)
                    with ui.wheel if simulated else nullcontext(wheel) as controls:
                        try:
                            drive_live(
                                beam,
                                planner,
                                controls,
                                sup,
                                cfg,
                                args,
                                record,
                                timer,
                                set_destination,
                                read_inputs,
                                update_result,
                            )
                        finally:
                            controls.disarm()
                            beam.release()
                        state = controls.snapshot()
                    if simulated:
                        record.write(
                            "virtual_rim",
                            pulses=ui.device.count,
                            peak=ui.device.peak,
                            released=ui.device.closed and not ui.device.armed,
                        )
                    input_loss = finish_observation(wheel, record)
            finally:
                gc.callbacks.remove(trace)
                if display is not None:
                    display.close()
                planner.close()
                record.write("gc", pauses_ms=durations)
                record.close(sup)
            stats = json.loads((record.path / "summary.json").read_text())
            result = dict(
                id=record.path.name,
                label=label,
                source=folder.name,
                case=asdict(c),
                mode=sup.mode,
                reason=sup.status,
                initial_speed=measured,
                stats=stats,
            )
            result.update(
                stages=stages,
                completed=ui.completed,
                stationary_timeout=timer.expired,
                observer_loss=input_loss,
            )
            if out:
                with out.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(
                "BILAN", record.path.name, sup.mode, sup.status, round(stats["auto_m"]), flush=True
            )
            if (
                input_loss
                or state.fault
                or state.interlock
                or not state.connected
                or sup.mode == Mode.TAKEOVER
                or display is not None
                and display.done.is_set()
            ):
                break


def parse_case(s):
    v = s.split(",")
    if len(v) not in (2, 3, 4):
        raise ValueError("Spécifier départ,durée[,destination[,vitesse_initiale_kmh]]")
    return (
        float(v[0]),
        float(v[1]),
        int(v[2]) if len(v) > 2 else None,
        float(v[3]) if len(v) > 3 else None,
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--source", type=Path, default=Path("runs/20261229-072359-drive"))
    p.add_argument("--case", type=parse_case, action="append", required=True)
    p.add_argument("--config", default="configs/city.json")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--next",
        type=parse_stage,
        action="append",
        default=[],
        help="Changer de destination à l’arrivée",
    )
    p.add_argument(
        "--observe", type=float, default=0.0, help="Secondes de roue libre avant engagement virtuel"
    )
    p.add_argument(
        "--virtual-rim",
        type=Path,
        nargs="+",
        help="Volant virtuel identifié avec ces relevés CSV du banc",
    )
    p.add_argument(
        "--dashboard",
        action="store_true",
        help="Voir la simulation en direct, sans commande du G29",
    )
    a = p.parse_args()
    run(
        a.label,
        a.source,
        a.case,
        a.config,
        out=a.out,
        stages=a.next,
        observe=a.observe,
        virtual_rim=a.virtual_rim,
        dashboard=a.dashboard,
    )
