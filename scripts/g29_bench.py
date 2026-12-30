"""One physical confirmation per stationary G29 test. No BeamNG commands."""

import argparse
import ctypes
import json
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from apex.wheel import DirectInput, Wheel, rest_tolerance, smooth_rest

ARM = 1 << 7
CONFIG = dict(
    enabled=True,
    required=True,
    allow_ffb=True,
    driver_override=True,
    optional_motor=True,
    constant_pulses=True,
    force_limit=0.04,
    timeout_ms=140,
    rotation_deg=900,
    velocity_deg_s=40,
)


class ThresholdDevice(DirectInput):
    """Only for the stationary test. Does not accept steering commands."""

    def __init__(self, single=False):
        super().__init__(constant=3 if single else 2, freewheel=True)
        self.single = single
        self.level = self.sent = 0
        self.finished = False
        self.before = self.acquired = self.playing = ()

    def open(self):
        found = super().open()
        if found:
            self.before = self.feedback()
        self.dll.g29_probe_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.dll.g29_single_test.argtypes = [ctypes.c_void_p]
        return found

    def arm(self):
        super().arm()
        self.acquired = self.feedback()
        if self.acquired[3] == 1:
            self.disarm()
            raise OSError("Rappel automatique encore actif en exclusif")

    def pulse(self, normalized, limit):
        level = self.level
        if not level or self.finished or level == self.sent:
            return
        if self.single:
            if self.sent or level != 70:
                return
            rc = self.dll.g29_single_test(self.dev)
        else:
            rc = self.dll.g29_probe_step(self.dev, level)
        self.check(rc, "mesure du seuil")
        if rc:
            self.finished = True
        else:
            if level != self.sent:
                self.playing = self.feedback()
                gain, flags, effect, center = self.playing
                if center == 1 or gain == 0 or (flags != -1 and flags & 0xA4) or effect == 0:
                    self.disarm()
                    raise OSError(f"Effet G29 inactif ou conflit de rappel · {self.playing}")
            self.sent = level


class MappingWheel(Wheel):
    """Only for the stationary mapping run, never used by the game."""

    start_limit = 44.0

    def _driver_motion(self, angle, movement, speed, dt, target):
        if not self._armed:
            return abs(angle - target) > 0.65 or abs(self._speed) > 5
        return super()._driver_motion(angle, movement, speed, dt, target)


class SweepWheel(MappingWheel):
    start_limit = 100.0


PROFILE = (
    (0, 12),
    (12, 8),
    (-12, 8),
    (32, 16),
    (-32, 16),
    (55, 25),
    (-55, 25),
    (90, 32),
    (-90, 32),
    (0, 28),
    (180, 36),
    (-180, 36),
    (180, 42),
    (0, 30),
    (55, 50),
    (-55, 50),
    (0, 24),
)
EXTENDED = (
    (0, 24),
    (70, 42),
    (-70, 42),
    (80, 50),
    (-80, 50),
    (180, 45),
    (-180, 45),
    (180, 50),
    (0, 38),
)
FAST = (
    (0, 24),
    (80, 56),
    (-80, 56),
    (125, 65),
    (-125, 65),
    (215, 70),
    (-215, 70),
    (215, 70),
    (0, 56),
)
VELOCITY = (
    (0, 24),
    (80, 65),
    (-100, 85),
    (120, 105),
    (-145, 125),
    (165, 145),
    (-180, 160),
    (180, 160),
    (0, 70),
)
HIGH_RATE = (
    (0, 35),
    (90, 75),
    (-120, 110),
    (145, 140),
    (-160, 160),
    (175, 185),
    (-180, 210),
    (180, 240),
    (-180, 240),
    (0, 75),
)


class ProfileWheel(SweepWheel):
    """Keep the original encoder cadence without disk I/O in the motor loop."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.samples = []

    def _poll(self, now=None):
        super()._poll(now)
        s = self._state
        if s.armed:
            self.samples.append(
                (
                    self._prev_time,
                    s.steering_deg,
                    s.target_deg,
                    s.velocity_deg_s,
                    s.demand_deg_s,
                    s.pulse_percent,
                    s.pulse_count,
                )
            )


class VelocityBenchWheel(ProfileWheel):
    """Only the stationary bench can select native effect 7."""

    bench_velocity = True
    start_limit = 184.0


class TestRun:
    """Compare motion to a slow, small reference relative to initial position."""

    def __init__(
        self,
        probe=None,
        *,
        mapping=False,
        sweep=False,
        profile=False,
        smooth=False,
        extended=False,
        fast=False,
        velocity=False,
        high_rate=False,
    ):
        self.probe = probe
        self.high_rate = high_rate
        velocity |= high_rate
        self.velocity = velocity
        fast |= velocity
        self.fast = fast
        self.steps = (
            HIGH_RATE
            if high_rate
            else VELOCITY
            if velocity
            else FAST
            if fast
            else EXTENDED
            if extended
            else PROFILE
        )
        self.coast = None
        profile |= extended or fast
        self.smooth = smooth or profile
        self.profile = profile
        self.mapping = mapping or sweep or profile
        self.sweep = sweep or profile
        self.section = 0
        self.reference = self.since = self.stable = None
        self.requested = 0.0
        self.base = self.started = self.armed_at = None
        self.done = False
        self.message = "Centrer le volant"
        self.last = None
        self.peak = self.low = 0.0
        self.prev_t = None
        self.prev_sample = None
        self.neutral = None

    def stop(self, reason):
        if self.probe:
            self.probe.level = 0
        self.done = True
        self.message = reason
        return None

    def step(self, s, t):
        if self.done:
            return None
        angle = s.steering_deg
        if s.fault or not s.connected:
            return self.stop(s.fault or "G29 absent")
        if s.interlock or s.brake > 0.04 or s.throttle > 0.04 or s.buttons & ~ARM or s.manual_steer:
            self.neutral = None
            if self.armed_at is not None or s.armed:
                return self.stop(s.interlock or "Intervention · test interrompu")
            self.message = s.interlock or "Relâche les pédales et les boutons"
            return None
        if not s.armed:
            if self.armed_at is not None:
                return self.stop(s.tracking_notice or "Suivi interrompu")
            if abs(angle) > (
                184
                if self.high_rate
                else 100
                if self.profile
                else SweepWheel.start_limit
                if self.sweep
                else MappingWheel.start_limit
                if self.mapping
                else 4
            ):
                self.neutral = None
                self.message = "Centre le G29 à ±4°"
                return None
            if self.neutral is None or abs(angle - self.neutral[1]) > 0.3:
                self.neutral = t, angle
            if t - self.neutral[0] < 0.35:
                self.message = (
                    "Relâche L2 et stabilise le volant" if s.buttons else "Stabilise le volant"
                )
                return None
            if s.buttons == ARM:
                self.message = (
                    "Maintiens L2…"
                    if s.arm_progress > 0
                    else "Relâche L2, puis appuie à nouveau 2 s"
                )
            else:
                self.message = "Prêt · maintiens L2 seul 2 s puis lâche la jante"
            return angle
        if self.armed_at is None:
            self.armed_at = t
            self.base = self.last = angle
            self.prev_t = t
        x = angle - self.base
        dt = t - self.prev_t
        # A dashboard loop may read the same encoder report twice and skip
        # the next one. Use the actual acquisition interval for displacement.
        sample = getattr(s, "sample_time", None)
        read_dt = dt if sample is None or self.prev_sample is None else sample - self.prev_sample
        self.prev_sample = sample
        if (
            abs(angle)
            > (
                190
                if self.velocity
                else 219
                if self.fast
                else 184
                if self.profile
                else 104
                if self.sweep
                else 46
                if self.mapping
                else 11
            )
            or abs(angle if self.profile and self.section else x)
            > (219 if self.fast else 204 if self.sweep else 90 if self.mapping else 7.5)
            or dt > 0.035
            or not 0 <= read_dt <= 0.035
            or abs(angle - self.last) > (min(4.0, 0.9 + 250 * read_dt) if self.velocity else 1.5)
        ):
            return self.stop(
                f"Mouvement {angle - self.last:+.2f}° · lectures {1000 * read_dt:.1f} ms · boucle {1000 * dt:.1f} ms"
            )
        self.last, self.prev_t = angle, t
        self.peak = max(self.peak, x)
        self.low = min(self.low, x)
        if self.probe and (x != 0 or self.probe.finished):
            return self.stop(
                f"Mouvement à {self.probe.sent} % · moteur coupé"
                if self.probe.sent
                else "Volant déplacé avant la mesure"
            )
        if self.started is None:
            if abs(x) > 0.65 or t - self.armed_at > 3:
                return self.stop("Stabilité ou délai de relâchement dépassé")
            if s.buttons == ARM:
                self.message = "Relâche L2 et dégage la jante"
                return angle
            self.started = t
        elif s.buttons:
            return self.stop("Bouton · test interrompu")
        elapsed = t - self.started
        if self.probe and getattr(self.probe, "single", False):
            if elapsed < 2:
                self.message = (
                    "Mains dégagées · impulsion dans 2 s"
                    if elapsed < 1
                    else "Mains dégagées · impulsion dans 1 s"
                )
                return self.base
            if elapsed > 2.25:
                return self.stop(
                    "Impulsion terminée sans mouvement"
                    if self.probe.sent
                    else "Impulsion non envoyée"
                )
            self.message = "Impulsion unique · 10 ms"
            self.probe.level = 70
            return self.base
        delay = 2.0 if self.velocity else 0.6
        if elapsed < delay:
            self.message = "Démarrage imminent · ne touche pas la jante"
            return self.base
        # Nominal peak excursion 5 degrees. A missing or inverted response
        # cancels before any reversal. No retries and no force escalation.
        u = elapsed - delay
        if self.mapping:
            return self.map_step(s, u, dt)
        if self.probe:
            level = int(u / 0.14) + 1
            if level > 30:
                return self.stop("Aucun mouvement jusqu’à 30 %")
            self.message = f"Mesure du seuil · {level} %"
            self.probe.level = level
            return self.base
        if u < 1.4 and x < -0.55:
            return self.stop("Mouvement en sens inverse")
        if u >= 1.15 and self.peak < 0.5:
            return self.stop("Aucun mouvement détecté")
        if u >= 1.4 and self.peak < 2.5:
            return self.stop("Mouvement insuffisant")
        if u < 1.4:
            self.message = "Test vers la gauche"
            return self.base + min(5.0, u * 6)
        if u < 3.65:
            self.message = "Test vers la droite"
            return self.base + max(-5.0, 5.0 - (u - 1.4) * 6)
        if self.low > -2.5:
            return self.stop("Réponse insuffisante vers la droite")
        if u < 5.05:
            self.message = "Retour au point de départ"
            return self.base + min(0.0, -5.0 + (u - 3.65) * 6)
        return self.stop(
            "Mouvements mesurés dans les deux sens" if abs(x) < 2.0 else "Retour incomplet"
        )

    def map_step(self, s, t, dt):
        # Absolute encoder zero. Never build up error against a stuck rim.
        steps = [(0, 10), (10, 10), (-10, 10), (25, 20), (-25, 20), (42, 32), (-42, 32), (0, 40)]
        if self.sweep:
            steps = [(0, 20), (-100, 40), (100, 50), (-100, 50), (0, 36)]
        if self.profile:
            steps = self.steps
        if self.reference is None:
            self.reference, self.since = self.base, t
        target, rate = steps[self.section]
        lag = self.reference - s.steering_deg
        if (
            t > (135 if self.profile else 28)
            or t - self.since > (24 if self.profile else 9 if self.sweep else 6)
            or abs(lag) > (7.5 if self.velocity else 6.6 if self.fast else 5.5)
            or abs(s.velocity_deg_s)
            > (
                min(270 if self.high_rate else 190, rate + 35)
                if self.velocity
                else 87
                if self.fast
                else 65
            )
        ):
            return self.stop("Mesure interrompue · limite de suivi")
        # Freeze the ramp while the wheel catches up. No reversal until the
        # requested stop is measured and stable, no open-loop excitation.
        if self.sweep:
            # Soften the first and last few degrees at each reversal.
            if self.velocity:
                # Bound acceleration and plan a deceleration to every endpoint.
                accel = 410.0 if self.high_rate else 280.0
                rate = min(
                    rate,
                    12.0 + accel * (t - self.since),
                    max(7.0, (2 * accel * abs(target - self.reference)) ** 0.5),
                )
            elif self.fast:
                rate = min(
                    rate,
                    12 + 100 * (t - self.since),
                    max(8.0, (240 * abs(target - self.reference)) ** 0.5),
                    max(5.0, 75.0 - max(0.0, abs(s.velocity_deg_s) - 62.0) * 1.7),
                )
            elif self.profile:
                # Leave headroom for the measured coasting and the next stroke.
                rate = min(
                    rate,
                    8 + 65 * (t - self.since),
                    max(7.0, (175 * abs(target - self.reference)) ** 0.5),
                    max(5.0, 60.0 - max(0.0, abs(s.velocity_deg_s) - 36.0) * 1.6),
                )
            else:
                rate = min(
                    rate,
                    15 + 110 * (t - self.since),
                    max(10.0, (320 * abs(target - self.reference)) ** 0.5),
                )
        self.requested = (
            rate if target > self.reference else -rate if target < self.reference else 0.0
        )
        cushion = 6.9 if self.velocity else 5.8 if self.fast else 4.5
        bound = min(
            rate * min(dt, 0.015) * min(1.0, max(0.0, (cushion - abs(lag)) / 1.5)),
            max(0.0, cushion - abs(lag)),
        )
        self.reference += max(-bound, min(bound, target - self.reference))
        self.message = f"Mesure {self.section + 1}/{len(steps)} · {target:+d}° · {rate:.0f}°/s"
        tolerance = (
            4.5
            if self.velocity
            else (smooth_rest if self.smooth else rest_tolerance)(s.steering_deg)
        )
        if self.profile and (target or self.velocity) and abs(target - s.steering_deg) <= tolerance:
            # Keep the actual endpoint as the position reference. Inertia
            # towards it is not an intervention. Inhibit writes separately.
            if self.coast is None:
                self.coast = target if self.velocity else s.steering_deg
        if self.coast is not None:
            if abs(s.steering_deg - self.coast) > (tolerance if self.velocity else 3.0):
                return self.stop("Dérive en fin de palier")
            self.reference = self.coast
        if (
            (self.reference != target and self.coast is None)
            or abs(target - s.steering_deg) > tolerance
            or abs(s.velocity_deg_s) > 3
        ):
            self.stable = None
        elif self.stable is None:
            self.stable = t
        elif t - self.stable >= (0.75 if self.profile else 0.28):
            self.section += 1
            self.coast = None
            self.stable, self.since = None, t
            if self.section == len(steps):
                return self.stop(f"Mesure terminée · centre {s.steering_deg:+.2f}°")
        return self.reference


def display(port):
    html = Path("apex/dashboard/bench.html").read_bytes()

    class Page(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{port}":
                return self.send_error(403)
            if self.path not in ("/", "/state"):
                return self.send_error(404)
            body = html if self.path == "/" else self.server.latest
            self.send_response(200)
            self.send_header(
                "Content-Type", "text/html; charset=utf-8" if body is html else "application/json"
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Page)
    server.latest = b"{}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spring", action="store_true")
    parser.add_argument("--threshold", action="store_true")
    parser.add_argument("--single-70", action="store_true")
    parser.add_argument("--position", action="store_true")
    parser.add_argument("--map-speed", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--velocity", action="store_true", help="Essai progressif à 160°/s, ±180°, 24 % maximum"
    )
    parser.add_argument(
        "--high-rate", action="store_true", help="Banc uniquement · 240°/s et ±180°, 30 % maximum"
    )
    args = parser.parse_args()
    if (
        sum(
            (
                args.threshold,
                args.spring,
                args.single_70,
                args.position,
                args.map_speed,
                args.sweep,
                args.profile,
                args.extended,
                args.fast,
                args.velocity,
                args.high_rate,
            )
        )
        > 1
    ):
        parser.error("Choisir un seul test")
    args.velocity |= args.high_rate
    args.profile |= args.extended or args.fast or args.velocity
    args.sweep |= args.profile
    args.smooth |= args.profile
    args.map_speed |= args.sweep
    args.position |= args.map_speed
    if args.smooth and not args.position:
        parser.error("--smooth exige --position, --map-speed ou --sweep")
    cfg = dict(
        CONFIG,
        constant_pulses=not args.spring and not args.position,
        position_pulses=args.position,
        smooth_force=args.smooth,
    )
    if args.sweep:
        cfg["velocity_deg_s"] = 70 if args.fast else 50
    if args.velocity:
        cfg.update(velocity_deg_s=240 if args.high_rate else 160, velocity_servo=True)
    probe = ThresholdDevice(args.single_70) if args.threshold or args.single_70 else None
    start = time.perf_counter()
    log = Path("reports") / time.strftime("bench-%Y%m%d-%H%M%S.jsonl")
    print(log, flush=True)
    server = display(8765)
    test = TestRun(
        probe,
        mapping=args.map_speed,
        sweep=args.sweep,
        profile=args.profile,
        smooth=args.smooth,
        extended=args.extended,
        fast=args.fast,
        velocity=args.velocity,
        high_rate=args.high_rate,
    )
    rows = []
    off = threading.Event()

    def abort(reason):
        if test.armed_at is not None or any(k in reason for k in ("F12", "Bouton", "bloquée")):
            off.set()

    try:

        def emergency():
            return bool(ctypes.windll.user32.GetAsyncKeyState(0x7B) & 0x8000)

        wheel_class = (
            VelocityBenchWheel
            if args.high_rate
            else ProfileWheel
            if args.profile
            else SweepWheel
            if args.sweep
            else MappingWheel
            if args.map_speed
            else Wheel
        )
        with wheel_class(
            cfg, on_takeover=abort, on_engage=off.set, backend=probe, emergency=emergency
        ) as wheel:
            try:
                while not test.done:
                    now = time.perf_counter() - start
                    s = wheel.snapshot()
                    if off.is_set() or now > (300 if args.profile else 150):
                        test.stop(s.fault or s.interlock or "Essai interrompu")
                    target = test.step(s, now)
                    if target is None:
                        wheel.disarm()
                    else:
                        wheel.heartbeat(
                            target,
                            coast=test.velocity and test.coast is not None,
                            requested=test.requested,
                        )
                    row = dict(
                        t=now,
                        mode="Banc",
                        instance="g29testV9",
                        message=test.message,
                        profile=args.profile,
                        steps=len(test.steps),
                        fast=args.fast,
                        mapping=args.map_speed,
                        sweep=args.sweep,
                        section=test.section,
                        smooth=args.smooth,
                        position=args.position,
                        velocity=args.velocity,
                        high_rate=args.high_rate,
                        single=args.single_70,
                        threshold=bool(probe),
                        sent=probe.sent if probe else None,
                        initial=probe.before if probe else None,
                        exclusive=probe.acquired if probe else None,
                        playing=probe.playing if probe else None,
                        target=target,
                        requested_deg_s=test.requested,
                        peak=test.peak,
                        low=test.low,
                        wheel=asdict(s),
                    )
                    rows.append(row)
                    if len(rows) % 10 == 1:
                        server.latest = json.dumps(row).encode()
                    time.sleep(0.005)
            finally:
                wheel.disarm()
            # Passive readback after the native cut, never another heartbeat.
            if probe and probe.sent:
                until = time.perf_counter() + 0.35
                while time.perf_counter() < until:
                    s = wheel.snapshot()
                    if not s.connected or s.fault:
                        break
                    x = s.steering_deg - test.base
                    test.peak, test.low = max(test.peak, x), min(test.low, x)
                    rows.append(
                        dict(
                            row,
                            t=time.perf_counter() - start,
                            message="Lecture après coupure",
                            peak=test.peak,
                            low=test.low,
                            wheel=asdict(s),
                        )
                    )
                    time.sleep(0.005)
        print(test.message, test.peak, test.low, flush=True)
        server.latest = json.dumps(dict(row, done=True, wheel=asdict(wheel.snapshot()))).encode()
        with log.open("x", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    dict(
                        cfg,
                        profile=test.steps if args.profile else None,
                        probe_limit_percent=70 if args.single_70 else 30 if probe else None,
                    )
                )
                + "\n"
            )
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if args.profile:
            import csv

            with log.with_suffix(".csv").open("x", newline="") as f:
                data = csv.writer(f)
                data.writerow(("time", "encoder", "target", "velocity", "demand", "level", "count"))
                for t, *values in wheel.samples:
                    data.writerow((t - start, *values))
        time.sleep(8)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
