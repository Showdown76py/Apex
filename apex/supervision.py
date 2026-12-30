import threading
from dataclasses import replace
from enum import StrEnum
from math import isfinite, sqrt
from time import perf_counter

from .assistant import Assistance
from .control import Command, Plan, Rejected, Tracker
from .departure import Departure
from .guidance import RouteIntent
from .navigation import Navigator
from .spring import Sample, longitudinal_horizon
from .types import MAX_DRIVE_ACCEL
from .vision import VisualSignals


def pedal_headroom(details, speed, age):
    """Additional m/s² available for a driver request, including engagement.

    Invert openpilot long_mpc.get_safe_obstacle_distance for a stationary
    object. Use the near side of the network's longitudinal uncertainty and
    account for image age. The 1.52 m offset follows radard's camera frame.
    No scene object, sign, light state or destination enters this estimate.
    """
    probability = details["lead_prob"][0]
    if not isfinite(probability) or not 0.0 <= probability <= 1.0:
        return 0.0
    if probability < 0.45:
        return float("inf")
    if not details.get("lead_xy") or not details.get("lead_xy_std"):
        return 0.0
    distance, sigma = details["lead_xy"][0], details["lead_xy_std"][0]
    if not (isfinite(distance) and isfinite(sigma) and sigma >= 0.0):
        return 0.0
    v = max(0.0, speed)
    braking, follow, stopped = 2.5, 1.45, 6.0
    room = max(0.0, distance - sigma - 1.52 - v * max(0.0, age) - stopped)
    safe_speed = sqrt((braking * follow) ** 2 + 2.0 * braking * room) - braking * follow
    return max(0.0, (safe_speed - v) / follow)


def g29_slew(angle, demand, *, smooth=False):
    """Local reference speed in deg/s, from the 04:32 and 04:53 sweeps.

    Interpolate by angle and motion direction. Outside the measured sector
    do not extrapolate faster. Neither car nor rim angles are rescaled.
    """
    knots = (-100.0, -90.0, -70.0, -50.0, -30.0, -10.0, 10.0, 30.0, 50.0, 70.0, 90.0, 100.0)
    left = (31.0, 32.0, 44.0, 42.0, 42.0, 41.0, 40.0, 39.0, 39.0, 40.0, 35.0, 33.0)
    right = (24.0, 22.0, 31.0, 33.0, 36.0, 37.0, 38.0, 37.0, 40.0, 39.0, 34.0, 32.0)
    if smooth:
        # 11,572 encoder samples with the 20.5% renewable effect.
        # The final 20 degrees include deceleration into the bench stop.
        # Keep a conservative flat limit beyond the observed travel.
        knots = (-180.0, -150.0, -110.0, -70.0, -30.0, 10.0, 50.0, 90.0, 130.0, 150.0, 180.0)
        left = (35.0, 42.0, 44.0, 43.0, 42.0, 42.0, 42.0, 43.0, 42.0, 41.0, 35.0)
        right = (33.0, 38.0, 41.0, 40.0, 41.0, 40.0, 40.0, 39.0, 38.0, 36.0, 33.0)
    if abs(demand) < 2.0:
        return 40.0 if smooth else 34.0
    values = left if demand > 0 else right
    for i, upper in enumerate(knots[1:]):
        if angle <= upper:
            portion = max(0.0, (angle - knots[i]) / (upper - knots[i]))
            return values[i] + portion * (values[i + 1] - values[i])
    return values[-1]


class Mode(StrEnum):
    MANUAL = "Manuel"
    STANDBY = "Préparation"
    AUTO = "Autonome"
    HELP = "Assistance demandée"
    TAKEOVER = "Reprise manuelle"
    STOP = "Arrêt sécurisé"
    FAULT = "Défaut"


class Supervisor:
    def __init__(self, cfg, roads=None):
        self.tracker = Tracker(**cfg.get("tracker", {}))
        self.left_traffic = cfg.get("model", {}).get("right_hand_drive", False)
        self.nav = Navigator(
            roads,
            left_traffic=self.left_traffic,
            wheelbase=self.tracker.wheelbase,
            maneuver_cost=cfg.get("maneuver_cost", False),
            release_exits=cfg.get("release_exits", False)
            and cfg.get("beam", {}).get("traffic") == 0,
        )
        self.intent = RouteIntent(cfg)
        # Map progress and pose refer to the rear axle. For a route ending
        # on a road, line the front axle up with the requested station.
        self.front_arrival = cfg.get("front_arrival", False)
        # The recorder and dashboard read signals.observed. Only the RGB
        # frames themselves reach Springbok, never these annotations.
        self.signals = self.vision = VisualSignals(cfg)
        self.advice = Assistance(self.tracker.speed_limit)
        self.max_age = cfg.get("max_age", 1.5)
        self.allow_gaps = cfg.get("realtime", False)
        # The expiry deadline and the BeamNG watchdog do not depend on
        # whether a replacement frame is already being processed.
        wheel = cfg.get("wheel", {})
        self.software_only = (
            wheel.get("enabled") is False
            and not wheel.get("allow_ffb")
            and not wheel.get("required")
            and bool(cfg.get("web_drive") or cfg.get("virtual_demo"))
        )
        self.tracker.virtual_rack = self.software_only and self.tracker.model_path
        self.gap_budget = self.max_age if self.software_only else 0.10
        self.gap_since = None
        self.gap_count = 0
        self.timeout = cfg.get("timeout", 30.0)
        self.mode = Mode.MANUAL
        self.epoch = self.failures = self.interventions = 0
        self.history_epoch = 0
        self.warm_vision = cfg.get("warm_vision", False)
        self.arrival_vision = self.warm_vision and cfg.get("arrival_vision", False)
        self.observation_failed = False
        self.primed = None
        self.plan = self.line = None
        self.status = ""
        self.revoked = threading.Event()
        self.engage_requested = threading.Event()
        self.takeover_t = None
        self.takeover_reason = ""
        self.closing = False
        self.touchpad = self.indicators = None
        self.release_ms = None
        self.owned = False
        self.latest_reasoning = ""
        self.accepted = 0
        self.objects = []
        self.metrics = {}
        self.last_good = None
        self.stop_force = lambda: None
        self.arrived = False
        self.damage_baseline = None
        self.follow_g29 = cfg.get("wheel", {}).get("allow_ffb", False)
        self.position_follow = self.follow_g29 and cfg["wheel"].get("position_pulses", False)
        self.soft_start = (
            self.position_follow
            and cfg["wheel"].get("sync_on_arm", False)
            and cfg["wheel"].get("driver_override", False)
        )
        self.wait_first = self.soft_start and cfg.get("wait_first", False)
        self.rate_map = self.soft_start and cfg["wheel"].get("speed_map") == "g29_24"
        self.smooth = self.rate_map and cfg["wheel"].get("smooth_force") is True
        self.nominal_rate = self.tracker.rate
        self.steering_deg_s = cfg.get("steering_deg_s")
        self.independent_follow = self.smooth and cfg["wheel"].get("independent_follow") is True
        self.coupled = self.soft_start and cfg["wheel"].get("coupled_l3", False)
        self.require_follow = self.coupled or cfg.get("require_follow", False)
        self.rolling_engage = (
            self.coupled and self.independent_follow and cfg.get("rolling_engage", False)
        )
        self._check_motion = False
        self._rolling_armed = False
        self.rolling_since = None
        self.wait_follow = False
        self.ready_at = None
        self.follow_ready = False
        self.driver_override = cfg.get("wheel", {}).get("driver_override", False)
        self.steering_lock = 540.0
        self.manual_angle = None
        self.auto_angle = None
        self.returning = None
        self.pedal_request = 0.0
        self.engage_from_plan = cfg.get("engage_from_plan", False)
        self.hesitant_start = self.software_only and cfg.get("hesitant_start", False)
        self.start_horizon = longitudinal_horizon(
            cfg.get("model", {}).get("longitudinal_delay", 0.2)
        )
        self.departure = None
        self.departing = False
        self.pedal_block = ""
        self.follow_released = False

    def check_damage(self, damage):
        """Only for stopping and recording. Damage can accumulate over many ticks."""
        if self.damage_baseline is None or damage < self.damage_baseline:
            self.damage_baseline = damage
        if damage - self.damage_baseline > 20 and self.planning:
            self.halt(Mode.FAULT, "Dommages détectés par BeamNG")

    def takeover(self, reason, *, closing=False, web_manual=False):
        if self.touchpad and not web_manual:
            self.touchpad.cancel()
        if not self.revoked.is_set():
            self.takeover_t = perf_counter()
            self.takeover_reason = reason
            self.closing = closing
            self.revoked.set()
        self.engage_requested.clear()
        self.stop_force()

    def engage(self):
        if self.touchpad:
            self.touchpad.cancel()
        if not self.revoked.is_set():
            self.engage_requested.set()

    def toggle(self):
        at_goal = self.arrived and self.to_destination == 0.0
        if (
            self.owned and (not self.coupled or self.planning or at_goal)
        ) or self.engage_requested.is_set():
            self.takeover("Désengagement L3")
        else:
            self.engage()

    def driver_inputs(self, snap):
        self.pedal_request = 0.0
        self.tracker.rate = (
            self.steering_deg_s / self.steering_lock
            if self.steering_deg_s is not None
            else self.nominal_rate
        )
        if not self.planning or not self.driver_override:
            return
        if snap.fault or snap.interlock or snap.brake > 0.06:
            self.takeover(snap.fault or snap.interlock or "Frein G29")
            return
        if self.coupled and (not snap.connected or snap.manual_steer):
            self.takeover("Reprise au volant" if snap.manual_steer else "G29 déconnecté")
            return
        if not snap.connected:
            return
        if self.rolling_since is not None:
            if self._rolling_armed and not snap.armed:
                self.takeover("Armement en roulant interrompu")
                return
            self._rolling_armed = snap.armed
        self.follow_ready = snap.armed and not snap.buttons and not snap.synchronizing
        if self.position_follow and snap.armed and not self.independent_follow:
            # Only pace the change of steering, never feed the uncommanded rim
            # angle into the steering command. Leave headroom for inertia.
            # If the encoder falls behind, slow the reference before the
            # 8° interlock. Allow the handwheel to catch up even at low speed.
            lag = abs(snap.target_deg - snap.steering_deg)
            if self.rate_map and not snap.synchronizing:
                rate = g29_slew(snap.steering_deg, snap.demand_deg_s, smooth=self.smooth)
                self.tracker.rate = (
                    rate * min(1.0, max(0.04, (5.8 - lag) / 2.25)) / self.steering_lock
                )
            else:
                rate = (17.0 if snap.synchronizing else 31.0) * min(
                    1.0, max(0.04, (5.6 - lag) / 2.4)
                )
                self.tracker.rate = min(self.nominal_rate, rate / self.steering_lock)
        if self.wait_follow:
            if snap.manual_steer:
                self.takeover("Synchronisation interrompue au volant")
            return
        if snap.manual_steer:
            self.follow_released = True
            self.manual_angle = snap.steering_deg
            self.returning = None
        elif self.manual_angle is not None:
            self.returning = self.manual_angle / self.steering_lock
            self.manual_angle = None
        if snap.armed:
            self.follow_released = False
        if (
            self.require_follow
            and not self.follow_released
            and not snap.armed
            and self.mode == Mode.AUTO
        ):
            self.takeover("Suivi G29 interrompu")
            return
        self.pedal_request = max(0.0, min(1.0, (snap.throttle - 0.04) / 0.96))

    def driver_steering(self, cmd, dt):
        self.auto_angle = cmd.steering * self.steering_lock
        if self.manual_angle is not None:
            self.status = "Direction G29 · relâcher au centre pour rendre la main"
            return replace(
                cmd, steering=max(-1.0, min(1.0, self.manual_angle / self.steering_lock))
            )
        if self.returning is not None:
            delta = cmd.steering - self.returning
            step = 0.35 * max(0.001, min(dt, 0.05))
            if abs(delta) <= step:
                self.returning = None
            else:
                self.returning += max(-step, min(step, delta))
                self.status = "Retour progressif à la direction automatique"
                return replace(cmd, steering=self.returning)
        return cmd

    @property
    def observing(self):
        return (
            self.warm_vision
            and not self.revoked.is_set()
            and not self.observation_failed
            and self.mode in (Mode.MANUAL, Mode.TAKEOVER, Mode.STOP)
        )

    def observe(self, result, pose):
        """Acknowledge an uncommanded image, never a driving prediction."""
        if not (result.observing and result.epoch == self.epoch and self.observing):
            return False
        if result.error:
            self.primed = None
            self.observation_failed = True
            return False
        captured = result.captured if result.captured is not None else result.submitted
        if not (
            0 <= pose.t - result.pose.t <= self.max_age and 0 <= perf_counter() - captured <= 0.25
        ):
            self.primed = None
            return False
        self.primed = (self.history_epoch, captured)
        return True

    def reset_history(self):
        self.history_epoch += 1
        self.primed = None
        self.reset_intent()

    def reset_intent(self):
        self.intent.last = None
        self.intent.change = None
        self.intent.pending_turn = None
        self.intent.reset_geometry()

    def invalidate(self, keep_steering=False, keep_history=False, *, keep_follow=False):
        if not keep_follow:
            self.stop_force()
        self.departing = False
        self.departure = None
        self.ready_at = None
        if not keep_follow:
            self._check_motion = False
            self.rolling_since = None
        self.gap_since = None
        self.epoch += 1
        self.primed = None
        self.observation_failed = False
        if not keep_history:
            self.reset_history()
        self.plan = None
        self.latest_reasoning = ""
        previous = self.tracker.steering, self.tracker.curvature
        self.tracker.reset()
        if keep_steering:
            self.tracker.steering, self.tracker.curvature = previous

    def service(self, beam, wheel):
        # The input thread revokes immediately, only the simulation thread owns BeamNGpy.
        if self.revoked.is_set():
            wheel.disarm()
            if self.owned:
                beam.release()
                self.release_ms = 1000 * (perf_counter() - self.takeover_t)
                # Exiting releases the inputs too, but ends the recording
                # without starting a new manual leg or clearing the result.
                if not self.closing:
                    self.interventions += 1
            self.owned = False
            if self.arrived and not self.closing:
                # Leaving a completed destination is a free manual drive.
                # Otherwise passing it can replan a loop back to the same
                # point and L3 will unexpectedly try to drive that loop.
                self.nav.finish()
                self.arrived = False
                self.advice.advice = [a for a in self.advice.advice if a[0] != "route"]
                self.advice.request = ""
            self.manual_angle = self.returning = self.auto_angle = None
            self.pedal_request = 0.0
            self.invalidate()
            self.mode, self.status = Mode.TAKEOVER, self.takeover_reason
            self.engage_requested.clear()
            self.revoked.clear()
            return
        if self.engage_requested.is_set():
            self.engage_requested.clear()
            if not self.owned or self.mode in (Mode.HELP, Mode.STOP, Mode.FAULT):
                snap = wheel.snapshot()
                interlock = snap.fault or getattr(snap, "interlock", "")
                if (
                    interlock
                    or snap.brake > 0.06
                    or snap.throttle > 0.2
                    or (not self.soft_start and snap.connected and abs(snap.steering_deg) > 8)
                ):
                    self.status = interlock or "Centrez le volant et relâchez les pédales"
                    return
                # L3 has just been released. Preserve the single-use physical
                # request until the wheel receives the first waiting heartbeat.
                # Only neutral frames acquired since the last disengagement
                # can survive L3. Always change the control epoch and clear
                # every plan, including any result still being computed.
                warm = (
                    self.observing
                    and self.primed is not None
                    and self.primed[0] == self.history_epoch
                    and 0 <= perf_counter() - self.primed[1] <= 0.25
                )
                self.invalidate(keep_history=warm, keep_follow=self.coupled)
                self.failures = 0
                self.arrived = False
                # Let the next fresh vehicle sample decide whether the driver
                # is handing over at speed. A stop already commanded by Apex
                # retains its own braking authority.
                self._check_motion = self.rolling_engage and not self.owned
                self.owned = True
                self.mode, self.status = Mode.STANDBY, "En attente d’un plan valide"
                self.departure = Departure(self.start_horizon) if self.hesitant_start else None
                self.departing = self.engage_from_plan or self.departure is not None
                self.wait_follow = self.require_follow or self.wait_first
                self.follow_ready = False
                self.follow_released = False
                self.manual_angle = self.returning = self.auto_angle = None
                self.advice.request = ""

    def halt(self, mode, reason):
        if self._check_motion or self.rolling_since is not None:
            # A gear, damage or navigation fault can arrive between L3 and
            # the first sample. Never seize manual controls just to brake.
            self.takeover(reason)
            return
        continuous = self.arrival_vision and self.arrived and mode == Mode.STOP
        self.invalidate(keep_steering=True, keep_history=continuous)
        if continuous:
            self.reset_intent()
        self.mode, self.status = mode, reason
        if not self.arrived:
            self.observation_failed = True
            self.interventions += 1
        if mode == Mode.HELP:
            self.advice.request = reason

    @property
    def to_destination(self):
        if self.nav.remaining is None:
            return None
        offset = self.tracker.wheelbase if self.front_arrival else 5.0
        return max(0.0, self.nav.remaining - offset)

    @property
    def planning(self):
        return self.owned and self.mode in (Mode.STANDBY, Mode.AUTO) and not self.revoked.is_set()

    def accept(self, result, pose):
        if (
            result is None
            or getattr(result, "observing", False)
            or result.epoch != self.epoch
            or not self.planning
        ):
            return False
        if self.gap_since is not None and not self._can_bridge_gap(pose):
            self.halt(Mode.STOP, "Délai de renouvellement du plan dépassé")
            return False
        self.metrics = result.metrics
        try:
            if result.error:
                if "outofmemory" in result.error.lower() or "out of memory" in result.error.lower():
                    self.halt(Mode.FAULT, result.error)
                    return False
                raise Rejected(result.error)
            if perf_counter() - result.submitted > self.timeout:
                raise Rejected("Délai d’inférence dépassé")
            candidate = Plan(result.pose, result.prediction)
            candidate.check(pose, self.max_age)
        except (ValueError, TypeError) as exc:
            self.failures += 1
            self.status = str(exc)
            if self.failures >= 2:
                self.halt(Mode.HELP, self.status)
            return False
        self.plan = candidate
        self.gap_since = None
        self.latest_reasoning = candidate.reasoning
        if candidate.action is not None:
            lat, longitudinal = candidate.action
            self.latest_reasoning = f"a_long {longitudinal:+.2f} m/s² · a_lat {lat:+.2f} m/s²"
        self.last_good = perf_counter()
        self.mode = (
            Mode.STANDBY
            if self.rolling_since is not None or self.coupled and self.wait_follow
            else Mode.AUTO
        )
        self.status = "Suivi de la trajectoire"
        self.failures = 0
        self.accepted += 1
        return True

    def instruction(self, text, pose):
        version = self.advice.version
        answer = self.advice.respond(text, pose, self.nav, self.status, self.latest_reasoning)
        if self.advice.version != version:
            self.replan()
        if self.advice.request and self.planning:
            self.halt(Mode.HELP, self.advice.request)
        return answer

    def replan(self):
        if self.planning:
            self.invalidate(keep_steering=True, keep_history=True, keep_follow=self.coupled)
            self.mode, self.status = Mode.STANDBY, "Nouvelle consigne"

    def model_sample(self, pose, images, *, exposure=None, observing=False):
        stamp = pose if exposure is None else exposure
        desire, key = (
            (0, None)
            if observing
            else self.intent.request(
                self.nav, pose, self.plan, self.left_traffic, self.tracker.wheelbase
            )
        )
        if self.indicators and not observing:
            desire, key = self.indicators.request(self, pose, desire, key)
        approaching = bool(key and desire in (1, 2) and self.nav.before_turn(pose, key[1]))
        return Sample(
            stamp.t,
            images,
            self.history_epoch,
            desire,
            key,
            abs(stamp.speed) < 0.3,
            approaching,
            observing=observing,
        )

    def _can_bridge_gap(self, pose):
        return (
            0 <= pose.t - self.gap_since <= self.gap_budget
            and perf_counter() - self.last_good < self.timeout
        )

    def _rolling_handover(self, pose, steering_deg):
        """Keep BeamNG on local inputs until the wheel and vision are ready."""
        # Give acquisition and validation separate clocks. The mandatory
        # 400 ms zero-torque release period begins *after* acquisition.
        # Neither the active heartbeat nor image freshness is relaxed.
        phase_start = self.rolling_since if self.ready_at is None else self.ready_at
        if (
            pose.speed < 0.3
            or not self.rolling_since <= phase_start <= pose.t
            or pose.t - phase_start > self.timeout
            or steering_deg is None
            or not isfinite(steering_deg)
        ):
            self.takeover("Activation en roulant interrompue")
            return False
        # Vision can warm up in parallel with the passive release interval.
        # Only frames exposed *after* physical acquisition may be used. The
        # wheel still has to finish its entire hands-off interval first.
        if self.ready_at is None and self._rolling_armed:
            self.ready_at = pose.t
        self.wait_follow = not self.follow_ready
        self.status = "Activation en roulant · conduite manuelle"
        if (
            self.wait_follow
            or self.plan is None
            or self.ready_at is None
            or not self.ready_at < self.plan.t <= pose.t
            or pose.t - self.plan.t > self.max_age
            or not (self.plan.details or {}).get("image_pair_complete")
        ):
            return False
        if self.nav.conflict:
            self.takeover(self.nav.conflict)
            return False
        if self.to_destination is not None and self.to_destination <= 0.0:
            self.takeover("Destination déjà atteinte")
            return False
        # The previous autonomous steering and the manually held rim can both
        # differ from the actual car. Seed both rate limiters in vehicle space.
        self.tracker.match_steering(steering_deg / self.steering_lock, pose.speed)
        # Keep the handover pending until the first control update succeeds.
        self.ready_at = None
        self.mode = Mode.AUTO
        return True

    def _wait_for_frame(self, pose, pending_frame):
        """Remove propulsion as soon as the plan expires.

        In a software cockpit a fresh replacement may already be in flight.
        Do not manufacture a brake pulse and a long pedal recovery on every
        delayed image. Keep braking if already braking. Missing, rejected or
        late replacement frames still invoke the normal braking fallback.
        """
        moving = pose.speed >= 0.3
        fresh = (
            self.software_only
            and pending_frame is not None
            and pending_frame[0] == self.epoch
            and not self.failures
            and 0.0 <= pose.t - pending_frame[1] <= self.max_age
            and pending_frame[1] <= self.gap_since
            and not self.advice.waiting
            and not self.nav.conflict
            and not self.arrived
            and self.to_destination != 0.0
        )
        pedal = min(0.0, self.tracker.pedal)
        if fresh and moving:
            self.status = "Image en cours · gaz coupés"
        else:
            self.status = "Plan expiré · freinage transitoire"
            pedal = min(pedal, -0.35 if abs(pose.speed) < 0.3 else -0.12)
        # As in Tracker.spring_control, a stationary hold is a brake
        # command, not the initial condition for the next acceleration.
        self.tracker.pedal = (
            0.0 if fresh and abs(pose.speed) < 0.3 and self.tracker.separate_hold else pedal
        )
        return Command(self.tracker.steering, 0.0, -pedal, 0.0, self.status)

    def _pedal_override(self, pose, cap):
        """Keep an explicit pedal press separate from one-shot departure help."""
        if self.plan.action is None:
            return None, False
        if self.pedal_request > 0.02:
            return self._driver_pedal(pose, cap), False
        if not self.departing:
            return None, False

        details = self.plan.details
        room = (
            pedal_headroom(details, pose.speed, pose.t - self.plan.t)
            if details.get("lead_prob")
            else 0.0
        )
        if self.departure is not None:
            start = self.departure.request(pose, self.plan, self.tracker.wheelbase, room)
            self.departing = not self.departure.done
        else:
            request = self.plan.departure_request(pose, self.tracker.wheelbase)
            start = min(request, room) if min(request, room) > 0.0 else None
        return start, start is not None

    def _driver_pedal(self, pose, cap):
        if self.advice.waiting:
            self.pedal_block = "Pause demandée"
        elif not cap > max(0.2, pose.speed):
            self.pedal_block = "Vitesse cible atteinte"
        elif self.software_only and self.touchpad is not None:
            # Only a held web pedal may override a camera stop in the sim.
            return self.pedal_request * MAX_DRIVE_ACCEL
        elif not self.plan.action[1] > -0.5:
            self.pedal_block = "Freinage du modèle"
        else:
            room = pedal_headroom(self.plan.details, pose.speed, pose.t - self.plan.t)
            if room > 0.0:
                return min(0.20 + 1.6 * self.pedal_request, room)
            self.pedal_block = "Véhicule possible devant selon la caméra"
        return None

    def _track(self, pose, dt, cap, applied_brake, steering_deg=None):
        start, from_plan = self._pedal_override(pose, cap)
        sections = self.nav.sections() if self.tracker.path_feedback else ()
        cmd = self.tracker.update(
            pose,
            self.plan,
            dt,
            self.max_age,
            cap,
            start=start,
            departure_help=from_plan and self.departure is not None,
            road=self.nav.road_ahead() if self.tracker.route_fit_enabled else (),
            sections=sections,
            left_traffic=self.left_traffic,
            junction=self.nav.junction() if sections else None,
            previous_junction=(
                self.nav.preceding_junction() if sections and self.intent.linked_turns else None
            ),
            corridor=self.intent.corridor(self.nav, pose, self.tracker.wheelbase, self.left_traffic)
            if sections
            else None,
            changing_lane=bool(self.indicators and self.indicators.change),
            measured_rack=steering_deg / self.steering_lock if steering_deg is not None else None,
            applied_brake=applied_brake,
        )

        self.status = (
            "Attente demandée"
            if self.advice.waiting
            else cmd.intervention or "Suivi de la trajectoire"
        )
        if cmd.intervention != "Accélérateur G29":
            return cmd
        if not cmd.throttle:
            if not (self.touchpad or from_plan):
                return cmd
            self.status = "Accélération demandée · frein en cours de relâchement"
        elif from_plan:
            self.status = (
                "Aide au démarrage" if self.departure is not None else "Départ prévu par Springbok"
            )
        elif self.touchpad:
            self.status = "Accélération depuis le site"
        else:
            self.status = "Relance à la pédale · G29"
            return cmd
        return replace(cmd, intervention=self.status)

    def tick(self, pose, dt, *, applied_brake=None, steering_deg=None, pending_frame=None):
        self.pedal_block = ""
        if not self.owned or self.revoked.is_set():
            return None
        if self.departure is not None and (
            self.pedal_request > 0.02 or (abs(pose.speed) >= 0.3 and not self.departure.active)
        ):
            self.departing = False
        if self._check_motion:
            self._check_motion = False
            if pose.speed >= 0.3:
                self.departing = False
                self._rolling_armed = False
                self.rolling_since = pose.t
        if self.rolling_since is not None and not self._rolling_handover(pose, steering_deg):
            return None
        if self.allow_gaps and self.mode == Mode.AUTO and pose.t - self.plan.t > self.max_age:
            # Discard the old plan immediately. Keep polling the in-flight
            # observation without tracking the expired path or applying gas.
            # In a healthy coupled session STANDBY already sends coast=True:
            # do not renew any force or revoke the physical L3 request just
            # because a single frame is late. Loss of the wheel still revokes.
            if not self.coupled:
                self.stop_force()
            # A cold camera pair cannot have launched the web cockpit.
            # Preserve only the unconsumed engagement intent. The stale
            # prediction is discarded, with the brakes held until a new
            # complete pair passes the usual prediction and lead checks.
            cold = (
                self.software_only
                and abs(pose.speed) < 0.3
                and self.plan.action is not None
                and not self.plan.details.get("image_pair_complete", True)
            )
            self.departing = self.departing and cold
            # A new sample cannot be differentiated across a gap using one tick's dt.
            self.tracker.reset_longitudinal_feedback()
            self.gap_count += 1
            self.gap_since = pose.t
            self.plan = None
            self.mode, self.status = Mode.STANDBY, "Plan expiré · freinage transitoire"
        if self.gap_since is not None:
            # No previous acceleration or path is replayed during a gap.
            if self._can_bridge_gap(pose):
                return self._wait_for_frame(pose, pending_frame)
            self.halt(Mode.STOP, "Délai de renouvellement du plan dépassé")
        if self.mode == Mode.AUTO or (
            self.mode == Mode.STANDBY
            and self.coupled
            and self.wait_follow
            and self.plan is not None
        ):
            try:
                if perf_counter() - self.last_good > self.timeout:
                    raise Rejected("Trajectoire expirée en temps réel")
                if self.wait_follow:
                    self.status = (
                        "Armement et synchronisation du G29"
                        if self.coupled
                        else "À l’arrêt · maintenir L2 deux secondes puis relâcher"
                    )
                    if self.follow_ready:
                        self.wait_follow = False
                        self.wait_first = False
                        # The camera keeps running while the driver arms the
                        # wheel. Preserve recurrence but never drive on a
                        # prediction captured before the button was released.
                        self.ready_at = pose.t
                        self.status = "G29 actif · préparation du départ"
                    return self.tracker.stop(dt, self.status)
                if self.ready_at is not None:
                    if self.plan.t <= self.ready_at:
                        self.status = "G29 actif · attente d’une nouvelle image"
                        return self.tracker.stop(dt, self.status)
                    self.ready_at = None
                remaining = self.to_destination
                cap = self.advice.cap
                if self.nav.conflict:
                    self.halt(Mode.HELP, self.nav.conflict)
                    return self.tracker.stop(dt, self.status)
                if remaining is not None:
                    if remaining <= 0.0:
                        self.arrived = True
                        self.halt(Mode.STOP, "Destination atteinte")
                        return self.tracker.stop(dt, self.status)
                    cap = min(cap, sqrt(4 * remaining))
                if (
                    (abs(pose.speed) >= 0.3 and self.departure is None)
                    or self.advice.waiting
                    or self.manual_angle is not None
                    or self.nav.remaining is None
                    or (
                        self.departure is not None
                        and self.departure.active
                        and not self.plan.details.get("image_pair_complete", False)
                    )
                ):
                    self.departing = False
                if self.plan.action is not None and (
                    (self.departing and self.plan.details.get("history", 0) < 2)
                    or (
                        abs(pose.speed) < 0.3
                        and not self.plan.details.get("image_pair_complete", True)
                    )
                ):
                    self.status = "Initialisation de la vision"
                    return self.tracker.stop(dt, self.status)
                cmd = self._track(pose, dt, cap, applied_brake, steering_deg)
                command = self.driver_steering(cmd, dt)
                self.rolling_since = None
                return command
            except Rejected as exc:
                self.halt(Mode.STOP, str(exc))
                if self.revoked.is_set():
                    return None
        return self.tracker.stop(dt, self.status, self.mode == Mode.FAULT)

    def apply(self, beam, wheel, cmd, angle):
        if self.coupled and self.planning and not self.wait_follow:
            # A stale snapshot must never let a driving command follow a cut.
            snap = wheel.snapshot()
            if (
                not snap.armed
                or snap.synchronizing
                or snap.manual_steer
                or snap.interlock
                or snap.fault
            ):
                self.takeover(snap.interlock or snap.fault or "Suivi G29 interrompu")
        if self.rolling_since is not None and self.planning:
            # Only prepare the wheel. No car input, no torque, no centring.
            wheel.heartbeat(angle, waiting=True, coast=True)
        elif cmd is not None and not self.revoked.is_set() and self.owned:
            beam.control(cmd.steering, cmd.throttle, cmd.brake)
            if self.coupled and self.mode == Mode.STANDBY and not self.revoked.is_set():
                # The initial synchronization needs force even though BeamNG
                # is still braking. Only coast while replacing a driving plan.
                wheel.heartbeat(angle, waiting=self.wait_follow, coast=not self.wait_follow)
            elif self.mode == Mode.AUTO and not self.revoked.is_set():
                temporary = self.manual_angle is not None or self.returning is not None
                if self.wait_follow and self.soft_start:
                    wheel.heartbeat(angle, waiting=True)
                elif self.coupled and self.independent_follow and not temporary and cmd is not None:
                    # Only veto motor effort ahead of a change of direction.
                    # The target is always the measured wheel angle.
                    wheel.heartbeat(angle, command_deg=cmd.steering * self.steering_lock)
                else:
                    wheel.heartbeat(
                        self.auto_angle if temporary and self.auto_angle is not None else angle
                    )
            elif not self.coupled or wheel.snapshot().armed:
                wheel.disarm()
        if self.revoked.is_set():
            self.service(beam, wheel)
