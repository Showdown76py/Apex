"""Track a predicted path and convert model actions into simulator commands."""

from dataclasses import dataclass
from itertools import tee
from math import atan, radians, sqrt

import numpy as np

from .junction import (
    corner_preview,
    corner_residual,
    finish_steering,
    junction_feedback,
    tangent_entry,
    turn_reach,
)
from .junction import turn_support as turn_support
from .longitudinal import ACCEL_MAX, ACCEL_MIN, Cruise, should_stop
from .spring import LONG_SMOOTH_SECONDS, MODEL_DT, T
from .trajectory import _FIT as _FIT
from .trajectory import _X as _X
from .trajectory import _forward_arc as _forward_arc
from .trajectory import (
    lane_adjustment,
    preview_curvature,
    preview_distance,
    route_fit,
    unwind_pose,
    visual_weight,
)
from .types import BODY_HALF_WIDTH, MAX_DRIVE_ACCEL, Pose, Prediction

ROLLING_GAIN = 8.0  # ETK acceleration in m/s² per unit of pedal while rolling
GRAVITY = 9.81
SPEED_FEEDBACK = 1.6  # s^-1, proportional ceiling response
_CURVE_WINDOW = T < 6.0


@dataclass(frozen=True)
class Command:
    steering: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    target: float = 0.0
    intervention: str = ""


class Rejected(ValueError):
    pass


@dataclass(frozen=True)
class ElectricDrive:
    """Two-pedal calibration with force and power expressed per unit mass."""

    force: float
    power: float
    rolling: float
    aero: float

    def __post_init__(self):
        values = (self.force, self.power, self.rolling, self.aero)
        if not all(0.0 < x < np.inf for x in values):
            raise ValueError("Étalonnage électrique invalide")

    def pedal(self, v, demand, grade, brake_gain):
        gain = self.force if v * self.force <= self.power else self.power / v
        # A stopped vehicle must not move on a coasting estimate alone.
        moving = min(1.0, v / 0.3)
        load = GRAVITY * grade + moving * (self.rolling + self.aero * v * v)
        effort = demand + load
        if effort > 0.0:
            if demand <= 0.0 and v < 0.3:
                return min(0.0, demand / brake_gain)
            return effort / gain
        return effort / brake_gain


class Plan:
    def __init__(self, origin: Pose, prediction: Prediction):
        points = np.asarray(prediction.xyz, float)
        self.origin = origin
        self.camera_motion = None
        self.action = prediction.action
        self.details = prediction.details
        if self.action is not None:
            if (
                points.shape != (33, 3)
                or not np.isfinite(points).all()
                or np.shape(self.action) != (2,)
                or not np.isfinite(self.action).all()
                or max(map(abs, self.action)) > 15
                or np.max(abs(points)) > 600
            ):
                raise Rejected("Sortie Springbok hors domaine")
            self.world = origin.world(points)
            self.t = origin.t
            self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
            self.reasoning = ""
            if not isinstance(self.details, dict) or "speed" not in self.details:
                raise Rejected("Vitesses Springbok absentes")
            self.speed = np.asarray(self.details["speed"], float)
            if (
                self.speed.shape != (33,)
                or not np.isfinite(self.speed).all()
                or np.max(abs(self.speed)) > 100
                or np.max(abs(points[:9, 1])) > 10
            ):
                raise Rejected("Trajectoire Springbok incohérente")
            # openpilot v1.0 CurveSpeed, with zero road bank (Beam's body
            # roll includes suspension travel). Older records lack yaw rate.
            self.curve_target = None
            if "yaw_rate" in self.details:
                yaw_rate = np.asarray(self.details["yaw_rate"], float)
                if yaw_rate.shape != self.speed.shape or not np.isfinite(yaw_rate).all():
                    raise Rejected("Vitesse de lacet Springbok incohérente")
                lateral = self.speed[_CURVE_WINDOW] * yaw_rate[_CURVE_WINDOW]
                self.curve_target = -0.5 if np.any(np.abs(lateral) >= 2.8) else 0.0
            return
        if points.shape != (64, 3) or not np.isfinite(points).all():
            raise Rejected("Format ou valeurs invalides")
        delta = np.diff(np.vstack(([0.0, 0.0, 0.0], points)), axis=0)
        speed = 10 * np.linalg.norm(delta[:, :2], axis=1)
        if speed.max() > 65 or abs(speed[0] - origin.speed) > 5 or np.max(abs(delta[:, 2])) > 1:
            raise Rejected("Vitesse ou dénivelé incompatible")
        # A low-speed rollout may predict a parking reversal after first moving forward.
        # Arc-length speed alone would incorrectly turn that reversal into acceleration.
        short = np.cumsum(speed * 0.1) <= 5.0
        if (
            np.max(abs(np.diff(speed))) > 2.5
            or np.min(points[:10, 0]) < -0.3
            or np.any((np.maximum.accumulate(points[:, 0]) - points[:, 0] > 0.25) & short)
        ):
            raise Rejected("Accélération excessive ou marche arrière")
        if np.max(abs(delta[:3, 1])) > 0.3 + max(0.0, origin.speed) * 0.03:
            raise Rejected("Départ latéral incompatible")
        self.world = origin.world(np.vstack(([0.0, 0.0, 0.0], points)))
        self.t = origin.t
        self.s = np.r_[0.0, np.cumsum(speed * 0.1)]
        self.speed = speed
        self.reasoning = prediction.reasoning

    def departure_request(self, pose, wheelbase):
        """Interpret engagement from rest using the network's full horizon.

        A cold recurrent state can predict a moving car in a stationary frame.
        Require agreement on standstill and forward progress from both heads.
        """
        if (
            self.action is None
            or self.details.get("history", 0) < 2
            or abs(self.speed[0]) >= 0.3
            or self.action[1] <= -0.5
            or self.curve_target is not None
            and self.curve_target < 0.0
        ):
            return 0.0
        forward = float(pose.local(self.world[-1])[0])
        if forward <= wheelbase:
            return 0.0
        v = max(0.0, pose.speed)
        horizon = T[-1]
        # Equivalent constant accelerations for the predicted displacement
        # and terminal speed, expressed in the current vehicle frame.
        return max(
            0.0, min(2.0 * (forward - v * horizon) / horizon**2, (self.speed[-1] - v) / horizon)
        )

    def check(self, pose, max_age):
        age = pose.t - self.t
        if not -0.001 <= age <= min(5.0, max_age):
            raise Rejected("Plan périmé")
        if pose.speed < -0.65 or pose.rotation[2, 2] < 0.65:
            raise Rejected("Orientation ou recul incompatible")
        index = (
            round(32 * sqrt(max(0.0, age) / 10.0))
            if self.action is not None
            else min(63, max(0, round(age * 10)))
        )
        local = pose.local(self.world)
        if self.details and "camera_lever" in self.details:
            # Lines and edges start at the sensor, whereas the path and the
            # vehicle pose start at the rear axle. Transport both by odometry.
            shift = self.origin.local(pose.pos)[:2]
            shift[0] -= self.details["camera_lever"]
            self.camera_motion = shift, self.origin.rotation[:, :2].T @ pose.rotation[:, :2]
        d2 = np.sum(local[:, :2] ** 2, axis=1)
        near = int(d2[: index + 10].argmin())
        if d2[near] > 3.5**2 or abs(local[near, 2]) > 1.8:
            raise Rejected("Écart au plan")
        return index, near, local


class Tracker:
    def __init__(
        self,
        wheelbase=2.81,
        lock_deg=34.0,
        speed_limit=13.9,
        steering_rate=0.34,
        lane_feedback=False,
        grade_compensation=False,
        path_feedback=False,
        brake_gain=8.0,
        lateral_accel_m_s2=3.0,
        lateral_jerk_m_s3=5.0,
        brake_feedback=False,
        junction_preview=False,
        tangent_exit=False,
        standard_accel=False,
        brake_observer_s=None,
        separate_hold=False,
        corner_reach=False,
        steering_smoothing_s=0.0,
        throttle_smoothing_s=0.0,
        follow_arcs=False,
        corner_clearance=False,
        steering_response=None,
        electric_drive=None,
        turn_sweep=False,
        model_path=False,
        route_fit_enabled=False,
        openpilot_cruise=False,
        lateral_source="trajectory",
    ):
        self.openpilot_cruise = openpilot_cruise
        if model_path and (path_feedback or lane_feedback or turn_sweep or junction_preview):
            raise ValueError("Le suivi du modèle exclut les corrections de voie et de carrefour")
        self.model_path = model_path
        if lateral_source not in ("action", "trajectory"):
            raise ValueError("Source latérale Springbok invalide")
        self.lateral_source = lateral_source
        if route_fit_enabled and not model_path:
            raise ValueError("Le recalage cartographique nécessite la trajectoire visuelle")
        self.route_fit_enabled = route_fit_enabled
        self.virtual_rack = False
        self.turn_sweep = turn_sweep
        self.drive = ElectricDrive(**electric_drive) if electric_drive is not None else None
        self.path_feedback = path_feedback
        self.junction_preview = junction_preview
        if not isinstance(corner_reach, bool) and corner_reach != "progress":
            raise ValueError("Mode de prévision du braquage invalide")
        self.corner_reach = corner_reach
        self.follow_arcs = follow_arcs
        self.corner_clearance = corner_clearance
        if not (0.0 <= steering_smoothing_s < np.inf and 0.0 <= throttle_smoothing_s < np.inf):
            raise ValueError("Durée de lissage invalide")
        self.steering_smoothing_s = steering_smoothing_s
        self.throttle_smoothing_s = throttle_smoothing_s
        self.tangent_exit = tangent_exit
        self.standard_accel = standard_accel
        self.separate_hold = separate_hold
        if not (0 < lateral_accel_m_s2 < np.inf and 0 < lateral_jerk_m_s3 < np.inf):
            raise ValueError("Limites latérales invalides")
        self.lateral_accel = lateral_accel_m_s2
        self.lateral_jerk = lateral_jerk_m_s3
        if not np.isfinite(brake_gain) or brake_gain <= 0:
            raise ValueError("Gain de freinage invalide")
        self.brake_gain = brake_gain
        self.brake_feedback = brake_feedback
        if brake_observer_s is not None and not 0.0 < brake_observer_s < np.inf:
            raise ValueError("Invalid brake observer time constant")
        self.brake_observer_s = brake_observer_s
        self.lane_feedback = lane_feedback
        self.grade_compensation = grade_compensation
        self.wheelbase = wheelbase
        self.lock = radians(lock_deg)
        # Calibration gives the road-wheel angle for a full rack input at each speed.
        self.steering_response = None
        if steering_response is not None:
            curve = np.asarray(steering_response, dtype=float)
            if (
                curve.ndim != 2
                or curve.shape[1] != 2
                or len(curve) < 2
                or not np.isfinite(curve).all()
                or curve[0, 0] != 0.0
                or not np.all(np.diff(curve[:, 0]) > 0.0)
                or not np.all((curve[:, 1] > 0.0) & (curve[:, 1] < 90.0))
                or not np.isclose(curve[0, 1], lock_deg)
            ):
                raise ValueError("Étalonnage de la direction invalide")
            self.steering_response = (curve[:, 0].copy(), np.radians(curve[:, 1]))
        self.speed_limit = speed_limit
        self.rate = steering_rate
        self.reset()

    def reset(self):
        self.cruise = Cruise() if self.openpilot_cruise else None
        self.steering = self.pedal = self.integral = 0.0
        self.acceleration = self.curvature = 0.0
        self.model_t = None
        self.curve_offset = 0.0
        self.correction = 0.0
        self._reset_preference()
        self.curve_speed = None
        self.visual_mix = None
        self.reset_longitudinal_feedback()

    def effective_lock(self, speed):
        """Angle producing the observed steady yaw at this speed in m/s."""
        if self.steering_response is None:
            return self.lock
        return float(np.interp(speed, *self.steering_response))

    def match_steering(self, steering, speed=0.0):
        """Initialize from the measured steering at a rolling takeover."""
        if not np.isfinite(steering):
            raise ValueError("Angle de braquage invalide")
        self.steering = float(np.clip(steering, -1.0, 1.0))
        self.curvature = float(np.tan(self.steering * self.effective_lock(speed)) / self.wheelbase)
        self._steering_reference = None

    def reset_longitudinal_feedback(self):
        # A new plan after a gap must start from the wheel actually held,
        # without an unfinished turn or an old pedal request in the filter.
        self._steering_reference = None
        self.bend_accel = ACCEL_MAX
        self._assisted = False
        self.uphill_error = 0.0
        self.uphill_speed = None
        self.uphill_demand = 0.0
        self.reset_braking()

    def reset_braking(self):
        self.brake_bias = self.brake_mid = 0.0
        self.braking_speed = None

    def stop(self, dt, reason, emergency=False):
        if self.cruise is not None:
            self.cruise = Cruise()
        self.reset_longitudinal_feedback()
        self.integral = 0.0
        self.acceleration = self.curvature = 0.0
        self.model_t = None
        self.curve_offset = 0.0
        self._reset_preference()
        self.pedal = max(-0.62, min(-0.28, self.pedal - 2 * dt))
        slew = self.rate * max(0.001, min(dt, 0.1))
        self.steering = float(np.clip(0.0, self.steering - slew, self.steering + slew))
        return Command(
            self.steering, 0.0, 1.0 if emergency else min(0.62, -self.pedal), 0.0, reason
        )

    def update(
        self,
        pose,
        plan,
        dt,
        max_age,
        cap=float("inf"),
        gap=None,
        start=None,
        *,
        sections=None,
        junction=None,
        left_traffic=False,
        applied_brake=None,
        corridor=None,
        previous_junction=None,
        changing_lane=False,
        road=(),
        departure_help=False,
        measured_rack=None,
    ):
        index, near, local = plan.check(pose, max_age)
        dt = max(0.001, min(dt, 0.1))
        v = max(0.0, pose.speed)
        if plan.action is None:
            return self._pure_pursuit(plan, index, near, local, v, dt, cap, gap)

        lat, lon = plan.action
        self.curve_speed = None
        self.visual_mix = None
        intervention = None
        if self.model_path:
            rack = self.steering
            if self.virtual_rack and measured_rack is not None and np.isfinite(measured_rack):
                rack = float(np.clip(measured_rack, -1.0, 1.0))
            # A confirmed lane change temporarily has no single lane centre.
            lat = self._model_lateral(
                pose, local, near, v, lat, () if changing_lane else road, left_traffic, rack
            )
        if self.path_feedback:
            lat, cap, intervention = self._path_feedback(
                pose,
                plan,
                local,
                near,
                v,
                lat,
                dt,
                cap,
                sections,
                junction,
                previous_junction,
                left_traffic,
                corridor,
                changing_lane,
            )
        if self.lane_feedback:
            # Centering the original lane would cancel a requested lane change.
            adjust = (
                0.0
                if changing_lane or corridor and corridor.change
                else lane_adjustment(plan.details, v, getattr(plan, "camera_motion", None))
            )
            self.correction += (adjust - self.correction) * dt / (0.16 + dt)
            lat -= self.correction
        grade = float(pose.rotation[2, 0]) if self.grade_compensation else 0.0
        if self.virtual_rack and self.openpilot_cruise and self.model_path:
            self.curve_speed = self._curve_speed(plan, pose, lat, rack)
            # Smooth the constraint, not the driver's pedal or a stronger stop request.
            demand = ACCEL_MAX
            if self.curve_speed is not None:
                demand = np.clip((self.curve_speed - v) * SPEED_FEEDBACK, ACCEL_MIN, ACCEL_MAX)
            self.bend_accel += (1 - np.exp(-dt / LONG_SMOOTH_SECONDS)) * (
                demand - self.bend_accel
            )
            self.visual_mix["bend_accel"] = float(self.bend_accel)
        cmd = self.spring_control(
            v,
            (lat, lon),
            dt,
            cap,
            None if self.model_path else gap,
            start,
            grade,
            stamp=plan.t,
            departure_help=departure_help,
            curve_target=plan.curve_target
            if self.openpilot_cruise or not self.model_path
            else None,
            model_speed=plan.origin.speed if self.cruise is not None else None,
            vision=plan.details,
            applied_brake=applied_brake,
            forecast_x=plan.details.get("forecast_x"),
        )
        if intervention and cmd.intervention == "Limite de vitesse":
            return Command(cmd.steering, cmd.throttle, cmd.brake, cmd.target, intervention)
        return cmd

    def _curve_speed(self, plan, pose, lat, rack):
        """Speed compatible with the current rack and Springbok's upcoming arcs."""
        v = max(0.0, pose.speed)
        lock = self.effective_lock(v)
        actual = abs(np.tan(rack * lock)) / self.wheelbase
        requested = min(abs(lat) / max(v, 2.5) ** 2, np.tan(lock) / self.wheelbase)
        k = max(actual, requested)
        limit2 = self.lateral_accel / k if k else np.inf
        if plan.curve_target is not None:
            # Work backwards from each predicted bend using v² = u² + 2as.
            # Ignore points already passed and yaw estimates near standstill.
            yaw = np.abs(plan.details["yaw_rate"])
            valid = _CURVE_WINDOW & (T > pose.t - plan.t) & (plan.speed >= 2.5) & (yaw > 0)
            if valid.any():
                delay = plan.details.get("actuator_delay", 0.0) + LONG_SMOOTH_SECONDS
                ahead = np.maximum(0, plan.s[valid] - v * (pose.t - plan.t + delay))
                bend2 = self.lateral_accel * plan.speed[valid] / yaw[valid]
                limit2 = min(limit2, np.min(bend2 - 2 * ACCEL_MIN * ahead))
        return float(sqrt(limit2)) if limit2 < self.speed_limit**2 else None

    def _model_lateral(self, pose, local, near, v, lat, road, left_traffic, rack=0.0):
        """Keep both visual readouts in the log, even when tracking the direct action."""
        arc = preview_curvature(local, near, v, self.wheelbase, follow_arcs=True)
        speed2 = max(v, 2.5) ** 2
        action_k = -lat / speed2
        use_path = self.lateral_source == "trajectory" and arc is not None
        visual = arc if use_path else action_k
        self.visual_mix = dict(
            action_k=action_k, path_k=action_k if arc is None else arc, path_weight=float(use_path)
        )
        if self.route_fit_enabled:
            # Compare the current action on the same horizon as the model path.
            # A longer chord starts pulling toward the exit before the car turns.
            distance = (
                preview_distance(v, self.wheelbase) if self.lateral_source == "action" else None
            )
            unwind = self.virtual_rack and distance is not None and rack != 0
            if unwind:
                road, future = tee(road)
            fit = route_fit(
                pose, road, visual, self.wheelbase, left_traffic, distance=distance, path_k=arc
            )
            if fit is not None:
                reference, weight, error = fit
                combined = reference + weight * (visual - reference)
                if unwind and combined * rack > 0:
                    projected = unwind_pose(
                        pose, rack, self.effective_lock(v), self.rate, self.wheelbase
                    )
                    exit_fit = route_fit(
                        projected, future, visual, self.wheelbase, left_traffic,
                        distance=distance, path_k=arc,
                    )
                    if exit_fit is not None:
                        k, w, _ = exit_fit
                        # Start releasing the rack, never reverse on a projection alone.
                        ahead = k + w * (visual - k)
                        self.visual_mix["unwind_k"] = ahead
                        combined *= max(0.0, min(1.0, ahead / combined))
                visual = combined
                self.visual_mix.update(
                    map_k=reference,
                    visual_weight=weight,
                    chord_error_m=error,
                    combined_k=visual,
                )
        return -visual * speed2

    def _path_feedback(
        self,
        pose,
        plan,
        local,
        near,
        v,
        lat,
        dt,
        cap,
        sections,
        junction,
        previous_junction,
        left_traffic,
        corridor,
        changing_lane,
    ):
        """Blend the two model outputs and apply optional road and turn constraints."""
        curvature = preview_curvature(local, near, v, self.wheelbase, follow_arcs=self.follow_arcs)
        if curvature is None:
            return lat, cap, None

        speed2 = max(v, 2.5) ** 2
        action_k = -lat / speed2
        # None requests standalone path tracking. An empty set is a map
        # observation with no matching sections.
        weight = (
            1.0
            if sections is None
            else visual_weight(
                pose,
                plan.world[near:],
                sections,
                self.wheelbase,
                action_k,
                curvature,
                left_traffic,
            )
        )
        self.visual_mix = dict(action_k=action_k, path_k=curvature, path_weight=weight)
        lat += weight * (-curvature * speed2 - lat)
        corner_speed = None
        bend_speed = None
        if junction is not None:
            lock = self.effective_lock(v)
            if self.junction_preview:
                preview = self._turn_preview(pose, plan.world[near:], junction, left_traffic, lock)
                if preview:
                    self.visual_mix.update(preview)
                    corner_speed = preview["corner_speed"]
                    cap = min(cap, corner_speed)

            # Integrate v*tan(steer)/wheelbase during a linear return to neutral.
            steer = self.steering * lock
            yaw = (
                (-np.sign(steer) * v * np.log(np.cos(steer)) / (self.wheelbase * self.rate * lock))
                if self.rate > 0.0
                else 0.0
            )
            # A new turn request can arrive while the car is still exiting the last turn.
            link = previous_junction is not None and previous_junction.side * curvature > 0.0
            current = previous_junction if link else junction
            feedback = junction_feedback(
                pose,
                plan.world[near:],
                current,
                self.wheelbase,
                -lat / speed2,
                curvature,
                left_traffic,
                unwind_time=self.lateral_accel / self.lateral_jerk,
                unwind_yaw=yaw,
                tangent_exit=self.tangent_exit,
                corner_clearance=self.corner_clearance,
                min_radius=self.wheelbase / np.tan(self.lock),
            )
            if feedback is not None:
                self.visual_mix.update(feedback)
                if link:
                    self.visual_mix["previous_exit"] = True
                lat = -feedback["lane_k"] * speed2

        if corridor is not None and not changing_lane:
            feedback = corridor.adjust(pose, plan, near, local, self.wheelbase, -lat / speed2)
            if feedback is not None:
                self.visual_mix.update(feedback)
                lat = -feedback["route_k"] * speed2
                bend_speed = feedback.get("bend_speed")
        if self.turn_sweep and junction is not None and not changing_lane:
            fit = self._turn_sweep(
                pose,
                current,
                left_traffic,
                -lat / speed2,
                curvature,
                steer,
                yaw,
                dt,
                sections,
            )
            lat = -fit * speed2

        if abs(curvature) > 1.0e-5:
            self.curve_speed = sqrt(self.lateral_accel / abs(curvature))
            cap = min(cap, self.curve_speed)
        if bend_speed is not None:
            cap = min(cap, bend_speed)
        if cap == bend_speed:
            return lat, cap, "Courbure de la voie"
        if cap == corner_speed:
            return lat, cap, "Approche du virage"
        return lat, cap, None

    def _turn_preview(self, pose, world, junction, left_traffic, lock):
        preview = corner_preview(
            pose,
            world,
            junction,
            left_traffic,
            self.wheelbase,
            lock,
            self.rate,
            self.lateral_accel,
            self.lateral_jerk,
        )
        if self.corner_reach:
            room = turn_reach(
                pose,
                world,
                junction,
                left_traffic,
                self.wheelbase,
                lock,
                self.rate,
                self.lateral_accel,
                self.lateral_jerk,
                self.steering,
                progress=self.corner_reach == "progress",
            )
            if room and (not preview or room["corner_speed"] < preview["corner_speed"]):
                return room
        return preview

    def _turn_sweep(self, pose, junction, left_traffic, k, curvature, steer, yaw, dt, sections):
        """Check entry clearance and unwind the rack on the way out."""
        a, b, side = junction.incoming, junction.outgoing, junction.side
        fit = tangent_entry(
            pose,
            junction,
            self.wheelbase,
            k,
            self.visual_mix.get("support"),
            left_traffic,
            curvature,
        )
        if fit != k:
            k = fit
            self.visual_mix["tangent_k"] = float(k)

        # The inside rear wheel must clear the kerb even on a tight approach.
        if (
            side == (1 if left_traffic else -1)
            and a.two_way
            and a.lanes[0] == b.lanes[0] == 1
            and side * curvature > 0.0
            and side * k > 0.0
            and np.linalg.norm(pose.pos[:2] - b.start) <= a.radius + b.radius + 2.0 * self.wheelbase
        ):
            fit = corner_residual(
                pose, junction, left_traffic, self.wheelbase, BODY_HALF_WIDTH, k, 1.0
            )
            if fit != k:
                k = fit
                self.visual_mix["entry_k"] = float(k)
        fit = finish_steering(
            pose,
            junction,
            left_traffic,
            self.wheelbase,
            k,
            steer,
            yaw,
            self.steering_smoothing_s + dt,
            self.lateral_jerk,
            sections,
        )
        if fit != k:
            self.visual_mix["exit_k"] = float(fit)
        return fit

    def _pure_pursuit(self, plan, index, near, local, v, dt, cap, gap):
        """Track a 10 Hz trajectory from a model without an action output."""
        if v < 0.15 and self.pedal < -0.12:
            self.pedal = -0.12
        # Interpolate by arc length from the current rear axle.
        dist = min(plan.s[-1], plan.s[near] + max(5.0, v * 0.85))
        x, y = (np.interp(dist, plan.s, a) for a in local[:, :2].T)
        if x < -0.25:
            raise Rejected("Cible derrière le véhicule")
        # Limit the response to small lateral errors on short stopping paths.
        curvature = 2 * y / max(12.0, x * x + y * y)
        request = atan(self.wheelbase * curvature) / self.lock
        if abs(request) > 1.45 and v > 2.0:
            raise Rejected("Courbure non réalisable")
        rate = self.rate * dt
        request = self.steering + (request - self.steering) * dt / (0.22 + dt)
        self.steering = float(
            np.clip(request, max(-1.0, self.steering - rate), min(1.0, self.steering + rate))
        )
        # Speed is inferred from model displacement at 10 Hz. Anticipate braking.
        i = min(60, index + 3)
        predicted = float(plan.speed[i : i + 4].mean())
        curve_limit = sqrt(2.6 / max(abs(curvature), 0.0001))
        target = min(predicted, curve_limit, cap, self.speed_limit)
        reason = "Limite de vitesse" if target + 0.05 < predicted else ""
        if gap is not None:
            # Conservative distance to the nearest simulator vehicle on the planned arc.
            safe = sqrt(max(0.0, 6 * (gap - 3.0)))
            if gap < max(2.0, v * 0.4) and v > 0.4:
                return self.stop(dt, "Freinage de proximité (simulateur)", True)
            if safe < target:
                target, reason = safe, "Distance de sécurité (simulateur)"
        if target < 0.16:
            return self.stop(dt, reason or "Arrêt du plan")
        error = target - v
        if abs(error) < 3.0:
            self.integral = float(np.clip(self.integral + dt * error, -1.5, 1.5))
        else:
            self.integral = 0.0
        # Asymmetric longitudinal PI, mutually exclusive actuators and slew limiting.
        u = 0.22 * error + 0.06 * self.integral + 0.04
        if v > target + 0.4:
            u = min(u, -0.08)
        self.pedal = float(
            np.clip(u, max(-0.85, self.pedal - dt * 2.5), min(0.7, self.pedal + dt * 0.9))
        )
        return Command(self.steering, max(0.0, self.pedal), max(0.0, -self.pedal), target, reason)

    def _reset_preference(self):
        self.plan_ahead = None
        self.accel_bias = self.accel_delta = 0.0

    def _preference(self, v, forecast_x, dt):
        """Apply openpilot's Standard acceleration bias once per image."""
        if forecast_x is None or not np.isfinite(forecast_x):
            self._reset_preference()
            return
        ahead = forecast_x / float(T[-1]) - max(v, 1.0)
        if self.plan_ahead is None:
            self.plan_ahead = ahead
        else:
            self.plan_ahead += dt / (0.3 + dt) * (ahead - self.plan_ahead)
        gate = 0.0 if self.curve_offset else min(1.0, max(0.0, (self.plan_ahead + 0.5) / 1.5))
        bias = 0.15 * gate
        self.accel_bias = min(self.accel_bias, bias)
        self.accel_bias += dt / (1.0 + dt) * (bias - self.accel_bias)
        self.accel_delta = self.accel_bias + 0.1 * gate * max(0.0, self.acceleration)

    def _model_acceleration(self, forward, dt, stamp, curve_target, v=0.0, forecast_x=None):
        # Several actuator ticks can share one prediction.
        if stamp is not None:
            if self.model_t == stamp:
                return
            dt = MODEL_DT if self.model_t is None else stamp - self.model_t
            if not 0 < dt <= 0.25:
                self.acceleration = self.curve_offset = 0.0
                self._reset_preference()
                dt = MODEL_DT
        self.model_t = stamp
        self.acceleration += (1.0 - np.exp(-dt / LONG_SMOOTH_SECONDS)) * (
            forward - self.acceleration
        )
        if curve_target is None:
            self.curve_offset = 0.0
        else:
            step = 0.5 * dt  # m/s³, openpilot CurveSpeed.MAX_OFFSET_JERK
            self.curve_offset = float(
                np.clip(curve_target, self.curve_offset - step, self.curve_offset + step)
            )

        if self.standard_accel:
            self._preference(v, forecast_x, dt)

    def braking_pedal(self, v, demand, dt, applied_brake):
        """Estimate uncommanded acceleration from the brake actually applied."""
        if (
            not self.brake_feedback
            or demand >= 0.0
            or applied_brake is None
            or not 0.0 <= applied_brake <= 1.0
            or not 0.0 < dt < np.inf
            or not np.isfinite(v)
        ):
            self.reset_braking()
        else:
            if self.braking_speed is not None:
                residual = (v - self.braking_speed) / dt + self.brake_gain * applied_brake
                if self.brake_observer_s is None:
                    alpha = -np.expm1(-dt / LONG_SMOOTH_SECONDS)
                    self.brake_bias += alpha * (residual - self.brake_bias)
                else:
                    # Exact zero-order hold for two equal low-pass stages.
                    # Retain low noise on short frames as engine drag turns
                    # into automatic creep during the last metres of a stop.
                    ratio = dt / self.brake_observer_s
                    decay = np.exp(-ratio)
                    alpha = -np.expm1(-ratio)
                    self.brake_bias += alpha * (residual - self.brake_bias) + decay * ratio * (
                        self.brake_mid - residual
                    )
                    self.brake_mid += alpha * (residual - self.brake_mid)
            self.braking_speed = v
        return min(0.0, (demand - self.brake_bias) / self.brake_gain)

    def uphill_pedal(self, v, demand, grade, dt, limit):
        """Correct for lost speed uphill without releasing a brake hold."""
        load = GRAVITY * grade
        # At low speed, separate hold mode requires a positive model demand.
        no_drive = (v < 0.3 and demand <= 0.0) if self.separate_hold else v <= 0.5
        if (
            not self.grade_compensation
            or no_drive
            or v >= limit
            or load <= 0.0
            or demand <= -load
            or dt <= 0.0
        ):
            self.uphill_speed = None
            self.uphill_error = 0.0
            return None
        if self.uphill_speed is not None:
            error = self.uphill_demand * dt - (v - self.uphill_speed)
            self.uphill_error = float(np.clip(self.uphill_error + error, -load, load))
        self.uphill_speed = v
        self.uphill_demand = demand
        effort = demand + load + self.uphill_error
        if effort <= 0.0:
            return None
        # Match the ordinary pedal law continuously when the hill flattens.
        proportion = max(demand, 0.0) / (max(demand, 0.0) + load)
        return effort * (proportion / 4.5 + (1.0 - proportion) / ROLLING_GAIN) + 0.035

    def _steering_command(self, request, dt):
        """Smooth the ramp after limiting rack speed.

        For a sustained ramp the lag is bounded by rate*tau, even with
        irregular control intervals.
        """
        slew = self.rate * dt
        start = self._steering_reference if self._steering_reference is not None else self.steering
        self._steering_reference = float(
            np.clip(request, max(-1.0, start - slew), min(1.0, start + slew))
        )
        if not self.steering_smoothing_s:
            return self._steering_reference
        alpha = dt / (dt + self.steering_smoothing_s)
        delta = alpha * (self._steering_reference - self.steering)
        return self.steering + max(-slew, min(slew, delta))

    def _pedal_command(self, pedal, dt, assisted, releasing):
        # Never store throttle across a brake request, driver release or
        # model hold. The brake observer and hard cut still run every tick.
        if pedal <= 0.0:
            self.pedal = min(0.0, self.pedal)
        if self.throttle_smoothing_s and not assisted and pedal > 0.0 and self.pedal >= 0.0:
            if self._assisted:
                self.pedal = min(self.pedal, pedal)
            if not releasing or pedal > self.pedal:
                pedal = self.pedal + dt / (dt + self.throttle_smoothing_s) * (
                    min(0.7, pedal) - self.pedal
                )
        self._assisted = assisted
        return float(
            np.clip(pedal, max(-0.85, self.pedal - dt * 3.0), min(0.7, self.pedal + dt * 1.6))
        )

    def spring_control(
        self,
        v,
        action,
        dt,
        cap,
        gap,
        start=None,
        grade=0.0,
        *,
        stamp=None,
        curve_target=None,
        applied_brake=None,
        forecast_x=None,
        departure_help=False,
        model_speed=None,
        vision=None,
    ):
        # openpilot v1.0 modeld.get_action_from_model. Beam steering is left
        # positive and the network uses right positive.
        lateral, forward = action
        sample_speed = v if model_speed is None or self.cruise is None else max(0.0, model_speed)
        hold_requested = should_stop(sample_speed, forward)
        self._model_acceleration(forward, dt, stamp, curve_target, v, forecast_x)
        # Only departure help bridges a transient spike in the raw prediction.
        # Driver input still has to exceed the model's current request.
        reference = min(forward, self.acceleration) if departure_help else forward
        assisted = start is not None and start > reference
        if v > 0.3:
            # openpilot drive_helpers.clip_curvature, flat-road bounds adapted
            # to the actual simulated interval rather than a fixed 10 ms.
            speed2 = max(v, 1.0) ** 2
            change = self.lateral_jerk * dt / speed2
            # Use this simulated vehicle's steering geometry for its
            # minimum radius. The physical G29 follows separately.
            lock = self.effective_lock(v)
            # The virtual rack uses the full calibrated steering range.
            maximum = np.tan(lock) / self.wheelbase
            if not self.virtual_rack:
                maximum = min(maximum, self.lateral_accel / speed2)
            desired = -lateral / max(v, 2.5) ** 2
            limited = np.clip(desired, self.curvature - change, self.curvature + change)
            self.curvature = float(np.clip(limited, -maximum, maximum))
            request = atan(self.wheelbase * self.curvature) / lock
            if self.lane_feedback and self.steering_response is None:
                request *= 1.0 + min(0.20, 0.00063 * v * v)
            self.steering = self._steering_command(request, dt)
        else:
            self._steering_reference = None
        accel = self.acceleration + self.accel_delta + self.curve_offset
        if self.cruise is not None:
            accel, hold_requested = self.cruise.update(
                stamp, sample_speed, min(self.speed_limit, cap), accel, hold_requested, vision
            )
        if assisted:
            accel = max(self.acceleration, start) + self.curve_offset
        accel = float(np.clip(accel, -4.0, MAX_DRIVE_ACCEL))
        limit = min(cap, self.speed_limit)
        reason = (
            "Courbure prédite par Springbok" if limit == self.curve_speed else "Limite de vitesse"
        )
        if gap is not None:
            if gap < max(2.0, v * 0.4) and v > 0.4:
                return self.stop(dt, "Freinage de proximité (simulateur)", True)
            safe = sqrt(max(0.0, 6 * (gap - 3.0)))
            if safe < limit:
                limit, reason = safe, "Distance de sécurité (simulateur)"
        if limit < 0.1:
            return self.stop(dt, reason)
        if hold_requested and not assisted:
            # A normal model stop keeps the wheel and the acceleration filter
            # alive. Only a supervisory stop should unwind the steering.
            self.reset_longitudinal_feedback()
            hold = max(0.28, -self.pedal)
            # A stationary brake hold is distinct from a request to
            # decelerate at 0.28 * brake_gain. Do not feed the static
            # holding pressure back as the starting state of the PID.
            self.pedal = 0.0 if self.separate_hold else -hold
            return Command(self.steering, 0.0, hold, 0.0, "Arrêt du modèle")
        # Only reduce the model acceleration when a supervisory ceiling binds.
        bounded = min(accel, (limit - v) * SPEED_FEEDBACK)
        if not assisted and self.virtual_rack and self.bend_accel < bounded:
            bounded = self.bend_accel
            reason = "Courbure prédite par Springbok"
        if bounded == accel:
            reason = "Accélérateur G29" if assisted else ""
        uphill = None if self.drive else self.uphill_pedal(v, bounded, grade, dt, limit)
        if not self.drive and self.grade_compensation and v > 0.5 and grade < 0.0:
            # With room below the ceiling, allow coasting when the model
            # requests propulsion. The automatic ETK already has engine drag.
            down = float(np.clip((v - limit + 2.0) * 0.5, 0.0, 1.0))
            bounded += max(-1.3, grade * 6.0 * down)
        if v < 0.15 and self.pedal < -0.12:
            self.pedal = -0.12
        if self.drive:
            # Motor drag and braking are already part of this calibration.
            pedal = self.drive.pedal(
                v, bounded, grade if self.grade_compensation else 0.0, self.brake_gain
            )
        elif uphill is not None:
            self.reset_braking()
            pedal = uphill
        else:
            braking = self.braking_pedal(v, bounded, dt, applied_brake)
            pedal = bounded / 4.5 + 0.035 if bounded > 0 else braking
        if not self.drive and v > limit:
            pedal = min(pedal, (limit - v) * 1.6 / 8.0)
        self.pedal = self._pedal_command(pedal, dt, assisted, bounded <= 0.0 or bounded < accel)
        return Command(
            self.steering,
            max(0.0, self.pedal),
            max(0.0, -self.pedal),
            max(0.0, min(limit, v + bounded)),
            reason,
        )
