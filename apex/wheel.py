"""G29 input and low-force steering supervision, independent of the model/UI."""

from __future__ import annotations

import ctypes
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

if __package__:
    from . import directinput as _driver
    from . import wheel_control as _control
else:  # Running the read-only button check directly.
    import directinput as _driver
    import wheel_control as _control

# The bench scripts and replay tools import these names from apex.wheel.
ArmDeclined = _driver.ArmDeclined
DirectInput = _driver.DirectInput
_Sample = _driver._Sample
_Capabilities = _driver._Capabilities

DRIVE_TRAVEL = _control.DRIVE_TRAVEL
TRACKING_ERROR = _control.TRACKING_ERROR
SERVO_LEAD = _control.SERVO_LEAD
FOLLOW_TRAVEL = _control.FOLLOW_TRAVEL
EFFECT_TTL = _control.EFFECT_TTL
STILL_TOLERANCE = _control.STILL_TOLERANCE

converging = _control.converging
unwind_ahead = _control.unwind_ahead
ramp_damping = _control.ramp_damping
rest_tolerance = _control.rest_tolerance
position_level = _control.position_level
pulse_spacing = _control.pulse_spacing
smooth_rest = _control.smooth_rest
smooth_level = _control.smooth_level


@dataclass(frozen=True)
class WheelState:
    connected: bool = False
    steering_deg: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    buttons: int = 0
    armed: bool = False
    fault: str = ""
    target_deg: float = 0.0
    interlock: str = ""
    suspended: bool = False
    manual_steer: bool = False
    arm_progress: float = 0.0
    tracking_seen: bool = False
    tracking_notice: str = ""
    effect_state: tuple = ()
    spring_deg: float = 0.0
    pulse_percent: float = 0.0
    velocity_deg_s: float = 0.0
    demand_deg_s: float = 0.0
    pulse_count: int = 0
    last_pulse: float = 0.0
    autocenter: int = -1
    synchronizing: bool = False
    raw_velocity_deg_s: float = 0.0
    catching_up: bool = False
    trip_raw_deg_s: float | None = None
    trip_filtered_deg_s: float | None = None
    peak_raw_deg_s: float = 0.0
    skipped_speed_samples: int = 0
    sample_time: float | None = None
    travel_limited: bool = False
    poll_count: int = 0
    poll_gaps: int = 0
    poll_max_ms: float = 0.0
    effort_gaps: int = 0


def button_ids(cfg):
    """DirectInput and BeamNG name the 25 G29 buttons from zero."""
    ids = (cfg.get("engage_button", 11), cfg.get("cancel_button", 10), cfg.get("arm_button", 7))
    if not all(type(i) is int and 0 <= i < 25 for i in ids) or len(set(ids)) != 3:
        raise ValueError("Les trois boutons G29 doivent être distincts et compris entre 0 et 24")
    return ids


class NoDevice:
    """Reject device access in sessions without a wheel."""

    def open(self):
        raise RuntimeError("Le mode sans volant ne peut pas ouvrir de périphérique")

    def close(self):
        pass


class Observer:
    """Stop a virtual session if the driver touches the physical controls."""

    def __init__(self):
        self.device = DirectInput()
        self.initialized = False

    def open(self):
        return self.device.open()

    def read(self):
        raw = self.device.read()
        empty = (
            abs(raw.steering) < 0.00002
            and abs(raw.brake - 0.5) < 0.00001
            and abs(raw.throttle - 0.5) < 0.00001
        )
        if not self.initialized and empty and raw.buttons == 0:
            return _Sample()
        self.initialized = True
        if raw.buttons or abs(raw.steering) * 450 > 8 or raw.brake > 0.01 or raw.throttle > 0.01:
            raise OSError(
                f"Activité G29 · {raw.steering * 450:.1f}° · frein {raw.brake:.1%} · gaz {raw.throttle:.1%} · boutons {raw.buttons}"
            )
        return raw

    def close(self):
        self.device.close()


class Wheel:
    """Only call heartbeat during active, fresh, model-controlled driving.

    Positive angles turn left. Button indices are zero-based DirectInput IDs.
    Coupled driving requires a fresh physical press and release of L3.
    """

    # Only the legacy mode requires near-centre engagement.
    start_limit = 8.0
    bench_velocity = False

    def __init__(
        self,
        cfg,
        on_takeover=lambda reason: None,
        on_engage=lambda: None,
        *,
        backend=None,
        emergency=None,
        clock=time.perf_counter,
    ):
        self._clock = clock if backend is not None else time.perf_counter
        self._position = cfg.get("position_pulses") is True
        self._smooth = cfg.get("smooth_force") is True
        self._servo = cfg.get("velocity_servo") is True
        self._high_drive = cfg.get("high_rate_drive") is True
        if self._high_drive and (
            not self._servo or self.bench_velocity or cfg.get("independent_follow") is not True
        ):
            raise ValueError("Le suivi rapide exige le contrôle en vitesse indépendant")
        self._high_rate = self.bench_velocity or self._high_drive
        if self.bench_velocity and (not self._servo or cfg.get("sync_on_arm")):
            raise ValueError("Le banc de vitesse est réservé aux mesures à l’arrêt")
        if self._servo and not (self._smooth and cfg.get("driver_override") is True):
            raise ValueError("Le suivi en vitesse exige le suivi lissé et la reprise manuelle")
        if self._smooth and (not self._position or cfg.get("constant_pulses")):
            raise ValueError("Le suivi lissé exige le mode position seul")
        effect = (
            8
            if self._high_drive
            else 7
            if self.bench_velocity
            else 6
            if self._servo
            else 5
            if self._smooth
            else 4
            if self._position
            else cfg.get("constant_pulses") is True
        )
        self._device = (
            backend
            if backend is not None
            else DirectInput(
                float(cfg.get("force_limit", 0.04)),
                constant=effect,
                coupled=cfg.get("coupled_l3") is True,
                freewheel=cfg.get("allow_ffb") is True or cfg.get("freewheel") is True,
            )
        )
        self._enabled = cfg.get("enabled", True) and (backend is not None or os.name == "nt")
        self._allow = cfg.get("allow_ffb", False) is True
        self._required = cfg.get("required", False) or self._allow
        self._override = cfg.get("driver_override", False) is True
        self._soft_start = (
            self._position and self._override and self._allow and cfg.get("sync_on_arm") is True
        )
        self._independent = cfg.get("independent_follow") is True
        self._coupled = cfg.get("coupled_l3") is True
        if self._coupled and (not self._soft_start or cfg.get("optional_motor")):
            raise ValueError("L3 requiert le suivi et la synchronisation du G29")
        self._l3_down = False
        self._arm_until = None
        if self._independent and not (self._smooth and self._soft_start):
            raise ValueError("Le rattrapage exige le suivi lissé et une synchronisation initiale")
        self._catch_since = self._last_car = None
        self._profile_rate = 0.0
        self._car_velocity = self._car_trend = 0.0
        self._trip_raw = self._trip_filtered = None
        self._release_speed = self._release_demand = 0.0
        self._touch = None
        self._peak_raw = self._speed_skips = 0
        self._speed_hold = 0
        self._syncing = False
        self._released_at = None
        self._sync_deadline = None
        self._accel = cfg.get("accelerator_override", True) and not self._override
        self._half = float(cfg.get("rotation_deg", 900)) / 2
        self._rate = float(cfg.get("velocity_deg_s", 40))
        self._force = float(cfg.get("force_limit", 0.04))
        self._timeout = float(cfg.get("timeout_ms", 140)) / 1000
        max_rate = (
            240
            if self._high_rate
            else 160
            if self._servo
            else 70
            if self._smooth or not self._position
            else 50
        )
        if self._position and (self._half != 450 or self._rate > max_rate or self._force != 0.04):
            raise ValueError("Mode position limité au profil G29 900°")
        if not (
            90 <= self._half <= 450
            and 5 <= self._rate <= max_rate
            and 0.001 <= self._force <= 0.06
            and 0.03 <= self._timeout <= 0.2
        ):
            raise ValueError("Limites de sécurité du G29 hors plage")
        self._engage, self._cancel, self._arm = (1 << i for i in button_ids(cfg))
        if self._coupled and self._engage != 1 << 11:
            raise ValueError("Le couplage DirectInput exige L3 (bouton 11)")
        self._on_takeover = on_takeover
        self._on_engage = on_engage
        if emergency is None and os.name == "nt":

            def emergency():
                return bool(ctypes.windll.user32.GetAsyncKeyState(0x7B) & 0x8000)

        self._emergency = emergency or (lambda: False)
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._cut = threading.Event()
        self._suspended = threading.Event()
        self._quiet = threading.Event()
        self._request = None
        self._state = WheelState()
        self._connected = self._armed = False
        self._acquiring = None
        self._fault = ""
        self._prev_time = self._hold = self._prev_buttons = None
        self._poll_count = self._poll_gaps = self._effort_gaps = 0
        self._poll_max_ms = 0.0
        self._lag_since = None
        self._manual_steer = False
        self._settled_since = None
        self._rest_angle = 0.0
        self._last_reason = None
        self._target = self._output = self._angle = self._speed = 0.0
        self._arm_angle = 0.0
        self._tracking_seen = False
        self._tracking_notice = ""
        self._feedback = ()
        self._autocenter = -1
        self._feedback_t = None
        self._pulse_t = None
        self._coast_sample = None
        self._runout = deque(maxlen=64)
        self._level = 0
        self._demand = self._last_pulse = 0.0
        self._pulse_count = 0
        self._effort_start = None
        self._effort_angle = 0.0
        self._effort_loss = self._rebuild = 0.0
        self._pulse_interval = 0.012 if cfg.get("constant_pulses") is True else 0.0
        self._max_motion = 0.0
        self._motion_origin, self._motion_t = 0.0, None
        self._optional_motor = self._override and cfg.get("optional_motor", False)
        self._thread = threading.Thread(target=self._run, daemon=True, name="g29")
        self._stalled = threading.Event()
        self._last_poll = None
        self._watcher = None
        # The cockpit records ~50 Hz. Keep the much faster native samples
        # only around a cut, and never serialize or touch a file here.
        self._recent = deque(maxlen=96)
        self._cut_traces = deque(maxlen=4)

    def pop_cut_trace(self):
        try:
            reason, samples = self._cut_traces.popleft()
        except IndexError:
            return None
        return dict(
            reason=reason,
            fields=(
                "wall",
                "dt",
                "rim",
                "target",
                "game",
                "raw",
                "filtered",
                "demand",
                "ramp",
                "writes",
                "last_percent",
                "age",
                "release_speed",
                "coasting",
                "passive",
                "gesture_hold",
                "brake",
                "buttons",
                "heartbeat_age",
            ),
            samples=tuple(samples),
        )

    def __enter__(self):
        self._thread.start()
        if not self._ready.wait(3.0):
            self._stop.set()
            raise TimeoutError("Initialisation G29 bloquée")
        if self._connected:
            self._watcher = threading.Thread(
                target=self._watch_inputs, daemon=True, name="g29-watch"
            )
            self._watcher.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.disarm()
        if self._watcher:
            self._watcher.join(0.1)
        self._thread.join(0.5)

    @property
    def closed(self):
        """The old DirectInput owner must exit before another can open."""
        return not self._thread.is_alive() and not (self._watcher and self._watcher.is_alive())

    def snapshot(self):
        if self._stalled.is_set():
            return replace(
                self._state,
                fault="Lecture G29 bloquée",
                interlock="Lecture G29 bloquée",
                manual_steer=False,
            )
        return self._state

    def _watch_inputs(self):
        # A stuck DirectInput call can also prevent the owner from polling F12.
        # Never touch the device from here. Latch until this session is closed.
        while not self._stop.wait(0.01):
            stamp = self._last_poll
            if not self._connected:
                return
            if stamp is not None and time.perf_counter() - stamp > 0.140:
                self._stalled.set()
                self.disarm()
                self._on_takeover("Lecture G29 bloquée")
                return

    def heartbeat(
        self, steering_deg, *, waiting=False, coast=False, requested=0.0, command_deg=None
    ):
        """While steering manually keep sending the independent autonomous target."""
        if not math.isfinite(steering_deg) or (
            command_deg is not None and not math.isfinite(command_deg)
        ):
            self.disarm()
            raise ValueError("Angle G29 invalide")
        if not self._suspended.is_set() and not self._stalled.is_set():
            # Only saturate the local handwheel reference. The simulated
            # steering, takeover and replay retain the full measured angle.
            travel = FOLLOW_TRAVEL if self._coupled else self._half
            goal = max(-travel, min(travel, steering_deg))
            now, previous = self._clock(), self._request
            preview = None
            if self._high_drive and command_deg is not None and not waiting and not coast:
                rate = 0.0
                if (
                    previous
                    and len(previous) > 6
                    and previous[6] is not None
                    and 0.0 < now - previous[0] <= 0.055
                ):
                    rate = (command_deg - previous[6][0]) / (now - previous[0])
                preview = command_deg, max(-self._rate, min(self._rate, rate))
            self._request = now, goal, waiting, coast, requested, goal != steering_deg, preview

    def disarm(self):
        self._arm_until = None
        self._l3_down = False
        self._request = None
        # A heartbeat from a new plan must not erase a stop requested between polls.
        self._cut.set()

    def suspend(self):
        """Explicit simulation pause. Keep polling takeover inputs without force."""
        if self._suspended.is_set():
            return
        self._quiet.clear()
        self._suspended.set()
        self.disarm()
        # Only the polling thread may touch DirectInput. A blocked driver must
        # never be treated as confirmation that its effect has stopped.
        if (
            self._enabled
            and self._allow
            and self._thread.is_alive()
            and threading.current_thread() is not self._thread
            and not self._quiet.wait(0.035)
        ):
            self._on_takeover("Désarmement du G29 non confirmé")

    def resume(self):
        """Allow new commands, still requiring a new physical request."""
        if self._suspended.is_set():
            self.disarm()
            self._suspended.clear()

    def _apply_cut(self):
        if self._cut.is_set():
            self._cut.clear()
            self._reset_steering()
            self._stop_effect()
            if self._suspended.is_set():
                self._state = replace(self._state, armed=False, suspended=True, manual_steer=False)
                self._quiet.set()

    def _stop_effect(self):
        self._touch = None
        self._hold = self._lag_since = None
        self._catch_since = self._last_car = None
        self._profile_rate = 0.0
        self._car_velocity = self._car_trend = 0.0
        self._syncing = False
        self._released_at = self._sync_deadline = None
        self._effort_start = None
        self._tracking_seen = False
        if self._armed or self._acquiring is not None:
            self._armed = False
            self._acquiring = None
            self._device.disarm()

    def _reset_steering(self):
        self._manual_steer = False
        self._settled_since = None
        self._rest_angle = self._angle if self._soft_start else 0.0

    def _unavailable_effort(self, now):
        """Time lost to an expired effect and the ramp back to its prior level."""
        if not self._high_drive or self._pulse_t is None:
            return 0.0
        elapsed = max(0.0, now - self._pulse_t)
        on = min(EFFECT_TTL, elapsed)
        loss = elapsed - on
        if self._rebuild:
            loss += on * max(0.0, 1.0 - abs(self._last_pulse) / self._rebuild)
        return loss

    def _effort_stalled(self, now):
        if self._effort_start is None:
            return False
        elapsed = now - self._effort_start
        if elapsed < 0.16:
            return False
        # The independent 250 ms no-motion window also bounds fragmented
        # attacks. Neither a stream of short pulses nor delays can extend it.
        return (
            elapsed >= 0.25 or elapsed - self._effort_loss - self._unavailable_effort(now) >= 0.16
        )

    def _runout_trend(self, now, angle, speed):
        """Check for deceleration across two consecutive unpowered intervals."""
        samples = self._runout
        if samples and (samples[-1][0] != self._pulse_t or not 0.0 < now - samples[-1][1] <= 0.035):
            samples.clear()
        if (
            self._release_speed * self._last_pulse <= 0.0
            or self._speed * self._last_pulse <= 0.0
            or abs(self._speed) <= 5.0
            or speed * self._last_pulse < 0.0
        ):
            samples.clear()
            return False
        samples.append((self._pulse_t, now, angle, abs(self._speed), abs(speed)))
        if now - samples[0][1] < 0.050:
            return False
        mid = None
        prior_peak = 0.0
        for _, t, p, v, raw in reversed(samples):
            if now - t < 0.025:
                continue
            # Very near the reference, compare an individual USB delta
            # with earlier USB deltas as well as the two window means.
            # Outside that band require the stricter rate test.
            if abs(angle - self._target) <= 3.0:
                prior_peak = max(prior_peak, raw)
            if mid is None:
                mid = t, p, v
            elif now - t >= 0.050:
                tm, pm, vm = mid
                if tm - t < 0.0125 or now - tm > 0.035:
                    return False
                before = abs(pm - p) / (tm - t)
                after = abs(angle - pm) / (now - tm)
                return (
                    after < before
                    and abs(self._speed) < vm
                    and abs(speed) <= max(before, vm, prior_peak)
                    and abs(self._speed) <= abs(self._release_speed)
                )
        return False

    def _coasting(self, now, angle, speed):
        """Short unpowered runout in the direction of the last motor effort."""
        prior, self._coast_sample = self._coast_sample, None
        if not (
            self._high_drive
            and self._armed
            and self._pulse_t is not None
            and EFFECT_TTL <= now - self._pulse_t
        ):
            self._runout.clear()
            return False
        decaying = self._runout_trend(now, angle, speed)
        offset = angle - self._target
        # Allow extra travel after a reversal only while the rim slows
        # within the same coast distance used by smooth_level.
        extra = abs(offset) > 4.5
        tail = now - self._pulse_t >= 0.16 or extra
        if extra and (
            self._release_speed * self._speed <= 0
            or abs(offset) > min(TRACKING_ERROR, 0.055 * abs(self._release_speed))
        ):
            return False
        continuous = prior and prior[0] == self._pulse_t and 0.0 < now - prior[1] <= 0.035
        if (
            tail
            and not decaying
            and (not continuous or abs(self._speed) >= prior[2] or abs(speed) > prior[2])
        ):
            return False
        # A slowing rim can be just short of the target or just past it.
        slowing = decaying or abs(speed) <= abs(self._speed)
        if self._release_speed * self._speed > 0:
            # Compare the trend since the last powered sample as well as a
            # single USB interval. Quantization can briefly invert the latter.
            slowing |= max(abs(speed), abs(self._speed)) <= abs(self._release_speed)
        coast = (
            self._speed * self._last_pulse > 0
            and abs(self._speed) > 5.0
            and speed * self._last_pulse >= 0
            and slowing
        )
        if coast:
            # USB reports arrive in bursts. Compare against the recent trend
            # rather than interpreting one larger encoder delta as a new push.
            trend = abs(self._speed)
            if continuous:
                trend = prior[2] + min(1.0, (now - prior[1]) / 0.025) * (trend - prior[2])
            self._coast_sample = self._pulse_t, now, trend
        return coast

    def _passive_follow(self, now, angle, speed, goal):
        """Allow 55 ms of free travel and 25 ms of speed filtering after expiry.

        The last driven speed bounds this window. Peak monitors stay active
        and the motor stays off.
        """
        if not (
            self._high_drive
            and self._armed
            and not self._syncing
            and self._pulse_t is not None
            and EFFECT_TTL <= now - self._pulse_t <= EFFECT_TTL + 0.055 + 0.025
            and self._release_speed * self._last_pulse > 0.0
            and self._release_demand * self._last_pulse > 0.0
            and self._speed * self._last_pulse > 0.0
            and speed * self._last_pulse >= 0.0
        ):
            return False
        # Both speed and motion had to be established *before* power ended.
        driven = min(abs(self._release_demand), abs(self._release_speed))
        if driven <= 55.0 or abs(self._speed) > min(self._rate + 30.0, driven + 50.0):
            return False
        gap = self._target - angle
        return abs(gap) <= TRACKING_ERROR and (
            (gap * self._speed >= 0 and (goal - angle) * self._speed >= 0)
            or abs(gap) <= min(3.0, 0.055 * driven)
        )

    def _turn_intent(self, now, angle, movement, speed, dt, target):
        """Pause torque on a touch and yield control on a sustained turn."""
        suspect = self._driver_motion(angle, movement, speed, dt, target)
        if not (self._coupled and self._high_drive and self._armed and not self._syncing):
            self._touch = None
            return suspect
        offset = angle - self._target
        if self._touch is not None:
            start, sign, last = self._touch
            if now - last > 0.025 or sign * offset <= 0.0 or sign * movement < -0.005:
                self._touch = None
            elif sign * movement > 0.005:
                self._touch = start, sign, now
        if not suspect:
            return False
        if self._touch is None:
            self._touch = angle - movement, math.copysign(1.0, movement), now
        start, sign, _ = self._touch
        # Never delay a measured countersteer under a live effect, including
        # the first sample if the filtered speed still points the other way.
        powered_opposition = (
            self._pulse_t is not None
            and now - self._pulse_t < EFFECT_TTL
            and self._last_pulse * movement < 0.0
        )
        recent_effort = self._pulse_t is not None and now - self._pulse_t < 0.25
        return (
            powered_opposition
            or abs(movement) > 3.0
            or (recent_effort and abs(offset) > 4.5)
            or (abs(offset) > 3.0 and (angle - start) * sign >= 1.0)
        )

    def _at_rest(self, gap):
        """Keep the motor idle while the projected gap fits within the lead."""
        if not (
            self._high_drive and self._coupled and not self._syncing and abs(self._speed) < 5.0
        ):
            return False
        direction = math.copysign(1.0, gap)
        opening = max(0.0, direction * self._car_trend, direction * self._demand)
        return abs(gap) + 0.055 * opening <= SERVO_LEAD

    def _driver_motion(self, angle, movement, speed, dt, target):
        # A jump in the simulation or a blocked wheel is not a driver input.
        # Reject implausible discontinuities and motion towards the spring.
        if not (0 < dt <= 0.035 and 0.005 < abs(movement) <= min(16.0, 1.0 + 1400.0 * dt)):
            return False
        offset = angle - (self._target if self._armed else self._rest_angle)
        if movement * offset <= 0:
            return False
        # Countersteering can precede a change in the filtered speed's sign.
        if (
            self._high_drive
            and self._armed
            and abs(movement) > 3.0
            and abs(offset) > 3.0
            and abs(speed) > self._rate + 30.0
            and speed * self._demand < 0
            and speed * self._last_pulse < 0
        ):
            return True
        if self._speed * offset <= 0:
            return False
        if not self._armed:
            return abs(offset) > 4 and abs(self._speed) > 3
        if not self._syncing and (abs(target - self._target) > 16 or abs(target - angle) > 16):
            return False
        return (abs(offset) > 3 and abs(self._speed) > 5) or (
            abs(offset) > 0.5 and abs(speed) > 145
        )

    def _settle_steering(self, angle, target, now):
        # After matching the model in a curve the unpowered rim can remain
        # off-centre. Require fresh movement from that position to override again.
        centred = abs(angle) <= 3
        if abs(self._speed) >= 5 or not (centred or abs(angle - target) <= 3):
            self._settled_since = None
        elif self._settled_since is None:
            self._settled_since = now
        elif now - self._settled_since >= 0.25:
            self._reset_steering()
            self._rest_angle = 0.0 if centred else angle

    def _can_start(self, angle, target):
        if self._soft_start:
            return abs(angle) <= DRIVE_TRAVEL and abs(target) <= DRIVE_TRAVEL
        return abs(angle) <= self.start_limit and abs(target - angle) < 8

    def _sync_reference(self, now, dt, angle, target, buttons):
        """Bound a one-time catch-up separately from normal tracking.

        The vehicle never takes this angle as an input. The actuator tracks
        the local ramp with the same encoder, stall and timeout protections.
        """
        if abs(target) > DRIVE_TRAVEL or abs(angle) > DRIVE_TRAVEL:
            return self._target, "G29 proche de la butée · suivi interrompu"
        if now >= self._sync_deadline:
            return self._target, "Délai de synchronisation G29 dépassé"
        if self._released_at is None:
            if not self._coupled and buttons == self._arm:
                return self._target, None
            self._released_at = now
        if buttons:
            return self._target, "Synchronisation interrompue au volant"
        elapsed = now - self._released_at
        if elapsed < 0.4:
            return self._target, None
        if abs(target - angle) <= 3 and abs(target - self._target) <= 3:
            self._syncing = False
            return target, None
        pace = min(26.0, 10.0 + 24.0 * (elapsed - 0.4), self._rate)
        pace *= min(1.0, max(0.0, (5.0 - abs(self._target - angle)) / 2.0))
        step = pace * min(dt, 0.015)
        return self._target + max(-step, min(step, target - self._target)), None

    def _follow_reference(self, now, dt, angle, request):
        """Track the latest measured car angle. Never queue unfinished turns."""
        stamp, goal = request[:2]
        if max(abs(goal), abs(angle)) > DRIVE_TRAVEL:
            return self._target, "G29 proche de la butée · suivi interrompu"
        if self._last_car:
            previous, old = self._last_car
            if stamp < previous or abs(goal - old) > 10.0 + 300.0 * (stamp - previous):
                return self._target, "Saut de position du volant en jeu"
            if stamp > previous:
                self._car_velocity = (goal - old) / (stamp - previous)
                # Account for the slower car sample rate once per new
                # heartbeat, never once per USB report.
                fraction = min(1.0, (stamp - previous) / 0.055)
                self._car_trend += fraction * (self._car_velocity - self._car_trend)
        self._last_car = stamp, goal
        if abs(goal - angle) <= 8:
            self._catch_since = None
        elif self._catch_since is None:
            self._catch_since = now
        elif now - self._catch_since > 8.0:
            return self._target, "Délai de rattrapage du G29 dépassé"
        # Bound local lead separately from the real car angle.
        room = (SERVO_LEAD if self._servo else 5.8) - abs(self._target - angle)
        pace = self._rate
        if self._servo:
            # Accelerate and coast using the same profile as the bench.
            # Recompute stopping distance from the latest car position.
            delta = goal - self._target
            # Use terminal velocity to follow motion between car samples.
            # The last measured angle still bounds the target.
            trend = self._car_trend if self._high_drive and now - stamp < 0.045 else 0.0
            sign = math.copysign(1.0, delta or trend)
            terminal = max(0.0, sign * trend) if sign * self._car_velocity > 0 else 0.0
            pace = min(
                pace,
                max(0.0, sign * self._profile_rate) + 410.0 * min(dt, 0.015),
                math.sqrt(terminal**2 + 820.0 * abs(delta)),
            )
            self._profile_rate = sign * pace
        pace *= max(0.0, min(1.0, room / 1.5))
        if (goal - self._target) * (self._target - angle) < 0:
            pace = self._rate
        # During a reversal, let the rim coast to rest before taking the
        # reference through it. Keep the old reference fixed while coasting
        # so a push by the driver still accumulates a measurable offset.
        if self._speed * (goal - angle) < 0 and abs(self._speed) > 5.0:
            if self._speed * (self._target - angle) <= 0:
                return self._target, None
            goal = angle
        step = pace * min(dt, 0.015)
        if self._servo and (goal - self._target) * (self._target - angle) >= 0:
            step = min(step, max(0.0, room))
        return self._target + max(-step, min(step, goal - self._target)), None

    def _confirm_arm(self, now, angle):
        """Discard the last session's measurements before tracking a fresh target."""
        self._acquiring = None
        self._armed = True
        self._recent.clear()
        self._trip_raw = self._trip_filtered = None
        self._peak_raw = self._speed_skips = self._speed_hold = 0
        self._arm_angle = angle
        self._tracking_notice, self._feedback, self._max_motion = "", (), 0.0
        self._pulse_t = None
        self._release_speed = self._release_demand = 0.0
        self._touch = self._coast_sample = None
        self._demand = self._last_pulse = 0.0
        self._pulse_count = 0
        self._target = self._output = angle
        self._syncing = self._soft_start
        self._sync_deadline = now + 30.0

    def _monitor_speed(self, now, angle, speed, request, coasting):
        """Hold off writes after a fast USB report and flag repeated peaks."""
        passive = False
        self._peak_raw = max(self._peak_raw, abs(speed))
        # A USB report can span several polls. Require two clean polls
        # after a peak before the next write.
        following = abs(self._demand) if self._servo and speed * self._demand > 0 else 0.0
        raw_peak = abs(speed) > max(
            145.0, min(440.0 if self._high_rate else 300.0, 80.0 + 1.55 * following)
        )
        filtered_limit = 105.0
        if self._servo:
            filtered_limit = max(105.0, min(self._rate + 30.0, 50.0 + abs(self._demand)))
        ramp = request[4] if self.bench_velocity else self._profile_rate
        if self._high_rate and self._speed * ramp > 0:
            # Monitor against the actual signed ramp while local
            # position lead is limited.
            filtered_limit = max(filtered_limit, min(self._rate + 30.0, abs(ramp) + 25.0))
        if abs(self._speed) > filtered_limit and not coasting:
            passive = self._passive_follow(now, angle, speed, request[1])
        repeated = raw_peak and self._speed_hold > 0
        if raw_peak:
            self._speed_skips += 1
            self._speed_hold = 2
        elif self._speed_hold:
            self._speed_hold -= 1
        return filtered_limit, raw_peak, repeated, passive

    def _smooth_position_level(self, now, angle, speed, request, error):
        """Apply feedback and coast checks before renewing a smooth effect."""
        previous = (
            round(100 * self._last_pulse)
            if self._pulse_t is not None and now - self._pulse_t < EFFECT_TTL
            else 0
        )
        level = smooth_level(
            error,
            self._speed,
            self._demand,
            previous,
            rate=self._rate,
            angle=angle,
            bench_velocity=self._high_rate,
            requested=request[4] if self.bench_velocity else self._profile_rate,
        )
        if self._high_rate and (speed if level > 0 else -speed) <= 30.0:
            level = max(-2400, min(2400, level))
        elif self._high_drive and level:
            level = ramp_damping(level, speed, self._speed, self._profile_rate)
        if self._independent:
            if self._high_drive and (
                converging(request[1], angle, self._car_velocity, self._speed)
                or (
                    len(request) > 6
                    and now - request[0] <= 0.055
                    and not self._syncing
                    and unwind_ahead(request[6], request[1], angle, self._speed)
                )
            ):
                level = 0
            # Avoid loading stationary gears for small corrections.
            settled = 4.5 if self._servo and not self._syncing else 3.0
            # Account for ongoing motion only when renewing an effect.
            motion = 0.0
            if (
                self._high_drive
                and not self._syncing
                and previous * level > 0
                and self._speed * level > 0
                and self._car_velocity * level > 0
                and self._car_trend * level > 0
            ):
                motion = max(0.0, 0.045 - (now - request[0])) * min(
                    abs(self._car_trend), abs(self._car_velocity), abs(self._speed)
                )
            if (
                level * (request[1] - angle) <= 0
                or self._at_rest(request[1] - angle)
                or (abs(self._speed) > 5 and self._speed * (request[1] - angle) < 0)
                or (
                    abs(error) <= settled
                    and (abs(self._speed) < 5 or abs(request[1] - angle) + motion <= settled)
                )
            ):
                level = 0
        return level

    def _record_position_pulse(self, now, angle, level):
        """Update stall accounting only after the device accepts a pulse."""
        if (
            self._effort_start is None
            or abs(angle - self._effort_angle) >= 0.20
            or self._last_pulse * level <= 0
            or now - self._pulse_t >= 0.05
        ):
            self._effort_start, self._effort_angle = now, angle
            self._effort_loss = self._rebuild = 0.0
        elif self._high_drive:
            self._effort_loss += self._unavailable_effort(now)
            if now - self._pulse_t >= EFFECT_TTL:
                self._rebuild = max(self._rebuild, abs(self._last_pulse))
            if abs(level) >= 100.0 * self._rebuild:
                self._rebuild = 0.0
        self._level = level
        self._pulse_t = now
        self._release_speed = self._speed
        self._release_demand = self._demand
        self._last_pulse = level / 100.0
        self._pulse_count += 1

    def _poll(self, now=None):
        self._apply_cut()
        if self._connected:
            raw = self._device.read()
            if self._stalled.is_set():
                raise OSError("Lecture G29 bloquée")
            if not (-1 <= raw.steering <= 1 and 0 <= raw.throttle <= 1 and 0 <= raw.brake <= 1):
                raise OSError("Lecture G29 hors plage")
            angle, throttle, brake, buttons = (
                raw.steering * self._half,
                raw.throttle,
                raw.brake,
                raw.buttons,
            )
            if self._position and self._allow and hasattr(self._device, "feedback"):
                check_time = self._clock() if now is None else now
                if (
                    self._acquiring is not None
                    or self._feedback_t is None
                    or check_time - self._feedback_t >= 0.25
                ):
                    self._autocenter = self._device.feedback()[3]
                    self._feedback_t = check_time
                    if self._autocenter != 0:
                        raise OSError("Rappel automatique du G29 non désactivé · moteur coupé")
        else:
            angle = throttle = brake = 0.0
            buttons = 0
        # Read the clock *after* DirectInput, including the duration of a blocked poll.
        if now is None:
            now = self._clock()
        emergency = self._emergency()
        self._apply_cut()
        edge = 0 if self._prev_buttons is None else buttons & ~self._prev_buttons
        self._prev_buttons = buttons
        dt = 0.0 if self._prev_time is None else now - self._prev_time
        # Count late reads against the finite effect duration, independently
        # of the slower cockpit samples. Never infer motion from these counts.
        if self._prev_time is not None and dt > 0.0:
            self._poll_count += 1
            self._poll_max_ms = max(self._poll_max_ms, dt * 1000.0)
            if dt >= EFFECT_TTL:
                self._poll_gaps += 1
                if self._armed and self._pulse_t is not None and self._pulse_t == self._prev_time:
                    self._effort_gaps += 1
        movement = angle - self._angle
        speed = movement / dt if dt > 0.0001 else 0
        self._speed += min(1.0, dt / 0.025) * (speed - self._speed)
        self._prev_time, self._angle = now, angle
        if self._motion_t is None or abs(angle - self._motion_origin) >= 0.25:
            self._motion_origin, self._motion_t = angle, now
        request = None if self._suspended.is_set() else self._request
        self._level = 0
        fresh = request is not None and now - request[0] <= self._timeout
        # While holding the car on the brake before synchronization, setting
        # down the unpowered rim at a different angle is not a steering input.
        if (
            fresh
            and self._soft_start
            and len(request) > 2
            and request[2]
            and not self._armed
            and self._acquiring is None
            and not self._manual_steer
        ):
            self._rest_angle = angle
            if abs(self._speed) >= 5 or abs(movement) > 0.25:
                self._hold = None
                edge &= ~self._arm
        manual = self._manual_steer
        coasting = self._coasting(now, angle, speed)
        if coasting:
            self._touch = None
        passive = False
        # The physical edge and its release must be observed in this thread.
        # Neither an HTTP command nor a held button at connection can arm it.
        released = self._coupled and self._l3_down and not buttons
        if self._coupled:
            self._l3_down = (
                buttons == self._engage
                and not self._armed
                and self._acquiring is None
                and (self._l3_down or bool(edge & self._engage))
            )
        reason = None
        if emergency:
            reason = "Arrêt d’urgence F12"
        elif buttons & self._cancel:
            reason = "Bouton de reprise G29"
        elif abs(brake - 0.5) < 0.00001 and abs(throttle - 0.5) < 0.00001:
            # DirectInput returns both axes centred until the first physical report.
            reason = "G29 à initialiser, bougez le volant puis relâchez les pédales"
        elif brake > 0.06:
            reason = "Frein G29"
        elif (
            self._soft_start
            and edge & self._engage
            and (
                self._armed
                or self._coupled
                and (self._acquiring is not None or self._arm_until is not None)
            )
        ):
            reason = "Désengagement L3"
        elif (
            self._coupled
            and self._arm_until is not None
            and (
                now > self._arm_until
                or buttons
                or abs(self._speed) >= 5
                or throttle > 0.2
                or fresh
                and not self._can_start(angle, request[1])
            )
        ):
            reason = "Armement G29 annulé · immobilise le volant et relâche les pédales"
        elif self._accel and throttle > 0.2:
            reason = "Accélérateur G29"
        elif manual:
            if not fresh or dt > 0.035:
                reason = "Délai de commande G29 dépassé"
            elif abs(movement) > max(16.0, 1.0 + 1400.0 * dt):
                reason = "Saut de position G29"
            else:
                self._settle_steering(angle, request[1], now)
        elif (
            self._override
            and fresh
            and self._connected
            and self._acquiring is None
            and not coasting
            and not (
                self._lag_since is not None
                and abs(angle - request[1]) > 8
                and now - self._lag_since >= 0.035
            )
            and self._turn_intent(
                now, angle, movement, speed, dt, self._target if self._independent else request[1]
            )
        ):
            if self._coupled:
                reason = "Reprise au volant"
            else:
                self._manual_steer = True
                self._stop_effect()
        elif self._acquiring is not None:
            # Exclusive acquisition creates an inactive effect. No motor command
            # until we have a new target and two timely post-acquisition reads.
            since, first = self._acquiring
            if not fresh or now - since > self._timeout:
                reason = "Délai d’initialisation G29 dépassé"
            elif self._override and edge & self._engage:
                # L3 disengages even if it briefly overlaps the arming button.
                self._stop_effect()
            elif (
                not self._can_start(angle, request[1])
                or abs(angle - self._target) > 2
                or abs(self._speed) >= 5
                or buttons != (0 if self._coupled else self._arm)
            ):
                reason = (
                    "G29 instable ou bouton actionné pendant l’initialisation"
                    if self._coupled
                    else "G29 instable ou L2 relâché pendant l’initialisation"
                )
            elif first is not None and dt > 0.035:
                reason = "Délai de lecture G29 dépassé"
            elif first is None:
                self._acquiring = since, now
                return
            elif request[0] <= first:
                return
            else:
                self._confirm_arm(now, angle)
                reference = angle
        elif self._armed and request is not None:
            # A stalled handwheel and a fast simulated turn are separate
            # faults. A working slew limiter can hide a large tracking lag.
            reference = request[1]
            # During rolling L3 engagement, hold the acquisition angle
            # without torque until the supervisor accepts a fresh prediction.
            rolling = self._coupled and self._independent and request[2] and request[3]
            if self._syncing:
                goal = self._target if rolling else request[1]
                reference, reason = self._sync_reference(now, dt, angle, goal, buttons)
                if self._independent and not self._syncing:
                    self._last_car = request[:2]
            elif rolling:
                reference = self._target
                self._last_car = request[:2]
            elif self._independent:
                reference, reason = self._follow_reference(now, dt, angle, request)
            lag = abs(angle - reference)
            filtered_limit, raw_peak, repeated, passive = self._monitor_speed(
                now, angle, speed, request, coasting
            )
            self._max_motion = max(self._max_motion, abs(angle - self._arm_angle))
            if lag <= 8:
                self._lag_since = None
            elif self._lag_since is None:
                self._lag_since = now
            if not fresh or dt > 0.035:
                reason = "Délai de commande G29 dépassé"
            elif (
                (
                    abs(self._speed) > filtered_limit
                    and (not (coasting or passive) or abs(self._speed) > self._rate + 30.0)
                )
                or repeated
                or (raw_peak and not (self._independent or self._servo))
            ):
                # The dashboard polls more slowly. Keep the triggering
                # measurement until the next physical arm.
                self._trip_raw, self._trip_filtered = speed, self._speed
                reason = (
                    f"G29 · suivi interrompu · {abs(speed):.0f}°/s instantané, "
                    f"{abs(self._speed):.0f}°/s filtré"
                )
            elif (
                self._position
                and self._effort_stalled(now)
                and abs(angle - self._effort_angle) < 0.20
                and lag > 1.05
                and self._pulse_t is not None
                and now - self._pulse_t < 0.05
            ):
                # The local ramp is deliberately much closer to the rim
                # than the car can be. Report the measured game gap to the user.
                gap = abs(request[1] - angle)
                cause = "commandes discontinues" if self._effort_loss else "sous commande"
                reason = f"G29 immobile · {cause} · écart de suivi {gap:.1f}° · moteur coupé"
            elif (
                (self._max_motion < 0.25 or now - self._motion_t >= 0.25)
                and lag <= 16
                and (
                    abs(angle - self._target) > 8
                    or (self._lag_since is not None and now - self._lag_since >= 0.035)
                )
            ):
                # The encoder is stationary. This is not a steering intervention.
                # Cut the motor even if the simulator can run independently.
                self._tracking_notice = "G29 immobile · suivi coupé"
                if self._optional_motor and abs(angle) < 8:
                    self._stop_effect()
                    self._rest_angle = angle
                    self._target = self._output = angle
                else:
                    reason = self._tracking_notice
            elif abs(angle - self._target) > TRACKING_ERROR:
                reason = "Écart de suivi du G29 supérieur à 8°"
            elif (angle > 8 and reference < -8) or (angle < -8 and reference > 8):
                # The slew-limited servo can look accurate while a rapid change
                # leaves the rim pointing opposite to the simulated vehicle.
                reason = "Braquages opposés entre le G29 et la simulation"
            elif lag > 16 or (self._lag_since is not None and now - self._lag_since >= 0.035):
                reason = "Décalage entre le G29 et la simulation"
            elif (
                not coasting
                and abs(self._target - angle) > 3
                and self._speed * (self._target - angle) < -95
                and (
                    self._touch is None
                    or abs(self._speed) > 95.0
                    or self._pulse_t is not None
                    and now - self._pulse_t < 0.25
                )
            ):
                reason = "Effort opposé au volant"
        elif (
            not self._armed
            and abs(angle - self._rest_angle) > self.start_limit
            and (not self._soft_start or fresh)
        ):
            reason = (
                "G29 décentré · recentrer avant activation"
                if request is None
                else "Reprise de la direction G29"
            )

        gesture_hold = self._touch is not None
        if self._armed and self._high_drive and self._coupled:
            self._recent.append(
                (
                    now,
                    dt,
                    angle,
                    self._target,
                    request[1] if request else None,
                    speed,
                    self._speed,
                    self._demand,
                    self._profile_rate,
                    self._pulse_count,
                    self._last_pulse,
                    None if self._pulse_t is None else now - self._pulse_t,
                    self._release_speed,
                    coasting,
                    passive,
                    gesture_hold,
                    brake,
                    buttons,
                    now - request[0] if request else None,
                )
            )
            if reason:
                self._cut_traces.append((reason, self._recent))
                self._recent = deque(maxlen=self._recent.maxlen)
        if reason or not fresh or self._stop.is_set() or self._stalled.is_set():
            self._reset_steering()
            if not reason and request is None:
                self._target = angle
            if reason:
                self._arm_until = None
                self._l3_down = False
                self._request = None
                # Revoke the simulation before any driver call that might block.
                if reason != self._last_reason or request is not None:
                    self._state = WheelState(
                        self._connected,
                        angle,
                        throttle,
                        brake,
                        buttons,
                        self._armed,
                        self._fault,
                        self._target,
                        reason,
                        self._suspended.is_set(),
                    )
                    self._on_takeover(reason)
            self._stop_effect()
        elif manual or self._manual_steer:
            # Never reuse an L2 edge from the intervention or the return tick.
            self._target = angle
            self._hold = None
        elif self._allow and self._connected:
            if self._coupled or buttons != self._arm or dt > 0.035:
                self._hold = None
            elif edge & self._arm:
                self._hold = now
            coupled_request = (
                self._coupled
                and self._arm_until is not None
                and request[2]
                and not buttons
                and 0.0 < dt <= 0.035
            )
            if not self._armed and (
                coupled_request or self._hold is not None and now - self._hold >= 1.5
            ):
                self._hold = None
                if (
                    self._can_start(angle, request[1])
                    and abs(self._speed) < 5
                    and not self._cut.is_set()
                    and not self._suspended.is_set()
                    and self._request is request
                ):
                    self._arm_until = None
                    try:
                        self._device.arm()
                    except ArmDeclined as exc:
                        self._request = None
                        self._state = replace(self._state, armed=False, interlock=str(exc))
                        self._on_takeover(str(exc))
                        return
                    self._acquiring = now, None
                    self._target = self._output = angle
                    # Check brake, angle, F12 and command age again after exclusive acquisition.
                    if self._stop.is_set() or self._cut.is_set() or self._stalled.is_set():
                        self._stop_effect()
                    return
            if self._armed:
                # Confirm tracking from the encoder and the simulated angle.
                if (
                    not self._syncing
                    and abs(angle - self._arm_angle) >= 6
                    and abs(angle - request[1]) <= 3
                ):
                    self._tracking_seen = True
                move = self._rate * min(dt, 0.015)
                wanted = reference if self._syncing or self._independent else request[1]
                step = max(-move, min(move, wanted - self._target))
                self._target += step
                if dt > 0:
                    self._demand += min(1.0, dt / 0.045) * (step / dt - self._demand)
                # The full-scale DirectInput spring at 4 degrees of error only
                # requests 4/450 of nominal force. Apply proportional feedback
                # to the centre, with no integral wind-up on a stationary rim.
                # Both the centre and the car target remain rate limited.
                error = self._target - angle
                correction = (
                    4.0 * error - 0.12 * self._speed
                    if self._optional_motor
                    else error - 0.04 * self._speed
                )
                bound = self._half * self._force
                output = angle + max(-bound, min(bound, correction))
                output = max(-self._half, min(self._half, output))
                self._output += max(-move, min(move, output - self._output))
                coasting = coasting or passive or gesture_hold or (len(request) > 3 and request[3])
                if coasting:
                    self._effort_start = None
                if (
                    not coasting
                    and not self._speed_hold
                    and self._request is request
                    and not self._stop.is_set()
                    and not self._cut.is_set()
                    and not self._suspended.is_set()
                    and (self._pulse_t is None or now - self._pulse_t >= self._pulse_interval)
                ):
                    if self._position:
                        if self._smooth:
                            level = self._smooth_position_level(now, angle, speed, request, error)
                            spacing = 0.003
                        else:
                            level = position_level(
                                error, self._speed, self._demand, rate=self._rate, angle=angle
                            )
                            spacing = pulse_spacing(error, self._speed, self._demand, angle)
                        if not level or buttons or brake >= 0.04:
                            self._effort_start = None
                        cleared = not self._syncing or (
                            self._released_at is not None and now - self._released_at >= 0.4
                        )
                        if (
                            level
                            and cleared
                            and not buttons
                            and brake < 0.04
                            and abs(self._target) <= DRIVE_TRAVEL
                            and (self._pulse_t is None or now - self._pulse_t >= spacing)
                            and self._device.position_step(self._target, level)
                        ):
                            self._record_position_pulse(now, angle, level)
                    else:
                        self._device.pulse(self._output / self._half, self._force)
                        self._pulse_t = now
                    if (
                        self._pulse_t is not None
                        and not self._feedback
                        and hasattr(self._device, "feedback")
                    ):
                        self._feedback = self._device.feedback()
                        if self._position and self._feedback[3] != 0:
                            raise OSError("Rappel automatique du G29 détecté · moteur coupé")
        self._state = WheelState(
            self._connected,
            angle,
            throttle,
            brake,
            buttons,
            self._armed,
            self._fault,
            self._target,
            reason or "",
            self._suspended.is_set(),
            self._manual_steer,
            min(1.0, (now - self._hold) / 1.5) if self._hold is not None else 0.0,
            self._tracking_seen and self._armed,
            self._tracking_notice,
            self._feedback,
            self._output if self._armed and not self._position else 0.0,
            self._level / 100.0,
            self._speed,
            self._demand if self._armed else 0.0,
            self._pulse_count,
            self._last_pulse if self._armed else 0.0,
            self._autocenter,
            self._syncing,
            speed,
            self._catch_since is not None,
            self._trip_raw,
            self._trip_filtered,
            self._peak_raw,
            self._speed_skips,
            now,
            bool(self._coupled and self._armed and request and len(request) > 5 and request[5]),
            self._poll_count,
            self._poll_gaps,
            self._poll_max_ms,
            self._effort_gaps,
        )
        if not reason and not self._fault and not self._stalled.is_set():
            if self._coupled:
                if (
                    released
                    and not self._suspended.is_set()
                    and not self._cut.is_set()
                    and throttle <= 0.2
                    and abs(self._speed) < 5
                    and self._can_start(angle, angle)
                ):
                    self._arm_until = now + 2.0
                    self._on_engage()
            elif edge & self._engage:
                self._on_engage()
        self._last_reason = reason

    def _disconnect(self, reason):
        self._reset_steering()
        self._acquiring = None
        self._fault = str(reason)
        self._state = WheelState(fault=self._fault)
        self._request = None
        if not self._stalled.is_set():
            self._on_takeover(self._fault)
        self._device.close()
        self._connected = self._armed = False
        self._state = WheelState(fault=self._fault)

    def _run(self):
        try:
            try:
                self._connected = self._enabled and self._device.open()
                if self._required and not self._connected:
                    raise OSError("G29 requis mais absent")
            except OSError as exc:
                self._disconnect(exc)
            while not self._stop.is_set():
                try:
                    self._poll()
                except OSError as exc:
                    self._disconnect(exc)
                self._last_poll = time.perf_counter()
                self._ready.set()
                # CPython 3.12 time.sleep uses a high resolution Windows timer.
                # threading.Event.wait may round small timeouts to a full 15.6 ms.
                time.sleep(0.004)
        except Exception as exc:
            self._disconnect(exc)
        finally:
            self._device.close()
            self._connected = self._armed = False
            self._state = WheelState(fault=self._fault)
            self._ready.set()


if __name__ == "__main__":
    # Read-only connectivity and button-index test. Never sends a heartbeat.
    if os.name != "nt":
        raise SystemExit("DirectInput disponible sous Windows.")
    device = DirectInput()
    try:
        if not device.open():
            raise SystemExit("Aucun G29 détecté.")
        print(device.info())
        print(
            "Lecture seule. Tournez légèrement le volant pour initialiser les pédales. F12 pour quitter."
        )
        print("Repères G29 de BeamNG, numérotation depuis zéro · 7 L2 · 10 R3 · 11 L3.")
        while not ctypes.windll.user32.GetAsyncKeyState(0x7B) & 0x8000:
            s = device.read()
            keys = [i for i in range(32) if s.buttons & (1 << i)]
            print(
                f"Volant {450 * s.steering:+7.2f}°   Accélérateur {s.throttle:5.1%}   "
                f"Frein {s.brake:5.1%}   Boutons {keys!s:26s}",
                end="\r",
                flush=True,
            )
            time.sleep(0.03)
    finally:
        device.close()
