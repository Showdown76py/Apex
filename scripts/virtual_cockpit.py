"""An in-memory G29 on its own input clock for isolated BeamNG trials.

The live wheel is opened separately by city_trials as a read-only Observer.
A simulated press only changes the sample object below. This module has no
DirectInput calls, keyboard injection, hardware effect API or HTTP access.
"""

from collections import deque
from math import copysign
from queue import SimpleQueue
from threading import Event
from time import perf_counter

from apex.supervision import Mode
from apex.wheel import Observer, Wheel
from scripts.identify_g29 import TTL
from scripts.replay_wheel import VirtualWheel


def control_config(physical):
    if physical.get("allow_ffb") or physical.get("coupled_l3"):
        raise ValueError("Le périphérique physique doit rester en lecture seule")
    return dict(
        physical,
        allow_ffb=True,
        position_pulses=True,
        sync_on_arm=True,
        driver_override=True,
        smooth_force=True,
        independent_follow=True,
        velocity_deg_s=physical["follow_deg_s"],
        velocity_servo=True,
        high_rate_drive=True,
        coupled_l3=True,
        optional_motor=False,
    )


class MotorSimulation(VirtualWheel):
    def __init__(self, motor, observer, clock=perf_counter):
        super().__init__()
        if not isinstance(observer._device, Observer) or observer._allow:
            raise ValueError("Le banc exige un observateur en lecture seule")
        self.observer = observer
        self.motor = motor
        self.clock = clock
        self.history = deque()
        self.last = None
        self.velocity = self.peak = 0.0
        self.count = 0

    def position_step(self, target, level):
        if not self.armed or self.sample.buttons or abs(level) > 3000.0:
            raise ValueError("Commande virtuelle incohérente")
        now = self.clock()
        prior = self.history[-1][1] if self.history and now - self.history[-1][0] < TTL else 0.0
        if prior * level < 0:
            level = 0.0
        else:
            level = copysign(min(abs(level), abs(prior) + 220.0), level)
        self.history.append((now, level))
        self.count += 1
        return True

    def read(self):
        physical = self.observer.snapshot()
        if (
            physical.fault
            or not physical.connected
            or physical.interlock
            or physical.armed
            or self.observer._allow
        ):
            raise OSError("Interruption par l’observateur physique")
        now = self.clock()
        if self.last is None:
            self.last = now
        if not 0 <= now - self.last < 0.14:
            raise OSError("Horloge virtuelle interrompue")
        while self.last < now:
            end = min(self.last + 0.001, now)
            t = (self.last + end) * 0.5 - self.motor.delay
            while len(self.history) > 1 and self.history[1][0] <= t:
                self.history.popleft()
            level = (
                self.history[0][1] if self.history and 0 <= t - self.history[0][0] < TTL else 0.0
            )
            angle, self.velocity = self.motor.advance(
                self.sample.steering * 450.0, self.velocity, level, end - self.last
            )
            self.sample.steering = angle / 450.0
            self.peak = max(self.peak, abs(self.velocity))
            self.last = end
        return super().read()

    def disarm(self):
        self.history.clear()
        super().disarm()


class VirtualCockpit:
    """One synthetic L3 edge on an in-memory object, no automatic retry."""

    def __init__(self, motor, observer, cfg, sup):
        self.commands = SimpleQueue()
        self.done = Event()
        self.completed = []
        self.first = self.cut = None
        self.pressed = self.sent = False
        self.device = MotorSimulation(motor, observer)
        self.wheel = Wheel(
            cfg, sup.takeover, sup.toggle, backend=self.device, emergency=lambda: False
        )
        self.button = 1 << cfg["engage_button"]

    def publish(self, sensor, pose, cmd, sup, snapshot, record, images):
        if (
            self.wheel._device is not self.device
            or not sup.coupled
            or snapshot.fault
            or not snapshot.connected
            or snapshot.interlock
            or sup.revoked.is_set()
        ):
            self.done.set()
            return
        if self.first is None:
            self.first = pose.t
        elapsed = pose.t - self.first
        if sup.mode == Mode.MANUAL and not self.sent:
            if cmd is not None or sup.owned or sup.epoch or self.wheel.snapshot().armed:
                self.done.set()
                return
            if elapsed >= 0.25 and not self.pressed:
                self.pressed = True
                self.device.sample.buttons = self.button
            elif elapsed >= 0.40 and self.pressed:
                self.device.sample.buttons = 0
                self.sent = True
            return
        if sup.mode in (Mode.TAKEOVER, Mode.FAULT, Mode.HELP) or (
            sup.mode == Mode.MANUAL and elapsed > 1.0
        ):
            self.done.set()
        if sup.mode == Mode.STOP and abs(pose.speed) < 0.10:
            if sup.arrived:
                self.completed.append(sup.nav.destination)
            self.done.set()
        if sup.mode == Mode.AUTO and not snapshot.armed:
            self.done.set()
