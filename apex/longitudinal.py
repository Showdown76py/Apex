"""Model and cruise arbitration for the simulated car.

Based on openpilot v1.0, longitudinal_planner.py and drive_helpers.py.
The actuator adapter runs faster than the model, so update only on a new plan.
"""

from dataclasses import dataclass, field

import numpy as np

from .following import LeadPlanner
from .spring import MODEL_DT

# openpilot cruise jerk at 0, 10, 25 and 40 m/s, and opendbc's default bounds.
J_CRUISE_BP = (0.0, 10.0, 25.0, 40.0)
J_CRUISE_VALS = (1.6, 1.2, 0.8, 0.6)
ACCEL_MIN, ACCEL_MAX = -3.5, 2.0
A_CRUISE_MIN = -0.5


def should_stop(speed, acceleration):
    return bool(speed < 0.3 and acceleration < 0.1)


@dataclass
class Cruise:
    stamp: float | None = None
    speed: float = 0.0
    acceleration: float = 0.0
    target: float = 0.0
    stop: bool = False
    lead_target: float | None = None
    planner: LeadPlanner = field(default_factory=LeadPlanner, compare=False, repr=False)

    def update(self, stamp, speed, set_speed, model_accel, model_stop, vision=None):
        if stamp is None:
            stamp = 0.0 if self.stamp is None else self.stamp + MODEL_DT
        if self.stamp is not None and stamp == self.stamp:
            return self.target, self.stop
        dt = stamp - self.stamp if self.stamp is not None else MODEL_DT
        if self.stamp is None or not 0.0 < dt <= 0.25:
            self.planner = LeadPlanner()
            self.speed = speed
            self.acceleration = self.target = 0.0
            dt = MODEL_DT
        self.stamp = stamp

        self.speed = max(0.0, self.speed + dt / (2.0 + dt) * (speed - self.speed))
        demand = np.clip(set_speed - self.speed, A_CRUISE_MIN, ACCEL_MAX)
        step = np.interp(self.speed, J_CRUISE_BP, J_CRUISE_VALS) * dt
        self.acceleration = float(
            np.clip(demand, min(self.acceleration, self.target) - step, self.acceleration + step)
        )
        previous = self.target
        self.lead_target = self.planner.update(
            vision, speed, self.speed, previous, dt, ACCEL_MIN, ACCEL_MAX
        )
        request = min(self.acceleration, model_accel)
        self.stop = model_stop or should_stop(speed, self.acceleration)
        if self.lead_target is not None:
            request = min(request, self.lead_target)
            self.stop |= should_stop(speed, self.lead_target)
        self.target = float(np.clip(request, ACCEL_MIN, ACCEL_MAX))
        self.speed += 0.5 * dt * (previous + self.target)
        return self.target, self.stop
