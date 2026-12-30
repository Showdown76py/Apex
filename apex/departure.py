"""One chance to help a stationary car start after explicit engagement."""

from dataclasses import dataclass

import numpy as np

from .spring import T
from .types import MAX_DRIVE_ACCEL


@dataclass
class Departure:
    confirmation: float
    opened: float | None = None
    waiting: float | None = None
    deadline: float | None = None
    done: bool = False

    def request(self, pose, plan, wheelbase, room):
        """Return a net acceleration, or None to leave both pedals to the model."""
        if self.opened is None:
            self.opened = plan.t
        if self.done or pose.t >= self.opened + T[-1] or abs(pose.speed) >= 0.3:
            self.done = True
            return None

        # A nearby lead, a brake request or a stationary forecast rules out
        # assistance. Once the car has had help, don't start another attempt.
        eligible = (
            plan.details.get("image_pair_complete", False)
            and abs(plan.speed[0]) < 0.3
            and plan.action[1] >= 0.0
            and room > 0.0
            and plan.speed[-1] > 0.3
            and pose.local(plan.world[-1])[0] > wheelbase
        )
        if not eligible:
            self.waiting = None
            self.done = self.deadline is not None
            return None

        # A positive frame during a start isn't proof that the car has moved.
        # Let the model try first and keep the original deadline on handoff.
        if self.deadline is None and plan.action[1] >= 0.1:
            self.waiting = None
            return None
        if self.waiting is None:
            self.waiting = plan.t
        # Count image time, not control ticks that reuse the same image.
        if plan.t - self.waiting < self.confirmation:
            return None

        # Use the speed forecast one wheelbase ahead to solve v² = v0² + 2as.
        target = float(np.interp(wheelbase, plan.s, plan.speed))
        v = max(0.0, pose.speed)
        demand = min(MAX_DRIVE_ACCEL, room, (target**2 - v**2) / (2.0 * wheelbase))
        if target <= 0.3 or demand <= 0.0:
            self.done = self.deadline is not None
            self.waiting = None
            return None
        if self.deadline is None:
            if demand <= plan.action[1]:
                return None
            # Allow for drive response, but never keep pushing a stuck car.
            self.deadline = pose.t + self.confirmation + (0.3 - v) / demand
        if pose.t >= self.deadline:
            self.done = True
            return None
        return demand
