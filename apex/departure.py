"""One chance to help a stationary car start after explicit engagement."""

from dataclasses import dataclass

import numpy as np

from .types import MAX_DRIVE_ACCEL

# A small negative action is common on stationary frames, even when the
# trajectory predicts a departure. These settings apply to the simulator only.
BRAKE_CANCEL = -0.2  # m/s²
HANDOFF_SPEED = 1.0  # m/s


@dataclass
class Departure:
    confirmation: float
    opened: float | None = None
    waiting: float | None = None
    deadline: float | None = None
    done: bool = False

    @property
    def active(self):
        return self.deadline is not None and not self.done

    def request(self, pose, plan, wheelbase, room):
        """Return a net acceleration, or None to leave both pedals to the model."""
        if self.opened is None:
            self.opened = plan.t
        if self.active:
            expired = pose.t >= self.deadline or abs(pose.speed) >= HANDOFF_SPEED
        else:
            expired = plan.t >= self.opened + 2 * self.confirmation or abs(pose.speed) >= 0.3
        if self.done or expired:
            self.done = True
            return None

        # Keep checking the latest image during the pulse.
        eligible = (
            plan.details.get("image_pair_complete", False)
            and (self.active or abs(plan.speed[0]) < 0.3)
            and plan.action[1] > BRAKE_CANCEL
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

        target = min(HANDOFF_SPEED, float(np.interp(wheelbase, plan.s, plan.speed)))
        if target <= max(0.3, pose.speed):
            self.done = self.deadline is not None
            self.waiting = None
            return None
        # Give the next images time to show motion. Ending at the first
        # standstill threshold can leave the model holding the brake again.
        if self.deadline is None:
            self.deadline = pose.t + self.confirmation
        # Account for the time spent releasing the brake and ramping the pedal.
        remaining = self.deadline - pose.t
        return min(MAX_DRIVE_ACCEL, room, (target - max(0.0, pose.speed)) / remaining)
