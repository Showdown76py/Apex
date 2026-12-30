"""Vision-only lead planning for BeamNG.

Based on openpilot v1.0 radard and long_mpc. Use a condensed least-squares
step here so the simulator doesn't need acados or a generated native solver.
"""

import numpy as np

from .spring import MODEL_DT, T, from_plan

# Standard personality and shooting grid from long_mpc.py.
FOLLOW, BRAKE, STOP = 1.45, 2.5, 6.0
RADAR_TO_CAMERA = 1.52
TIMES = 10.0 * np.linspace(0.0, 1.0, 13) ** 2
DT = np.diff(TIMES)
LEAD_TIMES = np.arange(0.0, 11.0, 2.0)
DECAY = np.exp(-0.15 * TIMES**2)
WEIGHT = np.r_[DT, 1.0]
CHANGE = 200.0 * WEIGHT * np.clip(2.0 - TIMES, 0.0, 1.0)


def _dynamics():
    # Each column is the response to a unit acceleration at one grid node.
    # Linear acceleration between nodes gives piecewise constant jerk.
    a = np.eye(len(TIMES))
    jerk = np.diff(a, axis=0) / DT[:, None]
    h = DT[:, None]
    v = np.zeros_like(a)
    v[1:] = np.cumsum(h * (a[:-1] + a[1:]) / 2.0, axis=0)
    x = np.zeros_like(a)
    x[1:] = np.cumsum(h * v[:-1] + h**2 * (2 * a[:-1] + a[1:]) / 6.0, axis=0)
    return x, v, jerk.T @ ((5.0 * h) * jerk)


POSITION, VELOCITY, JERK_COST = _dynamics()


def _obstacle(distance, speed, accel):
    v = np.maximum(0.0, speed + np.cumsum(np.r_[0.0, DT] * accel))
    return distance + np.cumsum(np.r_[0.0, DT] * v) + v**2 / (2 * BRAKE)


def _forecast(lead, speed, model_speed, ego):
    v = max(0.0, speed + lead["v"] - model_speed)
    distance = max(lead["x"] - RADAR_TO_CAMERA, 0.5 * (ego**2 - v**2) / (2 * 3.5))
    accel = np.clip(lead["a"], -10.0, 2.0)
    forecast = _obstacle(distance, v, np.interp(TIMES, LEAD_TIMES, accel))
    # radard's vision fallback uses the current model acceleration as aLeadK.
    current = np.clip(lead["a"][0], -10.0, 5.0)
    coast = _obstacle(distance, v, current * DECAY)
    stopped = distance + v**2 / (2 * max(3.5, -current))
    low = STOP + ego**2 / (2 * 3.5)
    high = STOP + ego**2 / (2 * BRAKE) + 0.5
    blend = np.interp(stopped, [low, high], [1.0, 0.0])
    return forecast + blend * np.minimum(0.0, coast - forecast)


class LeadPlanner:
    def __init__(self):
        self.confidence = [0.0, 0.0]
        self.previous = None

    def update(self, vision, speed, ego, initial, dt, minimum, maximum):
        obstacles = []
        if vision and vision.get("leads"):
            for i, lead in enumerate(vision["leads"][:2]):
                prob = vision["lead_prob"][i]
                old = self.confidence[i]
                self.confidence[i] = max(prob, old + dt / (0.2 + dt) * (prob - old))
                if self.confidence[i] > 0.5:
                    obstacles.append(_forecast(lead, speed, vision["speed"][0], ego))
        else:
            self.confidence = [0.0, 0.0]
        if not obstacles:
            self.previous = None
            return None

        obstacle = np.minimum.reduce(obstacles)
        if self.previous is None:
            previous = np.full_like(TIMES, initial)
        else:
            previous = np.interp(TIMES + dt, TIMES, self.previous)
        a = previous.copy()
        a[0] = initial
        x = ego * TIMES + POSITION @ a
        v = np.maximum(0.0, ego + VELOCITY @ a)
        gap = obstacle - x
        desired = STOP + FOLLOW * v + v**2 / (2 * BRAKE)
        change = CHANGE if speed > 0.0 else np.zeros_like(CHANGE)
        hessian = JERK_COST + np.diag(change)
        gradient = JERK_COST @ a + change * (a - previous)
        # Linearize the distance residual and the soft danger constraint
        # around the shifted solution from the last camera frame.
        for factor, cost in ((1.0, 3.0), (0.75, 100.0)):
            residual = (gap - factor * desired) / (v + 10.0)
            weight = cost * WEIGHT
            if factor < 1:
                weight = weight * (residual < 0.0)
            slope = factor * (FOLLOW + v / BRAKE) + residual
            jac = -(POSITION + slope[:, None] * VELOCITY) / (v + 10.0)[:, None]
            hessian += jac.T @ (weight[:, None] * jac)
            gradient += jac.T @ (weight * residual)
        a[1:] -= np.linalg.solve(hessian[1:, 1:], gradient[1:])
        self.previous = np.clip(a, minimum, maximum)
        velocity = np.maximum(0.0, ego + VELOCITY @ self.previous)
        delay = vision.get("actuator_delay", 0.2) + MODEL_DT
        return from_plan(np.interp(T, TIMES, velocity), initial, delay)
