from dataclasses import dataclass

import numpy as np

# Nominal lateral envelope used by both ETK axles, in metres.
BODY_HALF_WIDTH = 0.95
# Positive acceleration available in the simulated longitudinal controller.
MAX_DRIVE_ACCEL = 2.4


@dataclass(frozen=True)
class Observation:
    t: float
    images: dict[str, np.ndarray]
    xyz: np.ndarray
    rotations: np.ndarray
    navigation: str | None
    timestamps: dict[str, np.ndarray] | None = None


@dataclass(frozen=True)
class Prediction:
    xyz: np.ndarray
    reasoning: str = ""
    action: tuple[float, float] | None = None  # m/s², positive right and forward
    details: dict | None = None


@dataclass(frozen=True)
class Pose:
    t: float
    pos: np.ndarray
    rotation: np.ndarray
    speed: float

    @classmethod
    def from_sensor(cls, s):
        # Columns: forward, left, up in the world frame. Orthonormalize noisy axes.
        forward = np.asarray(s.forward, float)
        left = np.cross(s.up, forward)
        axes = np.stack((forward, left, np.cross(forward, left)), axis=1)
        lengths = np.linalg.norm(axes, axis=0)
        if min(lengths) < 0.1 or not np.isfinite([*axes.flat, *s.pos, *s.vel, s.t]).all():
            raise ValueError("Télémétrie invalide")
        rotation = axes / lengths
        return cls(s.t, np.asarray(s.pos, float), rotation, float(rotation[:, 0] @ s.vel))

    def local(self, world):
        return (world - self.pos) @ self.rotation

    def world(self, local):
        return local @ self.rotation.T + self.pos
