"""Synchronize vehicle poses and camera frames for Alpamayo observations."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .types import Observation, Pose

POSE_COUNT = 20
POSE_INTERVAL = 0.1
_FRONT_TIMES = (-2.0, -1.0, -0.5, -0.1, 0.0)
_SIDE_TIMES = (-1.0, -0.1, 0.0)
OFFSETS = {
    "front_wide": _FRONT_TIMES,
    "front_tele": _FRONT_TIMES,
    "cross_left": _SIDE_TIMES,
    "cross_right": _SIDE_TIMES,
    "rear_left": _SIDE_TIMES,
    "rear_right": _SIDE_TIMES,
}


class Reset(Exception):
    """Clock discontinuity or teleport. The caller must revoke the current plan."""


class History:
    def __init__(self):
        self.poses = deque(maxlen=400)
        self.frames = deque(maxlen=32)

    def push(self, pose: Pose):
        if self.poses:
            last = self.poses[-1]
            dt = pose.t - last.t
            if (
                not 0 < dt <= 0.25
                or np.linalg.norm(pose.pos - last.pos) > 1 + 80 * dt
                or np.dot(last.rotation[:, 0], pose.rotation[:, 0]) < 0.7
            ):
                self.poses.clear()
                self.frames.clear()
                raise Reset("Temps discontinu ou véhicule déplacé")
        self.poses.append(pose)

    def capture(self, images: dict[str, np.ndarray]):
        if set(images) != set(OFFSETS):
            raise ValueError("Six caméras synchronisées requises")
        shape = images["front_wide"].shape
        if (
            len(shape) != 3
            or shape[-1] != 3
            or any(a.dtype != np.uint8 or a.shape != shape for a in images.values())
        ):
            raise ValueError("Images RGB uint8 de même taille requises")
        # Sensors reuse their image buffers between captures.
        if not self.frames:
            self.anchor = self.poses[-1].t
        self.frames.append((self.poses[-1].t, {k: v.copy() for k, v in images.items()}))

    def ready(self):
        # Allow 30 ms of jitter at the start of the two-second front camera window.
        return (
            len(self.frames) >= len(_FRONT_TIMES)
            and self.frames[-1][0] - self.frames[0][0] >= -_FRONT_TIMES[0] - 0.03
        )

    def schedule(self, now, sparse, interval=0.5):
        """Capture the union of NVIDIA offsets on a fixed plan grid."""
        if not self.frames:
            return True, True
        if now - self.frames[-1][0] < 0.099:
            return False, False
        if not sparse:
            return True, True
        # Compare centiseconds so rounding drift cannot skip a capture.
        period = round(interval * 100)
        phase = round((now - self.anchor) * 100) % period
        return phase in (0, period - 10, period - 50), phase == 0

    def _pose_history(self, now: Pose):
        """Interpolate in world coordinates, then express every pose in the current frame."""
        times = np.array([p.t for p in self.poses])
        sample_t = now.t - POSE_INTERVAL * np.arange(POSE_COUNT - 1, -1, -1)
        if (
            sample_t[0] < times[0]
            or np.diff(times[times >= sample_t[0] - POSE_INTERVAL]).max() > 0.105
        ):
            raise ValueError("Historique de poses discontinu")
        positions = np.stack([p.pos for p in self.poses])
        xyz = np.stack([np.interp(sample_t, times, a) for a in positions.T], axis=1)
        rot = Rotation.from_matrix(np.stack([p.rotation for p in self.poses]))
        relative = now.rotation.T @ Slerp(times, rot)(sample_t).as_matrix()
        return now.local(xyz), relative

    def _camera_history(self, t):
        """Select distinct captures at each requested offset and keep their timestamps."""
        frames = list(self.frames)
        frame_t = np.array([stamp for stamp, _ in frames])
        images, stamps = {}, {}
        for name, offsets in OFFSETS.items():
            error = np.abs(frame_t[None, :] - (t + np.array(offsets)[:, None]))
            indices = np.argmin(error, axis=1)
            if error.min(axis=1).max() > 0.031 or np.any(np.diff(indices) <= 0):
                raise ValueError("Décalage des images supérieur à 31 ms")
            images[name] = np.stack([frames[i][1][name] for i in indices])
            stamps[name] = frame_t[indices]
        return images, stamps

    def build(self, navigation: str) -> Observation:
        now = self.poses[-1]
        if not self.ready() or now.t != self.frames[-1][0]:
            raise ValueError("Historique incomplet")
        xyz, rotations = self._pose_history(now)
        images, stamps = self._camera_history(now.t)
        return Observation(now.t, images, xyz, rotations, navigation, stamps)
