"""Checks and measurements shared by both driving loops."""

from time import perf_counter

import numpy as np

from .supervision import Mode


def pose_jumped(pose, previous, dt):
    """Detect a discontinuity in position or heading between sensor readings."""
    return (
        np.linalg.norm(pose.pos - previous.pos) > 1 + 80 * dt
        or np.dot(pose.rotation[:, 0], previous.rotation[:, 0]) < 0.7
    )


def update_navigation(sup, pose):
    try:
        sup.nav.update(pose)
    except ValueError as exc:
        if sup.planning:
            sup.halt(Mode.HELP, str(exc))


def record_applied(record, sup, cmd):
    """Count only the first command from an accepted plan in the active epoch."""
    if not record.pending_command:
        return
    epoch, since = record.pending_command
    if cmd and sup.owned and sup.epoch == epoch and sup.mode == Mode.AUTO:
        record.applied.append(1000 * (perf_counter() - since))
    record.pending_command = None


def stopped(sup, pose):
    return sup.mode in (Mode.FAULT, Mode.STOP, Mode.HELP) and abs(pose.speed) < 0.1
