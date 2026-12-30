"""Rebuild Springbok's 20 Hz queues from actual, timestamped inference results."""

import math
from collections import deque

import numpy as np

from .spring_runtime import (
    COMPACT_INPUTS,
    COMPACT_STRIDE,
    INPUTS,
    MODEL_HZ,
    QUEUE_AXES,
    STATE_PAIRS,
)

HZ = MODEL_HZ
_EPS = 1e-6  # simulation clock rounding, in seconds


def _sample_spec(name, axis):
    shape, dtype = INPUTS[name]
    return shape[:axis] + shape[axis + 1 :], dtype


_SAMPLES = {name: _sample_spec(name, axis) for name, axis in QUEUE_AXES.items()}
_WINDOWS = {name: INPUTS[name][0][axis] / HZ for name, axis in QUEUE_AXES.items()}


def _ticks(dt):
    return math.floor((dt + _EPS) * HZ + 0.5)


def _sample(history, now, out, *, stride=1):
    """Gather the nearest real observation to each target. Earlier wins a tie."""
    if not history:
        out.fill(0)
        return
    stamps = np.fromiter((entry[0] for entry in history), dtype=np.float64, count=len(history))
    # The full queue ends at t-50 ms. The compact graph reads only the
    # historical image at t-200 ms and features at 200 ms intervals.
    targets = now - np.arange(len(out), 0, -1) * stride / HZ
    start = np.searchsorted(targets, stamps[0] - 0.5 / HZ - _EPS)
    out[:start] = 0  # keep the native cold start, never backfill a missing prefix
    targets = targets[start:]
    right = np.minimum(np.searchsorted(stamps, targets), len(stamps) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(targets - stamps[left] <= stamps[right] - targets + _EPS, left, right)
    for dest, index in zip(out[start:], indices, strict=True):
        dest[...] = history[index][1]


class Cadence:
    """Rebuild the model queues relative to each capture in simulation seconds.

    Push one sample per successful inference. Sampling by absolute timestamps
    avoids accumulating rounding errors when the frame rate varies.
    """

    def __init__(self, max_gap=0.25, *, compact=False):
        if not math.isfinite(max_gap) or max_gap <= 0:
            raise ValueError("Invalid Springbok maximum gap")
        self.max_gap = max_gap
        # One worker owns the queues, so the 10 MB buffers can be reused.
        specs = COMPACT_INPUTS if compact else INPUTS
        self._stride = COMPACT_STRIDE if compact else 1
        self._state = {name: np.empty(*specs[name]) for name in STATE_PAIRS}
        self.reset()

    def reset(self):
        self._images = deque()
        self._features = deque()
        self._pulses = deque()
        self._first = self._last = None

    @property
    def history_count(self):
        """Nominal 20 Hz length, including the last committed sample."""
        return 0 if self._first is None else 1 + _ticks(self._last - self._first)

    def _check(self, t):
        if not math.isfinite(t) or (
            self._last is not None and not 0 < t - self._last <= self.max_gap + _EPS
        ):
            self.reset()
            raise ValueError("Horloge Springbok discontinue, mémoire effacée")

    def forget_desires(self):
        """Keep frames and encoder samples but remove all route impulses."""
        self._pulses.clear()

    def inputs(self, t):
        """Return pre-insertion state arrays valid until the next inputs() call."""
        self._check(t)
        state = self._state
        _sample(self._images, t, state["state_img_q"].swapaxes(0, 1), stride=self._stride)
        _sample(self._features, t, state["state_feat_q"], stride=self._stride)
        # A pulse is an event, never a value to hold across skipped frames.
        desires = state["state_desire_q"]
        desires.fill(0)
        for stamp, value in self._pulses:
            lag = max(1, _ticks(t - stamp))
            if lag <= len(desires):
                np.maximum(desires[-lag], value, out=desires[-lag])
        return state

    def push(self, t, raw):
        """Commit just the actual samples at the tails of next_state_*."""
        self._check(t)
        for name, output in STATE_PAIRS.items():
            value = raw.get(output)
            if not isinstance(value, np.ndarray) or (value.shape, value.dtype) != INPUTS[name]:
                self.reset()
                raise ValueError(f"{output}: file Springbok invalide")
        image = raw["next_state_img_q"][:, -1]
        feature = raw["next_state_feat_q"][-1]
        pulse = raw["next_state_desire_q"][-1]
        self._commit(t, image, feature, pulse)

    def push_current(self, t, image, feature, pulse):
        """Same samples as push(), without materializing the shifted queues."""
        self._check(t)
        for name, value in (
            ("state_img_q", image),
            ("state_feat_q", feature),
            ("state_desire_q", pulse),
        ):
            if not isinstance(value, np.ndarray) or (value.shape, value.dtype) != _SAMPLES[name]:
                self.reset()
                raise ValueError(f"{name}: échantillon Springbok invalide")
        self._commit(t, image, feature, pulse)

    def _commit(self, t, image, feature, pulse):
        if not np.isfinite(feature).all() or not np.isfinite(pulse).all():
            self.reset()
            raise ValueError("État Springbok non fini")
        if self._first is None:
            self._first = t
        self._last = t
        # A view would retain the entire 10 MB output per observation.
        self._images.append((t, image.copy()))
        self._features.append((t, feature.copy()))
        if pulse.any():
            self._pulses.append((t, pulse.copy()))
        # Keep one sample immediately before each window for nearest selection.
        for queue, window in (
            (self._images, _WINDOWS["state_img_q"]),
            (self._features, _WINDOWS["state_feat_q"]),
        ):
            while len(queue) > 1 and queue[1][0] <= t - window:
                queue.popleft()
        # A pulse can round into the oldest tick for another half interval.
        while self._pulses and t - self._pulses[0][0] > _WINDOWS["state_desire_q"] + 0.5 / HZ:
            self._pulses.popleft()
