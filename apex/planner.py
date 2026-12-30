"""Transfer one prediction at a time between the control loop and the model thread."""

import queue
import threading
from dataclasses import dataclass
from time import perf_counter

from .types import Pose, Prediction


@dataclass
class Result:
    epoch: int
    pose: Pose
    submitted: float
    prediction: Prediction | None
    metrics: dict
    error: str = ""
    captured: float | None = None
    observing: bool = False


class Planner:
    """Only the control thread calls submit and poll, allowing one outstanding frame."""

    def __init__(self, model):
        self.model = model
        self.jobs = queue.Queue(maxsize=1)
        self.results = queue.Queue(maxsize=1)
        self.busy_since = None
        self.pending_frame = None
        self.thread = threading.Thread(target=self.worker, name="springbok", daemon=True)
        self.thread.start()

    def submit(self, epoch, pose: Pose, obs, captured=None, *, observing=False):
        if self.busy_since is not None:
            return False
        self.busy_since = perf_counter()
        # A passive image cannot extend the controller's wait for a fresh plan.
        self.pending_frame = None if observing else (epoch, pose.t)
        self.jobs.put_nowait((epoch, pose, obs, self.busy_since, captured, observing))
        return True

    def _evaluate(self, epoch, pose, obs, start, captured, observing) -> Result:
        result = Result(epoch, pose, start, None, {}, captured=captured, observing=observing)
        try:
            output = self.model.predict(obs)
            result.metrics = dict(self.model.last_metrics)
            # Passive observations only update history, even if the driver engages mid-frame.
            if not observing:
                result.prediction = output
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"[:600]
        result.metrics["planner_ms"] = 1000 * (perf_counter() - start)
        return result

    def worker(self):
        while (item := self.jobs.get()) is not None:
            self.results.put_nowait(self._evaluate(*item))
            del item  # Release the camera buffers before waiting for another job.

    def poll(self):
        try:
            result = self.results.get_nowait()
        except queue.Empty:
            return None
        self.busy_since = self.pending_frame = None
        return result

    def close(self):
        self.jobs.put(None, timeout=1)
        # Called after wheel disarming and BeamNG release. Don't tear CUDA down mid-kernel.
        self.thread.join()
