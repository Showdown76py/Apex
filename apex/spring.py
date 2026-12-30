"""Adapter for the fused openpilot 1.0 Springbok graph. BeamNG simulation only."""

import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .spring_runtime import COMPACT_STRIDE, INPUTS, MODEL_HZ, OUTPUTS
from .types import Prediction

OPENPILOT = Path(__file__).resolve().parents[1] / ".artifacts" / "openpilot"
VIEWS = ("narrow", "wide")
T = 10.0 * (np.arange(33) / 32.0) ** 2
X = 192.0 * (np.arange(33) / 32.0) ** 2
MODEL_DT = 1.0 / MODEL_HZ
# The encoder reads the current frame and the one four ticks earlier.
IMAGE_PAIR_TICKS = 1 + COMPACT_STRIDE
LONG_SMOOTH_SECONDS = 0.3
LONGITUDINAL_SOURCES = ("action", "trajectory", "mean")
DESIRES = (
    "none",
    "turnLeft",
    "turnRight",
    "laneChangeLeft",
    "laneChangeRight",
    "keepLeft",
    "keepRight",
)


def longitudinal_horizon(delay=0.2):
    """Include frame capture, the sample midpoint and longitudinal smoothing."""
    return delay + MODEL_DT * 1.5 + LONG_SMOOTH_SECONDS


@dataclass(frozen=True)
class Sample:
    t: float
    images: dict
    epoch: int
    desire: int = 0
    maneuver: tuple | None = None
    standstill: bool = False
    approaching: bool = False
    observing: bool = False


def calibrated(images):
    """Crop aligned BeamNG camera views to the two Springbok input windows."""
    # The model's principal points are at y=47.6 and y=151.8. Nearest sampling
    # rounds their offsets from the camera center (y=210) to 162 and 58 rows.
    out = {}
    for key, offset in zip(VIEWS, (162, 58)):
        rgb = images[key]
        if rgb.dtype != np.uint8 or rgb.shape not in ((420, 512, 3), (256, 512, 3)):
            raise ValueError(f"{key} : résolution ou format incorrect")
        out[key] = rgb[offset : offset + 256] if len(rgb) == 420 else rgb
    return out


def pack(images):
    """Match tinygrad 9ae5c0b frames_to_tensor, including Y01/Y10 order."""
    result = np.empty(*INPUTS["new_img"])
    for i, key in enumerate(VIEWS):
        planes = cv2.cvtColor(images[key], cv2.COLOR_RGB2YUV_I420)
        y = planes[:256]
        result[i, 0], result[i, 1] = y[::2, ::2], y[1::2, ::2]
        result[i, 2], result[i, 3] = y[::2, 1::2], y[1::2, 1::2]
        result[i, 4:] = planes[256:].reshape(2, 128, 256)
    return result


def from_plan(speed, acceleration, delay):
    """openpilot drive_helpers.get_accel_from_plan on the full time grid."""
    if len(speed) != len(T) or not np.isfinite(delay) or delay <= 0.0:
        raise ValueError("Échantillonnage de la trajectoire invalide")
    # Linear extrapolation below MIN_STABLE_DELAY cancels in the quotient.
    t = max(0.3, float(delay))
    return float(2.0 * (np.interp(t, T, speed) - float(speed[0])) / t - acceleration)


def mean_acceleration(speed, action_t):
    """Use the predicted speed difference around actuation to cancel any speed offset."""
    if not 0.0 < 2.0 * action_t <= T[-1] or np.shape(speed) != T.shape:
        raise ValueError("Horizon de vitesse invalide")
    return float((np.interp(2.0 * action_t, T, speed) - speed[0]) / (2.0 * action_t))


def _rear_axle_path(plan, lever):
    """Convert device positions (forward/right/down) to rear-axle positions (forward/left/up)."""
    xyz = (plan[:, :3].astype(float) - plan[0, :3]) * (1.0, -1.0, -1.0)
    # The sensor sits ahead of the axle and follows a different arc in turns.
    yaw = plan[:, 11] - plan[0, 11]
    xyz[:, 0] += lever * (1 - np.cos(yaw))
    xyz[:, 1] += lever * np.sin(yaw)
    return xyz


def _details(parsed, plan, desire, pulse, count, lever):
    # Velocity and yaw rate stay in the model frame on the same time grid.
    details = dict(
        desire=DESIRES[desire],
        pulse=pulse,
        history=count,
        camera_lever=lever,
        image_pair_complete=count >= IMAGE_PAIR_TICKS,
        forecast_x=float(plan[-1, 0]),
        speed=plan[:, 3].tolist(),
        yaw_rate=plan[:, 14].tolist(),
        lanes=(-parsed["lane_lines"][0, :, :, 0]).round(4).tolist(),
        probs=parsed["lane_lines_prob"][0, 1::2].tolist(),
        edges=(-parsed["road_edges"][0, :, :, 0]).round(4).tolist(),
        lead_prob=parsed["lead_prob"][0].tolist(),
        desire_state=parsed["desire_state"][0].tolist(),
    )
    # Keep the original display fields for older readers.
    for key, name in (("lead", "lead_xy"), ("lead_stds", "lead_xy_std")):
        if key in parsed:
            xy = np.asarray(parsed[key])[0, 0, 0, :2]
            if np.isfinite(xy).all():
                details[name] = xy.tolist()
    if "lead" in parsed:
        leads = np.asarray(parsed["lead"])[0, :2]
        if leads.shape == (2, 6, 4) and np.isfinite(leads).all():
            details["leads"] = [
                dict(x=float(lead[0, 0]), v=float(lead[0, 2]), a=lead[:, 3].tolist())
                for lead in leads
            ]
    return details


def _longitudinal(plan, raw, action_t, source, details):
    """Select the configured acceleration while recording the alternative readouts."""
    if source not in LONGITUDINAL_SOURCES:
        raise ValueError("Source longitudinale Springbok invalide")
    if action_t is None:
        if source != "action":
            raise ValueError("Horizon longitudinal Springbok manquant")
        return raw

    speed = plan[:, 3]
    derived = from_plan(speed, float(plan[0, 6]), action_t)
    details.update(direct_long_accel=raw, plan_long_accel=derived, longitudinal_source=source)
    if source == "trajectory":
        return derived
    if source == "mean":
        mean = mean_acceleration(speed, action_t)
        details["mean_long_accel"] = mean
        return 0.5 * (raw + mean)
    return raw


def decode(parsed, desire, pulse, count, lever, *, action_t=None, longitudinal_source="action"):
    """Convert a parsed model output into a trajectory, actions and diagnostics."""
    plan = parsed["plan"][0]
    action = np.asarray(parsed["action"][0][:2], dtype=float)
    if (
        plan.shape != (len(T), 15)
        or action.shape != (2,)
        or not np.isfinite(plan).all()
        or not np.isfinite(action).all()
    ):
        raise ValueError("Prédiction Springbok invalide")
    xyz = _rear_axle_path(plan, lever)
    details = _details(parsed, plan, desire, pulse, count, lever)
    if action_t is not None:
        details["actuator_delay"] = float(action_t) - LONG_SMOOTH_SECONDS - MODEL_DT * 1.5
    longitudinal = _longitudinal(plan, float(action[1]), action_t, longitudinal_source, details)
    return Prediction(xyz, action=(float(action[0]), longitudinal), details=details)


def _openpilot_parser():
    """Load the pinned parser and check that its sampling grids match this adapter."""
    sys.path.insert(0, str(OPENPILOT))
    try:
        from openpilot.selfdrive.modeld.constants import ModelConstants
        from openpilot.selfdrive.modeld.parse_model_outputs import Parser
    finally:
        sys.path.pop(0)
    if not (
        np.allclose(T, ModelConstants.T_IDXS)
        and np.allclose(X, ModelConstants.X_IDXS)
        and ModelConstants.MODEL_RUN_FREQ == MODEL_HZ
    ):
        raise RuntimeError("Contrat openpilot incompatible")
    return Parser()


class Springbok:
    """Own recurrent state for a single stream of timestamped camera pairs."""

    image_tensor = staticmethod(pack)

    def __init__(
        self,
        *,
        runtime=None,
        right_hand_drive=False,
        lateral_delay=0.10,
        longitudinal_delay=0.20,
        camera_lever=1.85,
        realtime=False,
        longitudinal_source="action",
        retain_turn=False,
        current_only=False,
        **options,
    ):
        if longitudinal_source not in LONGITUDINAL_SOURCES:
            raise ValueError("Source longitudinale Springbok invalide")
        self.longitudinal_source = longitudinal_source
        if not isinstance(retain_turn, bool) and retain_turn not in ("standstill", "approach"):
            raise ValueError("Politique de rappel de virage inconnue")
        self.retain_turn = retain_turn
        if runtime is None:
            from .spring_runtime import SpringRuntime

            runtime = SpringRuntime(**options)
        self.runtime = runtime
        self.realtime = realtime
        self.current_only = realtime and current_only
        self.compact = bool(getattr(runtime, "compact", False))
        if self.compact and not self.current_only:
            raise ValueError("Le modèle compact nécessite le flux temps réel et current_only")
        self.parser = _openpilot_parser()
        self.camera_lever = camera_lever
        self.convention = np.array([[0, 1] if right_hand_drive else [1, 0]], np.float32)
        self.delays = np.array(
            [[lateral_delay + MODEL_DT * 1.5, longitudinal_horizon(longitudinal_delay)]], np.float32
        )
        if not np.isfinite(self.delays).all() or min(lateral_delay, longitudinal_delay) < 0:
            raise ValueError("Délais Springbok invalides")
        self.last_metrics = {}
        self.reset()

    def reset(self):
        r = self.runtime
        self.state = {k: np.zeros(r.input_shapes[k], r.input_dtypes[k]) for k in r.state_pairs}
        if self.realtime:
            from .cadence import Cadence

            self.cadence = Cadence(max_gap=0.25, compact=self.compact)
        self.prev_desire = self.count = 0
        self.last_maneuver = None
        self.last_t = self.epoch = None

    def predict(self, sample: Sample) -> Prediction:
        try:
            return self._predict(sample)
        except Exception:
            self.reset()
            raise

    def _pulse(self, sample, state):
        """Pulse a new maneuver once. Only a pending turn can be renewed."""
        code = sample.desire
        if not code or sample.maneuver is None:
            return code if code != self.prev_desire else 0
        if sample.maneuver != self.last_maneuver:
            return code
        # A long wait can outlive the policy queue. A second pulse during a
        # turn could look like a request to turn again at the next junction.
        renew = (
            self.retain_turn is True
            or (self.retain_turn == "standstill" and sample.standstill)
            or (self.retain_turn == "approach" and sample.approaching)
        )
        if renew and code in (1, 2) and not state["state_desire_q"][:, 0, code].any():
            return code
        return 0

    def _prepare_inputs(self, sample):
        if self.epoch != sample.epoch:
            self.reset()
        if (
            not self.realtime
            and self.last_t is not None
            and abs(sample.t - self.last_t - MODEL_DT) > 0.001
        ):
            raise ValueError("Horloge Springbok discontinue, mémoire effacée")
        if not np.isfinite(sample.t) or sample.desire not in range(len(DESIRES)):
            raise ValueError("Horodatage ou consigne invalide")
        if sample.observing:
            if sample.desire:
                raise ValueError("Une observation ne peut pas commander de manœuvre")
            self.prev_desire, self.last_maneuver = 0, None
            if self.realtime:
                self.cadence.forget_desires()
            else:
                self.state["state_desire_q"].fill(0)
        desire = np.zeros(*INPUTS["desire"])
        state = self.cadence.inputs(sample.t) if self.realtime else self.state
        pulse = self._pulse(sample, state)
        if pulse:
            desire[pulse] = 1.0
        feed = dict(
            state,
            new_img=self.image_tensor(sample.images),
            desire=desire,
            traffic_convention=self.convention,
            action_t=self.delays,
        )
        return feed, pulse

    def _advance_history(self, t, feed, raw):
        """Keep whole queues at fixed frequency, or timestamp just the newest samples."""
        if not self.realtime:
            self.state = {key: raw[name] for key, name in self.runtime.state_pairs.items()}
            return self.count + 1
        if self.current_only:
            hidden = raw["outputs"][:, self.runtime.output_slices["hidden_state"]]
            self.cadence.push_current(t, feed["new_img"], hidden, feed["desire"][None, :])
        else:
            self.cadence.push(t, raw)
        return self.cadence.history_count

    def _predict(self, sample):
        start = perf_counter()
        feed, pulse = self._prepare_inputs(sample)
        ready = perf_counter()
        if self.current_only:
            raw = {"outputs": self.runtime.current(feed)}
        else:
            raw = self.runtime.run(feed)
        ran = perf_counter()
        y = raw["outputs"]
        if y.shape != OUTPUTS["outputs"][0] or not np.isfinite(y).all():
            raise ValueError("Sortie Springbok vide ou non finie")
        # The parser modifies slices in place. Keep the recurrent features intact.
        parsed = self.parser.parse_outputs(
            {k: y[:, s].copy() for k, s in self.runtime.output_slices.items()}
        )
        history = self._advance_history(sample.t, feed, raw)
        out = decode(
            parsed,
            sample.desire,
            pulse,
            history,
            self.camera_lever,
            action_t=float(self.delays[0, 1]),
            longitudinal_source=self.longitudinal_source,
        )
        out.details["standstill"] = bool(sample.standstill)
        out.details["approaching"] = bool(sample.approaching)
        self.prev_desire, self.epoch, self.last_t = sample.desire, sample.epoch, sample.t
        if pulse:
            self.last_maneuver = sample.maneuver
        self.count += 1
        self.last_metrics = dict(
            prepare_ms=(ready - start) * 1000,
            inference_ms=(ran - ready) * 1000,
            parse_ms=(perf_counter() - ran) * 1000,
            frames=self.count,
        )
        return out
