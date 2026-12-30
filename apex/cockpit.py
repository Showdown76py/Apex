"""Short-lived local driving inputs and the simulated car's own indicators."""

from dataclasses import dataclass
from math import isfinite
from threading import Lock
from time import perf_counter, time

from .control import ROLLING_GAIN, SPEED_FEEDBACK, Command
from .guidance import lane_evidence
from .spring import DESIRES
from .types import MAX_DRIVE_ACCEL


@dataclass(frozen=True)
class Touch:
    gesture: int = 0
    kind: str = "release"
    steer: float = 0.0
    drive: float = 0.0


class TouchPad:
    """One local gesture at a time. Never queue steering samples behind UI events."""

    ttl = 0.24
    speed_limit = 20.0 / 3.6
    # Leave 0.1 km/h for the delay between the speed sample and brake response.
    speed_margin = 0.1 / 3.6

    def __init__(self):
        self.lock = Lock()
        self.latest = Touch()
        self.sequence = -1
        self.expires = self.blocked = 0
        self.manual = False
        self.joystick_gas = None
        self.horn = False
        self.direction = 0
        self.gesture = None

    def receive(self, data):
        if not isinstance(data, dict):
            raise ValueError
        kind = data.get("action")
        start, seq, stamp = (data.get(k) for k in ("id", "seq", "sent"))
        x, y = data.get("x", 0), data.get("y", 0)
        if (
            kind not in ("joystick", "boost", "brake", "horn", "release")
            or any(type(n) is not int or n < 0 for n in (start, seq, stamp))
            or any(type(n) not in (int, float) or not -1 <= n <= 1 for n in (x, y))
            or kind != "joystick"
            and (x or y)
        ):
            raise ValueError
        with self.lock:
            now = perf_counter()
            age = time() - stamp / 1000.0
            if (
                start > stamp + 50
                or abs(age) > 1.0
                or start <= self.blocked
                or start < self.latest.gesture
                or start == self.latest.gesture
                and seq <= self.sequence
            ):
                return False
            if kind != "release" and (
                not -0.05 <= age < self.ttl
                or (
                    start == self.latest.gesture
                    and (self.expires < now or kind != self.latest.kind)
                )
            ):
                return False
            self.latest = Touch(start, kind, -float(x), float(y))
            self.sequence = seq
            self.expires = now + self.ttl - max(0.0, age)
            if kind == "release":
                self.blocked = start
            return True

    def cancel(self):
        with self.lock:
            self.blocked = max(self.blocked, self.latest.gesture, int(time() * 1000))
            self.latest = Touch()

    def sample(self):
        with self.lock:
            if perf_counter() >= self.expires:
                self.blocked = max(self.blocked, self.latest.gesture)
                self.latest = Touch()
            return self.latest

    def _limit_pedal(self, requested, pose, tracker, sign):
        # Taper the driver's request as we approach the limit. On a descent
        # the same bound can call for braking even with the stick held up.
        speed = abs(pose.speed)
        headroom = self.speed_limit - self.speed_margin - speed
        demand = max(-MAX_DRIVE_ACCEL, headroom * SPEED_FEEDBACK)
        if tracker.drive:
            grade = sign * float(pose.rotation[2, 0]) if tracker.grade_compensation else 0.0
            ceiling = tracker.drive.pedal(speed, demand, grade, tracker.brake_gain)
        else:
            ceiling = demand / (ROLLING_GAIN if demand > 0 else tracker.brake_gain)
        if speed >= self.speed_limit:
            ceiling = min(0.0, ceiling)
        return max(-1.0, min(requested, ceiling))

    def read(self, sup, beam, wheel, pose, sensor):
        touch = self.sample()
        self.joystick_gas = None
        horn = touch.kind == "horn"
        if horn != self.horn:
            beam.honk(horn)
            self.horn = horn
        if touch.kind == "boost" and sup.planning:
            sup.pedal_request = 1.0
        if touch.kind not in ("joystick", "brake") or sup.revoked.is_set():
            if self.manual:
                beam.release()
                self.manual = False
                if not sup.owned:
                    sup.status = "Commandes relâchées"
            return None
        if sup.owned:
            sup.takeover("Commande manuelle du site", web_manual=True)
            sup.service(beam, wheel)
        if touch.gesture != self.gesture:
            self.gesture = touch.gesture
            self.direction = 1 if pose.speed > 0.1 else -1 if pose.speed < -0.1 else 0
            if touch.kind == "brake" and not self.direction:
                self.direction = -1 if sensor.gear < 0 else 1
        self.manual = True
        if touch.kind == "brake":
            sup.status = "Frein manuel"
            return Command(brake=1.0, intervention=sup.status)
        if not self.direction and touch.drive:
            self.direction = 1 if touch.drive > 0 else -1
        # An opposite motion brakes until release. A new gesture from rest
        # is required to shift, even if the driver keeps pulling the stick.
        sign = self.direction or (-1 if sensor.gear < 0 else 1)
        requested = sign * touch.drive
        self.joystick_gas = max(0.0, requested)
        drive = self._limit_pedal(requested, pose, sup.tracker, sign)
        sup.status = "Joystick · " + (
            "frein" if requested < 0 else "marche arrière" if sign < 0 else "marche avant"
        )
        return Command(touch.steer, max(0.0, drive), max(0.0, -drive), self.speed_limit, sup.status)


def adjacent_lane(nav, pose, plan, side, left_traffic=False):
    """Match the visible lane with a lane travelling in our direction."""
    if nav.conflict or plan is None or not lane_evidence(plan.details, side):
        return False
    edges = nav.sections()
    if not edges:
        return False
    edge = edges[0]
    along, opposite = edge.lanes
    if along < 2 or opposite < 0 or edge.direction @ pose.rotation[:2, 0] <= 0.0:
        return False
    width = 2.0 * edge.radius / (along + opposite)
    delta = pose.pos[:2] - edge.start
    offset = edge.direction[0] * delta[1] - edge.direction[1] * delta[0]
    outer = edge.lane_offset(side, left_traffic)
    return bool(width > 0.0 and side * (outer - offset) > width * 0.5)


class Indicators:
    """Lamps and requests are distinct. A lit lamp never feeds back into policy."""

    def __init__(self):
        self.manual = self.auto = self.suppressed = 0
        self.pending = None
        self.notice = ""
        self.change = self.predicted = None
        self.serial = 0
        self.route_version = self.issued = None

    def select(self, side, sensor, pose, sup, beam):
        self.pending = self.change = None
        self.notice = ""
        if sensor.indicators == 3:
            self.notice = "Feux de détresse actifs"
            return
        if self.auto:
            self.suppressed = self.auto
        self.auto = self.manual = 0
        beam.indicate(side)
        self.issued = pose.t
        if not side:
            return
        self.manual = side
        if not sup.planning:
            return
        self.route_version = sup.nav.route_version
        if pose.speed > 0 and adjacent_lane(sup.nav, pose, sup.plan, side, sup.left_traffic):
            self.serial += 1
            self.pending = (side, pose.t, self.serial)
            self.notice = "Changement demandé · angle mort non visible"
        else:
            self.notice = "Clignotant seul · voie voisine non confirmée"

    def request(self, sup, pose, code, key):
        """One user-initiated laneChange pulse, never a steering setpoint."""
        if self.pending:
            side, stamp, serial = self.pending
            self.pending = None
            if (
                not code
                and sup.planning
                and self.manual == side
                and self.route_version == sup.nav.route_version
                and pose.speed > 0.0
                and 0 <= pose.t - stamp <= sup.max_age
                and adjacent_lane(sup.nav, pose, sup.plan, side, sup.left_traffic)
            ):
                self.change = (side, pose.t)
                return DESIRES.index("laneChangeLeft" if side == 1 else "laneChangeRight"), (
                    "touch",
                    serial,
                )
            self.notice = "Clignotant seul · manœuvre indisponible"
        return code, key

    def automatic(self, sup, pose, details):
        # The route provides advance notice. The network's own classifications
        # can also keep a manoeuvre lit after the one-frame desire pulse.
        name = details.get("desire", "none")
        probs = details.get("desire_state", ())
        inferred = 0
        if len(probs) >= 5 and all(isfinite(x) for x in probs):
            best = max(range(len(probs)), key=probs.__getitem__)
            if best in (1, 2, 3, 4) and probs[best] > 0.5:
                inferred = 1 if best in (1, 3) else -1
        if not self.predicted or self.predicted[0] != inferred:
            self.predicted = (inferred, pose.t)
        if name in DESIRES[1:5]:
            return 1 if name.endswith("Left") else -1
        if name in ("keepLeft", "keepRight"):
            return 1 if name == "keepLeft" else -1
        if self.auto and sup.nav.route and (fork := sup.nav.fork(pose)) and fork.side == self.auto:
            if 0.0 < fork.distance <= 4.0 * pose.speed:
                return self.auto
        return inferred if pose.t - self.predicted[1] >= 0.15 else 0

    def update(self, sup, sensor, pose, beam):
        actual = {1: 1, 2: -1}.get(sensor.indicators, 0)
        if self.issued is not None and 0 <= pose.t - self.issued < 0.08:
            return
        if sensor.indicators == 3:
            self.manual = self.auto = self.suppressed = 0
            self.pending = self.change = self.predicted = None
            self.notice = ""
            return
        if not sup.planning or self.route_version != sup.nav.route_version:
            self.change = self.pending = self.predicted = None
            self.suppressed = 0
            self.notice = ""
            self.route_version = sup.nav.route_version
        details = (sup.plan.details or {}) if sup.plan is not None else {}
        # A late frame is not evidence that a manoeuvre has ended.
        if sup.planning and not details and getattr(sup, "gap_since", None) is not None:
            return
        desired = self.automatic(sup, pose, details) if sup.planning and details else 0
        if self.manual:
            if actual != self.manual:
                self.manual = 0
                self.notice = ""
                self.change = self.pending = None
                self.suppressed = desired
            elif self.change:
                # Same probability and completion window as openpilot's
                # DesireHelper. This only cancels the lamps, never adds torque.
                side, start = self.change
                probs = details.get("desire_state", ())
                elapsed = pose.t - start
                if (
                    elapsed >= 10.0
                    or elapsed >= 0.5
                    and len(probs) > 4
                    and probs[3] + probs[4] < 0.02
                ):
                    self.select(0, sensor, pose, sup, beam)
                    self.suppressed = desired
            return
        if self.auto and actual != self.auto:
            self.suppressed, self.auto = self.auto, 0
        if not self.auto and actual:
            return  # native driver input
        if self.suppressed != desired:
            self.suppressed = 0
        if desired == self.suppressed:
            desired = 0
        if desired != self.auto:
            beam.indicate(desired, automatic=True)
            self.issued = pose.t
            self.auto = desired
