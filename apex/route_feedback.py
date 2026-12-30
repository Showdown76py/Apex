"""Fit route geometry to a visual path within the camera's road boundaries."""

from math import hypot, sqrt

import numpy as np

from .control import junction_feedback, turn_support
from .spring import DESIRES, X
from .types import BODY_HALF_WIDTH


def chord(path, reach):
    """Interpolate the first forward point a fixed distance from the axle."""
    distances = np.hypot(path[:, 0], path[:, 1])
    indices = np.flatnonzero(distances >= reach)
    if not len(indices) or indices[0] < 1:
        return None
    j = int(indices[0])
    lo, hi = distances[j - 1 : j + 1]
    if hi <= lo or not np.isfinite(path[: j + 1]).all() or np.any(np.diff(path[: j + 1, 0]) < 0.0):
        return None
    point = path[j - 1] + (path[j] - path[j - 1]) * ((reach - lo) / (hi - lo))
    return point if point[0] >= 0.5 * reach else None


def inside_camera(plan, point, residual, body_half):
    """Clip a lateral correction to the visible road, allowing for body width."""
    edges = np.asarray((plan.details or {}).get("edges", ()), float)
    if not (edges.shape == (2, 33) and np.isfinite(edges).all()):
        return None
    motion = getattr(plan, "camera_motion", None)
    if motion is not None:
        shift, rotation = motion
        x, y = shift + rotation @ point
        dx, dy = rotation[:, 1]
    else:
        x, y = point
        dx, dy = 0.0, 1.0
    if not 0.0 <= x <= X[-1] or not dy > 0.0:
        return None
    left, right = [np.interp(x, X, line) for line in edges]
    if left - right <= 2.0 * body_half:
        return None
    if not residual:
        return 0.0
    # A shift transverse to the current car can move longitudinally in the
    # captured frame. Limit to the first intersection with the measured
    # polyline, accounting for the changing station on bends.
    side = 1 if residual > 0 else -1
    line = edges[0 if side > 0 else 1]
    gap = side * ((left if side > 0 else right) - y) - body_half
    if gap <= 0.0:
        return 0.0
    end = x + residual * dx
    if not 0.0 <= end <= X[-1]:
        return None
    if abs(dx) < 1.0e-6:
        return side * min(abs(residual), gap / dy)
    knots = X[(X > min(x, end)) & (X < max(x, end))]
    previous = 0.0
    for station in [*(knots if end > x else knots[::-1]), end]:
        distance = (station - x) / dx
        next_gap = side * (np.interp(station, X, line) - y - distance * dy) - body_half
        if next_gap <= 0.0:
            return previous + (distance - previous) * gap / (gap - next_gap)
        previous, gap = distance, next_gap
    return residual


class TurnWindow:
    """Compare RGB forecasts of one exit in a common odometry frame.

    An image can lose the side road at the edge of the camera view. Use
    a better-supported recent forecast only while the current network
    still recognizes this turn and sees room on this side of the road.
    Never retain controls, speed, or an instruction across a new junction.
    """

    change = False

    def __init__(self, junction, left_traffic, unwind, *, visual_branch=False):
        self.junction = junction
        self.left_traffic = left_traffic
        self.unwind = unwind
        self.visual_branch = visual_branch
        self.reference = None

    def _branch(self, pose, plan, path, reach, base_k, confidence, body_half):
        """Resolve opposing steering and turn heads inside the visible fork.

        Intersect the preview chord with the finite receiving lane. Only a
        recognised turn with space in the current camera can change the
        command. This does not control the pedals or extrapolate an exit.
        """
        a, b, side = self.junction.incoming, self.junction.outgoing, self.junction.side
        lane = b.lane_offset(side, self.left_traffic)
        if (
            lane is None
            or b.lanes[0] != 1
            or a.direction @ b.direction <= 0.0
            or side * base_k > 0.0
            or side == (-1 if self.left_traffic else 1)
            and a.two_way
        ):
            return None
        direction = pose.rotation[:2, 0]
        if direction @ b.direction <= 0.0 or direction @ a.direction <= 0.0:
            return None
        pos = pose.pos[:2] - b.start
        normal = np.array([-b.direction[1], b.direction[0]])
        d = float(pos @ normal) - lane
        if abs(d) >= reach:
            return None
        along = sqrt(reach**2 - d**2)
        station = float(pos @ b.direction) + along
        if not 0.0 < station <= b.length:
            return None
        target = along * b.direction - d * normal
        lateral = float(direction[0] * target[1] - direction[1] * target[0])
        point = chord(path, reach)
        if side * lateral <= 0.0 or point is None or target @ direction < 0.5 * reach:
            return None
        # Compare displacements at the same chord. The road-edge check
        # starts from the innermost of the two predicted positions.
        arm = 0.5 * reach**2
        anchor = point.copy()
        anchor[1] = side * max(side * point[1], side * base_k * arm)
        delta = confidence * (lateral - base_k * arm)
        shift = inside_camera(plan, anchor, delta, body_half)
        if not shift:
            return None
        return dict(
            route_k=float(base_k + shift / arm),
            route_shift=float(shift),
            visual_branch=float(station),
            lane_change=False,
        )

    def adjust(self, pose, plan, near, local, wheelbase, base_k, body_half=BODY_HALF_WIDTH):
        side = self.junction.side
        code = 1 if side > 0 else 2
        state = (plan.details or {}).get("desire_state", ())
        if (
            len(state) <= code
            or not 0.5 < state[code] <= 1.0
            or plan.details.get("desire") != DESIRES[code]
            or pose.speed <= 0.0
        ):
            self.reference = None
            return None
        reach = hypot(wheelbase, 1.35 * pose.speed)
        if self.visual_branch:
            branch = self._branch(
                pose, plan, local[near:, :2], reach + wheelbase, base_k, state[code], body_half
            )
            if branch:
                self.reference = None
                return branch
        point = chord(local[near:, :2], reach)
        if point is None or (point[1] * side < 0.0 and base_k * side < 0.0):
            self.reference = None
            return None
        observed = turn_support(pose, plan.world[near:], self.junction, self.left_traffic)
        previous = self.reference
        if previous is not None:
            stamp, origin, world, score = previous
            age = pose.t - stamp
            travel = np.linalg.norm(pose.pos - origin)
            if not (0.0 <= age < self.unwind and travel < wheelbase and plan.t >= stamp):
                previous = self.reference = None
            else:
                score *= 1.0 - max(age / self.unwind, travel / wheelbase) ** 2
        if previous is None or observed >= score:
            if observed > 0.0 and side * point[1] > 0.0:
                self.reference = (plan.t, plan.origin.pos, plan.world, observed)
            return None
        if plan.t == stamp:
            return None
        path = pose.local(world)
        i = int(np.argmin(np.sum(path[:, :2] ** 2, axis=1)))
        if np.linalg.norm(path[i, :2]) > body_half:
            return None
        projected = chord(path[i:, :2], reach)
        if projected is None or side * projected[1] <= 0.0:
            return None
        # Apply the same corner and exit fit to the reprojected forecast
        # as to a current visual arc. Constrain it to the current RGB edges.
        k = 2.0 * projected[1] / reach**2
        fit = junction_feedback(
            pose,
            world[i:],
            self.junction,
            wheelbase,
            k,
            k,
            self.left_traffic,
            unwind_time=self.unwind,
            body_half_width=body_half,
            corner_clearance=True,
        )
        if not fit:
            return None
        delta = (fit["lane_k"] - base_k) * 0.5 * reach**2
        if side * delta <= 0.0:
            return None
        # Bound the extra curvature from the more restrictive of the
        # current forecast and the controller's already adjusted chord.
        anchor = point.copy()
        anchor[1] = side * max(side * point[1], side * base_k * 0.5 * reach**2)
        shift = inside_camera(plan, anchor, (score - observed) * state[code] * delta, body_half)
        if not shift:
            return None
        return dict(
            route_k=float(base_k + 2.0 * shift / reach**2),
            route_shift=float(shift),
            turn_evidence_s=float(age),
            lane_change=False,
        )


class Corridor:
    def __init__(
        self,
        edges,
        reach,
        decision,
        change,
        left_traffic,
        *,
        taper=None,
        lane_margin=False,
        hold_lane=False,
        single_lane=False,
    ):
        self.edges = edges
        self.reach = reach
        self.decision = decision
        self.change = change
        self.left_traffic = left_traffic
        self.taper = taper
        self.lane_margin = lane_margin
        self.single_lane = single_lane
        self.hold_lane = hold_lane

    def occupied_lane(self, pose, wheelbase, edge, body_half):
        """Carry a clearly occupied lane across samples of the same road.

        Derive its offset relative to the carriageway centre in lane widths.
        Refuse to infer a lane index across a change in road topology or
        if either axle overlaps a divider. An active lane request takes
        precedence and there is no persistence after any loss of evidence.
        """
        start = self.edges[0]
        along, opposing = start.lanes
        if (
            not self.hold_lane
            or along < 2
            or self.decision
            or self.taper
            or self.change
            or start.direction @ pose.rotation[:2, 0] <= 0.82
        ):
            return None
        for part in self.edges:
            if part.lanes != start.lanes or part.two_way != start.two_way:
                return None
            if part is edge:
                break
        normal = np.array([-start.direction[1], start.direction[0]])
        rear = float((pose.pos[:2] - start.start) @ normal) - start.lane_offset(
            0, self.left_traffic
        )
        front = rear + wheelbase * float(pose.rotation[:2, 0] @ normal)
        width = 2.0 * start.radius / (along + opposing)
        if width <= 2.0 * body_half:
            return None
        index = int(np.floor(rear / width + 0.5 * along))
        if not 0 <= index < along:
            return None
        offset = index - 0.5 * (along - 1)
        if max(abs(rear - width * offset), abs(front - width * offset)) + body_half > 0.5 * width:
            return None
        return float(offset)

    def narrowing(self, pose, plan, path, wheelbase, body_half):
        """Check the visual path at the entrance to a narrower carriageway.

        The ordinary lookahead point may still be on the wide part while the
        same prediction clips the shoulder at the merge. Intersect the actual
        prediction with the transverse line at the contraction. Never extend
        the model path or chase a point on a neighbouring ramp.
        """
        edge = self.taper
        if edge is None or len(path) < 2:
            return 0.0
        road_to_eye = pose.rotation[:2, :2].T
        axis = road_to_eye @ edge.direction
        if axis[0] <= 0.82:
            return 0.0
        start = road_to_eye @ (edge.start - pose.pos[:2])
        along = (path - start) @ axis
        indices = np.flatnonzero(along >= 0.0)
        if not len(indices) or indices[0] < 1:
            return 0.0
        j = indices[0]
        if not np.isfinite(path[: j + 1]).all() or np.any(np.diff(along[: j + 1]) < 0.0):
            return 0.0
        pt = path[j - 1] - (path[j] - path[j - 1]) * (along[j - 1] / (along[j] - along[j - 1]))
        distance = hypot(*pt)
        weight = 1.0 - abs(1.0 - distance / self.reach)
        if weight <= 0.0 or pt[0] < 0.5 * distance:
            return 0.0
        normal = np.array([-edge.direction[1], edge.direction[0]])
        cross = float((pt - start) @ (road_to_eye @ normal))
        middle = edge.lane_offset(0, self.left_traffic)
        margin = edge.radius / sum(edge.lanes) - body_half
        if margin <= 0.0 or abs(cross) > edge.radius + wheelbase:
            return 0.0
        delta = middle - cross
        if abs(delta) <= margin:
            return 0.0
        residual = (delta - margin**2 / delta) * axis[0] * weight
        shift = inside_camera(plan, pt, residual, body_half)
        if not shift:
            return 0.0
        return (
            shift * (self.reach**2 + wheelbase**2) / (max(distance, self.reach) ** 2 + wheelbase**2)
        )

    def adjust(self, pose, plan, near, local, wheelbase, base_k, body_half=BODY_HALF_WIDTH):
        """Correct the predicted lane intrusion at the lookahead point.

        A point on a circle tangent to the rear axle satisfies 2*y=k*r².
        Only the transverse residual of Springbok's own lookahead point
        contributes here. No prediction reaching that station means no fit.
        """
        if (
            self.decision
            and getattr(self.decision, "leaves_ring", False)
            and not self.decision.single_lane
            and not self.change
        ):
            # A visible lane divider blocks a correction toward a roundabout exit.
            probs = np.asarray((plan.details or {}).get("probs", ()), float)
            side = 1 if self.decision.side > 0 else 2
            if probs.shape != (4,) or not np.isfinite(probs[side]) or probs[side] >= 0.45:
                return None
        point = chord(local[near:, :2], self.reach)
        if point is None:
            return None
        world = pose.pos[:2] + pose.rotation[:2, :2] @ point
        best = None
        for edge in self.edges:
            v = world - edge.start
            station = float(v @ edge.direction)
            extra = max(-station, station - edge.length, 0.0)
            if extra > edge.radius:
                continue
            normal = np.array([-edge.direction[1], edge.direction[0]])
            cross = float(v @ normal)
            score = extra * extra + cross * cross
            if best is None or score < best[0]:
                best = (score, edge, normal, cross)
        if best is None:
            return None
        _, edge, normal, cross = best
        cos = float(normal @ pose.rotation[:2, 1])
        if cos <= 0.0 or abs(cross) > edge.radius + wheelbase:
            return None
        lanes, opposite = edge.lanes
        width = 2.0 * edge.radius / (lanes + opposite)
        if width <= 2.0 * body_half:
            return None
        centre = edge.lane_offset(0, self.left_traffic)
        space = 0.5 * width * lanes - body_half
        # With one lane on our side, penalize the projected displacement
        # continuously as it uses up the available body clearance. The gain
        # is dimensionless, approaches zero at the centre, and reaches 1/2
        # when the body would touch the boundary. Do not mix the individual
        # lanes on multi-lane roads or push through an upcoming fork.
        occupied = self.occupied_lane(pose, wheelbase, edge, body_half) if self.hold_lane else None
        if occupied is not None:
            delta = cross - (centre + width * occupied)
            margin = 0.5 * width - body_half
            goal = cross - delta * delta**2 / (delta**2 + margin**2)
        elif (
            self.lane_margin and lanes == 1 and (opposite or self.single_lane) and not self.decision
        ):
            delta = cross - centre
            goal = cross - delta * delta**2 / (delta**2 + space**2)
        else:
            goal = min(centre + space, max(centre - space, cross))
        if self.decision and (lanes == 1 or self.change):
            lane = edge.lane_offset(self.decision.side, self.left_traffic)
            weight = (
                1.0
                if self.change
                else min(1.0, max(0.0, 2.0 - self.decision.distance / self.reach))
            )
            goal += weight * (lane - goal)
        residual = (goal - cross) * cos
        if self.taper is not None:
            taper = self.narrowing(pose, plan, local[near:, :2], wheelbase, body_half)
            if taper * residual >= 0.0 and abs(taper) > abs(residual):
                # Respect the occupied carriageway at both stations.
                residual = (
                    min(centre + space - cross, max(centre - space - cross, taper / cos)) * cos
                )
        # Do not shift the visual plan beyond its own drivable envelope.
        shift = inside_camera(plan, point, residual, body_half)
        if shift is None or abs(shift) < 1.0e-5:
            return None
        k = base_k + 2.0 * shift / (self.reach**2 + wheelbase**2)
        return dict(
            route_k=float(k),
            route_shift=float(shift),
            lane_change=self.change,
            occupied_lane=occupied,
        )


class CrossingApproach:
    """Check the forecast front axle against the divider before a turn.

    Use only the portion of the approach upstream of the near boundary
    of the crossing road. The visual arc may then traverse opposing lanes.
    No stop, steering reversal or additional turn can originate here.
    """

    change = False

    def __init__(self, junction, reach, left_traffic):
        self.junction = junction
        self.reach = reach
        self.left_traffic = left_traffic

    def adjust(self, pose, plan, near, local, wheelbase, base_k, body_half=BODY_HALF_WIDTH):
        j = self.junction
        a, b, side = j.incoming, j.outgoing, j.side
        if (
            side != (-1 if self.left_traffic else 1)
            or side * base_k <= 0.0
            or not a.two_way
            or min(a.lanes) <= 0
            or b.lanes[0] <= 0
        ):
            return None
        width = 2.0 * a.radius / sum(a.lanes)
        if width <= 2.0 * body_half:
            return None
        normal = np.array([-a.direction[1], a.direction[0]])
        out_normal = np.array([-b.direction[1], b.direction[0]])
        sine = -side * float(a.direction @ out_normal)
        forward = pose.rotation[:2, 0]
        if (
            sine <= 0.0
            or a.direction @ forward <= 0.0
            or b.direction @ forward > a.direction @ forward
        ):
            return None
        front = pose.pos[:2] + wheelbase * forward
        before = side * float((front - b.start) @ out_normal) - b.radius
        # A long junction connector has its own route geometry.
        if (
            before <= 0.0
            or np.linalg.norm(b.start - a.start - a.direction * a.length) > a.radius + b.radius
        ):
            return None
        reach = min(self.reach, before / sine)
        path = local[near:, :2]
        point = chord(path, reach)
        back = chord(path, max(0.5 * reach, reach - wheelbase))
        if point is None or back is None or side * point[1] <= 0.0:
            return None
        tangent = point - back
        length = hypot(*tangent)
        if not length > 0.0:
            return None
        nose = point + wheelbase * tangent / length
        delta = pose.pos[:2] + pose.rotation[:2, :2] @ nose - a.start
        station = float(delta @ a.direction)
        cross = float(delta @ normal)
        if not 0.0 <= station <= a.length or abs(cross) > a.radius:
            return None
        lane = a.lane_offset(side, self.left_traffic)
        intrusion = side * (cross - lane) + body_half - 0.5 * width
        if intrusion <= 0.0:
            return None
        correction = -side * intrusion * float(normal @ pose.rotation[:2, 1])
        shift = inside_camera(plan, nose, correction, body_half)
        if shift is None or side * shift >= 0.0:
            return None
        # For a tangent rear arc, front displacement at s is approximately
        # k*(s²+2*wheelbase*s)/2. Regularize with a wheelbase and taper the
        # weight as the available approach shrinks. At most straighten.
        gain = reach / self.reach
        dk = min(abs(base_k), 2.0 * abs(shift) / (reach + wheelbase) ** 2)
        return dict(
            route_k=float(base_k - side * gain * dk),
            route_shift=float(shift),
            crossing_intrusion=float(intrusion),
            lane_change=False,
        )


class TurnExit:
    """Resolve the receiving lane beyond a channelized turn.

    Follow only the single unbranched link leading to a wider carriageway.
    A tie, an opposing lane or a new decision invalidates the association.
    The route node list also scopes the correction to this particular exit.
    """

    def __init__(self, nodes, road, side):
        self.nodes, self.road, self.side = nodes, road, side

    @classmethod
    def from_route(cls, nav):
        if not nav.last_pulse:
            return None
        node = nav.last_pulse[0]
        junction = nav.junctions.get(node)
        if not junction or node not in nav.route or junction.incoming.lanes[0] != 1:
            return None
        tail = nav.route[nav.route.index(node) :]
        side = junction.side
        for i, (a, b) in enumerate(zip(tail, tail[1:])):
            if nav.roads.links[a] != [b]:
                return None
            e = nav.roads.section(a, b)
            if not e or e.two_way or e.lanes[1] or e.direction @ junction.outgoing.direction <= 0.0:
                return None
            if e.lanes[0] > 1:
                if not i:
                    return None
                normal = np.array([-e.direction[1], e.direction[0]])
                # The connector should approach from the turn side. Do not
                # guess a lane if it arrives on the other side of the road.
                if side * ((nav.roads.points[tail[i - 1], :2] - e.start) @ normal) <= 0.0:
                    return None
                nodes = set(tail[: i + 1])
                # Include the single-exit pocket, even when the map has
                # sampled it as several edges of the same manoeuvre.
                before = nav.route[: nav.route.index(node)]
                following = node
                for other in reversed(before):
                    if nav.maneuvers.get(other, (None,))[0] != node or nav.roads.links[other] != [
                        following
                    ]:
                        break
                    nodes.add(other)
                    following = other
                return cls(frozenset(nodes), e, side)
            if e.lanes[0] != 1:
                return None
        return None

    def at(self, pose, previous, reach, left_traffic, wheelbase=0.0, body_half=BODY_HALF_WIDTH):
        if previous not in self.nodes:
            return None
        road = self.road
        along = (pose.pos[:2] - road.start) @ road.direction
        if not -2.0 * (reach + wheelbase) < along < min(road.length, reach):
            return None
        cos = float(road.direction @ pose.rotation[:2, 0])
        if cos <= 0.0:
            return None
        normal = np.array([-road.direction[1], road.direction[0]])
        cross = float((pose.pos[:2] - road.start) @ normal)
        lane = road.lane_offset(self.side, left_traffic)
        half = road.radius / road.lanes[0]
        # Already established in a different lane. Returning across the
        # divider here would require another deliberate lane change.
        if along >= 0.0 and (lane - cross) * self.side >= half + body_half:
            return None
        return ReceivingLane(self, reach, lane, half, normal)


class ReceivingLane:
    change = False

    def __init__(self, exit, reach, lane, half, normal):
        self.exit, self.reach = exit, reach
        self.lane, self.half, self.normal = lane, half, normal

    def action_residual(self, pose, plan, point, wheelbase, base_k):
        """Keep the useful part of the network action on an angled merge.

        A short diagonal inside the turn can pull the fitted path toward
        the other lane. If the action already asks to turn more, interpolate
        back toward it, only up to the tangent of our receiving lane.
        """
        action = getattr(plan, "action", None)
        road, side = self.exit.road, self.exit.side
        if action is None or point[1] * side <= 0.0 or side * base_k < 0.0:
            return 0.0
        action_k = -action[0] / max(pose.speed, 2.5) ** 2
        if side * (action_k - base_k) <= 0.0:
            return 0.0
        r = pose.pos[:2] - road.start
        d = float(r @ self.normal) - self.lane
        fwd = pose.rotation[:2, 0]
        sine = -float(fwd @ self.normal)
        if side * d <= 0.0 or side * sine <= 0.0:
            return 0.0
        angle = 1.0 - float(fwd @ road.direction)
        if angle <= 0.0:
            return 0.0
        # Only a tangent ending on the exit or on its final approach
        # can constrain the blend. Avoid the singularity at alignment.
        station = float(r @ road.direction) + sine * d / angle
        if not -self.reach <= station <= road.length:
            return 0.0
        diff = d * (angle - d * base_k) / (d * d + wheelbase**2)
        dk = side * max(0.0, min(side * diff, side * (action_k - base_k)))
        return 0.5 * dk * (self.reach**2 + wheelbase**2)

    def adjust(self, pose, plan, near, local, wheelbase, base_k, body_half=BODY_HALF_WIDTH):
        point = chord(local[near:, :2], self.reach)
        if point is None or self.half <= body_half:
            return None
        road = self.exit.road
        world = pose.pos[:2] + pose.rotation[:2, :2] @ point
        station = float((world - road.start) @ road.direction)
        if station > road.length:
            return None
        delta = float(self.lane - (world - road.start) @ self.normal)
        margin = self.half - body_half

        # Aim farther inside the lane as the squared predicted error
        # exceeds the squared clearance. Merely touching the line at the
        # preview station leaves no room for the steering to unwind.
        def correction(error):
            return error - margin * margin / error if abs(error) > margin else 0.0

        intrusion = correction(delta)
        # A rear axle in the lane can still put a front wheel across the
        # divider. Estimate the vehicle heading at the forecast station
        # from the visual chord one wheelbase long. Minimize the larger of
        # the two errors, without chasing the opposite half of the lane.
        prev = chord(local[near:, :2], self.reach - wheelbase * 0.5)
        nxt = chord(local[near:, :2], self.reach + wheelbase * 0.5)
        if prev is not None and nxt is not None:
            ds = pose.rotation[:2, :2] @ (nxt - prev)
            length = hypot(*ds)
            if length > 0.0 and ds @ road.direction > 0.0:
                # The leading axle reaches the receiving lane before the
                # rear axle. Phase in its correction at its own station.
                station += wheelbase * float(ds @ road.direction) / length
                front = delta - wheelbase * float(ds @ self.normal) / length
                nose = correction(front)
                if nose * delta > 0.0 and abs(nose) > abs(intrusion):
                    intrusion = np.sign(delta) * min(abs(nose), abs(delta))
        # Activate as the forecast reaches the merge. Leave the visual
        # prediction untouched when the body already fits in the exit lane.
        weight = min(1.0, max(0.0, 1.0 + station / self.reach))
        axis = float(self.normal @ pose.rotation[:2, 1])
        displacement = weight * intrusion * axis if axis * axis > 0.5 else 0.0
        retained = self.action_residual(pose, plan, point, wheelbase, base_k)
        if retained * displacement >= 0.0 and abs(retained) > abs(displacement):
            displacement = retained
        shift = inside_camera(plan, point, displacement, body_half)
        if shift is None or abs(shift) < 1.0e-5:
            return None
        k = base_k + 2.0 * shift / (self.reach**2 + wheelbase**2)
        return dict(
            route_k=float(k),
            route_shift=float(shift),
            lane_change=False,
            exit_error=delta,
            exit_side=self.exit.side,
        )


class Channel:
    """Local curvature of a single, physically separated through lane.

    Intersections with multiple lanes or opposing traffic have no known
    crossing path. Do not extrapolate their road axes into a turning lane.
    """

    def __init__(self, edges, turns):
        self.edges, self.turns = edges, turns

    @classmethod
    def from_route(cls, nav, prior=None):
        edges, turns = [], []
        at = 0.0
        if prior and prior.lanes != (1, 0):
            prior = None
        start = nav.previous
        for node in nav.route:
            e = nav.roads.section(start, node)
            if (
                not e
                or e.lanes != (1, 0)
                or e.two_way
                or (start, node) in getattr(nav, "through_lanes", {})
            ):
                break
            if prior is not None:
                u, v = prior.direction, e.direction
                span = prior.length * u + e.length * v
                # Curvature of the circumcircle through three samples.
                length = hypot(*span)
                k = 2.0 * (u[0] * v[1] - u[1] * v[0]) / length if length > 0.0 else 0.0
                if abs(k) > 1.0e-6:
                    turns.append((at, 0.5 * min(prior.length, e.length), k, e))
            edges.append(e)
            start, prior, at = node, e, at + e.length
        return cls(edges, turns) if turns else None

    def preview(self, pose, reach, accel, jerk):
        first = self.edges[0]
        delta = pose.pos[:2] - first.start
        station = float(delta @ first.direction)
        if (
            abs(delta[1] * first.direction[0] - delta[0] * first.direction[1])
            > first.radius + BODY_HALF_WIDTH
            or first.direction @ pose.rotation[:2, 0] <= 0.0
        ):
            return None
        # Back-propagate v² = a_lat / |k| to the present position, allowing
        # for the same jerk ramp as the actuator and for the speed loop lag.
        transition = pose.speed * (accel / jerk + 1.0 / 1.6)
        best, direction, exit_lane, entry = float("inf"), 0.0, None, 0.0
        for at, half, k, e in self.turns:
            if at + half < station:
                continue
            distance = max(0.0, at - half - station - transition)
            speed2 = accel / abs(k) + 2.0 * accel * distance
            if speed2 < best:
                best, direction = speed2, k
                exit_lane, entry = e, at - 2.0 * half - station
        if not direction or best > (pose.speed + accel * accel / jerk) ** 2:
            return None
        return Bend(self.edges, reach, sqrt(best), direction, exit_lane, entry)


class Bend:
    change = False

    def __init__(self, edges, reach, speed, curvature, exit_lane, entry):
        self.edges, self.reach = edges, reach
        self.speed, self.curvature = speed, curvature
        self.exit_lane, self.entry = exit_lane, entry
        self.receiving = None

    def target(self, pose):
        """First intersection of the chosen lane with the lookahead circle."""
        for edge in self.edges:
            delta = edge.start - pose.pos[:2]
            dot = float(delta @ edge.direction)
            disc = dot * dot + self.reach**2 - float(delta @ delta)
            if disc < 0.0:
                continue
            x = sqrt(disc) - dot
            if 0.0 <= x <= edge.length:
                return (delta + x * edge.direction) @ pose.rotation[:2, :2], edge.radius
        return None

    def adjust(self, pose, plan, near, local, wheelbase, base_k, body_half=BODY_HALF_WIDTH):
        point = chord(local[near:, :2], self.reach)
        if point is None or inside_camera(plan, point, 0.0, body_half) is None:
            return None
        update = dict(
            route_k=float(base_k),
            route_shift=0.0,
            lane_change=False,
            bend_speed=self.speed,
            bend_curvature=float(self.curvature),
        )
        target, error = self.target(pose), 0.0
        if target is not None:
            lane, radius = target
            if lane[0] > 0.0 and radius > body_half:
                delta = lane[1] - point[1]
                margin = radius - body_half
                error = delta - min(margin, max(-margin, delta))
        # A polygonal link through a bend has a corner at the apex. Waiting
        # to reach that corner before turning puts the axle outside the exit.
        # A circle tangent to that exit satisfies k*d = 1 - cos(theta).
        # Use the constraint only when the visual plan already turns towards
        # the exit. A finite target and camera edges are required.
        road = self.exit_lane
        normal = np.array([-road.direction[1], road.direction[0]])
        cross = float((pose.pos[:2] - road.start) @ normal)
        forward = pose.rotation[:2, 0]
        sine = float(-forward @ normal)
        if (
            cross * self.curvature > 0.0
            and sine * self.curvature > 0.0
            and point[1] * self.curvature > 0.0
        ):
            angle = 1.0 - float(road.direction @ forward)
            # Regularize the fit over the wheelbase as the exit is reached.
            k_arc = (cross * angle + wheelbase**2 * base_k) / (cross**2 + wheelbase**2)
            station = float((pose.pos[:2] - road.start) @ road.direction)
            if (
                k_arc * self.curvature > 0.0
                and -road.radius <= station + sine / k_arc <= road.length + road.radius
            ):
                visible = min(1.0, abs(point[1]) / body_half)
                w = visible * min(1.0, max(0.0, 1.0 - self.entry / self.reach))
                error += w * (0.5 * self.reach**2 * (k_arc - base_k) - error)
                update.update(tangent_k=float(k_arc), tangent_weight=w)
        shift = inside_camera(plan, point, error, body_half)
        k = base_k + 2.0 * shift / self.reach**2
        update.update(route_k=float(k), route_shift=float(shift))
        if self.receiving is not None:
            # The front axle can reach the exit during a bend. Keep its speed limit and apply
            # the stronger of the two compatible corrections once.
            merge = self.receiving.adjust(pose, plan, near, local, wheelbase, base_k, body_half)
            if (
                merge
                and merge["route_shift"] * shift >= 0.0
                and abs(merge["route_k"] - base_k) > abs(k - base_k)
            ):
                update.update(merge)
        return update
