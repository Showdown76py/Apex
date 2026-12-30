"""Track a route and time turn requests as the vehicle moves along it."""

from dataclasses import replace

import numpy as np

from .roads import GRAPH, Approach, Fork, Junction, RoadMap, Section, query, turn
from .types import BODY_HALF_WIDTH, MAX_DRIVE_ACCEL

__all__ = [
    "GRAPH",
    "Approach",
    "Fork",
    "Junction",
    "Navigator",
    "RoadMap",
    "Section",
    "query",
    "turn",
]


# Turn angles are measured between consecutive directed roads.
_TURN_ANGLE_DEG = 35.0
_REVERSAL_ANGLE_DEG = 145.0
_GUIDANCE_RANGE_M = 150.0


class Navigator:
    """Match the vehicle to its route and track upcoming turns and lane splits."""

    def __init__(
        self,
        roads=None,
        *,
        left_traffic=False,
        wheelbase=2.81,
        maneuver_cost=False,
        release_exits=False,
    ):
        self.roads = roads
        self.maneuver_cost = maneuver_cost
        self.release_exits = release_exits
        self._reverse_fix = None
        self.left_traffic = left_traffic
        self.wheelbase = wheelbase
        self.route = []
        self.previous = None
        self.destination = None
        self.blocked = set()
        self.offroad = None
        self.remaining = None
        self.direction = "Continue straight"
        self.next_turn = None
        self.turn_distance = None
        self.following_turn = None
        self.reroutes = 0
        self.turn_node = None
        self.maneuvers = {}
        self.junctions = {}
        self._forks = {}
        self.through_lanes = {}
        self._next_fork = self._approach = None
        self.last_pulse = None
        self.route_version = 0
        self.conflict = ""

    def finish(self):
        """End guidance on manual departure, keeping map and session counters."""
        self.route = []
        self.destination = self.previous = self.remaining = None
        self.blocked.clear()
        self._reverse_fix = None
        self.direction = "Continue straight"
        self.next_turn = self.turn_distance = self.following_turn = self.turn_node = None
        self._next_fork = self._approach = self.last_pulse = None
        self.maneuvers.clear()
        self.junctions.clear()
        self._forks.clear()
        self.through_lanes.clear()
        self.conflict = ""
        self.route_version += 1

    def road_ahead(self):
        """Yield the directed static route lazily, without manoeuvre labels."""
        if not self.route or not hasattr(self.roads, "section"):
            return
        a = self.previous
        for b in self.route:
            if a is not None:
                edge = self.through_lanes.get((a, b)) or self.roads.section(a, b)
                if edge is None:
                    return
                yield edge
            a = b

    def sections(self):
        """Adjacent directed edges only. No turn labels, signs or live objects."""
        if not self.route or not hasattr(self.roads, "section"):
            return ()
        nodes = self.route[:2]
        if self.previous is not None:
            nodes = [self.previous, *nodes]
        return tuple(
            edge
            for a, b in zip(nodes, nodes[1:])
            if (edge := self.through_lanes.get((a, b)) or self.roads.section(a, b)) is not None
        )

    def junction(self):
        """Keep the original branches through a turn, including a split junction."""
        if self.route and not self.conflict and self.last_pulse:
            node = self.last_pulse[0]
            if self.previous == node or node in self.route:
                return self.junctions.get(node)
        return None

    def before_turn(self, pose, node):
        """The front axle is still upstream of the selected cross street."""
        j = self.junctions.get(node)
        if not j or self.conflict or node not in self.route:
            return False
        b = j.outgoing
        front = pose.pos[:2] + self.wheelbase * pose.rotation[:2, 0] - b.start
        offset = b.direction[0] * front[1] - b.direction[1] * front[0]
        return bool(
            j.side * offset > b.radius and j.incoming.direction @ pose.rotation[:2, 0] > 0.0
        )

    def _exit_acquired(self, pose):
        """Release the turn once the car settles into its receiving lane.

        The distance to the next node depends on map sampling. Once the front
        axle clears the crossing, check that the body is inside the outgoing
        lane and its heading still fits a wheelbase beyond the front axle.
        Release once, so a later drift cannot reactivate the old turn.
        """
        if not self.last_pulse or self.previous != self.last_pulse[0]:
            return False
        j = self.junctions.get(self.previous)
        if not j or j.outgoing.lanes != (1, 1) or not j.outgoing.two_way:
            return False
        a, b = j.incoming, j.outgoing
        forward = pose.rotation[:2, 0]
        if forward @ b.direction <= max(0.0, float(forward @ a.direction)):
            return False
        arm = self.wheelbase * forward
        nose = pose.pos[:2] + arm - a.start
        if j.side * (a.direction[0] * nose[1] - a.direction[1] * nose[0]) <= a.radius:
            return False
        delta = pose.pos[:2] - b.start
        if not 0.0 <= delta @ b.direction < b.length:
            return False
        normal = np.array([-b.direction[1], b.direction[0]])
        rear = float(delta @ normal) - b.lane_offset(j.side, self.left_traffic)
        ahead = rear + 2.0 * float(arm @ normal)
        return bool(max(abs(rear), abs(ahead)) + BODY_HALF_WIDTH <= b.radius / sum(b.lanes))

    def preceding_junction(self):
        """The exit still under the car during two opposite, linked turns."""
        active = self.junction()
        prior = self.junctions.get(self.previous)
        if (
            active
            and prior
            and active.side != prior.side
            and prior.outgoing.same_axis(active.incoming)
        ):
            return prior
        return None

    def selected_branch(self, node, edge):
        split = self._forks.get(node)
        return bool(
            split
            and split.single_lane
            and split.outgoing.same_axis(edge)
            and len(self.roads.links[node]) == 2
        )

    def fork(self, pose):
        """A shallow split can require keeping a lane even on a curving road."""
        if not self.route or self.conflict:
            return None
        passed = self._forks.get(self.previous)
        if passed:
            edge = passed.outgoing
            station = float((pose.pos[:2] - edge.start) @ edge.direction)
            alt = passed.alternative
            separation = abs(
                station
                * (edge.direction[0] * alt.direction[1] - edge.direction[1] * alt.direction[0])
            )
            if (
                station <= edge.length
                and separation <= edge.radius + alt.radius
                and pose.rotation[:2, 0] @ edge.direction > 0.0
            ):
                return replace(passed, distance=-station)
        return self._at_pose(self._next_fork, pose)

    def _at_pose(self, advice, pose):
        """Progress between map updates, measured along the current segment."""
        if advice:
            travel = float((pose.pos[:2] - self._station) @ self._axis)
            return replace(advice, distance=advice.distance - travel)
        return None

    def approach(self, pose):
        """Current section only, including a multi-lane road before a short connector."""
        if not self.route or self.conflict or not self._approach:
            return None
        edge = self._approach.incoming
        pos = pose.pos[:2] - edge.start
        if (
            not 0.0 <= pos @ edge.direction < edge.length
            or pose.rotation[:2, 0] @ edge.direction <= 0.0
            or abs(pos[1] * edge.direction[0] - pos[0] * edge.direction[1]) > edge.radius
        ):
            return None
        return self._at_pose(self._approach, pose)

    def approach_lane(self, pose, left_traffic=False):
        """Advisory only. A map lane count cannot establish a clear blind spot."""
        approach = self.approach(pose)
        if not approach:
            return None
        edge = approach.incoming
        count, opposing = edge.lanes
        axis = edge.direction
        pos = pose.pos[:2] - edge.start
        width = 2.0 * edge.radius / (count + opposing)
        offset = float(pos @ np.array([-axis[1], axis[0]]))
        target = edge.lane_offset(approach.side, left_traffic)
        if abs(offset - edge.lane_offset(0, left_traffic)) >= 0.5 * width * count:
            return None
        return dict(
            side="left" if approach.side > 0 else "right",
            in_lane=bool(abs(offset - target) <= 0.5 * width),
        )

    def _through_split(self, previous, route, index):
        """Recover a continuous lane where a divided road branches off.

        Some maps join the *road axes* with a short dogleg. The incoming
        travel lane itself can be aligned with the single outgoing lane.
        Require a single approach, a real split, and agreement of both
        lane tangents, including body clearance through every map sample.
        Preserve the graph and route distances for matching and rerouting.
        """
        if index < 1:
            return None
        a, b = route[index - 1 : index + 1]
        before = route[index - 2] if index > 1 else previous
        roads = self.roads
        if set(roads.links[a]) - {before} != {b} or len(set(roads.links[b]) - {a}) != 2:
            return None
        entry = roads.section(before, a)
        link = roads.section(a, b)
        branch = roads.section(b, route[index + 1])
        if not (
            entry
            and link
            and branch
            and entry.lanes == link.lanes == (1, 1)
            and branch.lanes == (1, 0)
            and link.length <= 2.0 * (entry.radius + link.radius)
            and entry.direction @ link.direction > 0.0
            and entry.direction @ branch.direction > 0.0
            and turn(entry.direction, link.direction) * turn(link.direction, branch.direction) < 0.0
        ):
            return None
        normal = np.array([-entry.direction[1], entry.direction[0]])
        start = link.start + normal * entry.lane_offset(0, self.left_traffic)
        distance = 0.0
        for k in range(index, len(route) - 1):
            node, target = route[k : k + 2]
            edge = roads.section(node, target)
            if (
                not edge
                or edge.lanes != (1, 0)
                or edge.direction @ entry.direction <= 0.0
                or (k > index and roads.links[node] != [target])
            ):
                break
            if distance > 2.0 * (link.radius + edge.radius):
                break
            distance += edge.length
            span = edge.start - start
            along = float(span @ entry.direction)
            if along <= 0.0 or abs(normal @ span) > 0.5 * entry.radius - BODY_HALF_WIDTH:
                continue
            if (
                abs(span[0] * edge.direction[1] - span[1] * edge.direction[0])
                > edge.radius - BODY_HALF_WIDTH
            ):
                continue
            length = float(np.linalg.norm(span))
            direction = span / length
            side = np.array([-direction[1], direction[0]])
            nodes = route[index - 1 : k + 1]
            knots = roads.points[nodes, :2] - start
            stations = knots @ direction
            stations[0], stations[-1] = 0.0, length
            # A straight chord must remain within the mapped carriageway,
            # even if the roads look parallel at its two ends.
            half = min(
                0.5 * entry.radius,
                edge.radius,
                float(np.min(roads.widths[nodes] - np.abs(knots @ side))),
            )
            if half <= BODY_HALF_WIDTH or np.any(np.diff(stations) <= 0.0):
                continue
            return {
                (u, v): Section(start + s * direction, direction, float(t - s), half, False, (1, 0))
                for u, v, s, t in zip(nodes, nodes[1:], stations, stations[1:])
            }
        return None

    def _leaves_ring(self, previous, node, target, fork):
        """Recognize a tangential exit by following the *other* branch.

        A circle can meet its exit almost straight on. Require a closed,
        consistently turning one-way carriageway, not just a lane drop.
        Ambiguous continuations are not enough to classify a roundabout.
        """
        entry = fork.incoming
        outside = 1 if self.left_traffic else -1
        if (
            fork.side != outside
            or fork.outgoing.lanes != (1, 0)
            or fork.outgoing.two_way
            or entry.two_way
            or entry.lanes[1]
            or fork.alternative.lanes != entry.lanes
            or len(self.roads.links[node]) != 2
        ):
            return False
        seen = set()
        current = node
        while current not in seen:
            seen.add(current)
            next_edges = []
            for nxt in self.roads.links[current]:
                if current == node and nxt == target:
                    continue
                edge = self.roads.section(current, nxt)
                if (
                    edge
                    and not edge.two_way
                    and edge.lanes == entry.lanes
                    and entry.direction @ edge.direction > 0.0
                    and outside * turn(entry.direction, edge.direction) <= 0.0
                ):
                    next_edges.append((nxt, edge))
            if len(next_edges) != 1:
                return False
            nxt, entry = next_edges[0]
            if nxt == node:
                return current == previous
            current = nxt
        return False

    def _find_forks(self, previous, route):
        """Compare exits to each other. Both may bend the same way."""
        forks = {}
        for i, node in enumerate(route[:-1]):
            prev = route[i - 1] if i else previous
            target = route[i + 1]
            others = [j for j in self.roads.links[node] if j not in (prev, target)]
            if not others:
                continue
            entry = self.roads.section(prev, node)
            chosen = self.roads.section(node, target)
            if not entry or not chosen or not entry.lanes[0] or not chosen.lanes[0]:
                continue
            bend = abs(turn(entry.direction, chosen.direction))
            if bend > _TURN_ANGLE_DEG:
                continue
            # A side road beside several uninterrupted through lanes does
            # not require moving across them to stay on the main road.
            if bend < 5.0 and 2 <= entry.lanes[0] <= chosen.lanes[0]:
                continue
            choices = []
            for other in others:
                branch = self.roads.section(node, other)
                if (
                    branch
                    and branch.lanes[0]
                    and abs(turn(entry.direction, branch.direction)) <= 45.0
                ):
                    angle = turn(branch.direction, chosen.direction)
                    # The 45° criterion applies to each approach-to-exit
                    # change. In a Y both exits can qualify while their
                    # separation exceeds 45°.
                    if 5.0 <= abs(angle):
                        choices.append(Fork(entry, chosen, branch, 1 if angle > 0.0 else -1, 0.0))
            if len(choices) == 1:
                split = choices[0]
                if self._leaves_ring(prev, node, target, split):
                    forks[node] = replace(split, leaves_ring=True)
                    continue
                # A short, one-way link *inside* the junction can point to
                # the right of a through road and immediately cross it to
                # turn left (or vice versa). Its first few metres describe
                # neither a separate lane choice nor a missed exit.
                following = self.maneuvers.get(target)
                if (
                    following
                    and i + 2 < len(route)
                    and self.roads.links[target] == [route[i + 2]]
                    and chosen.length <= 4.0 * chosen.radius
                    and following[1] * split.side < 0.0
                ):
                    after = self.roads.section(target, route[i + 2])
                    if (
                        after
                        and turn(split.alternative.direction, after.direction) * split.side < 0.0
                    ):
                        continue
                forks[node] = split
        return forks

    def _divided_entries(self, previous, route):
        """A two-way road can divide into two separately drawn one-way ramps.

        Measure the turn up to the first merge. Otherwise a later fork can
        trigger a desire in the opposite direction before the splitter.
        """
        if not hasattr(self.roads, "in_degree"):
            return
        for i, node in enumerate(route[:-2]):
            prev = previous if i == 0 else route[i - 1]
            if set(self.roads.links[node]) != {prev, route[i + 1]}:
                continue
            if node in self.roads.links[route[i + 1]] or node in self.maneuvers:
                continue
            entry = self.roads.section(prev, node)
            if not entry or not entry.two_way or not all(entry.lanes):
                continue
            heading = entry.direction
            angle = 0.0
            for j in range(i, len(route) - 1):
                a, b = route[j : j + 2]
                if a in self.maneuvers or (j > i and self.roads.links[a] != [b]):
                    break
                edge = self.roads.section(a, b)
                if not edge or edge.two_way or not edge.lanes[0] or edge.lanes[1]:
                    break
                step = turn(heading, edge.direction)
                if abs(step) > _TURN_ANGLE_DEG or angle * step < 0.0:
                    break
                angle += step
                heading = edge.direction
                if self.roads.in_degree[b] > 1:
                    if _TURN_ANGLE_DEG < abs(angle) < _REVERSAL_ANGLE_DEG:
                        yield i, j, angle
                    break

    def _split_turns(self, route):
        """A channelized exit can turn in two shallow steps beside a through road."""
        for i, node in enumerate(route[:-2]):
            fork = self._forks.get(node)
            mid, end = route[i + 1 : i + 3]
            if not fork or node in self.maneuvers or mid in self.maneuvers:
                continue
            alternative = turn(fork.incoming.direction, fork.alternative.direction)
            if set(self.roads.links[mid]) - {node, end}:
                continue
            after = self.roads.section(mid, end)
            if not after or not after.lanes[0]:
                continue
            a = turn(fork.incoming.direction, fork.outgoing.direction)
            b = turn(fork.outgoing.direction, after.direction)
            if (
                a * fork.side <= 0.0
                or b * fork.side <= 0.0
                or not _TURN_ANGLE_DEG < abs(a + b) <= 70.0
            ):
                continue
            # A short exit and the circulating branch can still be nearly
            # parallel at the split. Compare the tangent *after* the second
            # bend too, provided there is no intermediate route choice.
            compact = fork.outgoing.length <= 4.0 * fork.outgoing.radius
            opposed = alternative * fork.side < 0.0 and (
                abs(a - alternative) > 45.0 or (compact and abs(a + b - alternative) > 45.0)
            )
            if opposed or (compact and abs(alternative) <= 5.0):
                yield i, i + 1, a + b

    def _lane_guidance(self, pose, distances):
        """Stop at the first decision. Never extend a turn lane across a lane drop."""
        self._next_fork = self._approach = None
        if self.previous is None or self.conflict or not hasattr(self.roads, "section"):
            return
        current = self.roads.section(self.previous, self.route[0])
        if not current:
            return
        self._station, self._axis = pose.pos[:2], current.direction
        multi = current.lanes[0] >= 2
        for i, node in enumerate(self.route[:-1]):
            if distances[i] > _GUIDANCE_RANGE_M:
                break
            split = self._forks.get(node)
            maneuver = self.maneuvers.get(node)
            if split or maneuver:
                distance = float(distances[i])
                if split:
                    self._next_fork = replace(split, distance=distance)
                if multi:
                    decision = split or self.junctions.get(maneuver[0])
                    following = self.maneuvers.get(self.route[i + 1])
                    if split and following:
                        junction = self.junctions.get(following[0])
                        if junction and junction.side == split.side:
                            decision = junction
                    if decision:
                        self._approach = Approach(
                            current, decision.outgoing, decision.side, distance
                        )
                break
            if multi:
                edge = self.roads.section(node, self.route[i + 1])
                multi = edge and edge.lanes[0] >= 2

    def _fork_turn_distance(self, pose, junction, wheelbase):
        """Detect the entrance of a single-lane channel leading into a turn.

        A divided intersection may be drawn as a narrow throat, a shallow
        split and a final change of heading. The turn node is then on the
        *far* side of the junction. Start its existing low-speed preview
        at the channel entrance. Do not join consecutive roads or bends
        that merely happen to be nearby.
        """
        fork = self.fork(pose)
        if not (
            fork
            and fork.side == junction.side
            and fork.distance > 0.0
            and fork.outgoing.same_axis(junction.incoming)
        ):
            return None
        entry, connector, leave = fork.incoming, fork.outgoing, junction.outgoing
        if entry.lanes != (1, 0) or entry.two_way or connector.two_way:
            return None
        if entry.length > 2.0 * (entry.radius + connector.radius) or connector.length > 2.0 * (
            connector.radius + leave.radius
        ):
            return None
        if (
            fork.side * turn(entry.direction, connector.direction) <= 0.0
            or not _TURN_ANGLE_DEG
            < fork.side * turn(entry.direction, leave.direction)
            < _REVERSAL_ANGLE_DEG
        ):
            return None
        # Both mapped pieces are part of the same crossing. The axle and
        # lane-width margin is the same one used for an ordinary junction.
        return entry.length + connector.length + entry.radius + 2.0 * wheelbase

    def _single_lane_turn(self, junction):
        """One directed lane leads into a bend, without any intervening choice."""
        if (
            self.previous is None
            or self.turn_node not in self.route
            or junction.incoming.lanes != (1, 0)
            or junction.outgoing.lanes != (1, 0)
        ):
            return False
        previous = self.previous
        for node in self.route:
            edge = self.roads.section(previous, node)
            if (
                not edge
                or edge.lanes != (1, 0)
                or edge.two_way
                or len(self.roads.links[node]) != 1
                or node in self._forks
            ):
                return False
            if node == self.turn_node:
                return True
            previous = node
        return False

    def _ends_at_turn(self, junction):
        """One uninterrupted approach with no way to continue straight."""
        node = self.turn_node
        if not self.roads or self.previous is None or node not in self.route:
            return False
        previous = self.previous
        for current in self.route:
            if current == node:
                break
            if len(set(self.roads.links[current]) - {previous}) != 1:
                return False
            previous = current
        # A slip road, a divided junction or a bend with a branch ahead
        # cannot be treated as the end of one straight street.
        edge = self.roads.section(previous, node)
        if not edge or not edge.same_axis(junction.incoming):
            return False
        exits = set(self.roads.links[node]) - {previous}
        if not exits:
            return False
        for other in exits:
            nxt = self.roads.section(node, other)
            if (
                not nxt
                or not _TURN_ANGLE_DEG
                < abs(turn(edge.direction, nxt.direction))
                < _REVERSAL_ANGLE_DEG
            ):
                return False
        return True

    def _earlier_opening(self, side):
        """A turn cue here would also describe an earlier side road.

        Check the next split only while on the approach. Require the selected
        through edge to stay in the incoming strip and the competing exit to
        actually leave it. A connector already turning is part of the turn.
        """
        if self.previous is None or len(self.route) < 2 or self.route[0] == self.turn_node:
            return False
        node, through = self.route[:2]
        others = set(self.roads.links[node]) - {self.previous, through}
        if not others:
            return False
        approach = self.roads.section(self.previous, node)
        if approach is None:
            return False
        fwd = approach.direction
        normal = side * np.array([-fwd[1], fwd[0]])
        origin = self.roads.points[node][:2]
        straight = self.roads.points[through][:2] - origin
        if straight @ fwd <= 0.0 or abs(straight @ normal) > approach.radius:
            return False
        return any(
            (self.roads.points[other][:2] - origin) @ normal > approach.radius for other in others
        )

    def desire(
        self,
        pose,
        *,
        wheelbase=None,
        lane_preview=False,
        left_traffic=False,
        arc_preview=False,
        entry_preview=False,
        fork_turn_preview=False,
        separate_openings=False,
    ):
        if self.conflict or not self.route or self.turn_distance is None:
            return 0
        # Give the roundabout exit priority over a later turn on that road.
        fork = self._next_fork
        if fork and fork.leaves_ring and 0.0 < fork.distance < self.turn_distance:
            return 0
        pending = self.last_pulse is not None and self.last_pulse[0] == self.turn_node
        floor = 24.0
        preview_s = 4.0
        lookahead = pose.speed * preview_s
        if wheelbase is not None and self.turn_node in self.junctions:
            # At low speed a fixed distance can be many seconds before the
            # crossing. Keep the four-second preview and allow for the width
            # of the street and both axles as the car creeps up to the turn.
            if pending:
                return self.last_pulse[1]
            j = self.junctions[self.turn_node]
            floor = j.outgoing.radius + 2.0 * wheelbase
            if entry_preview:
                # The remaining distance is rear axle to road axis. Time the
                # turn request to the front axle reaching the near boundary
                # of the cross street. Keep the low-speed geometry below.
                lookahead += wheelbase + j.outgoing.radius
            if entry_preview == "channel" and self.turn_distance > max(floor, lookahead):
                # If slowing down, v*t alone can shrink faster than the
                # remaining distance. Give the network the direction of an
                # unavoidable curve within its own four-second horizon.
                reach = 0.5 * MAX_DRIVE_ACCEL * preview_s**2 + wheelbase + j.outgoing.radius
                if self.turn_distance <= reach and self._single_lane_turn(j):
                    floor = max(floor, reach)
            if lane_preview:
                lane = j.outgoing.lane_offset(j.side, left_traffic)
                if lane is not None:
                    # Signed projection of the target lane offset on the
                    # approach axis. A near lane is reached earlier than a
                    # crossing to a lane on the far side of the junction.
                    x, y = j.outgoing.direction
                    floor += wheelbase + lane * float(j.incoming.direction @ np.array([y, -x]))
            # The channel entrance already includes both axles and the
            # approach radius. Its distance is independent of the target
            # lane on the far road. Never count either allowance twice.
            if fork_turn_preview:
                distance = self._fork_turn_distance(pose, j, wheelbase)
                if distance is not None:
                    floor = max(floor, distance)
            if arc_preview:
                arc = j.tangent_arc(left_traffic)
                if arc:
                    floor = max(floor, arc[1])
                    if entry_preview in ("tangent", "terminal", "channel"):
                        # A stopped car can be on the final approach while
                        # its rear axle is still far from the road axis.
                        # Apply the same two-axle preview to the tangent
                        # where the approach ends. Do not extend this extra
                        # window backwards across a previous junction.
                        floor = max(floor, min(j.incoming.length, arc[1] + 2.0 * wheelbase))
                    if entry_preview == "terminal":
                        # From rest, measure the reachable distance from the start of the arc.
                        reach = arc[1] + 0.5 * MAX_DRIVE_ACCEL * preview_s**2
                        if max(
                            floor, lookahead
                        ) < self.turn_distance <= reach and self._ends_at_turn(j):
                            floor = reach
        if self.turn_distance > max(floor, lookahead):
            return 0
        code = {"left": 1, "right": 2}.get(self.next_turn, 0)
        if pending:
            return self.last_pulse[1]
        if code and separate_openings and self._earlier_opening(1 if code == 1 else -1):
            return 0
        if code:
            self.last_pulse = (self.turn_node, code)
        return code

    def _same_departure(self, route, start, end):
        """Detect a one-way slip lane returning to the crossing just left.

        A direct U-turn may be replaced by going one lane farther and taking
        a channelized turn from the wrong approach. It is still the same
        reversal if that lane merges back into the very same outward edge.
        """
        p = self.roads.points
        crossing, far = route[end - 1 : end + 1]
        if (
            np.linalg.norm(p[crossing] - p[far])
            > self.roads.widths[crossing] + self.roads.widths[far]
        ):
            return False
        exits = set(self.roads.links[crossing]) - set(route[start : end + 1])
        for k in range(end + 1, len(route) - 1):
            node = route[k]
            if self.roads.links[node] != [route[k + 1]]:
                break
            if route[k + 1] in exits:
                return True
        return False

    def _maneuvers(self, previous, route):
        """One turn for connected bends inside the same junction footprint.

        Node spacing depends on how the map was digitized. Group consecutive
        turns of the same sign when the full road widths overlap. Keep the
        final node as the event key even after the first node is passed.
        """
        segments = np.diff(self.roads.points[[previous, *route]], axis=0)
        groups = []
        for i, (incoming, outgoing) in enumerate(zip(segments, segments[1:])):
            angle = turn(incoming, outgoing)
            if abs(angle) <= _TURN_ANGLE_DEG:
                continue
            if groups and abs(groups[-1][2]) < _REVERSAL_ANGLE_DEG and angle * groups[-1][2] > 0.0:
                total = self._merged_angle(previous, route, segments, groups[-1], i, angle)
                if total is not None:
                    groups[-1][1:] = [i, total]
                    continue
            groups.append([i, i, angle])
        for group in groups:
            self._extend_departure(route, segments, group)
        return groups

    def _merged_angle(self, previous, route, segments, group, i, angle):
        """Combine same-side bends only when they share a junction or departure."""
        widths = self.roads.widths
        first, j, previous_angle = group
        a, b = route[j], route[i]
        adjacent = i == j + 1 and np.linalg.norm(segments[i]) <= 2.0 * (widths[a] + widths[b])
        # At a channelized junction, the same branch can join both ends of a short connector.
        shared = set(self.roads.links[a]).intersection(self.roads.links[b])
        shared.difference_update(route[j : i + 1])
        direct = all(self.roads.links[route[k]] == [route[k + 1]] for k in range(j + 1, i))
        length = np.linalg.norm(segments[j + 1 : i + 1], axis=1).sum()
        connector = shared and length <= max(
            2.0 * (widths[a] + widths[b] + widths[n]) for n in shared
        )
        arc = [turn(segments[k], segments[k + 1]) for k in range(j + 1, i + 1)]
        total = previous_angle + sum(arc)
        # A short one-way connector can hide a reversal even when
        # the outbound carriageway does not link back to its entrance.
        reversal = abs(total) >= _REVERSAL_ANGLE_DEG and length <= 2.0 * (widths[a] + widths[b])
        # Check the full span. A chain of short links can cross several separate junctions.
        span = np.linalg.norm(segments[first + 1 : i + 1], axis=1).sum()
        overlaps = span <= 2.0 * (widths[route[first]] + widths[b])
        # Keep independent choices on two-way streets with disjoint junction footprints.
        before = route[first - 1] if first else previous
        after = route[i + 1]
        separate = (
            abs(total) >= _REVERSAL_ANGLE_DEG
            and i == first + 1
            and span > widths[a] + widths[b]
            and before in self.roads.links[a]
            and a in self.roads.links[b]
            and b in self.roads.links[after]
            and len(self.roads.links[a]) >= 3
        )
        duplicate = abs(total) >= _REVERSAL_ANGLE_DEG and self._same_departure(route, first, i)
        compact = direct and (connector or ((adjacent or reversal) and overlaps))
        if not separate and (duplicate or compact) and all(delta * angle >= 0.0 for delta in arc):
            return total
        return None

    def _extend_departure(self, route, segments, group):
        """Follow short, shallow bends to the departure axis of a turn."""
        widths = self.roads.widths
        first, j, angle = group
        length = np.linalg.norm(segments[first + 1 : j + 1], axis=1).sum()
        while j + 2 < len(route) and abs(angle) < _REVERSAL_ANGLE_DEG:
            node = route[j + 1]
            if self.roads.links[node] != [route[j + 2]]:
                # A triangle's diagonal ends at the same crossing. Keep looking for the
                # departure axis.
                a = route[j]
                shared = set(self.roads.links[node]).intersection(self.roads.links[a])
                shared.difference_update(route[j : j + 3])
                if not shared or set(self.roads.links[node]) - {a, route[j + 2]} != shared:
                    break
            length += np.linalg.norm(segments[j + 1])
            delta = turn(segments[j + 1], segments[j + 2])
            if (
                length > 2.0 * (widths[route[first]] + widths[node])
                or delta * angle <= 0.0
                or not 5.0 <= abs(delta) <= _TURN_ANGLE_DEG
            ):
                break
            j += 1
            angle += delta
        group[1:] = [j, angle]

    def _search(self, pose, previous, a, end, blocked, via, rejoin):
        # Block the immediate U-turn after a missed split. A later loop may legitimately reach
        # the same road in the other direction.
        forbidden = {(previous, a, previous)} if rejoin else set()
        if rejoin and self.route and self.last_pulse and self.route[0] == self.last_pulse[0]:
            # Do not double back across a splitter to retry a missed turn.
            # Another approach to the same road is still allowed.
            if (self.roads.points[self.route[0]] - pose.pos) @ pose.rotation[:, 0] < 0.0:
                forbidden.add((previous, a, self.route[0]))

        def find_path():
            return self.roads.path(
                a,
                end,
                blocked,
                previous=previous,
                via=via,
                forbidden=forbidden,
                wheelbase=self.wheelbase if self.maneuver_cost else 0.0,
            )

        route = find_path()
        groups = self._maneuvers(previous, route)
        # Try another exit for an unsupported reversal. Keep the exclusion
        # local to this search. Without an alternative, request assistance.
        while True:
            reversals = {
                (previous if i == 0 else route[i - 1], *route[i : j + 2])
                for i, j, angle in groups
                if abs(angle) >= _REVERSAL_ANGLE_DEG
            }
            if not reversals.difference(forbidden):
                break
            forbidden.update(reversals)
            try:
                candidate = find_path()
            except ValueError:
                break
            route = candidate
            groups = self._maneuvers(previous, route)
        return route, groups

    def _check_reverse_progress(self, pose, edge):
        """Confirm travel on an opposing one-way lane from successive fixes."""
        prior = self._reverse_fix
        self._reverse_fix = None
        if edge is None or not hasattr(self.roads, "oncoming_station"):
            return
        station = self.roads.oncoming_station(pose, *edge, self.wheelbase)
        if station is None:
            return
        start = station
        confirmed = False
        if prior and prior[0] == edge and pose.t >= prior[3]:
            # Only successive fixes on this edge can confirm reverse travel.
            confirmed = prior[4]
            if confirmed or (station <= prior[2] and pose.t > prior[3]):
                start = prior[1]
        confirmed = confirmed or start - station >= self.wheelbase
        self._reverse_fix = edge, start, station, pose.t, confirmed
        if confirmed:
            self.conflict = "Contresens sur une voie à sens unique. Reprends la main."

    def go(self, pose, end, avoid=False, via=None, *, rejoin=False):
        """Choose a route from the current pose and initialize its guidance."""
        if self.roads is None:
            raise ValueError("Carte indisponible")
        blocked = self.blocked.copy() if end == self.destination else set()
        if avoid:
            if len(self.route) < 2:
                raise ValueError("Aucun segment \u00e0 \u00e9viter")
            i, j = self.route[:2]
            blocked.update(((i, j), (j, i)))
        # Alternatives must share the fork and contain the vehicle.
        best = failure = oncoming = None
        for rank, (origin, node, _) in enumerate(
            self.roads.origins(pose.pos, pose.rotation[:, 0], self.left_traffic, self.wheelbase)
        ):
            if rank and (origin, node) in blocked:
                continue
            if rejoin:
                # The nearest road across a junction may run against the current heading.
                axis = self.roads.points[node] - self.roads.points[origin]
                if axis @ pose.rotation[:, 0] <= 0.0:
                    if not rank:
                        oncoming = (origin, node)
                    continue
            try:
                path, turns = self._search(pose, origin, node, end, blocked, via, rejoin)
            except ValueError as exc:
                failure = exc
                continue
            points = np.vstack((pose.pos, self.roads.points[path]))
            length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
            score = length
            if self.maneuver_cost:
                score += self.wheelbase * sum(
                    self.roads.change_of_heading(a, b, c)
                    for a, b, c in zip([origin, *path], path, path[1:])
                )
            key = (any(abs(angle) >= _REVERSAL_ANGLE_DEG for _, _, angle in turns), score, rank)
            if best is None or key < best[0]:
                best = key, origin, path, turns
        if best is None:
            if rejoin and failure is None:
                # Keep the current route until a forward origin is available. Check for
                # continued wrong-way travel in the meantime.
                self._check_reverse_progress(pose, oncoming)
                return
            raise failure or ValueError("Aucun point de départ compatible")
        _, previous, route, groups = best
        self._index_route(previous, route, groups)
        self._reverse_fix = None
        self.blocked = blocked
        self.route_version += 1
        self.last_pulse = None
        self.conflict = ""
        self.route, self.destination = route, end
        self.previous = previous
        self.reroutes += int(avoid or rejoin)
        self.update(pose, recalc=False)

    def _index_route(self, previous, route, groups):
        """Map sampled turns to physical junctions before tracking progress."""
        self.through_lanes = {}
        if hasattr(self.roads, "section") and previous is not None:
            turns = []
            for i, j, angle in groups:
                path = (
                    self._through_split(previous, route, i)
                    if i == j and abs(angle) < 90.0
                    else None
                )
                if path:
                    self.through_lanes.update(path)
                else:
                    turns.append((i, j, angle))
            groups = turns
        self.maneuvers = {
            route[k]: (route[j], angle) for i, j, angle in groups for k in range(i, j + 1)
        }
        self.junctions = {}
        self._forks = {}
        if hasattr(self.roads, "section"):
            self._forks = self._find_forks(previous, route)
            for i, j, angle in self._split_turns(route):
                groups.append((i, j, angle))
                self.maneuvers[route[i]] = self.maneuvers[route[j]] = (route[j], angle)
            for i, j, angle in self._divided_entries(previous, route):
                groups.append((i, j, angle))
                for k in range(i, j + 1):
                    self.maneuvers[route[k]] = (route[j], angle)
            for i, j, angle in groups:
                # Use the approach and departure axes outside the junction.
                before = self.roads.section(route[i - 1] if i else previous, route[i])
                after = self.roads.section(route[j], route[j + 1])
                if (
                    before
                    and after
                    and before.lanes[0]
                    and after.lanes[0]
                    and abs(angle) < _REVERSAL_ANGLE_DEG
                ):
                    self.junctions[route[j]] = Junction(before, after, 1 if angle > 0 else -1)

    def suggest(self, pose, side):
        if self.roads is None:
            raise ValueError("Pas de carte pour vérifier ce virage")
        p = self.roads.points
        start, _ = self.roads.nearest(pose.pos, pose.rotation[:, 0])
        previous, current, seen = pose.pos, start, set()
        while current not in seen and np.linalg.norm(p[current] - pose.pos) < 120:
            seen.add(current)
            approach = p[current] - previous
            if np.linalg.norm(approach) < 1:
                approach = pose.rotation[:, 0]
            options = [
                (turn(approach, p[j] - p[current]), j)
                for j in self.roads.links[current]
                if j not in seen
            ]
            for angle, nxt in options:
                if _TURN_ANGLE_DEG < side * angle < 135 and len(options) >= 2:
                    self.go(
                        pose, self.destination if self.destination is not None else nxt, via=nxt
                    )
                    return
            if not options:
                break
            angle, nxt = min(options, key=lambda a: abs(a[0]))
            if abs(angle) > 85:
                break
            previous, current = p[current], nxt
        raise ValueError("Aucun embranchement compatible dans les 120 prochains mètres")

    def update(self, pose, recalc=True):
        """Advance the route, reroute after a missed exit and refresh the cues."""
        if self.roads is None:
            return
        if hasattr(self.roads, "nearest_segment"):
            start, a, deviation = self.roads.nearest_segment(pose.pos, pose.rotation[:, 0])
        else:
            start = None
            a, deviation = self.roads.nearest(pose.pos, pose.rotation[:, 0])
        self.offroad = deviation > 2.5
        if not self.route:
            return
        self.conflict = ""
        a, deviation = self._route_match(pose, start, a, deviation)
        if a in self.route[:6]:
            i = self.route.index(a)
            if i:
                self.previous = self.route[i - 1]
                self.route = self.route[i:]
        elif recalc and self._needs_reroute(pose):
            try:
                self.go(pose, self.destination, rejoin=True)
            except ValueError:
                self.conflict = "Embranchement dépassé. Choisissez un autre itinéraire."
            return
        self._reverse_fix = None
        points = self.roads.points[self.route]
        vectors = np.diff(np.vstack((pose.pos, points)), axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        if self.previous is not None and a == self.route[0] and deviation <= 0.0:
            # Measure progress along the approach so the car can reach the destination from
            # any lane.
            approach = points[0] - self.roads.points[self.previous]
            length = np.linalg.norm(approach)
            if length > 0.0:
                along = float(vectors[0] @ approach / length)
                if 0.0 <= along <= length:
                    lengths[0] = along
        distances = np.cumsum(lengths)
        self.remaining = float(distances[-1])
        self._turn_guidance(pose, vectors, distances)
        if self.release_exits and self._exit_acquired(pose):
            self.last_pulse = None
        self._lane_guidance(pose, distances)
        fork = self._next_fork
        if (
            fork
            and fork.leaves_ring
            and not self.conflict
            and fork.distance > 0.0
            and (self.turn_distance is None or fork.distance < self.turn_distance)
        ):
            side = "left" if fork.side > 0 else "right"
            self.direction = f"Exit {side} in {max(1, round(fork.distance))}m"

    def _route_match(self, pose, start, a, deviation):
        """Prefer a matching directed route segment where road footprints overlap."""
        if start is not None and a in self.route[:6] and self.previous is not None:
            # Parallel lanes may share a distant endpoint. Check the incoming edge before
            # advancing the route.
            i = self.route.index(a)
            expected = self.route[i - 1] if i else self.previous
            if (
                expected != start
                and np.linalg.norm(self.roads.points[a] - pose.pos) > self.roads.widths[a]
            ):
                a = None
        if (
            a not in self.route[:6]
            and self.previous is not None
            and hasattr(self.roads, "match_route")
        ):
            # A ramp centreline may be closer than the road axis underneath
            # our lane. Stay on the route while its footprint and heading fit.
            match = self.roads.match_route(pose, self.previous, self.route)
            if match:
                a, deviation = match
                self.offroad = False
        return a, deviation

    def _needs_reroute(self, pose):
        """Allow short gaps in map coverage unless the car has missed an exit."""
        to_node = self.roads.points[self.route[0]] - pose.pos
        missed = (
            self.last_pulse is not None
            and self.last_pulse[0] == self.route[0]
            and to_node @ pose.rotation[:, 0] < -7.0
        )
        split = self._forks.get(self.previous)
        if split:
            edge = split.outgoing
            normal = np.array([-edge.direction[1], edge.direction[0]])
            missed |= to_node[:2] @ edge.direction < 0.0 and abs(to_node[:2] @ normal) > edge.radius
        return missed or np.linalg.norm(to_node) > 15

    def _turn_guidance(self, pose, vectors, distances):
        """Find the first turn or reversal in range and any linked opposite turn."""
        self.direction = "Continue straight"
        self.next_turn = None
        self.turn_node = None
        self.turn_distance = None
        self.following_turn = None
        for i in range(len(vectors) - 1):
            if distances[i] > _GUIDANCE_RANGE_M:
                break
            # Use the road bearings while the car is still turning.
            if i:
                incoming = vectors[i]
            elif self.previous is not None:
                incoming = self.roads.points[self.route[0]] - self.roads.points[self.previous]
            else:
                incoming = pose.rotation[:, 0]
            node = self.route[i]
            if (node, self.route[i + 1]) in self.through_lanes:
                continue
            key, angle = self.maneuvers.get(node, (node, turn(incoming, vectors[i + 1])))
            if abs(angle) >= _REVERSAL_ANGLE_DEG:
                if distances[i] < 15:
                    self.conflict = "Demi-tour non pris en charge. Vérifiez la destination."
                break
            if _TURN_ANGLE_DEG < abs(angle) < _REVERSAL_ANGLE_DEG:
                self.turn_node = key
                self.next_turn = "left" if angle > 0 else "right"
                self.turn_distance = float(distances[i])
                self.direction = f"Turn {self.next_turn} in {max(1, round(distances[i]))}m"
                self.following_turn = self._opposite_turn(i, key, angle, distances)
                break

    def _opposite_turn(self, index, key, angle, distances):
        for j in range(index + 1, len(self.route) - 1):
            node = self.route[j]
            if distances[j] > _GUIDANCE_RANGE_M or node in self._forks:
                break
            decision = self.maneuvers.get(node)
            if decision and decision[0] != key:
                if angle * decision[1] < 0 and abs(decision[1]) < _REVERSAL_ANGLE_DEG:
                    return decision[0], 1 if decision[1] > 0 else 2, float(distances[j])
                break
        return None
