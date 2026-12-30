"""Route intent for Springbok from RGB predictions and the static road map.

Lane counts can't establish blind spot clearance. Automatic lane changes
require an empty course and visual evidence of the adjacent lane.
"""

from math import hypot, sqrt

import numpy as np

from .route_feedback import (
    Bend,
    Channel,
    Corridor,
    CrossingApproach,
    ReceivingLane,
    TurnExit,
    TurnWindow,
    chord,
    inside_camera,
)
from .spring import DESIRES
from .types import BODY_HALF_WIDTH

__all__ = [
    "Bend",
    "Channel",
    "Corridor",
    "CrossingApproach",
    "DESIRES",
    "ReceivingLane",
    "RouteIntent",
    "TurnExit",
    "TurnWindow",
    "chord",
    "inside_camera",
    "lane_acquired",
    "lane_evidence",
]


def lane_evidence(details, side):
    """Check that the requested adjacent lane also appears in the RGB model."""
    if not details or not side:
        return False
    prob = np.asarray(details.get("probs", ()), float)
    lanes = np.asarray(details.get("lanes", ()), float)
    if lanes.shape != (4, 33) or prob.shape != (4,):
        return False
    outer, inner = (0, 1) if side > 0 else (3, 2)
    width = side * (lanes[outer, :8] - lanes[inner, :8])
    return bool(
        np.isfinite(prob[[inner, outer]]).all()
        and min(prob[outer], prob[inner]) >= 0.45
        and np.all((width > 2.35) & (width < 4.6))
    )


class RouteIntent:
    """Request each maneuver once and choose its visual path correction."""

    def __init__(self, cfg):
        self.enabled = cfg.get("routing_desires", False)
        self.feedback = cfg.get("route_feedback", False)
        traffic = cfg.get("beam", {}).get("traffic")
        self.traffic_lane = cfg.get("traffic_lane") is True and type(traffic) is int and traffic > 0
        self.bend_preview = cfg.get("bend_preview", False)
        self.anticipate_turns = cfg.get("anticipate_turns", False)
        self.finish_turns = cfg.get("finish_turns", False)
        self.taper_preview = cfg.get("taper_preview", False)
        self.timed_turns = cfg.get("timed_turns", False)
        self.lane_preview = cfg.get("lane_preview", False)
        self.arc_preview = cfg.get("arc_preview", False)
        self.entry_preview = cfg.get("entry_preview", False)
        self.fork_turn_preview = cfg.get("fork_turn_preview", False)
        self.separate_openings = cfg.get("separate_openings", False)
        self.visual_branch = cfg.get("visual_branch", False)
        self.linked_turns = cfg.get("linked_turns", False)
        self.complete_changes = cfg.get("complete_changes", False)
        self.lane_margin = cfg.get("lane_margin", False)
        self.hold_lane = cfg.get("hold_lane", False)
        self.crossing_approach = cfg.get("crossing_approach", False)
        self._exit_key = self._exit = None
        self.pending_turn = None
        self._geometry = self._channel = self._window = None
        self.empty = type(traffic) is int and traffic == 0
        self.last = None
        self.change = None
        self.accel = cfg.get("tracker", {}).get("lateral_accel_m_s2", 3.0)
        self.jerk = cfg.get("tracker", {}).get("lateral_jerk_m_s3", 5.0)

    @staticmethod
    def key(nav, decision):
        road = decision.outgoing
        return (nav.route_version, tuple(road.start), tuple(road.direction), decision.side)

    def reset_geometry(self):
        self._exit_key = self._exit = None
        self._geometry = self._channel = self._window = None

    def request(self, nav, pose, plan, left_traffic=False, wheelbase=2.81):
        turn = (
            nav.desire(
                pose,
                wheelbase=wheelbase,
                lane_preview=self.lane_preview,
                left_traffic=left_traffic,
                arc_preview=self.arc_preview,
                entry_preview=self.entry_preview,
                fork_turn_preview=self.fork_turn_preview,
                separate_openings=self.separate_openings,
            )
            if self.timed_turns
            else nav.desire(pose)
        )
        if turn:
            return self._turn_request(nav, pose, turn)
        if not self.enabled or nav.conflict or not nav.route:
            return 0, None
        if self.empty:
            approach, fork = nav.approach(pose), nav.fork(pose)
        elif self.traffic_lane and hasattr(nav, "selected_branch"):
            # A roundabout exit can look straighter than the circulating lane. A keep request
            # identifies the chosen branch without requesting a lane change.
            approach, fork = None, nav.fork(pose)
            if not fork or not (fork.single_lane or fork.leaves_ring):
                return 0, None
        else:
            return 0, None
        decision = approach or fork
        if not decision or decision.distance <= 0.0 or pose.speed <= 0.0:
            return 0, None
        side = decision.side
        # Use the outgoing road as the key across all samples of the same split.
        key = self.key(nav, decision)
        if key == self.last:
            return 0, None
        lane = nav.approach_lane(pose, left_traffic) if approach else None
        name = None
        if lane and not lane["in_lane"] and plan is not None:
            e = approach.incoming
            width = 2.0 * e.radius / sum(e.lanes)
            # Peak acceleration and jerk of the smooth, zero-endpoint
            # displacement 10u³−15u⁴+6u⁵. This sizes the request window
            # only. Springbok produces the actual path and accelerations.
            duration = max(
                sqrt(10.0 * width / sqrt(3.0) / self.accel),
                (60.0 * width / self.jerk) ** (1.0 / 3.0),
            )
            if duration <= decision.distance / pose.speed <= 2.0 * duration and lane_evidence(
                plan.details, side
            ):
                name = "laneChange"
                self.change = key
        if name is None and fork and fork.distance <= 4.0 * pose.speed:
            name = "keep"
        if name is None:
            return 0, None
        self.last = key
        desire = DESIRES.index(name + ("Left" if side > 0 else "Right"))
        return desire, (key, desire)

    def _turn_request(self, nav, pose, turn):
        """Prepare a linked opposite turn once the car faces the current exit."""
        key = (nav.route_version, nav.turn_node, turn)
        if self.anticipate_turns and self.empty and nav.following_turn:
            node, code, distance = nav.following_turn
            junction = nav.junction()
            if (
                junction
                and nav.previous in nav.maneuvers
                and nav.maneuvers[nav.previous][0] == nav.turn_node
            ):
                heading = pose.rotation[:2, 0]
                toward_exit = heading @ (junction.outgoing.direction - junction.incoming.direction)
                if toward_exit > 0.0 and distance <= max(24.0, 4.0 * pose.speed):
                    self.pending_turn = (key, (nav.route_version, node, code))
        if self.pending_turn and self.pending_turn[0] == key:
            following = self.pending_turn[1]
            return following[2], following
        self.pending_turn = None
        return turn, key

    def _traffic_lane(self, nav, pose, reach, left_traffic):
        """Constrain a prediction to a single through lane in traffic.

        Follow only one travel lane, including the selected arm of a
        one-way split where neither arm requires a lane change.
        A joining opposing lane can shift the centre of the carriageway, so
        include the two-way section beyond a one-way exit. The camera's
        drivable envelope still bounds every correction in Corridor.adjust.
        """
        edges = []
        distance = 0.0
        aligned = getattr(nav, "through_lanes", {})
        for a, b in zip([nav.previous, *nav.route[:8]], nav.route[:8]):
            edge = aligned.get((a, b)) or nav.roads.section(a, b)
            if not edge or edge.lanes[0] != 1 or edge.direction @ pose.rotation[:2, 0] <= 0.0:
                break
            if edges:
                if edges[-1].direction @ edge.direction < 0.82:
                    break
                through = [i for i in nav.roads.links[a] if i != b]
                if (
                    (a, b) not in aligned
                    and any(
                        (e := nav.roads.section(a, i)) and e.direction @ edges[-1].direction > 0.0
                        for i in through
                    )
                    and not (hasattr(nav, "selected_branch") and nav.selected_branch(a, edge))
                ):
                    break
            else:
                distance = float((edge.start - pose.pos[:2]) @ edge.direction)
            edges.append(edge)
            distance += edge.length
            if distance >= reach + edge.radius:
                break
        if not edges or distance < reach:
            return None
        return Corridor(
            edges, reach, None, False, left_traffic, lane_margin=self.lane_margin, single_lane=True
        )

    def corridor(self, nav, pose, wheelbase, left_traffic=False):
        """Choose one correction for the forecast, giving bends speed priority."""
        if not (
            self.feedback
            and (self.empty or self.traffic_lane)
            and nav.route
            and nav.previous is not None
            and not nav.conflict
            and pose.speed > 0
        ):
            self._window = None
            return None
        reach = hypot(wheelbase, 1.35 * pose.speed)
        receiving = self._receiving_lane(nav, pose, reach, left_traffic, wheelbase)
        if self.bend_preview:
            bend = self._preview_bend(nav, pose, reach)
            if bend is not None:
                bend.receiving = receiving
                return bend
        if not self.empty:
            return self._traffic_corridor(nav, pose, reach, left_traffic, wheelbase)
        if receiving is not None:
            return receiving
        return self._course_corridor(nav, pose, reach, left_traffic, wheelbase)

    def _receiving_lane(self, nav, pose, reach, left_traffic, wheelbase):
        if not (self.empty and self.finish_turns):
            return None
        key = nav.route_version, nav.last_pulse
        if self._exit_key != key:
            self._exit_key = key
            self._exit = TurnExit.from_route(nav)
        if self._exit:
            return self._exit.at(pose, nav.previous, reach, left_traffic, wheelbase)
        return None

    def _preview_bend(self, nav, pose, reach):
        key = (nav.route_version, nav.previous, nav.route[0])
        if self._geometry != key:
            # Keep the entry tangent across the apex only on consecutive edges.
            prior = None
            if (
                self._geometry
                and self._geometry[0] == key[0]
                and self._geometry[-1] == nav.previous
            ):
                prior = nav.roads.section(self._geometry[1], nav.previous)
            self._channel = Channel.from_route(nav, prior)
            self._geometry = key
        if self._channel:
            return self._channel.preview(pose, reach, self.accel, self.jerk)
        return None

    def _traffic_corridor(self, nav, pose, reach, left_traffic, wheelbase):
        """Follow the selected exit or a single through lane in traffic."""
        fork = nav.fork(pose) if hasattr(nav, "selected_branch") else None
        if (
            fork
            and fork.leaves_ring
            and not fork.single_lane
            and self.last == self.key(nav, fork)
            and 0.0 < fork.distance <= 2.0 * reach
            and fork.outgoing.direction @ pose.rotation[:2, 0] > 0.82
        ):
            # Preserve the full approach width up to the mouth of the exit.
            return Corridor(
                [fork.incoming, fork.outgoing],
                reach,
                fork,
                False,
                left_traffic,
                taper=fork.outgoing,
            )
        junction = nav.junction() if hasattr(nav, "junction") else None
        if (
            junction
            and junction.incoming.lanes[0] == 1
            and nav.turn_distance is not None
            and nav.last_pulse[0] == nav.turn_node
        ):
            # Release the approach lane as soon as the forecast enters the turn.
            entry = _turn_entry(junction, left_traffic)
            if nav.turn_distance <= reach + wheelbase + entry:
                if not self._window or self._window.junction is not junction:
                    self._window = TurnWindow(
                        junction,
                        left_traffic,
                        self.accel / self.jerk,
                        visual_branch=self.visual_branch,
                    )
                return self._window
        self._window = None
        return self._traffic_lane(nav, pose, reach, left_traffic)

    def _course_corridor(self, nav, pose, reach, left_traffic, wheelbase):
        """Allow lane changes on an empty course after a visual request."""
        fork = nav.fork(pose)
        approach = nav.approach(pose)
        # Multi-lane selection is only valid for a change that was requested
        # with visual evidence, or while we are already on the desired side.
        change = bool(approach and self.change == self.key(nav, approach))
        if (
            change
            and self.complete_changes
            and lane_acquired(approach, pose, wheelbase, left_traffic)
        ):
            # Leave self.last latched. The network has received the change
            # already, even if the car wanders out of the lane again.
            self.change = None
            change = False
        target = approach if change else fork
        # Keep tracking a split until the car clears it, even with a turn already in view.
        junction = nav.junction()
        # Release the approach lane when the forecast reaches a turn on the chosen branch.
        if (
            fork
            and junction
            and self.arc_preview
            and fork.side == junction.side
            and fork.outgoing.same_axis(junction.incoming)
        ):
            edge = junction.incoming
            station = float((pose.pos[:2] - edge.start) @ edge.direction)
            entry = _turn_entry(junction, left_traffic)
            if station + reach >= edge.length - entry:
                return None
        if junction is not None and not fork:
            # Centering on the entry axis inside the crossing would cancel the turn.
            if not change or approach.distance <= reach + junction.outgoing.radius:
                if (
                    self.crossing_approach
                    and not change
                    and junction.incoming.two_way
                    and junction.side == (-1 if left_traffic else 1)
                    and not (self.hold_lane and junction.outgoing.lanes[0] >= 2)
                ):
                    return CrossingApproach(junction, reach, left_traffic)
                if not self.hold_lane or change or junction.outgoing.lanes[0] < 2:
                    return None
                edge = nav.roads.section(nav.previous, nav.route[0])
                if not edge or not edge.same_axis(junction.outgoing):
                    return None
        look_for_taper = (
            self.taper_preview
            and not change
            and junction is None
            and (not target or target.distance > 2.0 * reach)
        )
        edges, taper = _course_edges(nav, pose, reach, look_for_taper)
        if not edges:
            return None
        return Corridor(
            edges,
            reach,
            target,
            change,
            left_traffic,
            taper=taper,
            lane_margin=self.lane_margin,
            hold_lane=self.hold_lane,
        )


def _turn_entry(junction, left_traffic):
    """Distance from the road axis to the first boundary or arc tangent."""
    arc = junction.tangent_arc(left_traffic)
    return max(junction.outgoing.radius, arc[1] if arc else 0.0)


def _course_edges(nav, pose, reach, look_for_taper):
    """Collect connected lanes in view and check farther ahead for a lane drop."""
    edges = []
    upto = 0.0
    taper = None
    for a, b in zip([nav.previous, *nav.route[:8]], nav.route[:8]):
        edge = nav.roads.section(a, b)
        if (
            not edge
            or edge.lanes[0] <= 0
            or (edges and edge.direction @ edges[-1].direction < 0.82)
        ):
            break
        if not edges:
            upto = float((edge.start - pose.pos[:2]) @ edge.direction)
        if (
            edges
            and look_for_taper
            and edges[-1].lanes[0] > 1
            and edge.lanes[0] == 1
            and edge.radius < edges[-1].radius
            and edge.two_way == edges[-1].two_way
        ):
            taper = edge
            look_for_taper = False
        if not edges or upto < reach + edges[-1].radius:
            edges.append(edge)
        upto += edge.length
        if upto >= reach + edge.radius and (not look_for_taper or upto >= 2.0 * reach):
            break
    return edges, taper


def lane_acquired(approach, pose, wheelbase, left_traffic=False, body_half=BODY_HALF_WIDTH):
    """Both axles, including the body width, have cleared the divider.

    The forecast may already curve toward the exit. Continuing to fit that
    forecast to the entry lane can steer *against* the turn, particularly
    as the distance covered in the preview interval shrinks at low speed.
    """
    edge = approach.incoming
    target = edge.lane_offset(approach.side, left_traffic)
    if target is None:
        return False
    normal = np.array([-edge.direction[1], edge.direction[0]])
    rear = float((pose.pos[:2] - edge.start) @ normal) - target
    front = rear + wheelbase * float(pose.rotation[:2, 0] @ normal)
    return bool(max(abs(rear), abs(front)) + body_half <= edge.radius / sum(edge.lanes))
