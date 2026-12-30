"""Fit visual trajectories and compare them with the static road map.

Distances are in metres. In the vehicle frame x points ahead, y points
left, and curvature is positive for a left turn.
"""

from itertools import pairwise, tee
from math import cos, hypot, log, sin, sqrt
from typing import TYPE_CHECKING, Iterable

import numpy as np

from .spring import X
from .types import BODY_HALF_WIDTH, Pose

if TYPE_CHECKING:
    from .navigation import Section


PREVIEW_SECONDS = 1.35

# Fit a quadratic to the first 15 m of the two inner lane boundaries.
_X = X[:10]
_FIT = np.linalg.pinv(np.column_stack((np.ones_like(_X), _X, 0.5 * _X**2)))


def left_normal(axis):
    return np.array([-axis[1], axis[0]])


def path_tangents(world):
    """Return segment lengths and directions, using zero for repeated points."""
    segments = np.diff(world[:, :2], axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    tangent = np.divide(
        segments, lengths[:, None], out=np.zeros_like(segments), where=lengths[:, None] > 0.0
    )
    return lengths, tangent


def lane_adjustment(details, v, camera_motion=None):
    """Return a left-positive acceleration correction from the predicted lanes."""
    if v < 5.0 or not details or "lanes" not in details or "probs" not in details:
        return 0.0
    prob = min(details["probs"][1:3])
    if not np.isfinite(prob) or prob < 0.45:
        return 0.0
    left, right = np.asarray(details["lanes"])[1:3, :10]
    widths = left - right
    if not (np.all(widths > 2.35) and np.all(widths < 4.6)):
        return 0.0
    offset, slope, curvature = _FIT @ (0.5 * (left + right))
    if abs(offset) > 1.3 or abs(slope) > 0.18 or abs(curvature) > 0.045:
        return 0.0
    lever = details.get("camera_lever", 1.85)
    if camera_motion is not None:
        # Express the current camera position in the previous image frame.
        d, rotation = camera_motion
        x, y = d + rotation[:, 0] * lever
        if not -0.1 <= x <= _X[-1]:
            return 0.0
        offset += x * (slope + 0.5 * x * curvature) - y
        slope += x * curvature
        norm = rotation[1, 1] - slope * rotation[0, 1]
        if norm <= 0.0 or not np.isfinite(norm):
            return 0.0
        offset /= norm
        slope = (slope * rotation[0, 0] - rotation[1, 0]) / norm
    heading = slope - lever * curvature
    correction = 0.74 * offset + 0.95 * v * heading
    weight = min(1.0, (prob - 0.45) / 0.3, (v - 5.0) / 4.0)
    return float(np.clip(correction, -0.85, 0.85) * weight)


def _forward_arc(points, lateral):
    """Check that the path still advances along its tangent past 90 degrees."""
    segments = np.diff(points, axis=0)
    segments = segments[np.any(segments != 0.0, axis=1)]
    if not len(segments) or segments[0, 0] <= 0.0 or not lateral:
        return False
    if np.any((segments[1:] * segments[:-1]).sum(axis=1) <= 0.0):
        return False
    folded = segments[:, 0] <= 0.0
    return bool(folded.any() and np.all(segments[folded, 1] * lateral > 0.0))


def preview_distance(v: float, wheelbase: float) -> float:
    return hypot(wheelbase, PREVIEW_SECONDS * max(0.0, v))


def unwind_pose(pose, steering, lock, rate, wheelbase):
    """Equivalent arc for the yaw left in a rate-limited return to centre."""
    angle = abs(steering) * lock
    if not angle or rate <= 0 or pose.speed <= 0:
        return pose
    # Integrate v * tan(angle) / wheelbase as the road wheels straighten.
    # Travel the same yaw at the initial curvature to get the effective lag.
    yaw = -log(cos(angle)) * pose.speed / (wheelbase * rate * lock)
    if steering < 0:
        yaw = -yaw
    radius = wheelbase / np.tan(steering * lock)
    c, s = cos(yaw), sin(yaw)
    offset = np.array([s * radius, (1 - c) * radius, 0.0])
    rotation = pose.rotation @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return Pose(pose.t, pose.world(offset), rotation, pose.speed)


def preview_curvature(
    local: np.ndarray, near: int, v: float, wheelbase: float, *, follow_arcs: bool = False
) -> float | None:
    """Fit a tangent circle to the visible rear-axle path in the current frame."""
    path = local[near:, :2]
    distance = np.hypot(path[:, 0], path[:, 1])
    horizon = preview_distance(v, wheelbase)
    beyond = np.flatnonzero(distance >= horizon)
    if not len(beyond) or beyond[0] == 0:
        return None
    j = beyond[0]
    a, b = path[j - 1 : j + 1]
    fraction = (horizon - distance[j - 1]) / (distance[j] - distance[j - 1])
    x, y = a + fraction * (b - a)
    if a[0] < 0.0 or x <= 0.0:
        return None
    if b[0] <= a[0] or np.any(np.diff(path[: j + 1, 0]) < 0.0) or x < 0.5 * horizon:
        # The arc angle is twice the bearing of its chord. A fold before
        # a quarter turn usually means a late bend or a reversal.
        if not follow_arcs or abs(y) <= x or not _forward_arc(path[: j + 1], y):
            return None
    # Fit 2*y = k*r² by integrating over chord length. Repeated points
    # and uneven time steps then have no extra influence on the fit.
    radii = np.append(distance[:j], np.hypot(x, y))
    widths = np.diff(radii)
    if np.any(widths < 0):
        return None
    r2 = radii * radii
    cross = r2 * np.append(path[:j, 1], y)
    square = r2 * r2
    norm = widths @ (square[1:] + square[:-1])
    if norm <= 0.0:
        return None
    return float(2.0 * (widths @ (cross[1:] + cross[:-1])) / norm)


def _lane_fit(edge: "Section", normal, point, left_traffic):
    """Estimate the preferred lane centre and the clearance on either side."""
    along, opposing = edge.lanes
    if along <= 0 or opposing < 0:
        along, opposing = 1, int(edge.two_way)
    half_lane = edge.radius / (along + opposing)
    centre = (1.0 if left_traffic else -1.0) * opposing * half_lane
    clearance = max(0.0, half_lane - BODY_HALF_WIDTH)
    if along > 1 and clearance:
        # Weight lanes by the visual prediction to avoid aiming at a divider.
        offsets = centre + (2.0 * np.arange(along) - (along - 1)) * half_lane
        delta = (offsets - float((point - edge.start) @ normal)) / clearance
        cost = 0.5 * delta**2
        likelihood = np.exp(np.min(cost) - cost)
        centre = float(likelihood @ offsets / likelihood.sum())
    return centre, clearance


def _bend_support(pose, road, visual, reach, wheelbase):
    """How much of the front axle preview overlaps a bend in the requested direction?"""
    support = 0.0
    along = None
    for entry, exit_road in pairwise(road):
        if along is None:
            along = float((entry.start - pose.pos[:2]) @ entry.direction)
        along += entry.length
        if along > reach + wheelbase + max(entry.radius, exit_road.radius):
            break
        if along <= 0.0:
            continue
        sine = float(left_normal(entry.direction) @ exit_road.direction)
        if sine * visual <= 0.0:
            continue
        gap = exit_road.start - (entry.start + entry.length * entry.direction)
        if np.linalg.norm(gap) > entry.radius + exit_road.radius:
            break
        # A straight lane stops being a reliable reference at the near
        # edge of the crossing. Fade over the length of the preview.
        overlap = (wheelbase + reach + exit_road.radius - along) / reach
        support = max(support, sine * sine * min(1.0, overlap))
    return support


def route_fit(
    pose: Pose,
    road: Iterable["Section"],
    visual: float,
    wheelbase: float,
    left_traffic: bool = False,
    *,
    distance: float | None = None,
    path_k: float | None = None,
) -> tuple[float, float, float] | None:
    """Return map curvature, visual weight and lateral error in metres.

    Compare the two arcs over a band one wheelbase wide in travel order.
    If no forward section overlaps the band, there is no map correction.
    """
    preview = distance is not None
    if preview:
        road, bends = tee(road)
    if distance is None:
        distance = hypot(2.0 * wheelbase, PREVIEW_SECONDS * max(0.0, pose.speed))
    # Integrate in squared chord length q, where a tangent arc has y=k*q/2.
    low = distance * (distance - wheelbase)
    high = distance * (distance + wheelbase)
    cursor = low
    total = sum_q = sum_y = sum_space = 0.0
    forward = pose.rotation[:2, 0]
    norm = np.linalg.norm(forward)
    if not norm:
        return None
    forward = forward / norm
    left = left_normal(forward)
    # The visual endpoint can move between lanes during a lane change.
    y = max(-distance, min(distance, 0.5 * visual * distance**2))
    point = pose.pos[:2] + forward * sqrt(max(0.0, distance**2 - y**2)) + left * y
    for edge in road:
        axis = edge.direction
        normal = left_normal(axis)
        centre, clearance = _lane_fit(edge, normal, point, left_traffic)
        origin = edge.start - pose.pos[:2] + centre * normal
        cross = float(origin @ normal)
        projection = float(origin @ axis)
        # A point on this road is cross*normal + sqrt(q-cross**2)*axis.
        # Integrate the outgoing intersection of each circle only once.
        start = cross**2 + max(0.0, projection) ** 2
        end = cross**2 + max(0.0, projection + edge.length) ** 2
        if start >= high:
            break
        a = max(cursor, start)
        b = min(high, end)
        if b <= a:
            continue
        width = b - a
        length = (2.0 / 3.0) * ((b - cross**2) ** 1.5 - (a - cross**2) ** 1.5)
        integral = width * cross * normal + length * axis
        if integral @ forward <= 0.0:
            break
        total += width
        sum_q += width * (a + b) * 0.5
        sum_y += float(integral @ left)
        sum_space += width * clearance
        cursor = b
        if cursor >= high:
            break
    if not total:
        return None
    error = (0.5 * visual * sum_q - sum_y) / total
    space = sum_space / total
    coverage = min(1.0, total / (high - low))
    # Scale the Cauchy weight by the fraction of the band the map covers.
    weight = 1.0 - coverage * error**2 / (space**2 + error**2) if error else 1.0
    reference = 2.0 * sum_y / sum_q
    if preview and visual * (visual - reference) > 0.0 and weight < 1.0:
        support = _bend_support(pose, bends, visual, sqrt(high), wheelbase)
        release = min(1.0 - weight, abs(visual / (visual - reference)))
        if space > 0.0 and path_k is not None and path_k * visual > 0.0:
            # When both predictions leave the lane, centering on the
            # approach can reverse the requested turn. Compare the smaller
            # lateral displacement with the room left in the lane.
            shift = 0.5 * min(abs(visual), abs(path_k)) * sum_q / total
            agreement = min(1.0, shift / space)
            release += agreement * (1.0 - weight - release)
        weight += support * release
    return reference, weight, error


def visual_weight(pose, world, sections, wheelbase, action_k, path_k, left_traffic=False):
    """Weight path curvature against action curvature for a supported exit.

    A tangent arc with heading error a and lateral displacement d has
    residual k*d + cos(a) - 1 at alignment. Interpolate between the two
    model outputs to minimize that residual with a wheelbase prior.
    """
    if path_k == action_k:
        return 1.0
    # On a short preview, even small offsets can imply a large curvature.
    # Fall back to the action when no road section supports the path.
    if not sections:
        return 0.0
    forward = pose.rotation[:2, 0]
    forward = forward / np.linalg.norm(forward)
    lengths, tangent = path_tangents(world)
    reach = float(lengths.sum())
    best, weight = 0.0, 0.0
    for edge in sections:
        axis = edge.direction
        left = left_normal(axis)
        if (forward @ left) * path_k >= 0:
            continue
        start = pose.pos[:2] - edge.start
        nearest = np.clip(start @ axis, 0.0, edge.length)
        if np.linalg.norm(start - nearest * axis) > reach + edge.radius:
            continue
        cosine = float(forward @ axis)
        relative = world[1:, :2] - edge.start
        along = relative @ axis
        outside = along - np.clip(along, 0.0, edge.length)
        across = relative @ left
        # Confidence increases only if the visual path itself rotates into
        # this finite segment. Distant or unrelated streets carry little weight.
        alignment = np.maximum(tangent @ axis, 0.0)
        score = (alignment - max(0.0, cosine)) / (1.0 + (outside**2 + across**2) / edge.radius**2)
        idx = int(np.argmax(score))
        support = float(score[idx])
        if support <= best:
            continue
        best = support
        centre = 0.0
        if edge.two_way:
            centre = (0.5 if left_traffic else -0.5) * edge.radius
        d = float(start @ left) - centre
        action_error = d * action_k + cosine - 1.0
        path_error = d * path_k + cosine - 1.0
        prior = (wheelbase * (path_k - action_k)) ** 2
        delta = path_error - action_error
        # A small change of bearing only weakly supports geometric feedback.
        # The confidence tends to zero as the road and car become parallel.
        confidence = support * (float(alignment[idx]) + max(0.0, cosine))
        weight = (prior * confidence - support * delta * action_error) / (
            prior + support * delta**2
        )
    return float(np.clip(weight, 0.0, 1.0))
