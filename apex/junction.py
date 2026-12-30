"""Steering corrections and speed limits for visually supported junctions."""

from math import atan, atan2, hypot, sqrt

import numpy as np

from .trajectory import PREVIEW_SECONDS, left_normal, path_tangents
from .types import BODY_HALF_WIDTH


def corner_residual(pose, junction, left_traffic, wheelbase, body_half, curvature, support):
    """Soften a visual turn when the inside rear wheel would clip a corner.

    At curvature k the swept inner radius is 1/k minus the half-width h.
    A corner (x, y) clears the car if k*(x²+y²-h²)/2 <= y-h.
    """
    a, b, side = junction.incoming, junction.outgoing, junction.side
    if side * curvature <= 0.0 or support <= 0.0 or not a.lanes[0]:
        return curvature
    origin = a.start + a.length * a.direction
    # A connector or splitter is a different road, with its own width.
    if np.linalg.norm(b.start - origin) > 1.0e-4:
        return curvature
    n = left_normal(a.direction)
    m = left_normal(b.direction)
    den = float(a.direction @ m)
    if -side * den <= 0.0:
        return curvature
    limit = a.radius
    if a.two_way and a.lanes[1] and side == (-1 if left_traffic else 1):
        # Crossing the opposite stream begins at the near side of the
        # intersection. Use the actual split of lanes on this approach.
        limit = a.radius * (a.lanes[0] - a.lanes[1]) / sum(a.lanes)
    vertex = origin + side * limit * n
    vertex += a.direction * ((side * b.radius - (vertex - b.start) @ m) / den)
    forward = pose.rotation[:2, 0]
    forward = forward / np.linalg.norm(forward)
    offset = vertex - pose.pos[:2]
    x = float(offset @ forward)
    y = side * float(offset @ left_normal(forward))
    if x <= 0.0:
        return curvature
    arm = 0.5 * (x * x + y * y - body_half**2)
    if arm <= 0.0:
        return curvature
    # Near the corner, fade back to the visual turn as the lever arm shrinks.
    error = max(0.0, arm * side * curvature - max(0.0, y - body_half))
    prior = 0.5 * wheelbase**2
    return curvature - support * side * error * arm / (arm**2 + prior**2)


def tangent_entry(pose, junction, wheelbase, k, support, left_traffic=False, path_k=0.0):
    """Tighten a turn into a single lane before reaching its outer edge."""
    a, b, side = junction.incoming, junction.outgoing, junction.side
    if not support or side * k <= 0.0 or b.two_way or a.lanes[0] != 1 or b.lanes != (1, 0):
        return k
    fwd = pose.rotation[:2, 0]
    normal = left_normal(b.direction)
    pos = pose.pos[:2] - b.start
    distance = side * float(pos @ normal)
    sine = -side * float(fwd @ normal)
    preview = hypot(wheelbase, PREVIEW_SECONDS * pose.speed) + wheelbase
    if sine <= 0.0 or distance <= wheelbase or pos @ b.direction >= b.length:
        return k
    space = distance + max(0.0, b.radius - BODY_HALF_WIDTH)
    required = (1.0 - float(fwd @ b.direction)) / space
    if a.two_way:
        # A crossing needs room on the approach as well. Use the
        # tangent opening of the crossing and the swept inside edge.
        arc = junction.tangent_arc(left_traffic)
        if side != (-1 if left_traffic else 1) or not arc:
            return k
        # Lane centering can suppress the turn while the front axle enters.
        if distance > arc[1] + wheelbase:
            return k
        visual = min(required, side * path_k)
        residual = side * corner_residual(
            pose, junction, left_traffic, wheelbase, BODY_HALF_WIDTH, side * required, support
        )
        required = max(visual, residual) if distance <= arc[1] else visual
    elif distance > preview:
        return k
    return k + side * support * max(0.0, required - side * k)


def finish_steering(pose, junction, left_traffic, wheelbase, k, steer, yaw, lag, jerk, sections=()):
    """Allow for the yaw accumulated as the steering rack returns to neutral."""
    a, b, side = junction.incoming, junction.outgoing, junction.side
    lane = b.lane_offset(side, left_traffic)
    if (
        lane is None
        or b.lanes[0] != 1
        or side * k <= 0.0
        or side * steer <= 0.0
        or pose.speed <= 0.0
        or side * yaw <= 0.0
        or b.length < 2.0 * wheelbase
    ):
        return k
    fwd = pose.rotation[:2, 0]
    normal = left_normal(b.direction)
    pos = pose.pos[:2] - b.start
    along = float(pos @ b.direction)
    lateral = float(pos @ normal) - lane
    # Keep a close but unrelated branch out of the fit.
    if (
        along < -a.radius - wheelbase
        or along >= b.length
        or abs(lateral) > b.radius + wheelbase
        or fwd @ b.direction <= 0.0
        or side * (a.direction[0] * fwd[1] - a.direction[1] * fwd[0]) <= 0.0
    ):
        return k
    remaining = atan2(float(-fwd @ normal), float(fwd @ b.direction))
    # The front axle can still be outside the lane as the rear crosses it.
    front_error = lateral + wheelbase * float(fwd @ normal)
    remaining -= atan2(front_error, max(wheelbase, b.length - along))
    # The connector may lead straight into a narrower road or another bend.
    if sections:
        next_edge = sections[-1]
        end = b.start + b.length * b.direction
        connected = np.linalg.norm(next_edge.start - end) < 1.0e-4
        if connected:
            # Keep turning if the tangent would leave the next lane.
            look = min(next_edge.length, hypot(wheelbase, PREVIEW_SECONDS * pose.speed))
            drift = side * float(next_edge.direction @ normal) * look
            margin = next_edge.radius / max(1, sum(next_edge.lanes)) - BODY_HALF_WIDTH
            if drift > max(0.0, margin):
                return k
        if (
            connected
            and not b.two_way
            and next_edge.lanes == (1, 0)
            and next_edge.radius < b.radius
            and next_edge.direction @ b.direction > 0.0
        ):
            axis = next_edge.direction
            left = left_normal(axis)
            gap = float((end - pose.pos[:2]) @ axis)
            travel = 2.0 * abs(yaw) * wheelbase / abs(np.tan(steer))
            if 0.0 < gap < travel + wheelbase:
                target = atan2(float(-fwd @ left), float(fwd @ axis))
                target += atan2(float((end - pose.pos[:2]) @ left), gap + wheelbase)
                remaining = side * min(side * remaining, side * target)
    # Rack slew and the jerk bound act concurrently. Account only for
    # yaw in excess of the rack integral if the jerk bound is slower.
    v = pose.speed
    actual = np.tan(steer) / wheelbase
    jerk_time = abs(actual) * v * v / jerk
    unwind = max(abs(yaw), abs(actual) * v * jerk_time * 0.5)
    free = side * remaining - unwind - v * lag * abs(actual)
    lever = v * lag
    return side * min(side * k, max(0.0, free) / max(lever, 1.0e-6))


def turn_support(pose, world, junction, left_traffic=False):
    """Strength of the visual trajectory joining the selected finite exit."""
    enter, leave, side = junction.incoming, junction.outgoing, junction.side
    lane = leave.lane_offset(side, left_traffic)
    if lane is None or len(world) < 3:
        return 0.0
    fwd = pose.rotation[:2, 0]
    out = leave.direction
    normal = left_normal(out)
    cosine = float((fwd / np.linalg.norm(fwd)) @ out)
    if cosine >= 1.0:
        return 0.0
    _, tangent = path_tangents(world)
    r = world[1:, :2] - leave.start
    beyond = r @ out
    outside = beyond - np.clip(beyond, 0.0, leave.length)
    error2 = outside**2 + (r @ normal - lane) ** 2
    align = tangent @ out
    # Require a forecast that reaches the finite branch and points more
    # along it than along the road we are leaving.
    if not np.any(
        (error2 <= (enter.radius + leave.radius) ** 2)
        & (align > 0.0)
        & (align > tangent @ enter.direction)
    ):
        return 0.0
    gain = np.maximum(align - max(0.0, cosine), 0.0) / (1.0 - cosine)
    return min(1.0, float(np.max(gain / (1.0 + error2 / leave.radius**2))))


def junction_feedback(
    pose,
    world,
    junction,
    wheelbase,
    base_k,
    path_k,
    left_traffic=False,
    *,
    unwind_time,
    unwind_yaw=0.0,
    body_half_width=BODY_HALF_WIDTH,
    tangent_exit=False,
    corner_clearance=False,
    min_radius=0.0,
):
    """Blend the visual turn with the approach and exit lane constraints."""
    enter, leave, side = junction.incoming, junction.outgoing, junction.side
    lane = leave.lane_offset(side, left_traffic)
    if lane is None or side * path_k <= 0.0 or len(world) < 3:
        return None
    fwd = pose.rotation[:2, 0]
    fwd = fwd / np.linalg.norm(fwd)
    out = leave.direction
    normal = left_normal(out)
    cosine = float(fwd @ out)
    sine = float(-fwd @ normal)
    delta = pose.pos[:2] - leave.start
    along = float(delta @ out)
    d = float(delta @ normal) - lane
    if side * sine <= 0.0 or cosine >= 1.0 or along >= leave.length:
        return None

    support = turn_support(pose, world, junction, left_traffic)
    if support <= 0.0:
        return None

    # A tangent exit requires k*d = 1-cos(theta). Near d=0 use a pursuit
    # distance that includes the time to unwind lateral acceleration.
    look = np.hypot(np.hypot(wheelbase, pose.speed * unwind_time), d)
    pursuit = 2.0 * (look * sine - d * cosine) / (look**2 + d**2)
    lever = side * max(0.0, side * d)
    # Aiming short of the tangent point d*cot(theta/2) unwinds too early.
    if tangent_exit and d * sine > look * (1.0 - cosine):
        fit = (1.0 - cosine) / d
    else:
        fit = (lever * (1.0 - cosine) + wheelbase**2 * pursuit) / (lever**2 + wheelbase**2)
    confidence = support * min(1.0, abs(path_k) * look / (1.0 - cosine))
    # Discount the yaw accumulated while unwinding.
    remaining_yaw = abs(atan2(sine, cosine))
    if side * unwind_yaw > 0.0:
        confidence *= max(0.0, 1.0 - (unwind_yaw / remaining_yaw) ** 2)
    k = base_k + confidence * (fit - base_k)

    # Keep the approach lane until the rear axle reaches the crossing.
    axis = enter.direction
    left = left_normal(axis)
    pos = pose.pos[:2] - enter.start
    split = enter.start + enter.length * axis
    gap = abs(float((leave.start - split) @ normal))
    remaining = enter.length - float(pos @ axis) - max(0.0, leave.radius - gap)
    crosses = side == (-1 if left_traffic else 1)
    if remaining > 0.0 and (not crosses or enter.lanes[1]):
        # Inside turns need the whole body clear of the kerb. A mapped
        # splitter can precede the crossing instead of lying at its centre.
        centre = (
            enter.lane_offset(side, left_traffic)
            if crosses
            else side * max(0.0, enter.radius - body_half_width)
        )
        slope = float(fwd @ left)
        arm = 0.5 * remaining**2
        # Correcting an existing offset this late can force a counter-turn.
        straight = side * (pos @ left - centre + remaining * slope)
        intrusion = max(0.0, straight + arm * side * k) - max(0.0, straight)
        k -= support * side * intrusion * arm / (arm**2 + wheelbase**4)
    feedback = dict(
        lane_offset=float(lane), lane_error=d, support=support, unwind_yaw=float(unwind_yaw)
    )
    arc = junction.tangent_arc(left_traffic, body_half_width) if corner_clearance else None
    if arc and arc[0] >= min_radius:
        # Use the mapped corner only if it can be cleared at full lock.
        adjusted = corner_residual(
            pose, junction, left_traffic, wheelbase, body_half_width, k, support
        )
        if adjusted != k:
            feedback["corner_delta_k"] = float(adjusted - k)
            k = adjusted
    return dict(feedback, lane_k=float(k))


def corner_preview(
    pose,
    world,
    junction,
    left_traffic,
    wheelbase,
    lock,
    rate,
    accel,
    jerk,
    body_half=BODY_HALF_WIDTH,
):
    """Limit speed for a tangent arc that clears the inner corner."""
    a, b, side = junction.incoming, junction.outgoing, junction.side
    if len(world) < 3 or not (a.lanes[0] and b.lanes[0]) or rate <= 0.0:
        return None
    arc = junction.tangent_arc(left_traffic, body_half)
    if arc is None:
        return None
    c = float(a.direction @ b.direction)
    normal = left_normal(b.direction)
    sine = -side * float(a.direction @ normal)
    if sine <= 0.0 or pose.rotation[:2, 0] @ (b.direction - a.direction) >= 0.0:
        return None
    exit_lane = b.lane_offset(side, left_traffic)
    delta = (pose.pos[:2] - b.start) @ normal - exit_lane
    if side * delta <= 0.0:
        return None
    # On a straight forecast there is no evidence for the curve. Require
    # part of the predicted path close to this exit and pointing along it.
    ds = np.diff(world[:, :2], axis=0)
    lengths = np.hypot(ds[:, 0], ds[:, 1])
    projected = ds @ b.direction
    toward = (projected > 0.0) & (projected > ds @ a.direction) & (lengths > 0.0)
    if not np.any(toward):
        return None
    p = world[1:, :2][toward] - b.start
    along = p @ b.direction
    beyond = along - np.clip(along, 0.0, b.length)
    if not np.any(np.hypot(p @ normal - exit_lane, beyond) <= a.radius + b.radius):
        return None
    radius = max(arc[0], wheelbase / np.tan(lock))
    # The tangent point precedes the intersection by R*tan(theta/2).
    # Include the steering ramp and measured speed response in the delay.
    distance = max(0.0, (side * delta - radius * (1.0 - c)) / sine)
    ramp = max(accel / jerk, atan(wheelbase / radius) / (rate * lock))
    delay = 1.0 / 1.6 + 0.5 * ramp
    turn_speed = sqrt(accel * radius)
    bound = max(
        turn_speed,
        sqrt(turn_speed * turn_speed + 2.0 * accel * distance + (accel * delay) ** 2)
        - accel * delay,
    )
    return dict(
        corner_speed=float(bound), corner_radius=float(radius), corner_distance=float(distance)
    )


def turn_reach(
    pose,
    world,
    junction,
    left_traffic,
    wheelbase,
    lock,
    rate,
    accel,
    jerk,
    steering,
    *,
    progress=False,
):
    """Estimate the speed feasible with the steering angle and room left."""
    a, b, side = junction.incoming, junction.outgoing, junction.side
    if len(world) < 3 or rate <= 0.0 or pose.speed <= 0.0 or not a.lanes[0] or not b.lanes[0]:
        return None
    if np.linalg.norm(b.start - a.start - a.direction * a.length) > a.radius + b.radius:
        return None
    f = pose.rotation[:2, 0]
    f = f / np.linalg.norm(f)
    cosine = float(f @ b.direction)
    norm = left_normal(b.direction)
    sine = -side * float(f @ norm)
    if sine <= 0.0 or cosine >= float(f @ a.direction):
        return None
    # Require a forecast that reaches this crossing while moving forward.
    relative = world[1:, :2] - b.start
    step = np.diff(world[:, :2], axis=0)
    if not np.any(
        (step @ f > 0.0)
        & (np.abs(relative @ a.direction) <= b.radius)
        & (np.abs(relative @ b.direction) <= a.radius)
    ):
        return None
    remaining = side * (float((pose.pos[:2] - b.start) @ norm) - b.lane_offset(side, left_traffic))
    # k*d = 1-cos(theta). During a linear steering ramp, about half the
    # ramp length is lost from the available tangent. Include the same
    # speed-loop time constant as corner_preview. Solve the quadratic in v.
    minimum = wheelbase / np.tan(lock)
    radius = max(minimum, remaining / (1.0 - cosine))
    need = atan(wheelbase / radius)
    built = side * steering * lock
    ramp = max(0.0, (need - built) / (rate * lock), accel / jerk * (1.0 - built / need))
    delay = sine * (1.0 / 1.6 + 0.5 * ramp)
    if progress:
        # Discount the part of the steering ramp already completed.
        fraction = radius * np.tan(built) / wheelbase
        delay *= 1.0 - min(1.0, max(0.0, fraction))
    k = (1.0 - cosine) / accel
    speed = 2.0 * max(0.0, remaining) / (delay + sqrt(delay**2 + 4.0 * k * max(0.0, remaining)))
    speed = max(sqrt(accel * minimum), speed)
    return dict(
        corner_speed=float(speed),
        corner_radius=float(radius),
        corner_distance=float(remaining),
        reachable=True,
    )
