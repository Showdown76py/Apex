"""G29 tracking limits and pulse calculations in degrees and seconds."""

import math

# Leave room for tracking error and coast before reaching the wheel stop.
DRIVE_TRAVEL = 425.0
TRACKING_ERROR = 8.0
SERVO_LEAD = 6.9
FOLLOW_TRAVEL = DRIVE_TRAVEL - TRACKING_ERROR
STILL_TOLERANCE = 1.65
# The native position effect expires after 10 ms and restarts from zero.
EFFECT_TTL = 0.010


def converging(goal, angle, car_velocity, rim_velocity):
    """Can the rim coast to the reversing car angle within 55 ms?"""
    gap = goal - angle
    return (
        rim_velocity * gap > 0.0
        and car_velocity * gap < 0.0
        and abs(gap) <= 0.055 * abs(rim_velocity - car_velocity)
    )


def unwind_ahead(preview, goal, angle, rim_velocity):
    """A pending BeamNG command can veto torque before the car angle updates."""
    if preview is None:
        return False
    command, velocity = preview
    return (
        velocity * rim_velocity < 0
        and (goal - angle) * rim_velocity > 0
        and (command - angle) * math.copysign(1.0, rim_velocity)
        <= 0.055 * abs(rim_velocity - velocity)
    )


def ramp_damping(level, raw, filtered, ramp):
    """Reduce a moving pulse when the encoder overtakes a slowing ramp.

    The 25 ms filter lags acceleration. The measured gain is about nine
    DirectInput units per degree/s. Damping may reduce torque to zero.
    """
    rising = max(0.0, abs(raw) - abs(filtered))
    excess = max(0.0, abs(raw) - abs(ramp)) if ramp * level > 0.0 and raw * level > 0.0 else 0.0
    damping = min(320, round(5.0 * rising)) + round(9.0 * excess)
    return (1 if level > 0 else -1) * max(0, abs(level) - damping)


def rest_tolerance(angle):
    # Static friction leaves a larger gap at high steering angles.
    return STILL_TOLERANCE + min(1.0, max(0.0, (abs(angle) - 45.0) / 40.0)) * (
        3.0 - STILL_TOLERANCE
    )


def position_level(error, speed, demand=0.0, *, rate=40.0, angle=0.0):
    """Signed hundredths of a percent. Coast during the measured travel delay."""
    # Ignore small offsets even while the target is moving.
    if not all(map(math.isfinite, (error, speed, demand))) or not 1.05 < abs(error) <= 8:
        return 0
    if abs(demand) < 6 and abs(error) <= rest_tolerance(angle):
        return 0
    # Give a moving target a short lead, never reverse through zero or
    # accelerate away from a stationary reference. Velocity is in deg/s.
    toward = max(0.0, min(rate, demand if error > 0 else -demand))
    residual = abs(error) - 0.065 * abs(speed) + 0.048 * toward
    if residual < 0.4 or abs(speed) > min(52.0, rate + 2.0) or speed * error < -12:
        return 0
    level = min(2400, round(1780 + 150 * residual + 100 * max(0.0, residual - 2.5) + 10 * toward))
    return level if error > 0 else -level


def pulse_spacing(error, speed, demand, angle=0.0):
    """Space out fine positioning. Close the gap only on a moving reference."""
    # The rim slows at high right lock. Shorten spacing there first.
    if angle < -40 and demand < -7 and error < -2.0 and abs(speed) < 32.0:
        return 0.016
    if demand * error > 0 and abs(demand) > 2.0 and abs(error) > 3.5 and abs(speed) < 38.0:
        return 0.016
    if demand * error <= 0 or abs(demand) < 9 or abs(error) < 1.0 or abs(speed) > 38:
        return 0.024
    deficit = max(0.0, abs(demand) - abs(speed))
    return max(0.016, 0.024 - 0.0025 * (abs(error) - 1) - 0.00045 * deficit)


def smooth_rest(angle):
    # Allow more slack at steady lock than near centre.
    return min(3.0, STILL_TOLERANCE + 0.15 * max(0.0, abs(angle) - 6.0))


def smooth_level(
    error, speed, demand, previous, *, rate, angle, bench_velocity=False, requested=0.0
):
    """Return a signed torque level in hundredths of a percent."""
    if not all(map(math.isfinite, (error, speed, demand, previous, rate, angle, requested))):
        return 0
    gap = abs(error)
    fast = rate > 50.0
    servo = 70 < rate <= (240 if bench_velocity else 160)
    if (
        not 1.05 < gap <= TRACKING_ERROR
        or abs(angle) > DRIVE_TRAVEL
        or abs(speed) > (rate + 3.0 if servo else min(72.0, rate + 2.0))
    ):
        return 0
    sign = 1 if error > 0 else -1
    v, follow = speed * sign, min(rate, max(0.0, demand * sign))
    # Near the end of a stroke the filtered demand still takes ~100 ms
    # to decay. Release immediately when both movement and demand drop.
    if v < -12 or (
        gap <= smooth_rest(angle)
        and (follow < 3 or (v < 2.0 and follow < 12.0 and abs(angle) > 15))
    ):
        return 0
    # Estimate remaining travel after coasting. No integral against stiction.
    ahead = gap + 0.045 * follow - 0.055 * max(0.0, v)
    if ahead < 0.45 or previous * sign < 0:
        return 0
    if servo:
        # Under load, the local travel limit can slow the reference.
        # Blend in the requested speed only once the rim is moving.
        if bench_velocity and requested * sign > 0 and v > 30:
            load = min(1.0, max(0.0, (gap - 4.0) / 2.0))
            follow += load * (min(rate, abs(requested)) - follow)
        desired = min(
            rate, follow + 8.0 * (gap - 2.5), math.sqrt(1100.0 * max(0.0, gap - 1.0) + follow**2)
        )
        if (
            v > max(20.0, desired + 15.0)
            or desired <= 0
            or (bench_velocity and requested * sign > 0 and v > abs(requested) + 12.0)
        ):
            return 0
        bias = 1420.0 + min(140.0, max(0.0, -angle * sign))
        effort = bias + 6.0 * desired + 6.0 * (desired - v) + 35.0 * (gap - 3.0)
        start = min(2400.0, 1850.0 + 95.0 * (gap - 1.05) + 1.4 * follow)
        blend = min(1.0, max(0.0, v / 15.0))
        level = round(start + blend * (effort - start))
        # A stalled encoder can't qualify for extra effort.
        ceiling = 2400
        if bench_velocity and v > 30:
            ceiling += round(min(600.0, max(0.0, follow - 90.0) * 9.0))
        return sign * min(ceiling, abs(previous) + 210, max(0, level))
    # Reduce effort early because filtered speed rises briefly after release.
    desired = min(rate, follow + 7.0 * (gap - 1.6), math.sqrt(650.0 * ahead))
    if fast and follow > 30:
        # Allow more stopping distance as the rim speeds up.
        blend = min(1.0, (follow - 30.0) / 25.0)
        desired = min(rate, follow + 6.0 * (gap - 2.0), math.sqrt((650.0 + 510.0 * blend) * ahead))
    moving = min(1.0, max(0.0, v / 9.0))
    start = min(2050.0, 1850.0 + 85.0 * (gap - 1.05) + 1.4 * follow)
    # Moving friction depends on angle and direction.
    bias = (
        1360.0 + min(65.0, max(0.0, angle - 40.0))
        if sign > 0
        else 1425.0 + min(155.0, max(0.0, -angle * 2.0))
    )
    cruise = (
        bias + 5.0 * desired + 8.0 * (desired - v) + 67.0 * (gap - 1.6) + 90.0 * max(0.0, gap - 3.0)
    )
    if fast and v > 46:
        cruise -= 5.0 * (v - 46.0) + 9.0 * max(0.0, v - 62.0)
    level = round(start + (cruise - start) * moving)
    return sign * min(2050, abs(previous) + 210, max(0, level))
