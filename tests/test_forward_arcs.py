"""Only admit bends that are still travelling forwards along the curve."""

import numpy as np
import pytest

from apex.control import preview_curvature


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("angle", [100.0, 120.0, 151.0, 164.0])
def test_circle_can_cross_transverse_axis(side, angle):
    radius = 4.5
    wheelbase = 2.81
    theta = np.linspace(0.0, np.deg2rad(angle + 5.0), 31)
    points = np.column_stack((radius * np.sin(theta), side * radius * (1.0 - np.cos(theta))))
    h = 2.0 * radius * np.sin(np.deg2rad(angle) / 2.0)
    speed = np.sqrt(h**2 - wheelbase**2) / 1.35
    assert preview_curvature(points, 0, speed, wheelbase) is None
    expected = side / radius
    assert preview_curvature(points, 0, speed, wheelbase, follow_arcs=True) == pytest.approx(
        expected, abs=0.0003
    )
    duplicated = np.insert(points, 9, points[9], axis=0)
    assert preview_curvature(duplicated, 0, speed, wheelbase, follow_arcs=True) == pytest.approx(
        expected, abs=0.0003
    )
    shifted = np.vstack(([20.0, 7.0], points))
    assert preview_curvature(shifted, 1, speed, wheelbase, follow_arcs=True) == pytest.approx(
        expected, abs=0.0003
    )


@pytest.mark.parametrize(
    "points",
    [
        [(0.0, 0.0), (0.3, 1.0), (0.6, 2.0), (0.9, 3.0)],  # lateral drift
        [(0.0, 0.0), (0.0, 1.0), (0.0, 2.0), (0.0, 3.0)],  # sideways
        [(0.0, 0.0), (-1.0, 0.0), (-2.0, 0.0), (-3.0, 0.0)],  # reverse
        [(0.0, 0.0), (1.0, 0.0), (0.3, 1.5), (0.1, 3.0)],  # sharp reversal
        [(0.0, 0.0), (2.0, 0.0), (1.7, 0.3), (1.2, 3.0)],  # radius retracts
        [(0.0, 0.0), (0.5, 0.2), (0.9, 1.0), (0.8, 2.0)],  # too short
        [(0.0, 0.0), (1.0, 0.5), (1.0, 1.0), (0.4, 2.0), (-1.0, 3.0)],  # behind
        [(0.0, 0.0), (2.0, 0.0), (2.6, 0.6), (2.5, 1.8)],  # straight, then a late bend
        [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
    ],
)
def test_bad_chord_not_rescued(points):
    assert preview_curvature(np.array(points), 0, 0.0, 2.81, follow_arcs=True) is None


def test_normal_path_unchanged():
    x = np.arange(20.0) * 0.5
    points = np.column_stack((x, 0.04 * x * x))
    assert preview_curvature(points, 0, 4.0, 2.81, follow_arcs=True) == preview_curvature(
        points, 0, 4.0, 2.81
    )
