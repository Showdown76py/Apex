import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from apex.continuous import ExposureHistory
from apex.types import Pose


def sample(t, yaw):
    return Pose(
        t, np.array([3 * t, t, 0.0]), Rotation.from_euler("z", yaw, degrees=True).as_matrix(), 2 * t
    )


def test_lag_compensation_with_irregular_sensor_times_and_yaw_wrap():
    h = ExposureHistory(0.06)
    first = sample(10.0, 179.0)
    h.push(first)
    assert h.sample() is first
    for t, yaw in [(10.02, 179.0), (10.04, -179.0), (10.055, -177.0), (10.09, -174.0)]:
        h.push(sample(t, yaw))
    p = h.sample()
    assert p.t == pytest.approx(10.03)
    assert p.pos == pytest.approx([30.09, 10.03, 0])
    assert p.speed == pytest.approx(20.06)
    assert p.rotation == pytest.approx(np.diag([-1.0, -1.0, 1.0]))
    assert len(h.poses) == 4


def test_zero_delay_and_bad_inputs():
    h = ExposureHistory(0.0)
    for t in (0.0, 0.02, 0.04):
        pose = sample(t, 0.0)
        h.push(pose)
        assert h.sample() is pose and len(h.poses) == 1
    for bad in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            ExposureHistory(bad)
