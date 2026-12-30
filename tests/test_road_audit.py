import numpy as np
import pytest

from apex.spring import T
from scripts.audit_acceleration import from_plan
from scripts.yellow_audit import double_yellow, estimate, pixel_path


def test_reproject_left_of_camera_and_mask_backwards_points():
    pts = np.array([[10.0, 0.0, 0.0], [10.0, 1.0, -1.0], [-5.0, 0.0, 0.0]])
    u, v, valid = pixel_path(pts, "narrow")
    assert u[:2].tolist() == [256, 165]
    assert v[:2].tolist() == [48, 139]
    assert valid.tolist() == [True, True, False]


def test_two_stripes_not_rails_or_occlusion():
    valid = np.ones(120, bool)
    px = np.zeros((120, 3), np.uint8)
    px[10:20] = px[30:41] = [151, 132, 113]
    assert double_yellow(px, valid) is None
    px[10:20] = px[30:41] = [250, 232, 187]
    assert double_yellow(px, valid) == 10
    valid[:20] = False
    assert double_yellow(px, valid) is None
    valid[:] = True
    px[53:64] = [250, 232, 187]
    assert double_yellow(px, valid) is None


def test_two_crops_of_one_exposure_are_not_two_measurements():
    data = [(t, v, x) for t, x in enumerate((0.11, 0.12, 0.13)) for v in ("wide", "narrow")]
    assert not estimate(data[:4])
    assert estimate(data)["margin"][1] == pytest.approx(0.12)
    assert not estimate([(0, "wide", -0.4), (1, "wide", 0.0), (2, "wide", 0.4)])


def test_openpilot_trajectory_acceleration_reproduces_constant_acceleration():
    for a in (-2.0, 0.0, 2.0):
        for delay in (0.05, 0.575, 1.0):
            assert from_plan(5.0 + T * a, a, delay) == pytest.approx(a)
    for delay in (0.0, np.nan):
        with pytest.raises(ValueError):
            from_plan(T, 0.0, delay)
