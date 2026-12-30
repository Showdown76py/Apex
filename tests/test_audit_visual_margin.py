import numpy as np
import pytest

from apex.types import Pose
from scripts.audit_visual_margin import audit, body, compare, project, residual


def example():
    rig = np.array([1.85, 0.0, 1.30])
    pose = Pose(1.0, np.array([10.0, 0.4, 0.0]), np.eye(3), 4.0)
    points = body(pose, 2.81)
    edges = np.broadcast_to(np.array([2.0, -2.0])[:, None], (2, 33))
    return points, np.zeros((1, 3)), np.eye(3)[None], rig, edges[None]


def test_projection_and_margin_are_in_the_original_camera_frame():
    pts, origin, rot, mount, edges = example()
    loc, pixels, valid = project(pts, origin, rot, mount)
    np.testing.assert_allclose(loc[0, 0], [8.15, 1.35, -1.3])
    assert np.all(valid)
    assert pixels[0, 0, 0] < 256.0 < pixels[0, 1, 0]
    assert pixels[0, 0, 1] > pixels[0, 2, 1] > 151.8
    m = residual(pts, origin, rot, mount, edges)
    np.testing.assert_allclose(m, [[0.65, 1.45, 0.65, 1.45]])
    r = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    offset = np.array([28.0, -36.0, 8.0])
    np.testing.assert_allclose(
        residual(pts @ r.T + offset, origin + offset, r[None], mount, edges), m
    )


@pytest.mark.parametrize(
    "move",
    [[-15.0, 0.0, 0.0], [-7.0, 0.0, 0.0], [0.0, 18.0, 0.0], [0.0, 0.0, 8.0], [200.0, 0.0, 0.0]],
)
def test_unseen_points_remain_unscored(move):
    pts, origin, rot, mount, edges = example()
    assert np.isnan(residual(pts + move, origin, rot, mount, edges)).all()
    assert compare(1.0, pts + move, [(0.5, origin[0], rot[0], edges[0])], mount) is None


def test_reversed_edges_and_missing_points_are_not_evidence():
    pts, origin, rot, mount, edges = example()
    assert np.isnan(residual(pts, origin, rot, mount, edges[:, ::-1])).all()
    views = [(0.25, origin[0], rot[0], edges[0]), (0.5, origin[0], rot[0], edges[0])]
    pts[0, 1] += 2.0
    pts[2, 0] = 0.0
    obs = compare(1.0, pts, views, mount)
    assert obs["rear_l"]["median"] == -1.35
    assert obs["rear_l"]["latest"] == 0.5 and obs["rear_l"]["n"] == 2
    assert "front_l" not in obs
    with pytest.raises(ValueError):
        residual(pts, origin, rot, mount, edges[:, :, :10])
    with pytest.raises(ValueError):
        project(pts, origin, rot, mount[:2])
    with pytest.raises(ValueError):
        list(audit(None, 12.0, 1.0))
