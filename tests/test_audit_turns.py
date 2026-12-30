import numpy as np
import pytest

from apex.navigation import Section
from scripts.audit_turns import crossing, stats


def drive(y, z=0.0, heading=(1.0, 0.0)):
    x = np.arange(0.0, 15.0, 0.5)
    returns = np.zeros((len(x), 9))
    returns[:, 0] = x / 5.0
    returns[:, 1] = x
    returns[:, 2] = y
    returns[:, 3] = z
    returns[:, 4:6] = heading
    returns[:, 7] = 5.0
    returns[:, 8] = 1.0
    return returns


def street():
    return Section(np.zeros(2), np.array([1.0, 0.0]), 16.0, 7.2, True, (2, 2))


@pytest.mark.parametrize(
    "side,left,lane", [(1, False, -1.8), (-1, False, -5.4), (1, True, 5.4), (-1, True, 1.8)]
)
def test_two_axles_at_interpolated_plane(side, left, lane):
    v = crossing(drive(lane + 0.2), street(), side, 9.25, 2.7, left)
    assert v["front"] == v["rear"] == 0.2
    assert v["at"] == 1.85 and v["kmh"] == 18.0 and v["yaw"] == 0.0
    assert v["auto"] and v["lane"] == 0.65


def test_adjacent_lane_and_opposing_lane_are_distinct():
    adjacent = crossing(drive(-1.8), street(), -1, 9.25, 2.7)
    opposite = crossing(drive(1.8), street(), -1, 9.25, 2.7)
    assert adjacent["lane"] < 0.0 < adjacent["side"]
    assert opposite["side"] < 0.0
    summary = stats([{"exit": x} for x in [adjacent, opposite, None, dict(opposite, auto=False)]])
    assert summary["planned"] == 4 and summary["scored"] == 2
    assert summary["outside_lane"] == 2 and summary["outside_side"] == 1


def test_crossing_rejects_overpass_missing_front_behind_and_jumps():
    s = drive(-5.4)
    assert crossing(s, street(), -1, 18.0, 2.7) is None
    assert crossing(s, street(), -1, 2.5, 2.7) is None
    assert crossing(s, street(), -1, 9.25, 2.7, altitude=7.0) is None
    assert crossing(s, street(), -1, 9.25, 2.7, after=10.0) is None
    assert crossing(drive(-5.4, heading=(-1.0, 0.0)), street(), -1, 9.25, 2.7) is None
    assert crossing(s[::5], street(), -1, 9.25, 2.7) is None


def through_drive():
    from apex.navigation import Junction, RoadMap

    points = [
        [-9.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [24.0, 0.0, 0.0],
        [30.0, 0.0, 0.0],
        [24.0, 12.0, 0.0],
    ]
    links = [[1], [0, 2], [1, 3], [2, 4, 5], [3], [3]]
    m = RoadMap(
        {
            str(i): [point, 4.0, list(map(str, edges)), [[1, 1]] * len(edges)]
            for i, (point, edges) in enumerate(zip(points, links))
        }
    )
    j = Junction(m.section(0, 1), m.section(1, 2), 1)
    samples = np.vstack([drive(-2.0), drive(-2.0)])
    samples[30:, 0] += 3.0
    samples[30:, 1] += 15.0
    return m, [1, 2, 3, 4], j, 2.7, False, samples


def test_follow_checks_drift_after_first_aligned_exit_and_stops_before_new_decision():
    from scripts.audit_turns import follow_through

    args = through_drive()
    s = args[-1]
    normal = follow_through(*args)
    assert normal["complete"] and normal["worst"]["lane"] == 1.05
    s[s[:, 1] >= 20, 2] += 4.0
    assert follow_through(*args) == normal
    s[(s[:, 1] >= 13) & (s[:, 1] < 18), 2] += 1.5
    drift = follow_through(*args)
    assert drift["complete"] and drift["worst"]["lane"] == -0.45
    assert 13.0 <= drift["worst"]["distance"] <= 18.0


def test_follow_stops_at_first_unobservable_section():
    from scripts.audit_turns import follow_through

    args = through_drive()
    full = follow_through(*args)
    args[-1][24:28, 8] = 0.0
    short = follow_through(*args)
    assert not short["complete"] and short["sections"] < full["sections"]
    args[-1][:, 8] = 0.0
    assert follow_through(*args) is None
    with pytest.raises(ValueError):
        follow_through(*args, spacing=0.0)


@pytest.mark.parametrize("reason", ["gap", "teleport", "manual", "reverse"])
def test_follow_never_completes_an_interrupted_exit_from_the_next_pass(reason):
    from scripts.audit_turns import follow_through

    *args, samples = through_drive()
    first = samples[:26]
    second = samples.copy()
    second[:, 0] += first[-1, 0] + 0.1
    if reason == "gap":
        second[:, 0] += 1.0
    elif reason == "manual":
        second[:3, 8] = 0.0
    elif reason == "reverse":
        second[:5, 4] = -1.0
    if reason in ("manual", "reverse"):
        # Come back progressively, with no spatial jump at the join.
        second[:13, 1] = np.linspace(first[-1, 1], 6.0, 13)
    expected = follow_through(*args, first)
    assert expected and not expected["complete"]
    measured = follow_through(*args, np.vstack([first, second]))
    assert measured == expected


def test_probe_crosses_a_short_first_segment_without_extending_its_axis():
    from dataclasses import replace

    from scripts.audit_turns import exit_section, follow_through

    m, route, j, base, left, samples = through_drive()
    # Split the same 24 m straight at x=4, inside the crossing footprint.
    m.points[2, 0] = 4.0
    j = replace(j, outgoing=m.section(1, 2))
    edge, station, z = exit_section(m, route, j, 6.7)
    assert edge.start[0] == 4.0 and station == pytest.approx(2.7) and z == 0.0
    result = follow_through(m, route, j, base, left, samples)
    assert result["complete"] and result["worst"]["lane"] == 1.05
    assert result["worst"]["distance"] == pytest.approx(6.7)
    m.links[2].append(5)
    assert exit_section(m, route, j, 6.7) is None
    assert follow_through(m, route, j, base, left, samples) is None
    m.links[2].remove(5)
    m.points[3, :2] = [4.0, 13.0]
    assert exit_section(m, route, j, 6.7) is None


@pytest.mark.parametrize("side,left", [(1, False), (-1, True)])
def test_corner_surveys_inner_side_and_wrong_way_sections_separately(side, left):
    from apex.navigation import Junction
    from scripts.audit_turns import corner_margins

    a = Section(np.array([-16.0, 0.0]), np.array([1.0, 0.0]), 16.0, 3.0, True, (1, 1))
    b = Section(np.zeros(2), np.array([0.0, side]), 12.0, 4.0, True, (1, 1))
    pts = np.array([[-6.0, 1.0], [-5.0, 3.5], [-3.0, 2.0], [1.0, 4.0], [-2.0, 4.0], [1.0, 2.0]])
    pts[:, 1] *= side
    q = corner_margins(pts, Junction(a, b, side), left)
    assert np.allclose(q["road"], [2.0, -0.5, 1.0, 3.0, 2.0, 3.0])
    assert np.allclose(q["incoming"], [-1.0, -1.0, 1.0, 5.0, 2.0, 5.0])
    assert np.allclose(q["outgoing"], [2.0, -0.5, 1.0, 1.0, -1.0, 1.0])


def test_corner_rejects_jumps_manual_input_and_complex_connectors():
    from dataclasses import replace

    from apex.navigation import Junction
    from scripts.audit_turns import corner_margins, swept

    a = Section(np.array([-16.0, 0.0]), np.array([1.0, 0.0]), 16.0, 3.0, True, (1, 1))
    b = Section(np.zeros(2), np.array([0.0, 1.0]), 12.0, 4.0, False, (1, 0))
    j = Junction(a, b, 1)
    assert corner_margins(np.zeros((1, 2)), Junction(a, replace(b, start=np.ones(2)), 1)) is None
    assert corner_margins(np.array([[0.0, 13.0]]), j) is None
    s = drive(-1.5)
    s[:, 1] -= 10.0
    e, x = dict(auto=True, at=0.2), dict(auto=True, at=1.5)
    ok = swept(s, j, 2.81, False, e, x)
    assert "outgoing" not in ok and ok["incoming"]["margin"] > 0.0
    assert not swept(s[::4], j, 2.81, False, e, x)
    s[5, 8] = 0.0
    assert not swept(s, j, 2.81, False, e, x)
    s[5, 8] = 1.0
    s[5, 1] += 5.0
    assert not swept(s, j, 2.81, False, e, x)
