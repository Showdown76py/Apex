import numpy as np
import pytest

from scripts.g29_profile import crossings, sectors, stroke


@pytest.mark.parametrize("sign", [-1, 1])
def test_delay_from_crossings_has_the_right_sign(sign):
    t = np.arange(0.0, 2.8, 0.004)
    q = sign * np.minimum(t * 20.0, 40.0)
    r = sign * np.clip((t - 0.085) * 20.0, 0.0, 40.0)
    v = np.gradient(r, t)
    d = np.gradient(q, t)
    data = np.column_stack((t, r, q, v, d, v, t))
    row = stroke(data, 0.0, sign * 40.0)
    assert row["lag_ms"] == pytest.approx(85.0)
    assert row["measured"] == pytest.approx(20.0)
    assert row["reference"] == pytest.approx(20.0)
    assert row["p95"] == pytest.approx(1.7)
    assert crossings(t, r, 0.0, sign * 100) is None
    assert stroke(data[:76], 0.0, sign * 40.0) is None
    regions = sectors(data)
    assert len(regions) == 2
    assert all(x["direction"] == ("gauche" if sign > 0 else "droite") for x in regions)
    assert all(x["measured"] == pytest.approx(20.0, abs=2.0) for x in regions)
