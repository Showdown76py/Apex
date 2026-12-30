"""Known luma/chroma values on uniform and mixed 2×2 blocks."""

import numpy as np
import pytest

from scripts.audit_rgb import convert


@pytest.mark.parametrize("full", [False, True])
def test_rgb_order_shape_and_range(full):
    wide = np.full((256, 512, 3), 255, np.uint8)
    narrow = np.zeros_like(wide)
    narrow[::2, ::2, 0] = 255
    narrow[1::2, ::2, 1] = 255
    narrow[::2, 1::2, 2] = 255
    yuv = convert(dict(wide=wide, narrow=narrow), full=full)
    assert yuv.shape == (2, 6, 128, 256) and yuv.dtype == np.uint8
    np.testing.assert_array_equal(
        yuv[0, :, 0, 0], [76, 150, 29, 0, 128, 128] if full else [82, 145, 42, 16, 128, 128]
    )
    np.testing.assert_array_equal(yuv[1, :, 0, 0], [255 if full else 237] * 4 + [128, 128])
    assert np.all(yuv[0] == yuv[0, :, 0, 0, None, None])


def test_simulator_chroma_has_no_wrap_on_saturated_colours():
    red = np.zeros((256, 512, 3), np.uint8)
    red[:, :, 0] = 255
    blue = red[:, :, ::-1].copy()
    yuv = convert(dict(wide=blue, narrow=red))
    np.testing.assert_array_equal(yuv[0, 4:, 0, 0], [109, 184])
    np.testing.assert_array_equal(yuv[1, 4:, 0, 0], [184, 119])
    with pytest.raises(ValueError):
        convert(dict(wide=blue, narrow=red[::2]))
