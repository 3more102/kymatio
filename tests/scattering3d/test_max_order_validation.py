import numpy as np
import pytest
from kymatio import HarmonicScattering3D


@pytest.mark.parametrize("invalid", [-1, 0, 3, 4, 1.5, 2.5])
def test_invalid_max_order_does_not_silently_return_first_order(invalid):
    model = HarmonicScattering3D(J=1, shape=(4, 4, 4), L=1,
                                 max_order=invalid, frontend="numpy")
    with pytest.raises(ValueError, match="max_order"):
        model(np.ones((4, 4, 4), dtype=np.float32))


def test_supported_orders_and_late_order_change():
    model = HarmonicScattering3D(J=2, shape=(4, 4, 4), L=1,
                                 max_order=1, frontend="numpy")
    x = np.arange(64, dtype=np.float32).reshape((4, 4, 4))/64
    first = model(x)
    assert first.shape == (3, 2, 3)
    model.max_order = 2
    second = model(x)
    assert second.shape == (6, 2, 3)
    np.testing.assert_array_equal(first, second[:3])
    model.max_order = 3
    with pytest.raises(ValueError, match="max_order"):
        model(x)
