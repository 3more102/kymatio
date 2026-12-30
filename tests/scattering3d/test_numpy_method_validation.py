import numpy as np
import pytest

from kymatio import HarmonicScattering3D


@pytest.mark.parametrize("method", ["local", "standard", "", None])
def test_unsupported_method_rejected(method):
    scattering = HarmonicScattering3D(J=1, shape=(8, 8, 8), L=1,
                                     method=method, frontend="numpy")
    with pytest.raises(ValueError, match="method.*integral"):
        scattering(np.ones((8, 8, 8), dtype=np.float32))


def test_validate_changed_method_on_next_call():
    scattering = HarmonicScattering3D(J=1, shape=(8, 8, 8), L=1,
                                     frontend="numpy")
    x = np.ones((8, 8, 8), dtype=np.float32)
    expected = scattering(x)
    scattering.method = "unsupported"
    with pytest.raises(ValueError, match="method.*integral"):
        scattering(x)
    scattering.method = "integral"
    np.testing.assert_array_equal(scattering(x), expected)
