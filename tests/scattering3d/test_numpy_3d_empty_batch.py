import numpy as np
import pytest

from kymatio.numpy import HarmonicScattering3D
from kymatio.scattering3d.backend.numpy_backend import backend


@pytest.mark.parametrize("batch", [(0,), (2, 0), (0, 3)])
@pytest.mark.parametrize("max_order", [1, 2])
@pytest.mark.parametrize("rotation", [True, False])
def test_empty_batch_preserves_public_scattering_shape(batch, max_order, rotation):
    scattering = HarmonicScattering3D(1, (4, 6, 8), L=1, max_order=max_order,
                                    rotation_covariant=rotation)
    ordinary = scattering(np.ones((1, 4, 6, 8), dtype=np.float32))
    empty = scattering(np.empty(batch + (4, 6, 8), dtype=np.float32))
    assert empty.shape == batch + ordinary.shape[1:]
    assert empty.dtype == ordinary.dtype
    assert empty.size == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_integrals_of_empty_batch(dtype):
    empty = backend.compute_integrals(np.empty((0, 2, 3, 4), dtype=dtype), (0.5, 1., 2.))
    ordinary = backend.compute_integrals(np.ones((1, 2, 3, 4), dtype=dtype), (0.5, 1., 2.))
    assert empty.shape == (0, 3)
    assert empty.dtype == ordinary.dtype
    np.testing.assert_array_equal(ordinary, [[24, 24, 24]])
