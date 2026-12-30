from kymatio.scattering3d.utils import sqrt
import pytest
import warnings
import numpy as np

def test_utils():
    # Simple test
    x = np.arange(8)
    y = sqrt(x**2)
    assert (y == x).all()

    # Test problematic case
    x = np.arange(8193, dtype='float32')
    y = sqrt(x**2)
    assert (y == x).all()

    # Make sure we still don't let in negatives...
    with pytest.warns(RuntimeWarning) as record:
        x = np.array([-1, 0, 1])
        y = sqrt(x)
    assert "Negative" in record[0].message.args[0]

    # ...unless they are complex numbers!
    with warnings.catch_warnings(record=True) as record:
        x = np.array([-1, 0, 1], dtype='complex64')
        y = sqrt(x)
    assert len(record) == 0


def test_weighted_gaussian_integer_coordinates():
    from kymatio.scattering3d.utils import generate_weighted_sum_of_gaussians
    import math

    for dtype, sigma, coordinates in [
            (np.uint8, 20., [0, 16, 100, 255]),
            (np.int16, 150., [-300, -16, 16, 300]),
            (np.int32, 40000., [-100000, 0, 50000, 100000]),
            (np.int64, 2., [2**60, 2**60+1, 2**60+2, 2**60+3]),
            (np.uint64, 2., [2**63, 2**63+1, 2**63+2, 2**63+3])]:
        grid = np.zeros((3, 4, 1, 1), dtype=dtype)
        grid[0, :, 0, 0] = coordinates
        centers = np.array([[[coordinates[0], 0, 0],
                             [coordinates[-1], 0, 0]]], dtype=dtype)
        weights = np.array([[2., -0.5]])
        out = generate_weighted_sum_of_gaussians(grid, centers, weights, sigma)
        expected = [(2*math.exp(-0.5*((r-coordinates[0])/sigma)**2)
                     -0.5*math.exp(-0.5*((r-coordinates[-1])/sigma)**2))
                    / ((2*math.pi)**1.5*sigma**3) for r in coordinates]
        np.testing.assert_allclose(out.ravel(), expected, rtol=1e-12, atol=0)
