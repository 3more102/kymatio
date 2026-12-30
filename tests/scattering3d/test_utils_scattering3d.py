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


@pytest.mark.parametrize("dtype, scale", [
    (np.float32, 1e20), (np.float32, 1e-30),
    (np.float64, 1.4e308), (np.float64, 1e-300),
    (np.int32, 65536), (np.int64, 2**62),
    (np.float32, 1), (np.float64, 1),
])
def test_get_3d_angles_invariant_to_coordinate_scale(dtype, scale):
    from kymatio.scattering3d.utils import get_3d_angles

    directions = np.array([
        [1, 1, 1], [-1, 1, -1], [0, -1, 1],
        [1, 0, 0], [-1, 0, 0], [0, 0, 0],
    ], dtype=float)
    reference = directions.T.reshape(3, 1, 2, 3)
    grid = (reference * scale).astype(dtype)
    with np.errstate(over='raise', invalid='raise'):
        polar, azimuth = get_3d_angles(grid)
    expected_polar = np.arctan2(reference[0], np.hypot(reference[1], reference[2])) + np.pi / 2
    expected_azimuth = np.arctan2(reference[1], reference[2])
    np.testing.assert_allclose(polar, expected_polar, atol=5e-7, rtol=0)
    np.testing.assert_allclose(azimuth, expected_azimuth, atol=5e-7, rtol=0)


def test_get_3d_angles_preserves_nonfinite_and_zero_conventions():
    from kymatio.scattering3d.utils import get_3d_angles

    grid = np.array([
        [0., -0., 1., -1., np.nan, np.inf, 1.],
        [0., -0., np.inf, np.nan, 1., 1., 0.],
        [0., -0., np.nan, np.inf, 1., 1., np.inf],
    ]).reshape(3, 1, 1, -1)
    z, y, x = grid
    polar, azimuth = get_3d_angles(grid)
    expected_polar = np.arctan2(z, np.sqrt(x**2 + y**2)) + np.pi / 2
    np.testing.assert_array_equal(polar, expected_polar)
    np.testing.assert_array_equal(azimuth, np.arctan2(y, x))
