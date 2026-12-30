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


@pytest.mark.parametrize("n", [-1, 0, 1, 2, 10, 31, 32, 33, 34, 35, 36, 41, 64])
def test_double_factorial_no_integer_wrap(n):
    from math import factorial
    from kymatio.scattering3d.utils import double_factorial

    if n <= 0:
        expected = 1
    elif n % 2 == 0:
        expected = 2 ** (n // 2) * factorial(n // 2)
    else:
        expected = factorial(n) // (2 ** (n // 2) * factorial(n // 2))
    assert int(double_factorial(n)) == expected
    assert int(double_factorial(np.int64(n))) == expected


def test_high_order_wavelet_normalization():
    from math import factorial, pi, exp
    from kymatio.scattering3d.filter_bank import solid_harmonic_3d

    # At a pole and unit radius, the even-order m=0 spherical harmonic
    # equals sqrt((2*l+1)/(4*pi)). The radial grid is deliberately small
    # to avoid a separate float32 overflow in the unnormalized polynomial.
    l = 34
    expected = (np.sqrt((2*l+1)/(4*pi)) * exp(-0.5) /
                (2*pi*np.sqrt(l+0.5) * (factorial(l+1) //
                (2**(l//2)*factorial(l//2)))))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        wavelet = solid_harmonic_3d(2, 2, 2, 1., l, fourier=False)
    np.testing.assert_allclose(wavelet[l, 1, 0, 0], expected, rtol=1e-5, atol=0)
