"""Check the full periodic tail in the temporal support bound."""
import warnings

import numpy as np
import pytest

from kymatio.scattering1d.filter_bank import compute_temporal_support


@pytest.mark.parametrize("length,radii,amplitudes,eps", [
    (16, [4, 5, 6], [.06, .06, .06], .2),
    (9, [4], [.3], .2),
    (8, [4], [.3], .2),
    (16, [2, 5], [.01, .01], .1),
])
def test_temporal_support_bounds_total_tail(length, radii, amplitudes, eps):
    impulse = np.zeros(length)
    impulse[0] = 1
    for radius, amplitude in zip(radii, amplitudes):
        impulse[radius] = amplitude
        impulse[-radius] = amplitude

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        radius = compute_temporal_support(np.fft.fft(impulse)[None, :], eps)
    distance = np.minimum(np.arange(length), length - np.arange(length))
    assert np.sum(np.abs(impulse[distance > radius])) <= eps + 1e-12


def test_temporal_support_checks_each_filter():
    impulse = np.zeros((2, 16))
    impulse[:, 0] = 1
    impulse[0, [1, -1]] = .3
    impulse[1, [6, -6]] = .2
    eps = .25
    radius = compute_temporal_support(np.fft.fft(impulse, axis=1), eps)
    distance = np.minimum(np.arange(16), 16 - np.arange(16))
    assert np.all(np.sum(np.abs(impulse[:, distance > radius]), axis=1) <= eps)
