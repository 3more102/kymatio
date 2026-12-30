"""NumPy integer wavelet-density parameters are equivalent to Python ints."""

import numpy as np
import pytest
from kymatio.numpy import Scattering1D, TimeFrequencyScattering


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("form", ["scalar", "single", "pair"])
def test_numpy_integer_q(dtype, form):
    signal = np.random.default_rng(123).normal(size=256)
    q = {"scalar": 4, "single": (4,), "pair": (4, 2)}[form]
    typed = dtype(q) if form == "scalar" else tuple(dtype(x) for x in q)
    reference = Scattering1D(J=3, shape=256, Q=q)
    candidate = Scattering1D(J=3, shape=256, Q=typed)
    assert candidate.Q == reference.Q
    np.testing.assert_array_equal(candidate(signal), reference(signal))


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("tuple_form", [False, True])
def test_numpy_integer_q_fr(dtype, tuple_form):
    signal = np.random.default_rng(456).normal(size=256)
    q_fr = (dtype(2),) if tuple_form else dtype(2)
    kwargs = dict(J=3, J_fr=2, Q=4, shape=256)
    reference = TimeFrequencyScattering(Q_fr=2, **kwargs)
    candidate = TimeFrequencyScattering(Q_fr=q_fr, **kwargs)
    assert candidate.Q_fr == reference.Q_fr
    np.testing.assert_array_equal(candidate(signal), reference(signal))
