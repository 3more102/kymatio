"""A zero-scale scattering transform still has its zeroth-order channel."""
import numpy as np
import pytest

from kymatio import Scattering2D


@pytest.mark.parametrize("shape", [(4, 5), (7, 8)])
@pytest.mark.parametrize("batch", [(), (2,), (2, 1)])
def test_zero_scale_retains_lowpass(shape, batch):
    transform = Scattering2D(0, shape, L=2, frontend="numpy")
    x = np.arange(np.prod(batch + shape), dtype=np.float64).reshape(batch + shape)

    result = transform(x)
    assert result.shape == batch + (1,) + shape
    assert np.isfinite(result).all()

    transform.out_type = "list"
    paths = transform(x)
    assert len(paths) == 1
    assert paths[0]["j"] == paths[0]["n"] == paths[0]["theta"] == ()
    np.testing.assert_allclose(paths[0]["coef"], result[..., 0, :, :])


def test_zero_scale_prepad_matches_internal_padding():
    shape = (5, 6)
    x = np.arange(30, dtype=float).reshape(shape)
    source = Scattering2D(0, shape, L=2, frontend="numpy")
    target = Scattering2D(0, shape, L=2, pre_pad=True, frontend="numpy")
    np.testing.assert_allclose(target(np.pad(x, 1, mode="reflect")), source(x))


def test_positive_scale_filter_count_stays_unchanged():
    transform = Scattering2D(1, (8, 8), L=2, frontend="numpy")
    assert len(transform.phi["levels"]) == 1
    assert len(transform.psi) == 2
    assert transform(np.ones((8, 8))).shape == (3, 4, 4)
