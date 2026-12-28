import math

import numpy as np
import pytest

from kymatio.sklearn import (
    HarmonicScattering3D,
    Scattering1D,
    Scattering2D,
    TimeFrequencyScattering,
)


@pytest.fixture(params=[
    (Scattering1D, dict(J=2, shape=(64,), Q=1)),
    (Scattering2D, dict(J=1, shape=(8, 8), L=2)),
    (HarmonicScattering3D, dict(J=1, shape=(8, 8, 8), L=1)),
    (TimeFrequencyScattering, dict(J=4, J_fr=2, shape=(256,), Q=2)),
])
def transformer(request):
    factory, kwargs = request.param
    return factory(**kwargs)


@pytest.mark.parametrize("method", ["predict", "transform"])
@pytest.mark.parametrize("shape_factor", [0.5, 1.5])
def test_flattened_feature_width_cannot_cross_sample_boundaries(
    transformer, method, shape_factor
):
    n_features = math.prod(transformer.shape)
    # The total number of scalars is still an integer multiple of the
    # signal size, so a reshape of the entire array cannot detect the error.
    values = np.arange(2 * int(n_features * shape_factor), dtype=float)
    x = values.reshape(2, -1)
    with pytest.raises(ValueError, match="flattened feature width"):
        getattr(transformer, method)(x)


@pytest.mark.parametrize("batch_shape", [(), (2,), (2, 3)])
@pytest.mark.parametrize("channels", [1, 3])
def test_valid_flattened_features_preserve_samples(transformer, batch_shape, channels):
    n_features = math.prod(transformer.shape)
    rng = np.random.default_rng(471)
    x = rng.normal(size=batch_shape + (channels * n_features,))
    # Independently apply scattering to each original signal.
    signals = x.reshape((-1,) + transformer.shape)
    expected = np.stack([transformer.scattering(s).ravel() for s in signals])
    expected = expected.reshape(batch_shape + (channels * expected.shape[-1],))
    np.testing.assert_allclose(transformer.predict(x), expected)
    np.testing.assert_allclose(transformer.transform(x), expected)


def test_scalar_has_no_flattened_feature_axis(transformer):
    with pytest.raises(ValueError):
        transformer.transform(np.array(1.0))
