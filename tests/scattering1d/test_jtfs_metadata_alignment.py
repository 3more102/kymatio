"""JTFS metadata indexes coefficients in their actual emitted order."""

import numpy as np
import pytest

from kymatio.numpy import TimeFrequencyScattering


@pytest.mark.parametrize("format", ["time", "joint"])
@pytest.mark.parametrize("out_type", ["list", "dict", "array"])
@pytest.mark.parametrize("global_time", [False, True])
def test_metadata_matches_emitted_coefficients(format, out_type, global_time):
    kwargs = dict(J=5, J_fr=2, shape=128, Q=4, format=format,
                  T="global" if global_time else None)
    x = np.random.default_rng(42).normal(size=(2, 128))
    paths = TimeFrequencyScattering(out_type="list", **kwargs)(x)
    transform = TimeFrequencyScattering(out_type=out_type, **kwargs)
    coefficients = transform(x)
    if out_type == "array" and format == "joint":
        paths = paths[1:]
    keys = [path["n"] for path in paths]
    meta = transform.meta()

    assert meta["key"] == keys
    assert all(len(field) == len(keys) for field in meta.values())
    if out_type == "list":
        assert [path["n"] for path in coefficients] == keys
    elif out_type == "dict":
        assert list(coefficients) == keys
    else:
        axis = -3 if format == "joint" else -2
        assert coefficients.shape[axis] == len(keys)
        for i, path in enumerate(paths):
            coef = np.take(coefficients, i, axis=axis)
            if format == "joint":
                # Joint arrays deliberately retain the padded frequency axis.
                coef = coef[..., :path["coef"].shape[-2], :]
            np.testing.assert_array_equal(coef, path["coef"])
