"""Validate averaging support before filter construction."""
import numpy as np
import pytest
from kymatio.scattering1d.utils import parse_T
from kymatio.numpy import Scattering1D

@pytest.mark.parametrize("value", [float("nan"), np.float32("nan"), "bad", 1+2j, [8], np.array([8]), np.array([8,16])])
@pytest.mark.parametrize("alias", ["T","F"])
def test_invalid_support(value, alias):
    with pytest.raises(ValueError, match=alias + " must"):
        parse_T(value, 3, 128, T_alias=alias)

@pytest.mark.parametrize("value", [float("nan"), "bad", np.array([8])])
def test_public_frontend_invalid_support(value):
    with pytest.raises(ValueError, match="T must"):
        Scattering1D(3, 128, T=value)

@pytest.mark.parametrize("value,expected", [(None,(8,"local")),("global",(8,"global")),(0,(8,False)),(4,(4,"local")),(np.float64(4.5),(4.5,"local"))])
def test_valid_support(value,expected):
    assert parse_T(value,3,128)==expected
