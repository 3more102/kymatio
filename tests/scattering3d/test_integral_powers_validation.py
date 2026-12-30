"""3D scattering integral powers are finite, strictly positive exponents."""
import numpy as np
import pytest
from kymatio.numpy import HarmonicScattering3D


@pytest.mark.parametrize('powers',[(0.,),(-1.,),(np.nan,),(np.inf,),(-np.inf,),(.5,0.,2.),[1.,-2.]])
def test_invalid_exponent_rejected(powers):
    with pytest.raises(ValueError,match='integral_powers'):
        HarmonicScattering3D(J=1,shape=(4,4,4),L=1,integral_powers=powers)


@pytest.mark.parametrize('powers',[(.5,1.,2.),[1.,3.],np.array([.25,2.])])
def test_positive_real_exponents_yield_finite_features(powers):
    x=np.zeros((2,4,4,4),dtype=np.float32)
    x[1,1,2,1]=1.
    s=HarmonicScattering3D(J=1,shape=(4,4,4),L=1,integral_powers=powers)
    features=s(x)
    assert features.shape[-1]==len(powers)
    assert np.isfinite(features).all()
    assert np.all(features[0]==0)
    assert np.any(features[1]>0)
