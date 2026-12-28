import unittest
from types import SimpleNamespace
import numpy as np
from kymatio.numpy import Scattering2D, HarmonicScattering3D
from kymatio.backend.numpy_backend import NumpyBackend

class TestNumpyValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s2=Scattering2D(J=1, shape=(8,12), L=2)
        cls.s3=HarmonicScattering3D(J=1, shape=(4,6,8), L=1)

    def test_non_array_input(self):
        for scattering in (self.s2,self.s3):
            for value in ([],{},1,'bad',np.float32(1),object()):
                with self.subTest(frontend=type(scattering).__name__,arg=type(value).__name__):
                    with self.assertRaisesRegex(TypeError,'numpy array'):
                        scattering(value)

    def test_none(self):
        for scattering in (self.s2,self.s3):
            with self.subTest(frontend=type(scattering).__name__):
                with self.assertRaisesRegex(TypeError,'not empty'):
                    scattering(None)

    def test_three_dimensional_shape(self):
        with self.assertRaisesRegex(RuntimeError,'at least three'):
            self.s3(np.zeros((4,6)))
        for shape in ((6,6,8),(4,8,8),(4,6,10)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(RuntimeError,'spatial size'):
                    self.s3(np.zeros(shape))

    def test_three_dimensional_dtype(self):
        for dtype in (np.complex64,np.int64):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(TypeError,'real'):
                    self.s3(np.zeros((4,6,8),dtype=dtype))

    def test_supported_arrays(self):
        for scattering,shape in ((self.s2,(8,12)),(self.s3,(4,6,8))):
            for dtype in (np.float32,np.float64):
                with self.subTest(frontend=type(scattering).__name__,dtype=dtype):
                    a=np.ones(shape,dtype=dtype)
                    x=scattering(a)
                    self.assertTrue(np.isfinite(x).all())
                    np.testing.assert_array_equal(x,scattering(a.copy()))

    def test_backend_namespace(self):
        class AlternateArray: pass
        class AlternateBackend(NumpyBackend): _np=SimpleNamespace(ndarray=AlternateArray)
        AlternateBackend.input_checks(AlternateArray())
        AlternateBackend.input_checks(np.ones(2))
        with self.assertRaisesRegex(TypeError,'numpy array'):
            AlternateBackend.input_checks([])

if __name__=='__main__':
    unittest.main()
