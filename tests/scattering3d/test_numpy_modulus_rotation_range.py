"""Range regressions for the NumPy 3D rotation-covariant modulus."""
import math
import unittest

import numpy as np

from kymatio import HarmonicScattering3D
from kymatio.scattering3d.backend.numpy_backend import backend


class TestModulusRotationRange(unittest.TestCase):
    def test_finite_initial_modulus_at_extreme_scales(self):
        for dtype, scales in ((np.complex64, (1e-25, 1e20)),
                             (np.complex128, (1e-200, 1e200))):
            for scale in scales:
                with self.subTest(dtype=dtype, scale=scale):
                    x = np.array([3 + 4j, -5j, 0], dtype=dtype) * scale
                    want = np.array([math.hypot(float(z.real), float(z.imag))
                                     for z in x])
                    with np.errstate(over='ignore', under='ignore'):
                        got = backend.modulus_rotation(x)
                    self.assertEqual(got.dtype, x.real.dtype)
                    np.testing.assert_allclose(got, want, rtol=2e-7, atol=0)

    def test_incremental_modulus_at_extreme_scales(self):
        for dtype, scales in ((np.complex64, (1e-25, 1e20)),
                             (np.complex128, (1e-200, 1e200))):
            for scale in scales:
                with self.subTest(dtype=dtype, scale=scale):
                    x = np.array([3 + 4j, 0, -5j], dtype=dtype) * scale
                    prev = np.array([12, 5, 0], dtype=x.real.dtype) * scale
                    # Independently calculate sqrt(previous**2 + real**2 + imag**2).
                    want = np.array([math.hypot(float(p), float(z.real), float(z.imag))
                                     for p, z in zip(prev, x)])
                    with np.errstate(over='ignore', under='ignore'):
                        got = backend.modulus_rotation(x, prev)
                    self.assertEqual(got.dtype, prev.dtype)
                    np.testing.assert_allclose(got, want, rtol=2e-7, atol=0)

    def test_ordinary_multicomponent_accumulation(self):
        rng = np.random.default_rng(47)
        for dtype in (np.complex64, np.complex128):
            with self.subTest(dtype=dtype):
                x = (rng.uniform(-2, 2, (7, 3, 4)) +
                     1j * rng.uniform(-2, 2, (7, 3, 4))).astype(dtype)
                got = None
                for component in x:
                    got = backend.modulus_rotation(component, got)
                want = np.sqrt(np.sum(np.abs(x.astype(np.complex128))**2, axis=0))
                self.assertEqual(got.dtype, x.real.dtype)
                np.testing.assert_allclose(got, want, rtol=3e-7, atol=0)

    def test_scattering_homogeneity_with_representable_integrals(self):
        # With p=1, each first- and second-order coefficient scales by |scale|.
        # Keep integrals within float32 range while individual squared moduli
        # would overflow or underflow.
        rng = np.random.default_rng(41)
        shape = (8, 8, 8)
        x = rng.uniform(0.1, 1, (2,) + shape).astype(np.float32)
        for max_order in (1, 2):
            for rotation_covariant in (True, False):
                scattering = HarmonicScattering3D(
                    J=1, L=1, shape=shape, integral_powers=(1.,),
                    max_order=max_order, rotation_covariant=rotation_covariant,
                    frontend='numpy')
                ordinary = scattering(x)
                self.assertTrue(np.all(ordinary >= 0))
                for scale in (1e-25, 1e-22, 1e-2, 100., 1e20, 1e22):
                    with self.subTest(max_order=max_order,
                                      rotation_covariant=rotation_covariant,
                                      scale=scale):
                        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                            scaled = scattering(x * np.float32(scale))
                        self.assertEqual(scaled.dtype, np.float32)
                        # The l=0 second-order coefficients are close to zero;
                        # allow ordinary FFT cancellation at those zero locations.
                        np.testing.assert_allclose(scaled / np.float32(scale),
                                                   ordinary, rtol=3e-5, atol=3e-5)


if __name__ == '__main__':
    unittest.main()
