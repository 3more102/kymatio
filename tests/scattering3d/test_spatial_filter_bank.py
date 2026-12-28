"""Cartesian reference tests for the real-space 3-D filter branches."""
import unittest

import numpy as np

from kymatio.scattering3d.filter_bank import (
    gaussian_3d, gaussian_filter_bank, solid_harmonic_3d,
    solid_harmonic_filter_bank,
)


def _spatial_coordinates(shape):
    # Even grids deliberately isolate the spatial formula from odd-grid
    # alignment. Modular indexing constructs the coordinates without FFT shifts.
    return np.meshgrid(*[
        (np.arange(n) + n // 2) % n - n // 2 for n in shape
    ], indexing='ij')


def _reference(shape, sigma, order):
    z, y, x = _spatial_coordinates(shape)
    squared_radius = x*x + y*y + z*z
    envelope = np.exp(-squared_radius / (2*sigma*sigma))
    if order == 0:
        return (envelope / ((2*np.pi)**1.5 * sigma**3))[None]

    # Cartesian r^l Y_lm polynomials, m=-l,...,l. The filter's polar
    # convention measures angle from -z, so use w=-z.
    w = -z
    if order == 1:
        polynomials = np.stack([
            np.sqrt(3/(8*np.pi)) * (x-1j*y),
            np.sqrt(3/(4*np.pi)) * w,
            -np.sqrt(3/(8*np.pi)) * (x+1j*y)])
        norm = 1/(4*np.sqrt(3*np.pi))
    elif order == 2:
        polynomials = np.stack([
            np.sqrt(15/(32*np.pi)) * (x-1j*y)**2,
            np.sqrt(15/(8*np.pi)) * w*(x-1j*y),
            np.sqrt(5/(16*np.pi)) * (3*w*w-squared_radius),
            -np.sqrt(15/(8*np.pi)) * w*(x+1j*y),
            np.sqrt(15/(32*np.pi)) * (x+1j*y)**2])
        norm = 1/(6*np.pi*np.sqrt(2.5))
    else:
        raise ValueError("Reference supports orders 0, 1, 2 only")
    return norm * polynomials * envelope / sigma**(order+3)


class TestSpatialFilterBank(unittest.TestCase):
    def test_gaussian_spatial_normalization(self):
        for shape in [(6, 8, 10), (12, 10, 8)]:
            for sigma in [0.75, 1.5, 2.25]:
                with self.subTest(shape=shape, sigma=sigma):
                    actual = gaussian_3d(*shape, sigma, fourier=False)
                    self.assertEqual(actual.shape, shape)
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_allclose(actual, _reference(shape, sigma, 0)[0],
                                               atol=2e-8, rtol=2e-6)

    def test_solid_harmonic_spatial_cartesian(self):
        for shape in [(6, 8, 10), (12, 10, 8)]:
            for sigma in [0.75, 1.5, 2.25]:
                for order in range(3):
                    with self.subTest(shape=shape, sigma=sigma, order=order):
                        actual = solid_harmonic_3d(*shape, sigma, order, fourier=False)
                        self.assertEqual(actual.shape, (2*order+1,) + shape)
                        self.assertEqual(actual.dtype, np.complex64)
                        np.testing.assert_allclose(actual, _reference(shape, sigma, order),
                                                   atol=2e-8, rtol=3e-6)
                        if order:
                            np.testing.assert_array_equal(actual[:, 0, 0, 0], 0)

    def test_spatial_filter_banks_across_scales(self):
        shape, sigma_0, J, L = (6, 8, 10), 0.8, 2, 2
        gaussians = gaussian_filter_bank(*shape, J, sigma_0, fourier=False)
        harmonics = solid_harmonic_filter_bank(*shape, J, L, sigma_0, fourier=False)
        self.assertEqual(gaussians.shape, (J+1,) + shape)
        self.assertEqual(len(harmonics), L+1)
        self.assertEqual(gaussians.dtype, np.complex64)
        for order, bank in enumerate(harmonics):
            self.assertEqual(bank.shape, (J+1, 2*order+1) + shape)
            self.assertEqual(bank.dtype, np.complex64)
            for scale in range(J+1):
                with self.subTest(order=order, scale=scale):
                    expected = _reference(shape, sigma_0*2**scale, order)
                    np.testing.assert_allclose(bank[scale], expected, atol=2e-8, rtol=3e-6)
                    if order == 0:
                        np.testing.assert_allclose(gaussians[scale], expected[0],
                                                   atol=2e-8, rtol=2e-6)
