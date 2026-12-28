"""Check the spatial consequence of Fourier periodization (issue #646)."""
import unittest

import numpy as np

from kymatio.scattering2d.backend.numpy_backend import backend


class TestSpatialSubsampling(unittest.TestCase):
    def check_spatial_samples(self, image, factor):
        # Independent oracle: index the original signal directly, rather than
        # reimplementing the backend's reshape/mean in Fourier space.
        spectrum = np.fft.fft2(image, axes=(-2, -1))
        actual = np.fft.ifft2(
            backend.subsample_fourier(spectrum, factor), axes=(-2, -1))
        expected = image[:, ::factor, ::factor]
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_constant_preserves_amplitude(self):
        # Distinct amplitudes also detect mixing or dropping batch members.
        image = np.broadcast_to(
            np.array([1 + 2j, -3 + 0.5j, 0j])[:, None, None], (3, 8, 16))
        for factor in (1, 2, 4, 8):
            with self.subTest(factor=factor):
                self.check_spatial_samples(image, factor)

    def test_impulses_select_correct_phase(self):
        for factor in (2, 4):
            for row in range(factor):
                for col in range(factor):
                    with self.subTest(factor=factor, row=row, col=col):
                        # Only the impulse on the selected grid contributes.
                        image = np.zeros((2, 8, 12), dtype=np.complex128)
                        image[0, 4 + row, 4 + col] = 2 - 3j
                        image[1, row, 8 + col] = -1 + 0.5j
                        self.check_spatial_samples(image, factor)

    def test_asymmetric_complex_images(self):
        rng = np.random.RandomState(42)
        for shape, factors in (((1, 8, 16), (1, 2, 4, 8)),
                               ((3, 12, 20), (1, 2, 4)),
                               ((2, 9, 15), (1, 3)),
                               ((2, 2, 2), (1, 2))):
            image = rng.randn(*shape) + 1j * rng.randn(*shape)
            for factor in factors:
                with self.subTest(shape=shape, factor=factor):
                    self.check_spatial_samples(image, factor)

    def test_aliased_spatial_frequency(self):
        # Two different full-resolution frequencies coincide after stride 4.
        row, col = np.indices((12, 16))
        image = (np.exp(2j * np.pi * (row / 12 + col / 16))
                 + 0.5 * np.exp(2j * np.pi * (4 * row / 12 + 5 * col / 16)))
        self.check_spatial_samples(image[None, ...], 4)
