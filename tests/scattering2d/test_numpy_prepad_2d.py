"""Verify externally padded 2D scattering (issue #747)."""
import unittest

import numpy as np

from kymatio import Scattering2D


class TestPrePaddedScattering(unittest.TestCase):
    @staticmethod
    def reflect_pad(x, J):
        # The documented scattering grid is a multiple of the stride plus
        # two strides of padding. Reflect the spatial axes only, independently
        # of the scattering backend's Pad object.
        stride = 2 ** J
        widths = [(0, 0)] * (x.ndim - 2)
        for size in x.shape[-2:]:
            extent = (size // stride + 2) * stride
            extra = extent - size
            widths.append((extra // 2, extra - extra // 2))
        return np.pad(x, widths, mode='reflect')

    def test_manual_reflection_matches_internal_padding(self):
        rng = np.random.RandomState(81)
        for shape, batch, J in (
                ((16, 16), (), 2), ((17, 22), (2,), 2),
                ((23, 25), (2, 2), 3), ((12, 17), (1,), 1)):
            x = rng.randn(*(batch + shape))
            padded = self.reflect_pad(x, J)
            for max_order in (1, 2):
                with self.subTest(shape=shape, batch=batch, J=J, order=max_order):
                    internal = Scattering2D(J, shape, L=4,
                                            max_order=max_order, frontend='numpy')
                    external = Scattering2D(J, shape, L=4,
                                            max_order=max_order, frontend='numpy',
                                            pre_pad=True)
                    expected = internal(x)
                    actual = external(padded)
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertEqual(actual.shape[:-3], batch)
                    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9)

    def test_external_boundary_is_used(self):
        shape = (17, 22)
        J = 2
        x = np.zeros((2,) + shape)
        padded = self.reflect_pad(x, J)
        external = Scattering2D(J, shape, L=4, frontend='numpy', pre_pad=True)
        reference = external(padded)
        np.testing.assert_array_equal(reference, np.zeros_like(reference))

        # Same original image, different explicitly supplied external samples.
        changed = padded.copy()
        changed[:, 2, 7] = (2, -3)
        actual = external(changed)
        self.assertEqual(actual.shape, reference.shape)
        self.assertGreater(np.max(np.abs(actual)), 1e-5)

    def test_external_padding_shape_must_match(self):
        J, shape = 2, (17, 22)
        x = np.zeros(shape)
        padded = self.reflect_pad(x, J)
        external = Scattering2D(J, shape, L=4, frontend='numpy', pre_pad=True)
        for wrong in (x, padded[:-1, :], padded[:, :-1]):
            with self.subTest(shape=wrong.shape):
                with self.assertRaisesRegex(RuntimeError, 'Padded array must be'):
                    external(wrong)
