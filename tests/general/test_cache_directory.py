"""Regression tests for cache directory creation and validation."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kymatio.caching import get_cache_dir


class TestCacheDirectory(unittest.TestCase):
    def test_existing_regular_file_is_not_a_cache_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache'
            path.write_bytes(b'keep me')
            for create in (True, False):
                with self.subTest(create=create):
                    with self.assertRaises(NotADirectoryError):
                        get_cache_dir('cache', tmp, create=create)
                    self.assertEqual(path.read_bytes(), b'keep me')

    def test_concurrent_creation_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache'
            makedirs = os.makedirs

            def concurrent_creation(name, *args, **kwargs):
                # Model a second creator winning the race before this mkdir.
                makedirs(name, exist_ok=True)
                return makedirs(name, *args, **kwargs)

            with patch('kymatio.caching.os.makedirs', side_effect=concurrent_creation):
                self.assertEqual(get_cache_dir('cache', tmp), str(path))
            self.assertTrue(path.is_dir())

    def test_missing_and_existing_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'nested' / 'cache'
            with self.assertRaises(ValueError):
                get_cache_dir('nested/cache', tmp, create=False)
            self.assertFalse(path.exists())
            self.assertEqual(get_cache_dir('nested/cache', tmp), str(path))
            self.assertEqual(get_cache_dir('nested/cache', tmp, create=False), str(path))


if __name__ == '__main__':
    unittest.main()
