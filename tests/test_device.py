from __future__ import annotations

import unittest

from utils.device import resolve_torch_device


class DeviceResolutionTest(unittest.TestCase):
    def test_explicit_cpu_is_respected(self):
        self.assertEqual(resolve_torch_device("cpu").type, "cpu")

    def test_invalid_device_fails(self):
        with self.assertRaises(ValueError):
            resolve_torch_device("tpu")


if __name__ == "__main__":
    unittest.main()
