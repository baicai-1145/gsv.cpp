"""Run with numpy and gguf in the conversion environment."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from calibrate_bert import fit


class CalibrationTest(unittest.TestCase):
    def test_rounding_and_unconstrained_features(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((15, 32)).astype("f4")
        y = rng.standard_normal((15, 64)).astype("f4")
        w = rng.standard_normal((64, 32)).astype("f2")
        b = rng.standard_normal(64).astype("f4")
        updated = fit(x, y, w, b)
        self.assertEqual(updated.dtype, np.float64)
        np.testing.assert_array_equal((x @ updated.T + b).astype("f4"), y)
        # Any change along an unconstrained input direction is unnecessary.
        nullspace = np.linalg.svd(x.astype("f8"), full_matrices=True)[2][len(x):]
        np.testing.assert_allclose((updated - w) @ nullspace.T, 0, atol=1e-12)

    def test_invalid_pairs(self):
        w = np.zeros((2, 2))
        for x, y in [(w, w), (w[:1], w), (w[:0], w[:0]), (np.ones((3, 2)), np.ones((3, 2))),
                     (np.full_like(w, np.nan), w)]:
            with self.assertRaises(ValueError):
                fit(x, y, w, np.zeros(2))


if __name__ == "__main__":
    unittest.main()
