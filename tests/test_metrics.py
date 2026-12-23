import unittest
import numpy as np
from slp_eval import frame_alignment, motion_scores, reference_ratio


class TestScores(unittest.TestCase):
    def setUp(self):
        self.y = np.arange(5, dtype=float)[:, None]
        self.p = np.roll(np.arange(5), 1)

    def test_copy(self):
        result = motion_scores(self.y, self.y, permutation=self.p)
        self.assertEqual(result["rho_div"], 1)
        self.assertEqual(result["rho_faith"], 0)
        self.assertEqual(result["recorded_spread"], 2)
        self.assertEqual(result["fixed_points"], 0)

    def test_identical_distribution_wrong_pairs(self):
        result = motion_scores(self.y[::-1], self.y, permutation=self.p)
        self.assertEqual(result["rho_div"], 1)
        self.assertGreater(result["rho_faith"], 0)

    def test_constant(self):
        result = motion_scores(self.y * 0, self.y)
        self.assertEqual(result["rho_div"], 0)
        self.assertEqual(result["rho_faith"], 1)

    def test_degenerate_baselines(self):
        result = motion_scores(self.y * 0, self.y * 0)
        self.assertIsNone(result["rho_div"])
        self.assertIsNone(result["rho_faith"])
        self.assertIsNone(frame_alignment(self.y * 0, self.y * 0)["dtw_over_random"])

    def test_reference(self):
        self.assertAlmostEqual(reference_ratio(self.y, [[0, 1]], [[1, 4], [0, 3]]), 1/3)

    def test_dtw(self):
        x = self.y[[0, 1, 1, 2, 3, 4]]
        result = frame_alignment(x, self.y)
        self.assertEqual(result["path_length"], 6)
        self.assertEqual(result["dtw_over_random"], 0)
        self.assertGreater(result["diag_over_random"], 0)

    def test_invalid(self):
        for bad in (self.y[:1], self.y * np.nan, self.y.T):
            with self.assertRaises(ValueError):
                motion_scores(bad, self.y)
        with self.assertRaises(ValueError):
            motion_scores(self.y, self.y, permutation=[0]*5)
        with self.assertRaises(ValueError):
            reference_ratio(self.y, [[1, 1]], [[0, 1]])


if __name__ == "__main__":
    unittest.main()
