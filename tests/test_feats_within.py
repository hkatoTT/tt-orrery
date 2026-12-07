"""approx.split_adjust (run_approx feats_split with feats_within): the layer's mean by the line, the chip's deviation
by the within fit ("fit") or the sample's as it was ("keep")."""
import unittest

from orrery.approx import split_adjust


class SplitAdjust(unittest.TestCase):
    across, within = [5000.0, 4000.0], [2000.0, 9000.0]
    mean_e, mean_s = (40.0, 10.0), (36.0, 9.0)

    def test_fit(self):  # (as before 17.32: the line on the means plus the within fit on the deviations' change)
        f, fs = (43.0, 11.0), (35.0, 9.0)
        want = 5000 * 4 + 4000 * 1 + 2000 * ((43 - 40) - (35 - 36)) + 9000 * ((11 - 10) - (9 - 9))
        self.assertAlmostEqual(split_adjust(self.across, self.within, f, fs, self.mean_e, self.mean_s, "fit"), want)

    def test_keep(self):  # (every chip of the enqueue the same move: the layer's mean's)
        a = split_adjust(self.across, self.within, (43.0, 11.0), (35.0, 9.0), self.mean_e, self.mean_s, "keep")
        b = split_adjust(self.across, self.within, (30.0, 7.0), (39.0, 12.0), self.mean_e, self.mean_s, "keep")
        self.assertAlmostEqual(a, 5000 * 4 + 4000 * 1)
        self.assertAlmostEqual(a, b)

    def test_same_layer(self):  # (the sample's own enqueue: no move either way)
        f = (43.0, 11.0)
        for mode in ("fit", "keep"):
            self.assertAlmostEqual(split_adjust(self.across, self.within, f, f, self.mean_e, self.mean_e, mode), 0.0)


if __name__ == "__main__":
    unittest.main()
