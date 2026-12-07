"""approx.nearest_mean (run_approx post_context's time at a distance from the sampled kind's end): the k nearest by x,
ties toward the lower x, the ends clamped."""
import unittest

from orrery.approx import nearest_mean


class NearestMean(unittest.TestCase):
    def test_nearest(self):
        xs, ys = [0, 10, 20, 30, 40], [100, 90, 80, 70, 60]
        self.assertEqual(nearest_mean(xs, ys, 1, 21), 80)
        self.assertEqual(nearest_mean(xs, ys, 3, 21), 80)  # (10, 20, 30)
        self.assertEqual(nearest_mean(xs, ys, 2, 15), 85)  # (10, 20): the tie toward the lower first
        self.assertEqual(nearest_mean(xs, ys, 2, -5), 95)  # (the low end: 0, 10)
        self.assertEqual(nearest_mean(xs, ys, 2, 99), 65)  # (the high end: 30, 40)
        self.assertEqual(nearest_mean(xs, ys, 9, 20), 80)  # (k over the points: all of them)

    def test_one(self):
        self.assertEqual(nearest_mean([5], [7], 3, 0), 7)


if __name__ == "__main__":
    unittest.main()
