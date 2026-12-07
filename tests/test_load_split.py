"""approx.within_slope (run_approx load_split "shrink"): the slope of the groups' times on their loads within the
rounds, shrunk by its t."""
import random
import unittest

from orrery.approx import within_slope


class WithinSlope(unittest.TestCase):
    def test_clear_slope(self):  # (a slope the rounds tell well: kept nearly whole)
        rnd = random.Random(1)
        rounds = [[(x, 1000 * r + 500 * x + rnd.gauss(0, 50)) for x in (70, 75, 80, 85)] for r in range(16)]
        b_s, b, t = within_slope(rounds)
        self.assertAlmostEqual(b, 500, delta=10)
        self.assertGreater(t, 20)
        self.assertGreater(b_s, 0.99 * b)

    def test_noise_only(self):  # (the times do not follow the loads within a round: the slope counts as 0)
        rnd = random.Random(2)
        rounds = [[(x, 1000 * r + rnd.gauss(0, 30000)) for x in (70 + rnd.randint(0, 15) for _ in range(4))]
                  for r in range(16)]
        b_s, b, t = within_slope(rounds)
        if abs(t) <= 1:
            self.assertEqual(b_s, 0.0)
        else:
            self.assertLess(abs(b_s), abs(b))

    def test_shrink_formula(self):  # (t 2: 3 / 4 of the slope)
        rounds = [[(0, 0), (1, 3), (2, 2)], [(0, 1), (1, 2), (2, 4)]]
        b_s, b, t = within_slope(rounds)
        self.assertAlmostEqual(b_s, b * max(0.0, 1 - 1 / t ** 2))

    def test_none(self):  # (rounds of one group each, or no load differences: nothing to fit)
        self.assertIsNone(within_slope([[(70, 1.0)], [(80, 2.0)]]))
        self.assertIsNone(within_slope([[(70, 1.0), (70, 2.0)], [(80, 3.0), (80, 1.0)]]))


if __name__ == "__main__":
    unittest.main()
