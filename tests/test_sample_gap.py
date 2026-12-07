"""approx.gap_starts: where a sample's context starts with --sample-context gap."""
import unittest

from orrery import approx


class TestGapStarts(unittest.TestCase):
    def test_stretch_after_post(self):
        # M = the sampled kind (an experts op), a .. = other kinds; post_context 2
        kinds = ["a", "b", "M", "p1", "p2", "c", "d", "e", "M", "p1", "p2", "c", "M", "q"]
        g = approx.gap_starts(kinds, {"M"}, 2)
        self.assertEqual(g[8], 5)    # (after M at 2 and its 2 post enqueues: c, d, e)
        self.assertEqual(g[12], 11)  # (a shorter stretch: c only)
        self.assertEqual(g[2], 0)    # (the first: the median stretch, 3 or 1 -> the upper middle, 3, clipped at 0)
        self.assertEqual(set(g), {2, 8, 12})

    def test_post_longer_than_stretch(self):
        kinds = ["M", "p", "M", "x", "x", "M"]
        g = approx.gap_starts(kinds, {"M"}, 4)
        self.assertEqual(g[2], 2)  # (no stretch left: no context)
        self.assertEqual(g[5], 5)

    def test_no_sampled(self):
        self.assertEqual(approx.gap_starts(["a", "b"], {"M"}, 4), {})


if __name__ == "__main__":
    unittest.main()
