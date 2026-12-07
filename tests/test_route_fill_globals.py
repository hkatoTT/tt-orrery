"""tools/orrery_route_fill.py's rows for real-weight routing: the
choice keys with a per-expert bias (--bias-npz) and the progressive form's global picks in id columns 12 .. 15
(--globals: rt_common.hpp's stage_row `globals`, two picks a word as id + 1, increasing)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import orrery_route_fill as rf  # noqa: E402


class TestRouteFillGlobals(unittest.TestCase):
    def test_bias_and_globals(self):
        t, e = 2, rf.E
        sc = np.full((t, e), 0.1, np.float32)
        sc[0, [3, 80, 150, 151, 200, 230, 260, 287]] = 0.9  # token 0: 8 top by score
        sc[1, :8] = 0.9
        bias = np.zeros(e, np.float32)
        bias[[10, 11]] = 5.0  # (a bias moves experts 10 / 11 into every token's top 8)
        ch = (sc + bias).astype(np.float32)
        out = rf.rows_of(sc, ch, 0, 0, 4 * t, True, True)
        ids0 = sorted(np.argsort(-ch[0], kind="stable")[:rf.K])
        self.assertIn(10, ids0)
        self.assertIn(11, ids0)
        col0 = [i for i in ids0 if i < rf.PER]
        self.assertEqual(list(out[0, :len(col0)]), col0)  # (the column's own experts, increasing, e - base)
        self.assertEqual(out[0, len(col0)], rf.PER)  # (then the shared expert: token 0 is in column 0's quarter)
        packed = [(int(out[0, 12 + j // 2]) >> (16 * (j % 2))) & 0xFFFF for j in range(rf.K)]
        self.assertEqual(packed, [i + 1 for i in ids0])
        plain = rf.rows_of(sc, ch, 0, 0, 4 * t, True)
        self.assertTrue((plain[:, 12:16] == 0).all())
        self.assertTrue((plain[:, :12] == out[:, :12]).all() and (plain[:, 16:] == out[:, 16:]).all())


if __name__ == "__main__":
    unittest.main()
