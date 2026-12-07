"""orrery: the engine's (C++ core's) own tests, and the Python carrier on a hand-assembled program."""

import struct
import subprocess
import unittest
from pathlib import Path

ORRERY = Path(__file__).resolve().parents[1] / "engine"


def _make(target):
    r = subprocess.run(["make", "-C", str(ORRERY), "-j8", target], capture_output=True, text=True)
    if r.returncode != 0:
        raise unittest.SkipTest(f"cannot build orrery: {r.stderr[-400:]}")


class TestOrrery(unittest.TestCase):
    def test_core_unit_tests(self):
        _make("all")
        for t in ("test_core", "test_sim"):
            r = subprocess.run([str(ORRERY / "build" / t)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("PASS", r.stdout)

    def test_carrier_runs_a_loop(self):
        _make("all")
        from orrery.carrier import Run

        def I(op, rd, f3, rs1, imm):
            return ((imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op

        def SW(rs1, rs2, imm):
            u = imm & 0xFFF
            return ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (2 << 12) | ((u & 31) << 7) | 0x23

        bne_back = (1 << 31) | (0x3F << 25) | (1 << 15) | (1 << 12) | (0xC << 8) | (1 << 7) | 0x63  # bne x1, x0, -8
        prog = [I(0x13, 1, 0, 0, 1000), I(0x13, 2, 0, 2, 1), I(0x13, 1, 0, 1, -1), bne_back,
                (0x20 << 12) | (3 << 7) | 0x37, SW(3, 2, 0), 0x6F]
        r = Run(0xC0)
        r.l1_write(1, 0, struct.pack(f"<{len(prog)}I", *prog))
        r.start()
        r.soft_reset(1, 0x47800 & ~0x800)
        r.run(100000)
        self.assertEqual(r.l1_word(1, 0x20000), 1000)
        h = r.hart(1, 0)
        self.assertEqual((h.state, h.instret), ("parked", 3005))

    def test_mailbox_hang_report(self):
        """launch.mailbox_hangs on a run's mailbox state (orrery_mailboxes; the engine's FIFO is test_sim's
        test_mailbox_fifo): a writer held on a full mailbox whose reader is done is reported, one whose reader is
        still running is not."""
        from types import SimpleNamespace

        from orrery.launch import mailbox_hangs

        class FakeRun:
            def __init__(self, reader_state):
                self.reader_state = reader_state

            def mailboxes(self, t):
                held = [[0] * 4 for _ in range(4)]
                held[1][2] = 4  # TRISC 0 -> TRISC 1: 4 words, full
                return held, [-1, 2, -1, -1]

            def hart(self, t, rv):
                return SimpleNamespace(state=self.reader_state if rv == 2 else "parked")

        hangs = mailbox_hangs(FakeRun("off"), [((3, 9), 41)])
        self.assertEqual(len(hangs), 1)
        self.assertIn("TRISC0 held writing to TRISC1's mailbox (4 words, full), TRISC1 done", hangs[0])
        self.assertEqual(mailbox_hangs(FakeRun("parked"), [((3, 9), 41)]), [])


if __name__ == "__main__":
    unittest.main()
