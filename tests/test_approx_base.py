"""orrery/approx.py's base mode (a design capture against a base design's runs): the
alignment of two enqueue sequences, the runs taken over from the base, and the local run's windows composed with the
base's times, on hand-made records (no capture, no engine)."""

import unittest

from orrery import approx


class _Cap:
    def __init__(self, seq):
        self.seq = seq


class _Sys:
    now = 0


class _Mc:
    def __init__(self, seq):
        self.cap = _Cap(seq)
        self.sys = _Sys()


def _entry(n, chips=(0, 1)):
    return {"n": n, "ranges": [{"pid": 1000 + n, "devices": list(chips)}]}


class TestAlign(unittest.TestCase):
    def test_insert_and_replace(self):
        base = ["a", "b", "c", "d", "e"]
        design = ["a", "b", "x", "c", "y", "e"]  # (x added, d replaced by y)
        m = approx.align_kinds(base, design)
        self.assertEqual(m, {0: 0, 1: 1, 2: None, 3: 2, 4: None, 5: 4})

    def test_same(self):
        m = approx.align_kinds(list("abcab"), list("abcab"))
        self.assertEqual(m, {i: i for i in range(5)})


class TestTranslate(unittest.TestCase):
    def test_runs_under_the_design_numbers(self):
        base = {"map": {20: 10, 21: 11}, "pid": {(10, 1010): (20, 1020)},
                "cache": {("sys", 700, ((10, (0, 1)), (11, (0, 1)))): {0: [(10, 5, 9), (11, 10, 14)],
                                                                     "_wall": {"engine_s": 3.0},
                                                                     "_skipped": {(10, 1010): "x"}, "_done": True},
                          ("sys", 700, ((10, (0, 1)), (12, (0, 1)))): {0: [(10, 5, 9)], "_done": True},
                          ("sys", 700, ((10, (0, 1)),), ("offsets", ((10, 0, 0), (10, 1, 5)))): {0: [(10, 5, 9)]},
                          ("sys", 700, ((10, (0, 1)),), ("offsets", ((12, 0, 3),))): {0: [(10, 5, 9)]},
                          "msgs": [(1, 0, 1)]}}
        tr = approx._translate_base(base)
        key = ("sys", 700, ((20, (0, 1)), (21, (0, 1))))
        self.assertIn(key, tr)
        self.assertEqual(tr[key][0], [(20, 5, 9), (21, 10, 14)])
        self.assertEqual(tr[key]["_wall"], {"engine_s": 0.0})  # (nothing simulated here)
        self.assertEqual(tr[key]["_skipped"], {(20, 1020): "x"})
        self.assertEqual(tr["msgs"], [(1, 0, 1)])
        # (a skew pass's sample run: its offsets under the design's numbers too; one whose offsets name an unmapped
        # base enqueue, and a run with a base enqueue unmapped: not taken over)
        self.assertEqual(tr[("sys", 700, ((20, (0, 1)),), ("offsets", ((20, 0, 0), (20, 1, 5))))][0], [(20, 5, 9)])
        self.assertEqual(len(tr), 3)

    def test_log_with_its_runs(self):
        """The message log's runs (msgs_for) under the design's numbers; none when one of
        their enqueues has no design counterpart (the log then is not the design's runs')."""
        run = ("sys", 700, ((10, (0, 1)), (11, (0, 1))))
        base = {"map": {20: 10, 21: 11}, "pid": {}, "cache": {run: {0: [(10, 5, 9), (11, 10, 14)]},
                                                              "msgs": [(1, 0, 1)], "msgs_for": (run,)}}
        tr = approx._translate_base(base)
        self.assertEqual(tr["msgs_for"], (("sys", 700, ((20, (0, 1)), (21, (0, 1)))),))
        base["map"] = {20: 10}
        self.assertNotIn("msgs_for", approx._translate_base(base))

    def test_offsets(self):
        base = {"map": {20: 10, 21: 11}}
        self.assertEqual(approx.translate_offsets({(10, 0): 0, (10, 1): 7, (12, 0): 3}, base), {(20, 0): 0, (20, 1): 7})

    def test_offsets_of_a_changed_kind(self):
        """A design that changes the experts op: its sample enqueues are base_plan's pairs, not its map; they take
        the offsets of the base enqueues they replace (else the 2-pass forms would run such a design's samples at no
        offsets)."""
        base = {"map": {20: 10, 22: 12}, "pairs": {21: 11, 23: 13}}
        offs = {(10, 0): 0, (11, 0): 0, (11, 1): 9, (13, 1): 4, (14, 0): 2}
        self.assertEqual(approx.translate_offsets(offs, base), {(20, 0): 0, (21, 0): 0, (21, 1): 9, (23, 1): 4})
        self.assertEqual(approx.translate_offsets(offs, {"map": {21: 11}, "pairs": {24: 11}}), {(21, 0): 0, (21, 1): 9})


class TestSkewFirstRounds(unittest.TestCase):
    """A design taking the base's runs runs its first pass as the base's did (a null design on the 128-user
    real-routing form, against a base made with --skew-pass0-rounds 1, came out +0.11 % and ran every sample again
    when the design's first pass took the form's 4 rounds)."""

    def test_base_and_design_alike(self):
        base = approx.skew_first_rounds(1, False, 1, 4)
        design = approx.skew_first_rounds(1, False, 1, 4)  # (--skew-offsets base: the same rounds as the base)
        self.assertEqual(base, 1)
        self.assertEqual(design, base)

    def test_no_first_pass_or_the_same_rounds(self):
        self.assertEqual(approx.skew_first_rounds(1, True, 1, 4), 0)  # (fixed: one pass at the base's last offsets)
        self.assertEqual(approx.skew_first_rounds(0, False, 1, 4), 0)  # (one pass)
        self.assertEqual(approx.skew_first_rounds(1, False, 0, 4), 0)  # (no --skew-pass0-rounds)
        self.assertEqual(approx.skew_first_rounds(1, False, 4, 4), 0)  # (the form's own rounds)


class TestCompareAlone(unittest.TestCase):
    def test_no_exact(self):
        class _Prog:
            kernel_names = ["k"]

        class _C:
            seq = [_entry(1), _entry(2)]
            spec = type("S", (), {"chips": [type("Ch", (), {"id": 0})(), type("Ch", (), {"id": 1})()]})()

            def program(self, pid):
                return _Prog()
        ap = {0: [(1, 0, 1350), (2, 1400, 2700)], 1: [(1, 0, 1350), (2, 1400, 4050)]}
        st = approx.compare(_C(), None, ap)["step"]
        self.assertEqual(st["chips"], 2)
        self.assertAlmostEqual(st["approx_ms"], 0.0025)  # (the median of 2.0 and 3.0 us)
        self.assertNotIn("err_med_pct", st)


class TestLocalWindows(unittest.TestCase):
    def setUp(self):
        # base local run: enqueues 10..17 on chips 0, 1 (durations 100 + n), back to back
        self.bseq = list(range(10, 18))
        self.bres = {c: [(n, 1000 * i, 1000 * i + 100 + n + c) for i, n in enumerate(self.bseq)] for c in (0, 1)}
        self.bres.update({"_wall": {"engine_s": 9.0}, "_skipped": {}, "_done": True})
        self.bkey = ("local", 700, tuple((n, ((0, 1),)) for n in self.bseq))

    def _base(self, mp, pairs, basewin):
        cache = {self.bkey: self.bres}
        for k, v in basewin.items():
            cache[("basewin", 700, tuple((n, ((0, 1),)) for n in k))] = v
        return {"map": mp, "pairs": pairs, "pid": {}, "cache": cache, "window": (1, 1),
                "local_mc": _Mc([_entry(n) for n in self.bseq])}

    def test_nothing_changed(self):
        keep = [_entry(n + 10) for n in self.bseq]  # (the design numbers 20..27)
        base = self._base({n + 10: n for n in self.bseq}, {}, {})

        def run_sequence(m, es, **kw):
            raise AssertionError("nothing should run")
        out = approx._local_windows(base, keep, [0, 1], None, run_sequence, 700, {})
        for c in (0, 1):
            self.assertEqual([(n - 10, go, end) for n, go, end in out[c]], self.bres[c])
        self.assertEqual(out["_windows"]["spans"], 0)

    def test_one_changed(self):
        # design: enqueue 23 (base 13) replaced by 33; windows of 1 + 1 around 33 and around 24 (the design enqueue after
        # the base's dropped 13), merged: design 22, 33, 24, 25 against base 12, 13, 14, 15
        dseq = [20, 21, 22, 33, 24, 25, 26, 27]
        keep = [_entry(n) for n in dseq]
        mp = {n: n - 10 for n in dseq if n != 33}
        dwin = {0: [(22, 0, 150), (33, 200, 400), (24, 500, 640), (25, 700, 830)],
                1: [(22, 0, 151), (33, 200, 401), (24, 500, 641), (25, 700, 831)],
                "_wall": {"engine_s": 1.0}, "_skipped": {}, "_done": True}
        bwin = {0: [(12, 0, 120), (13, 200, 320), (14, 500, 630), (15, 700, 825)],
                1: [(12, 0, 121), (13, 200, 321), (14, 500, 631), (15, 700, 826)],
                "_wall": {"engine_s": 1.0}, "_skipped": {}, "_done": True}
        base = self._base(mp, {33: 13}, {(12, 13, 14, 15): bwin})
        seen = []

        def run_sequence(m, es, **kw):
            seen.append([e["n"] for e in es])
            return dwin
        out = approx._local_windows(base, keep, [0, 1], None, run_sequence, 700, {})
        self.assertEqual(seen, [[22, 33, 24, 25]])
        d = {c: {n: end - go for n, go, end in out[c]} for c in (0, 1)}
        bf = {c: {n: end - go for n, go, end in self.bres[c] if n in self.bseq} for c in (0, 1)}
        for c in (0, 1):
            self.assertEqual(d[c][22], bf[c][12] + 150 - 120)  # (the base's time + the windows' difference)
            self.assertEqual(d[c][24], bf[c][14] + 140 - 130)
            self.assertEqual(d[c][25], bf[c][15] + 130 - 125)
            self.assertEqual(d[c][33], 200 + bf[c][13] - 120)  # (the window time less the base window's error)
            for n in (20, 21, 26, 27):
                self.assertEqual(d[c][n], bf[c][n - 10])  # (outside the windows: the base's times)


if __name__ == "__main__":
    unittest.main()
