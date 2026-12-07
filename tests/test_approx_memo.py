"""The approximate mode's per-program memos: the program facts carry ring.rta_cores
and ring.cb_rects and load_facts puts them back on the program as those functions keep them (the same counts without
parsing a lazy program's json again), and routing.prog_f skips the programs whose kernel names have no route_build
(no json parsed for them, the same F)."""

import gzip
import importlib.util
import tempfile
from pathlib import Path

from orrery import approx, ring

ROOT = Path(__file__).resolve().parents[1]


class _Prog:
    def __init__(self, d, names=()):
        self._d = d
        self.kernel_names = tuple(names)
        self.reads = 0

    @property
    def d(self):
        self.reads += 1
        if self._d is None:
            raise AssertionError("json parsed")
        return self._d


def _cb(addr):
    return [{"address": addr, "size": 4096, "page_size": 2048, "buffer_index": 0}]


def test_facts_memos_as_ring_keeps_them():
    cores = [f"{x},{y}" for y in range(3) for x in range(4)]
    d = {"kernels": [{"runtime_args": {c: ([1] if i % 3 == 0 else []) for i, c in enumerate(cores)}}],
         "circular_buffers": {c: (_cb(0x1000) if i < 6 else _cb(0x2000)) for i, c in enumerate(cores)}}
    want_rta, want_cb = ring.rta_cores(_Prog(d)), ring.cb_rects(_Prog(d))
    fx = {"rtac": want_rta, "cbr": [list(r) for r in want_cb]}  # (as the facts' json keeps them)
    p = _Prog(None)
    approx._facts_memos(p, fx)
    assert ring.rta_cores(p) == want_rta and ring.cb_rects(p) == want_cb  # (no json parsed: _Prog(None) raises)
    assert p.reads == 0


def test_facts_memos_old_facts_leave_the_program_alone():
    p = _Prog({"kernels": [], "circular_buffers": {}})
    approx._facts_memos(p, {"cores": 1})  # (facts of an older cache format: no rtac / cbr)
    assert "_rta_cores_memo" not in p.__dict__ and "_cb_rects_memo" not in p.__dict__


def _routing():
    spec = importlib.util.spec_from_file_location("routing_s100_memo", ROOT / "orrery" / "moe_routing.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Cap:
    def __init__(self, root, progs, seq):
        self.root, self._progs, self.seq = Path(root), progs, seq

    def program(self, pid):
        return self._progs[pid]


def test_prog_f_skips_programs_without_route_build():
    r = _routing()
    with tempfile.TemporaryDirectory() as t:
        with gzip.open(Path(t) / "run.log.gz", "wt") as f:
            f.write('clang ... -DFULL_KERNEL_NAME="route_build/123" -DMOE_PROG_F_MILLI=500 ...\n')
        progs = {1: _Prog(None, ("reader", "writer")),  # (no route_build: its json must not be parsed)
                 2: _Prog({"kernels": [{"name": "route_build", "full_name": "route_build/123"}]}, ("route_build",))}
        seq = [{"ranges": [{"pid": 1}]}, {"ranges": [{"pid": 2}]}]
        assert r.prog_f(_Cap(t, progs, seq)) == 0.5
        assert progs[1].reads == 0
        progs[3] = _Prog({"kernels": [{"name": "reader"}]}, ())  # (no names known: parsed as before)
        assert r.prog_f(_Cap(t, {3: progs[3]}, [{"ranges": [{"pid": 3}]}])) is None
        assert progs[3].reads == 1
