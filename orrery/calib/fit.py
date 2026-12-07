"""Fit orrery's timing values to the calibration benches.

A group is a few values fitted together on a few benches (the benches whose rows those values move). The fit is a
coordinate descent: for each value in turn, every candidate of its grid is run on the group's benches (the others held),
the one with the smallest error kept (the group's error: the mean over its benches of each bench's mean
|log(orrery / device)|; on a tie, the candidate closest to the value held); passes until nothing moves. Each value's last
scan gives its plateau: the candidates within `tol` of the best (relative), i.e. the values the benches cannot tell
apart.

Runs go through the comparators as subprocesses with ORRERY_TIMING (the base set: a name or a file) and ORRERY_TIMING_SET
(the group's values), so the fit uses exactly the comparators that check the engine bench by bench. Results are cached
by (bench run, the full override set).
"""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import suite
from .suite import BY_NAME, REPO, Data, Row


def argv_of(b, run: dict[str, str]) -> list[str]:
    """A run's comparator arguments: the bench's, with {cap} / {dev} / .. from the data, and the entry's own "args" (a
    space-separated string, e.g. a drisc rc layout's --dst-cols 8-11 --landing 0x100000) after them; an entry without "args" keeps
    the arguments, and so the cache keys, it had."""
    return [a.format(**run) for a in b.argv] + run.get("args", "").split()


@dataclass
class Param:
    key: str                     # a timing name (or several tied: "a+b+c", every one set to the value)
    start: int                   # the value before the bench set it (the older default / the switch off)
    grid: list[int]
    refine: int = 0              # after the grid: the integers within +-refine of the best, one by one
    note: str = ""
    switch: bool = False         # a model switch (grid [off, on]): its sub-values are fitted with it on first

    @property
    def on(self) -> int:
        return max(self.grid)

    @property
    def keys(self) -> list[str]:
        return self.key.split("+")


@dataclass
class Group:
    name: str
    what: str
    benches: list[str]
    params: list[Param]
    fixed: dict[str, int] = field(default_factory=dict)  # held while fitting (the model's switches)
    joint: list[tuple[str, str]] = field(default_factory=list)  # value pairs scanned together (one caps the other)


def rng(lo: int, hi: int, step: int = 1) -> list[int]:
    return list(range(lo, hi + 1, step))


# The groups in the order the suite fits them (a later group's benches may depend on an earlier group's values: the
# RISC-V core runs every bench's kernels; the Tensix costs the compute kernels; the NoC latencies every transfer).
# start: the value before the bench set it (an older default / the C++ default / the switch off), so the reproduction
# checks that the benches alone lead back to the base set's values.
GROUPS: list[Group] = [
    Group("riscv", "RISC-V instruction costs (division, load / store, mul)", ["cpidiv"], [
        Param("rv_lsu", 0, [0, 1], note="pipeline model (switch)", switch=True),
        Param("rv_div_fast", 8, rng(1, 10), note="division by 0 / 1"),
        Param("rv_div_base", 8, rng(1, 12)),
        Param("rv_div_per4", 0, rng(0, 8)),
        Param("rv_div_max", 8, [8, 12, 16, 20, 24, 28, 30, 31, 32, 33, 34, 35, 36, 40, 64]),
        Param("rv_load_inflight", 1, [1, 2, 3, 4, 5, 6, 8]),
        Param("rv_store_load_word", 0, [0, 1], switch=True),
        Param("rv_store_load_wait", 0, rng(0, 6)),
        Param("cpi.mul", 2, rng(1, 6), note="an older value (check)"),
        Param("rv_load_latency", 8, rng(4, 12), note="the C++ default (check)"),
        Param("rv_store_group_cycles", 5, rng(2, 8), note="the C++ default (check)"),
    ], fixed={"rv_div": 1}, joint=[("rv_div_per4", "rv_div_max"), ("rv_div_base", "rv_div_per4")]),
    Group("branch", "branch prediction", ["brbench"], [
        Param("cpi.branch_taken", 2, rng(1, 4)),
        Param("cpi.jump", 2, rng(1, 4)),
        Param("rv_bp", 0, [0, 3], note="the table that remembers taken branches (switch)", switch=True),
        Param("rv_bp_miss", 0, rng(0, 8)),
        Param("rv_bp_entries", 64, [16, 32, 64, 128, 256, 512, 1024]),
    ]),
    Group("icache", "instruction cache", ["icache"], [
        Param("rv_icache", 0, [0, 1], note="a switch", switch=True),
        Param("rv_ic_bytes_brisc+rv_ic_bytes_ncrisc+rv_ic_bytes_trisc0+rv_ic_bytes_trisc1+rv_ic_bytes_trisc2", 2048,
              [512, 1024, 2048, 3072, 4096, 6144, 8192, 16384], note="the same value on the 5 RISCs"),
        Param("rv_ic_line_bytes", 16, [16, 32, 64]),
        Param("rv_ic_miss", 8, rng(1, 10)),
        Param("rv_ic_ways", 0, [0, 1, 2, 4, 8], note="0: fully associative"),
    ], joint=[("rv_ic_line_bytes", "rv_ic_miss")]),
    Group("tensix", "Tensix instruction and hand-off costs", ["tensix", "tensixseq", "tensixpipe", "guh"], [
        Param("tt_cost.UNPACR", 16, rng(1, 20)),
        Param("tt_cost.UNPACR_NOP", 32, [1, 2, 3, 4, 6, 8, 16, 32]),
        Param("tt_cost.PACR", 4, rng(1, 8)),
        Param("tt_pack_dest_bytes_per_cycle", 0, [0, 32, 64, 96, 128, 160, 192, 256], note="0: off"),
        Param("tt_cost.ELWADD", 4, rng(1, 6)),
        Param("tt_cost.ELWMUL", 4, rng(1, 6)),
        Param("tt_cost.MOVA2D", 4, rng(1, 6)),
        Param("tt_cost.MOVB2D", 4, rng(1, 6)),
        Param("tt_cost.ZEROACC", 4, rng(1, 6)),
        Param("tt_unpack_dest_bytes_per_cycle", 12, [8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192]),
        Param("tt_sfpu_mad_latency", 0, rng(0, 4)),
        Param("tt_done_math", 0, [0, 2, 4, 6, 8, 10, 11, 12, 13, 14, 16, 20, 24]),
    ], joint=[("tt_cost.UNPACR", "tt_unpack_dest_bytes_per_cycle")]),
    Group("noclat", "one NoC / DRAM access's latency", ["noclat"], [
        Param("noc_return_wrap", 0, [0, 1], note="responses wrap around in the same NoC direction (switch)", switch=True),
        Param("noc_hop", 4, rng(1, 14)),
        Param("noc_issue", 8, rng(2, 40)),
        Param("dram_latency", 500, rng(50, 600, 10), refine=5),
    ], joint=[("noc_hop", "noc_issue")]),
    Group("nocstream", "back-to-back transfers from one / many cores", ["nocstream"], [
        Param("noc_issue_hold", 0, [0, 2, 4, 6, 8, 10, 12, 16]),
        Param("noc_req_tick", 0, [0, 1], switch=True),
        Param("dram_port_min_cycles", 0, [0, 4, 8, 12, 16, 20, 24, 32]),
    ]),
    Group("nocwrite", "NoC write speed and link holding", ["nocmc", "xchg", "tensixpipe"], [
        Param("noc_write_cmd_early", 0, [0, 1], note="a switch", switch=True),
        Param("noc_link_bytes_per_cycle", 64, [48, 52, 56, 58, 60, 62, 64, 68, 72]),
        Param("noc_link_buffer", 8192, [512, 1024, 1536, 2048, 3072, 4096, 6144, 8192]),
    ]),
    Group("mcast", "multicast port time", ["nocmc", "nocmc5", "nochops"], [
        Param("noc_mc_hop_fixed", 0, rng(0, 400, 16), refine=8, note="0: off (back to the per-shape values)"),
        Param("noc_mc_hop_base", 0, rng(0, 16)),
        Param("noc_mc_dest_fixed", 0, rng(0, 40, 4), note="no effect once the hop form is on"),
        Param("noc_mc_n1_col_fixed", 0, rng(0, 300, 25), note="as above"),
        Param("noc_mc_n1_colout_fixed", 0, rng(0, 300, 25), note="as above"),
        Param("noc_mc_n1_rect_fixed", 0, rng(0, 600, 50), note="as above"),
        Param("noc_mc_n1_rowin", 0, [0, 1], note="as above", switch=True),
        Param("noc_mc_n1_rowin_fixed", 0, rng(0, 400, 50), note="as above"),
    ], joint=[("noc_mc_hop_fixed", "noc_mc_hop_base")]),
    Group("dram", "DRAM channel congestion, response back-pressure, writes", ["chan", "gsplit", "dramrw"], [
        Param("dram_chan_queue", 0, [0, 100, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000], note="0: off"),
        Param("noc_resp_hold", 0, [0, 250, 500, 750, 1000, 1250, 1500, 2000, 3000], note="0: off"),
        Param("dram_write_issue", 0, [0, 1], note="a switch", switch=True),
    ]),
    Group("dramlat", "DRAM latency and response back-pressure on both the NoC latency bench and the DRAM benches (values shared across "
          "groups)",
          ["noclat", "chan", "gsplit", "dramrw"], [
        Param("dram_latency", 500, rng(50, 300, 10), refine=5),
        Param("noc_resp_hold", 0, [0, 250, 500, 750, 1000, 1250, 1500, 2000, 3000], note="0: off"),
    ]),
]

GROUP = {g.name: g for g in GROUPS}

# orrery's C++ defaults of the values the timing files leave out (engine/src/sim.h), for the comparison with the base
CPP_DEFAULTS = {"rv_div_fast": 2, "rv_div_base": 6, "rv_div_per4": 4, "rv_div_max": 33, "rv_load_latency": 8,
                "rv_store_group_cycles": 5, "mailbox_depth": 1, "rv_bp_ways": 1}


def _py() -> str:
    return os.environ.get("ORRERY_CALIB_PY") or sys.executable


class Fitter:
    def __init__(self, data: Data, base: str = "", workers: int = 2, cache: str | Path | None = None,
                 log=print, timeout: float = 600):
        self.data, self.base, self.workers, self.log, self.timeout = data, base, workers, log, timeout
        self.cache_path = Path(cache) if cache else None
        # the cache: key -> [case-list id, orrery values, device values]; the case lists (the same for every run of a
        # bench run) are kept once in self.cases (an older cache of [case, orrery, dev] rows is converted on load)
        self.cache: dict[str, list] = {}
        self.cases: list[list[str]] = []
        self._case_id: dict[tuple, int] = {}
        self.dirty = False
        if self.cache_path and self.cache_path.exists():
            d = json.loads(self.cache_path.read_text())
            if "cases" in d:
                self.cases, self.cache = d["cases"], d["runs"]
                self._case_id = {tuple(c): i for i, c in enumerate(self.cases)}
            else:
                for k, rows in d.items():
                    self.cache[k] = self._pack([Row(*r) for r in rows])
        self.lock = threading.Lock()
        self.runs = 0
        self.run_s = 0.0
        lib = REPO / "engine" / "build" / ("liborrery.dylib" if sys.platform == "darwin" else "liborrery.so")
        self.env = dict(os.environ, PYTHONPATH=str(REPO))
        self.env.setdefault("ORRERY_LIB", str(lib))
        self.env.pop("ORRERY_TIMING_SET", None)

    # -- one bench ----------------------------------------------------------------------------------------------------

    def _key(self, bench: str, i: int, ov: dict[str, int], run: dict[str, str] | None = None) -> str:
        """The run's every input: the base set, the bench, its comparator and arguments (with the data's paths) and
        the values set (a run whose comparator or arguments change does not reuse its old rows)."""
        b = BY_NAME[bench]
        args = argv_of(b, run) if run is not None else []
        envs = sorted((k, v) for k, v in (run or {}).items() if k.startswith("env_"))
        return (f"{self.base}|{bench}|{i}|{b.script} {' '.join(args)} {envs}|"
                + ",".join(f"{k}={ov[k]}" for k in sorted(ov)))

    def run_rows(self, bench: str, i: int, run: dict[str, str], ov: dict[str, int]) -> list[Row]:
        key = self._key(bench, i, ov, run)
        with self.lock:
            hit = self.cache.get(key)
        if hit is not None:
            return [Row(c, k, d) for c, k, d in zip(self.cases[hit[0]], hit[1], hit[2])]
        b = BY_NAME[bench]
        argv = argv_of(b, run)
        env = dict(self.env, ORRERY_TIMING=self.base, ORRERY_TIMING_SET=",".join(f"{k}={v}" for k, v in sorted(ov.items())))
        env.update({k[4:]: v for k, v in run.items() if k.startswith("env_")})  # (a run's own environment)
        t0 = time.time()
        p = subprocess.run([_py(), str(REPO / "tools" / b.script)] + argv, capture_output=True, text=True, env=env,
                           cwd=str(REPO), timeout=self.timeout)
        rows = b.parse(p.stdout) if p.returncode == 0 else []
        if p.returncode != 0 or not rows:
            self.log(f"  ! {bench} run {i}: exit {p.returncode}, {len(rows)} rows; {p.stderr.strip()[-300:]}")
        with self.lock:
            self.runs += 1
            self.run_s += time.time() - t0
            if rows:  # (a failed run is not kept: the next call runs it again)
                self.cache[key] = self._pack(rows)
                self.dirty = True
        return rows

    def rows(self, bench: str, ov: dict[str, int]) -> list[Row]:
        out = []
        for i, run in enumerate(self.data.runs(bench)):
            out += [Row(f"{run.get('job', i)} {r.case}", r.orrery, r.dev) for r in self.run_rows(bench, i, run, ov)]
        return out

    def bench_err(self, bench: str, ov: dict[str, int]) -> float:
        rows = self.rows(bench, ov)
        return statistics.mean(r.err for r in rows) if rows else float("nan")

    def group_err(self, benches: list[str], ov: dict[str, int]) -> float:
        errs = [self.bench_err(b, ov) for b in benches]
        errs = [e for e in errs if not math.isnan(e)]
        return statistics.mean(errs) if errs else float("nan")

    def save(self) -> None:
        if self.cache_path and self.dirty:
            with self.lock:
                self.cache_path.write_text(json.dumps({"cases": self.cases, "runs": self.cache}))
                self.dirty = False

    def _pack(self, rows: list[Row]) -> list:
        cs = tuple(r.case for r in rows)
        i = self._case_id.get(cs)
        if i is None:
            i = self._case_id[cs] = len(self.cases)
            self.cases.append(list(cs))
        return [i, [r.orrery for r in rows], [r.dev for r in rows]]

    # -- a group ------------------------------------------------------------------------------------------------------

    def scan(self, g: Group, cur: dict[str, int], p: Param, values: list[int]) -> dict[int, float]:
        def one(v: int) -> float:
            ov = dict(cur)
            for k in p.keys:
                ov[k] = v
            return self.group_err(g.benches, ov)

        with ThreadPoolExecutor(self.workers) as ex:
            return dict(zip(values, ex.map(one, values)))

    @staticmethod
    def _param(g: Group, key: str) -> Param:
        return next(p for p in g.params if p.key == key)

    def _step(self, g: Group, cur: dict[str, int], p: Param, scans: dict) -> bool:
        """One value's scan over its grid (and refine): set it to the best; True if it moved."""
        held = cur[p.keys[0]]
        sc = self.scan(g, cur, p, sorted(set(p.grid) | {held}))
        if p.refine:
            best = min(sc, key=lambda v: (sc[v], abs(v - held)))
            extra = [v for v in range(best - p.refine, best + p.refine + 1) if v >= 0 and v not in sc]
            sc.update(self.scan(g, cur, p, extra))
        e0 = min(sc.values())
        pick = min((v for v, e in sc.items() if e <= e0 + 1e-12), key=lambda v: abs(v - held))
        scans[p.key] = sc
        for k in p.keys:
            cur[k] = pick
        self.save()
        return pick != held

    def _joint(self, g: Group, cur: dict[str, int], pa: Param, pb: Param) -> bool:
        """Two values scanned together on the product of their grids (one caps or masks the other)."""
        ha, hb = cur[pa.keys[0]], cur[pb.keys[0]]
        pairs = [(a, b) for a in sorted(set(pa.grid) | {ha}) for b in sorted(set(pb.grid) | {hb})]

        def one(ab):
            ov = dict(cur)
            for k in pa.keys:
                ov[k] = ab[0]
            for k in pb.keys:
                ov[k] = ab[1]
            return self.group_err(g.benches, ov)

        with ThreadPoolExecutor(self.workers) as ex:
            sc = dict(zip(pairs, ex.map(one, pairs)))
        e0 = min(sc.values())
        pick = min((ab for ab, e in sc.items() if e <= e0 + 1e-12), key=lambda ab: abs(ab[0] - ha) + abs(ab[1] - hb))
        for k in pa.keys:
            cur[k] = pick[0]
        for k in pb.keys:
            cur[k] = pick[1]
        self.save()
        self.log(f"  [{g.name}] joint {pa.key} x {pb.key}: {len(pairs)} pairs, best {pick} error {e0:.4f}")
        return pick != (ha, hb)

    def fit_group(self, g: Group, cur: dict[str, int], passes: int = 3, tol: float = 0.01,
                  also: dict[str, int] | None = None) -> dict:
        """also: a value per key to include in each value's final scan (the base's, for the report). cur: the overrides held (the other groups' values and this group's start); returns the fitted values,
        the error before / after and each value's last scan with its plateau."""
        cur = dict(cur)
        cur.update(g.fixed)
        for p in g.params:
            for k in p.keys:
                cur.setdefault(k, p.start)
        before = self.group_err(g.benches, cur)
        scans: dict[str, dict[int, float]] = {}
        # a switch's sub-values are first fitted with the switch on (with them at their start values the switch on
        # may look worse than off, and with it off they do nothing): pass 0 holds every switch on
        sw = [p for p in g.params if p.switch]
        if sw:
            for p in sw:
                for k in p.keys:
                    cur[k] = p.on
            for p in g.params:
                if not p.switch:
                    self._step(g, cur, p, scans)
            self.log(f"  [{g.name}] pass 0 (switches on): error {self.group_err(g.benches, cur):.4f}")
        for it in range(passes):
            moved = False
            for p in g.params:
                moved |= self._step(g, cur, p, scans)
            for a, b in g.joint:
                moved |= self._joint(g, cur, self._param(g, a), self._param(g, b))
            self.log(f"  [{g.name}] pass {it + 1}: error {self.group_err(g.benches, cur):.4f}"
                     f" ({self.runs} runs, {self.run_s:.0f} s of runs)")
            if not moved:
                break
        for p in g.params:  # each value's plateau at the fitted point (cached runs when nothing moved since)
            extra = {also[p.keys[0]]} if also and p.keys[0] in also else set()
            sc = self.scan(g, cur, p, sorted(set(p.grid) | {cur[p.keys[0]]} | extra))
            scans[p.key] = sc
        self.save()
        out = {"group": g.name, "before": before, "after": self.group_err(g.benches, cur), "values": {}, "plateau": {}}
        for p in g.params:
            sc = scans[p.key]
            best = min(sc.values())
            flat = sorted(v for v, e in sc.items() if e <= best * (1 + tol) + 1e-9)
            out["values"][p.key] = cur[p.keys[0]]
            out["plateau"][p.key] = {"best": best, "values": flat, "scan": {str(v): sc[v] for v in sorted(sc)}}
        out["joint_base"] = {}
        for a, b in g.joint:  # the base's pair with the other values fitted (two values that trade: their pair counts)
            pa, pb = self._param(g, a), self._param(g, b)
            if also and pa.keys[0] in also and pb.keys[0] in also:
                ov = dict(cur)
                for k in pa.keys:
                    ov[k] = also[pa.keys[0]]
                for k in pb.keys:
                    ov[k] = also[pb.keys[0]]
                out["joint_base"][f"{a} x {b}"] = [also[pa.keys[0]], also[pb.keys[0]], self.group_err(g.benches, ov)]
        self.save()
        out["cur"] = cur
        return out


DEFAULT = "default"


def resolve_base(name: str) -> str:
    """A timing set's name as ORRERY_TIMING takes it: "default" (or "") is the default set (timing.json), any other name
    a set file (a path, or timing_<name>.json next to the default), as given."""
    return "" if name in ("", DEFAULT) else name


def base_label(name: str) -> str:
    """The name to print for a set: "default" for the default set, else the name as given"""
    return name if resolve_base(name) else DEFAULT


def timing_file(name: str) -> dict[str, int]:
    from orrery import cache  # noqa: PLC0415

    return cache.named_timing(resolve_base(name))


# ---------------------------------------------------------------------------------------------------------------------
# the step stage


def heavy_procs(rss_kb: int = 300_000, cpu: float = 50.0) -> int:
    """Processes on this machine over rss_kb resident and cpu % (StepCheck waits while `max_heavy` of them run)."""
    out = subprocess.run(["ps", "-axo", "pcpu=,rss="], capture_output=True, text=True).stdout.split("\n")
    n = 0
    for line in out:
        f = line.split()
        if len(f) == 2 and float(f[0]) > cpu and int(f[1]) > rss_kb:
            n += 1
    return n


class StepCheck:
    """One captured step on orrery on chosen chips (orrery_step.py --out) against the device's replays
    (orrery_calib_step.py's summary), under a full timing set. Cached by the set (a file per set's digest). Before each
    run it waits until fewer than `max_heavy` heavy processes run here."""

    def __init__(self, cap: str, dev: str, chips: str = "0", cache_dir: str | Path = "", log=print,
                 max_heavy: int = 2, extra: list[str] | None = None):
        self.cap, self.dev, self.chips, self.log, self.max_heavy = cap, dev, chips, log, max_heavy
        self.extra = extra if extra is not None else ["--keep-payload", "--skip-unsupported", "--fill-logits",
                                                      "--fill-state"]
        self.dir = Path(cache_dir) if cache_dir else Path.cwd() / "orrery_calib_step"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.runs = 0

    def run(self, timing: dict[str, int]) -> dict:
        import hashlib  # noqa: PLC0415

        key = hashlib.sha1(json.dumps(sorted(timing.items())).encode()).hexdigest()[:16]
        res = self.dir / f"{key}.summary.json"
        if res.exists():
            return json.loads(res.read_text())
        tf = self.dir / f"{key}.timing.json"
        tf.write_text(json.dumps(timing))
        out = self.dir / f"{key}.step.json"
        while heavy_procs() >= self.max_heavy:
            time.sleep(15)
        lib = REPO / "engine" / "build" / ("liborrery.dylib" if sys.platform == "darwin" else "liborrery.so")
        env = dict(os.environ, PYTHONPATH=str(REPO), ORRERY_TIMING=str(tf))
        env.setdefault("ORRERY_LIB", str(lib))
        env.pop("ORRERY_TIMING_SET", None)
        t0 = time.time()
        p = subprocess.run(["nice", "-n", "10", _py(), str(REPO / "tools" / "orrery_step.py"), self.cap, "--chips",
                            self.chips, "--threads", "1", "--out", str(out)] + self.extra,
                           capture_output=True, text=True, env=env, cwd=str(REPO))
        if p.returncode != 0 or not out.exists():
            raise RuntimeError(f"orrery_step failed: {p.stderr[-500:]}")
        sys.path.insert(0, str(REPO / "tools"))
        import orrery_calib_step  # noqa: PLC0415

        s = orrery_calib_step.summary(orrery_calib_step.per_k(str(out), self.dev))
        s["wall_s"] = time.time() - t0
        res.write_text(json.dumps(s))
        out.unlink()  # (the per-program json is large; the summary is what the stage uses)
        self.runs += 1
        self.log(f"  [step] {key}: kind {s['kind']:.4f} shape {s['shape']:.4f} program {s['program']:.4f} "
                 f"op sum {s['op_sum']:.4f} ({s['wall_s']:.0f} s)")
        return s
