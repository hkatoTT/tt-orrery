"""Many readers on few DRAM banks (the test calib/device/files/test_dram_many_bench.py with its kernel
dram_many_bench.cpp) on orrery from the test's capture, next to the device's records.
Each arm is one program: cores reading `count` blocks of `nb` pages (one read barrier a block, `gap` cycles of spin
after it); each core writes a record of 16 words at rec + 64 slot of its L1 (t0, t1, the blocks' barrier waits summed /
longest / shortest / first / last, and after a block's writes their flush waits). orrery's are read back from the cores' L1 after the run, the device's from the test's
saved records (the 32 chips'). Per arm: the span from the earliest t0 to the last t1 (us; the device: the median over
the chips) and the mean block wait (cycles; the device: the median over the chips of the chip's mean).

    PYTHONPATH=. python tools/orrery_dramread.py <capture dir> --device <many.json.gz> [--arms a,b] [--clock F]
        [--cores] [--harvest H] [--side L|R|auto] [--synth] [--json out] [k=v ..]

--synth (a device run without an orrery capture of its own): every arm of the device's
records is run as the capture's first dram_many program (the same kernel, cores and CB) with that arm's runtime args,
made from the records' kernel spec (dtype, rectangle, nb, cstep, jstep, count, gap, first, noc) as the test makes them
(first_of / active); the buffer stays the capture's (its address, not the arm's tensor's: the same bank, the low
address bits as they fall); only single-kernel arms within the capture's rectangle.

A dual arm (a second kernel on the same cores, RISCV_0 on NoC 1) counts both kernels' records (the device's
partner slots: the records' "partners"). --harvest H: orrery runs the chip with that Tensix harvesting mask (bit i:
tensix column i off) in place of the captured chip's; --side L / R: the device's chips with the harvested column on the
left (masks 2..64) or the right half (128..8192) only, from the capture's dump/system.json (--side auto: the side of the
harvested column of the chip orrery runs).

Prints a line per arm "<arm>: span orrery <us> / device <us> (r), wait orrery <c> / device <c> (r), the writes' flush
waits a block", then the mean
|log(orrery / device)| over the arms' spans and waits (--cores: per core's t1 - t0 too, the quartiles).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

MAGIC, M32, MHZ = 0xD5A0, 0xFFFFFFFF, 1350.0
KERNEL = "dram_many_bench"


def synth_first(mode: str, k: int, count: int, jstep: int) -> int:
    """the test's first_of (test_dram_many_bench.py) for a non-partner kernel"""
    if mode.startswith("own@"):  # (own@K.K..: only the listed cores, the i-th listed core's own run i)
        ks = [int(v) for v in mode[4:].split(".")]
        return (ks.index(k) if k in ks else 0) * count * jstep
    if mode.startswith("sp"):  # (sp<D>@K.K..: only the listed cores, the i-th listed from bank page i x D on)
        d, ks = mode[2:].split("@")
        ks = [int(v) for v in ks.split(".")]
        return (ks.index(k) if k in ks else 0) * int(d) * 8
    if mode in ("own", "own+4"):
        return k * count * jstep + (4 if mode == "own+4" else 0)
    if mode.startswith("g"):
        banks = [int(c) for c in mode[1:].split("/")[0]]
        return banks[k % len(banks)] + 8 * 32 * (k // len(banks))
    if mode == "bank":
        return k % 8 + count * jstep * 2 * (k // 8)
    if mode == "own16":
        return k * 16
    if mode == "hot":
        return 0
    if mode.startswith("il"):
        return k * int(mode[2:])
    assert mode == "user", mode
    return (k // 7) * 4096 + (k % 7) * 37 * jstep


def synth_active(mode: str, k: int) -> bool:
    if mode.startswith("own@"):
        return k in [int(v) for v in mode[4:].split(".")]
    if mode.startswith("sp"):
        return k in [int(v) for v in mode.split("@")[1].split(".")]
    if not mode.startswith("g") or "/" not in mode:
        return True
    banks, on = mode[1:].split("/")
    return banks[k % len(banks)] in on


def synth_program(base, spec: list):
    """the capture's dram_many program `base` with an arm's runtime args from its kernel spec (the device records'
    "kernels"[arm]: dtype, [x0, y0, x1, y1], nb, cstep, jstep, count, gap, first, noc, ..)"""
    from orrery.bundle import Program
    _, (x0, y0, x1, y1), nb, cstep, jstep, count, gap, mode, noc = spec[:9]
    assert noc in (0, 1) and len(spec) <= 9, f"--synth: a read arm of one kernel only ({spec})"
    d = dict(base.d)
    d["kernels"] = [dict(k) for k in base.d["kernels"]]
    cores = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    n = 0
    for kd in d["kernels"]:
        if kd["name"] != KERNEL:
            continue
        rt = {c: list(a) for c, a in kd["runtime_args"].items()}
        for k, (x, y) in enumerate(cores):
            a = rt[f"{x},{y}"]
            a[1], a[2] = synth_first(mode, k, count, jstep), count if synth_active(mode, k) else 0
            a[3], a[4], a[5], a[6] = nb, cstep, jstep, gap
        assert len(rt) == len(cores), f"--synth: the capture's {len(rt)} cores, the arm's {len(cores)}"
        kd["runtime_args"] = rt
        n += 1
    assert n == 1, "--synth: the capture's program has one dram_many kernel"
    return Program(base.path, d, base.bins)


def stats(recs: list[list[int]]) -> dict:
    """span (us), mean block wait (cycles), each core's t1 - t0 (cycles) of one arm's records (words)"""
    t0 = min(w[4] for w in recs)
    span = max((w[5] - t0) & M32 for w in recs) / MHZ
    wait = statistics.mean(w[6] / max(1, w[2]) for w in recs)
    flush = statistics.mean(w[12] / max(1, w[2]) for w in recs)
    own = sorted((w[5] - w[4]) & M32 for w in recs)
    return {"span": span, "wait": wait, "flush": flush, "own": own}


def orrery_arm(b: Bundle, by_id: dict, e: dict, tm: dict, harvest: int | None = None, spec: list | None = None) -> list[list[int]]:
    prog = launch.enqueue_program(b, by_id[e["ranges"][0]["pid"]], e["n"])
    if spec is not None:  # (--synth: this arm's runtime args on the capture's program)
        prog = synth_program(prog, spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = launch.run_program(b, prog, tm, enqueue=None, snapshot=False, harvest=harvest)
    tile_of = {cr.logical: cr.tile for cr in r.cores}
    out = []
    for k in prog.d["kernels"]:  # (a dual arm: both kernels' records, each at its own slot)
        if k["name"] != KERNEL:
            continue
        for c, a in k["runtime_args"].items():
            x, y = map(int, c.split(","))
            base = a[7] + 64 * a[8]
            w = [int.from_bytes(r.run.l1_read(tile_of[(x, y)], base + 4 * i, 4), "little") for i in range(16)]
            if w[0] == ((MAGIC << 16) | a[8]):
                out.append(w)
    return out


def side_chips(bundle: str, side: str) -> set | None:
    """--side: the indices (the records' chip order: the system's devices in mesh order) of the chips whose harvested
    Tensix column is on the left (masks 2..64) or the right half (128..8192)"""
    if not side:
        return None
    devs = json.loads((Path(bundle) / "dump" / "system.json").read_text())["devices"]
    left = {i for i, v in enumerate(devs) if 2 <= int(v["harvesting_mask"]) <= 64}
    return left if side == "L" else set(range(len(devs))) - left


def device(path: str, clock: dict | None = None, chips: set | None = None) -> dict:
    """arm -> {"span": median over chips, "wait": median over chips, "own": all cores' t1 - t0, "n": chips}"""
    d = json.load(gzip.open(path))
    recs, gx, gy = d["recs"], d["grid"][0], d["grid"][1]
    partners = d.get("partners", {})
    out = {}
    for a in d["arms"]:
        slots = [d["all_arms"].index(a)] + ([partners[a]] if a in partners else [])
        spans, waits, flush, own = [], [], [], []
        for ci, chip in enumerate(recs):
            if chips is not None and ci not in chips:
                continue
            got = []
            for slot in slots:
                for i in range(gx * gy):
                    w = [int(v) for v in chip[i][slot]]
                    if w[0] != ((MAGIC << 16) | slot):
                        continue
                    if clock is not None:
                        off = int(round(clock[ci].get((i % gx, i // gx), 0.0)))
                        w[4], w[5] = (w[4] - off) & M32, (w[5] - off) & M32
                    got.append(w)
            if not got:
                continue
            s = stats(got)
            spans.append(s["span"])
            waits.append(s["wait"])
            flush.append(s["flush"])
            own.extend(s["own"])
        if spans:
            out[a] = {"span": statistics.median(spans), "wait": statistics.median(waits),
                      "flush": statistics.median(flush), "own": sorted(own), "n": len(spans)}
    return out


def clock_offsets(path: str | None) -> dict | None:
    """--clock: {device id: {(x, y) logical: the core's wall clock offset in cycles}} (calib/data/*-clock.json)."""
    if not path:
        return None
    d = json.loads(Path(path).read_text())
    return {int(dev): {tuple(map(int, k.split(","))): float(v) for k, v in m.items()} for dev, m in d["devices"].items()}


def quart(v: list) -> str:
    n = len(v)
    return f"{v[n // 4]}/{v[n // 2]}/{v[(3 * n) // 4]}/{v[-1]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--device", default="", help="the test's records (DRAM_MANY_JSON); without it, orrery only")
    ap.add_argument("--names", default="", help="without --device: the capture's arms in order (comma-separated)")
    ap.add_argument("--arms", default="")
    ap.add_argument("--clock", default="", help="the device's per-core clock offsets (calib/data/*-clock.json)")
    ap.add_argument("--cores", action="store_true", help="each core's t1 - t0 quartiles too")
    ap.add_argument("--json", default="", help="write the rows here")
    ap.add_argument("--harvest", type=int, default=None, help="orrery's chip with this Tensix harvesting mask")
    ap.add_argument("--side", default="", choices=["", "L", "R", "auto"], help="the device's chips by their harvested "
                    "column's side (L: masks 2..64, R: 128..8192; auto: the side of the chip orrery runs, --harvest or "
                    "the captured one's)")
    ap.add_argument("--synth", action="store_true", help="every arm of --device run as the capture's first dram_many "
                    "program with the arm's runtime args from the records' kernel spec (a device run without a capture)")
    ap.add_argument("set", nargs="*", help="timing k=v")
    a = ap.parse_args()
    tm = default_timing()
    for kv in a.set:
        k, v = kv.split("=")
        tm[k] = int(v, 0)
    b = Bundle.load(a.bundle)
    by_id = {p.id: p for p in b.programs}
    seq = [json.loads(line) for line in (Path(a.bundle) / "dump" / "seq.jsonl").read_text().splitlines() if line.strip()]
    seq = [e for e in seq if any(k["name"] == KERNEL for k in by_id[e["ranges"][0]["pid"]].d["kernels"])]
    side = a.side
    if side == "auto":  # (the device's chips on the side of the harvested column of the chip orrery runs)
        hv = a.harvest if a.harvest is not None else b.programs[0].harvest_mask()
        side = "L" if 2 <= hv <= 64 else "R"
    dev = device(a.device, clock_offsets(a.clock), side_chips(a.bundle, side)) if a.device else {}
    arms = json.load(gzip.open(a.device))["arms"] if a.device else a.names.split(",")
    specs = None
    if a.synth:
        assert a.device, "--synth needs --device (the arms' kernel specs)"
        specs = json.load(gzip.open(a.device))["kernels"]
        seq = [seq[0]] * len(arms)
    errs, rows = [], []
    for arm, e in zip(arms, seq):
        if a.arms and arm not in a.arms.split(","):
            continue
        k = stats(orrery_arm(b, by_id, e, tm, a.harvest, specs[arm] if specs else None))
        if arm not in dev:
            print(f"{arm:8s}: span orrery {k['span']:8.2f} us, block wait orrery {k['wait']:7.1f} cycles, writes' flush "
                  f"a block {k['flush']:7.1f}"
                  + (f"; each core's t1 - t0 {quart(k['own'])}" if a.cores else ""))
            rows.append({"arm": arm, "orrery_span": k["span"], "orrery_wait": k["wait"]})
            continue
        dv = dev[arm]
        rs, rw = k["span"] / dv["span"], k["wait"] / dv["wait"]
        errs += [abs(math.log(rs)), abs(math.log(rw))]
        rows.append({"arm": arm, "orrery_span": k["span"], "dev_span": dv["span"], "orrery_wait": k["wait"],
                     "dev_wait": dv["wait"]})
        print(f"{arm:8s}: span orrery {k['span']:8.2f} / device {dv['span']:8.2f} us ({rs:.3f}), block wait orrery "
              f"{k['wait']:7.1f} / device {dv['wait']:7.1f} cycles ({rw:.3f}), writes' flush a block orrery {k['flush']:.1f} / "
              f"device {dv['flush']:.1f}")
        if a.cores:
            print(f"{'':8s}  each core's t1 - t0 (cycles, quartiles/max): orrery {quart(k['own'])}, device "
                  f"{quart(dv['own'])}")
    if errs:
        print(f"mean |log(orrery / device)| over {len(errs)} (spans and waits of {len(errs) // 2} arms): "
              f"{statistics.mean(errs):.4f}")
    if a.json:
        Path(a.json).write_text(json.dumps({"rows": rows, "mean_abs_log": statistics.mean(errs) if errs else None}))


if __name__ == "__main__":
    main()
