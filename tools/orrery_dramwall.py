"""One chip's DRAM write rates by NoC, size, writers and banks (the test calib/device/files/test_dram_wall2_bench.py
with the kernel kernels/dram_wq_bench.cpp) on orrery from the test's capture, next to the device's records. The same
for any test of that kernel and record form (test_dram_rows_bench.py, test_dram_wsmall_bench.py, ...): the arms in the
order of the device file's "arms" (the capture's enqueues of the kernel, the same order) and its "page" (the readers'
page bytes, 1,088 when absent).
Each kernel of each arm (a program: writers of `count` writes of `bytes` all issued back to back and acked at the end,
or readers of 4-page requests, 2 x 4 in flight; the two-RISC arms two kernels) writes a record of 16 words in its
core's L1 (t0, t1, count, the time of its last issue, ...): orrery's are read back from the cores' L1 after the run, the
device's from the test's saved records (recs.json.gz: the 32 chips'). Per kernel: GB/s over the span from the earliest
t0 to the last t1 (the device: the median over the chips), and per logical grid row the last core's t1 (us).

    PYTHONPATH=. python tools/orrery_dramwall.py <capture dir> --device <recs.json.gz> [--arms a,b] [--rows]
        [--clock calib/data/bh-galaxy-clock.json] [k=v ..]

Prints a line per kernel "<arm> k<i> <w|r><noc> ...: orrery <GB/s> / device <GB/s>" (and with --rows one per grid row
"<arm> k<i> row <y>: orrery <us> / device <us>"), then the mean |log(orrery / device)| over the kernels.
"""

from __future__ import annotations

import argparse
import collections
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

PAGE, MAGIC, M32, MHZ = 1088, 0xD3A1, 0xFFFFFFFF, 1350.0
ARMS = ["w0_120_2k", "w1_120_2k", "w0_120_4k", "w1_120_4k", "w0_120_8k", "w1_120_8k", "w0_120_512", "w1_120_512",
        "w0_16_2k", "w1_16_2k", "wt_120_2k", "w0_120_b0_2k", "w1_120_b0_2k", "w0_row_b0_2k", "w1_row_b0_2k",
        "w0_1_b0_2k", "w1_1_b0_2k", "r0_120", "r1_120", "mix1", "mix0"]


def orrery_arm(b: Bundle, by_id: dict, e: dict, tm: dict) -> list[dict]:
    prog = launch.enqueue_program(b, by_id[e["ranges"][0]["pid"]], e["n"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = launch.run_program(b, prog, tm, enqueue=None, snapshot=False)
    tile_of = {cr.logical: cr.tile for cr in r.cores}
    out = []
    for k in prog.d["kernels"]:
        role = k["compile_time_args"][1]
        risc = 1 if k["binaries"][0]["processor_index"] == 1 else 0  # (the test's numbering: 1 NCRISC, 0 BRISC)
        recs = []
        for c, a in k["runtime_args"].items():
            x, y = map(int, c.split(","))
            base = a[7] + 64 * a[8]
            w = [int.from_bytes(r.run.l1_read(tile_of[(x, y)], base + 4 * i, 4), "little") for i in range(13)]
            if w[0] == ((MAGIC << 16) | a[8]):
                recs.append((y, w))
        a0 = next(iter(k["runtime_args"].values()))
        out.append({"role": role, "risc": risc, "size": a0[3], "count": a0[2], "recs": recs})
    return out


def summarize(recs: list, role: int, size: int, page: int = PAGE) -> tuple[float, dict[int, float]]:
    """(GB/s, {row: the last core's t1 in us}) of one kernel's records [(row, words)]."""
    nb = sum(w[4] for _, w in recs) * (size if role == 1 else size * page)
    t0 = min(w[2] for _, w in recs)
    span = max((w[3] - t0) & M32 for _, w in recs)
    rows: dict[int, float] = collections.defaultdict(float)
    for y, w in recs:
        rows[y] = max(rows[y], ((w[3] - t0) & M32) / MHZ)
    return nb / (span / MHZ) / 1e3, dict(rows)


def clock_offsets(path: str | None) -> dict | None:
    """--clock: {device id: {(x, y) logical: the core's wall clock offset in cycles}} (calib/data/*-clock.json)."""
    if not path:
        return None
    d = json.loads(Path(path).read_text())
    return {int(dev): {tuple(map(int, k.split(","))): float(v) for k, v in m.items()} for dev, m in d["devices"].items()}


def on_one_clock(w: list, off: float) -> list:
    """A record with its t0 / t1 / last issue (words 2, 3, 8) less its core's clock offset (32-bit wall clock)."""
    w = list(w)
    for k in (2, 3, 8):
        w[k] = (int(w[k]) - int(round(off))) & M32
    return w


def device(path: str, clock: dict | None = None) -> dict:
    """(arm, role, risc, size, count) -> (GB/s, {row: us}): the medians over the chips. clock (clock_offsets): each
    core's record put on its chip's common clock first (the records are in the chips' device id order, as the test's
    ttnn.get_device_tensors gives them); without it the cores' own wall clocks, whose columns differ by up to 555 cycles
    on the measured Galaxy, are mixed into the spans."""
    d = json.load(gzip.open(path))
    recs, slots, gx, gy = d["recs"], d["slots"], d["grid"][0], d["grid"][1]
    page = d.get("page", PAGE)
    out = {}
    for a in d["arms"]:
        for kern, s in zip(d["kernels"][a], slots[a]):
            role, risc, noc, which, size, count, step = kern
            g, rows = [], collections.defaultdict(list)
            for ci, chip in enumerate(recs):
                got = [(i // gx, chip[i][s]) for i in range(gx * gy) if int(chip[i][s][0]) == ((MAGIC << 16) | s)]
                if clock is not None:
                    got = [(i // gx, on_one_clock(chip[i][s], clock[ci][(i % gx, i // gx)])) for i in range(gx * gy)
                           if int(chip[i][s][0]) == ((MAGIC << 16) | s)]
                if not got:
                    continue
                gb, rw = summarize(got, role, size, page)
                g.append(gb)
                for y, t in rw.items():
                    rows[y].append(t)
            out[(a, role, risc, size, count)] = (statistics.median(g), {y: statistics.median(v) for y, v in rows.items()},
                                                 noc)
    return out


def device_arms(path: str) -> tuple[list[str], int]:
    """The device file's arm order and page bytes"""
    d = json.load(gzip.open(path))
    return d["arms"], d.get("page", PAGE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--device", required=True)
    ap.add_argument("--arms", default="")
    ap.add_argument("--rows", action="store_true")
    ap.add_argument("--clock", default="", help="the device's per-core clock offsets (calib/data/*-clock.json)")
    ap.add_argument("set", nargs="*", help="timing k=v")
    a = ap.parse_args()
    tm = default_timing()
    for kv in a.set:
        k, v = kv.split("=")
        tm[k] = int(v, 0)
    b = Bundle.load(a.bundle)
    by_id = {p.id: p for p in b.programs}
    seq = [json.loads(line) for line in (Path(a.bundle) / "dump" / "seq.jsonl").read_text().splitlines() if line.strip()]
    seq = [e for e in seq if any(k["name"] == "dram_wq_bench" for k in by_id[e["ranges"][0]["pid"]].d["kernels"])]
    dev = device(a.device, clock_offsets(a.clock))
    arms, page = device_arms(a.device)
    errs = []
    for arm, e in zip(arms, seq):
        if a.arms and arm not in a.arms.split(","):
            continue
        for i, k in enumerate(orrery_arm(b, by_id, e, tm)):
            key = (arm, k["role"], k["risc"], k["size"], k["count"])
            if key not in dev:
                continue
            dg, drows, noc = dev[key]
            kg, krows = summarize(k["recs"], k["role"], k["size"], page)
            errs.append(abs(math.log(kg / dg)))
            print(f"{arm} k{i} {'w' if k['role'] else 'r'}{noc} {k['size']} x {k['count']}: orrery {kg:.1f} / device {dg:.1f} "
                  f"GB/s ({kg / dg:.3f})")
            if a.rows:
                for y in sorted(drows):
                    if y in krows:
                        print(f"{arm} k{i} row {y}: orrery {krows[y]:.2f} / device {drows[y]:.2f} us")
    print(f"mean |log(orrery / device)| over {len(errs)} kernels: {statistics.mean(errs):.4f}")


if __name__ == "__main__":
    main()
