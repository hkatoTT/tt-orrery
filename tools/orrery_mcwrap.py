"""One core's multicasts in the shape of ttnn's 1D matmul's in0 multicast (calib/device/files/test_mc38_bench.py): the
sender at logical (0, 0) on NoC 1 to the 12 x 3 rectangle (0, 0) .. (11, 2), which NoC 1 (west and north) reaches the
long way round (the farthest destination ~26 hops), unlinked and linked (NOC_CMD_VC_LINKED, the data then its semaphore
word as the matmul sends a block), next to the same rectangle from the far corner (11, 2) on NoC 1 and from (0, 0) on
NoC 0, and rows / a column / a part from (0, 0) on NoC 1. On orrery from the multicast hop bench's capture
(test_nocmc_hops_bench.py: kernels/nocmc_bench.cpp built for NoC 1 and NoC 0) with the sender core and the cases
rewritten (the kernel is the device's, unchanged); with --device (the test's MC38_JSON output) the device's median over
the chips, k/d and the mean |log|.

    PYTHONPATH=. python tools/orrery_mcwrap.py --bundle <the hop bench's capture dir> [--device mc38.json] [k=v ..]
"""
import argparse
import copy
import json
import math
import statistics as st
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

KB = 1024


def virt(x, y):
    """BH's 12 x 10 worker grid (logical) to virtual NoC coordinates (the test asserts (7, 2) -> (10, 4))"""
    return (x + 1 if x < 7 else x + 3, y + 2)


def case(name, kind, lo, hi, size, reps):
    return dict(name=name, kind=kind, lo=lo, hi=hi, size=size, reps=reps,
                dests=(hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1))


RECT = ((0, 0), (11, 2))
# (arm, sender, NoC, cases): nocmc_bench.cpp's kinds 1 one at a time, 2 back to back, 4 linked back to back, 5 / 6 back
# to back, each followed by its semaphore word's multicast (5: the data linked, 6: not)
ARMS = [
    ("mm1", (0, 0), 1, [
        case("rect 16K stream", 2, *RECT, 16 * KB, 16),
        case("rect 8K stream", 2, *RECT, 8 * KB, 32),
        case("rect 64K+sem x4", 6, *RECT, 64 * KB, 4),
        case("rect 16K one", 1, *RECT, 16 * KB, 8),
        case("row1 16K stream", 2, (1, 0), (1, 0), 16 * KB, 16),
        case("row4 16K stream", 2, (1, 0), (4, 0), 16 * KB, 16),
        case("row11 16K stream", 2, (1, 0), (11, 0), 16 * KB, 16),
        case("col2 16K stream", 2, (0, 1), (0, 2), 16 * KB, 16),
        case("rect11x2 16K stream", 2, (1, 1), (11, 2), 16 * KB, 16),
        case("rect 32K stream", 2, *RECT, 32 * KB, 8),
        case("rect 64K linked+sem x4", 5, *RECT, 64 * KB, 4),
        case("rect 16K linked stream", 4, *RECT, 16 * KB, 16),
        case("row1 64K linked+sem x4", 5, (1, 0), (1, 0), 64 * KB, 4),
    ]),
    ("mm2", (11, 2), 1, [
        case("rect 16K stream", 2, *RECT, 16 * KB, 16),
        case("rect 64K+sem x4", 6, *RECT, 64 * KB, 4),
        case("row11 16K stream", 2, (0, 2), (10, 2), 16 * KB, 16),
        case("rect 64K linked+sem x4", 5, *RECT, 64 * KB, 4),
    ]),
    ("mm0", (0, 0), 0, [
        case("rect 16K stream", 2, *RECT, 16 * KB, 16),
        case("rect 64K+sem x4", 6, *RECT, 64 * KB, 4),
        case("row11 16K stream", 2, (1, 0), (11, 0), 16 * KB, 16),
        case("rect 64K linked+sem x4", 5, *RECT, 64 * KB, 4),
    ]),
]


def args_for(out_addr, ai):
    """the kernel's runtime args for arm ai (its records at slots 16 ai ..)"""
    _, (sx, sy), noc, cases = ARMS[ai]
    args = [out_addr, 16 * ai, 0, len(cases)]
    for cs in cases:
        lo, hi = virt(*cs["lo"]), virt(*cs["hi"])
        r = (hi[0], hi[1], lo[0], lo[1]) if noc == 1 else (lo[0], lo[1], hi[0], hi[1])
        inside = cs["lo"][0] <= sx <= cs["hi"][0] and cs["lo"][1] <= sy <= cs["hi"][1]
        args += [cs["kind"], *r, cs["dests"] - (1 if inside else 0), cs["size"], cs["reps"]]
    return args + [0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--device")
    ap.add_argument("kv", nargs="*")
    a = ap.parse_args()
    tm = default_timing()
    for kv in a.kv:
        k, v = kv.split("=")
        tm[k] = int(v)
    dev = json.load(open(a.device)) if a.device else None
    b = Bundle.load(a.bundle)
    src = {p.d["program_id"]: p for p in b.programs}
    errs = []
    for ai, (arm, (sx, sy), noc, cases) in enumerate(ARMS):
        p = src[0] if noc == 1 else src[2]  # (the hop bench's hops1 program: the NoC 1 build; hops0: NoC 0)
        d = copy.deepcopy(p.d)
        k = d["kernels"][0]
        out_addr = next(iter(k["runtime_args"].values()))[0]
        k["runtime_args"] = {f"{sx},{sy}": args_for(out_addr, ai)}
        d["kernel_groups"][0]["cores"] = "{[%d-%d - %d-%d]}" % (sx, sy, sx, sy)
        d.setdefault("virtual_cores", {})[f"{sx},{sy}"] = list(virt(sx, sy))
        cbd = d["circular_buffers"]
        cbd[f"{sx},{sy}"] = next(iter(cbd.values()))
        p.d = d
        res = launch.run_program(b, p, tm, keep_payload=True)
        cr = next(c for c in res.cores if c.logical == (sx, sy))
        cb = next(c for c in p.cbs((sx, sy)) if c["index"] == 0)
        raw = res.run.l1_read(cr.tile, cb["address"] + 64 * 16 * ai, 64 * len(cases))
        print(f"{arm} (sender logical ({sx}, {sy}), NoC {noc})")
        for c, cs in enumerate(cases):
            w = struct.unpack_from("<16I", raw, 64 * c)
            ku = w[10] / cs["reps"] if w[0] == (0xC0D3 << 16) | c else float("nan")
            line = f"  {cs['name']:24s} dests {cs['dests']:2d} orrery {ku:8.1f}"
            if dev:
                du = st.median(dev["arms"][arm][c]["per_transfer"])
                line += f" device {du:8.1f} k/d {ku / du:5.2f}"
                errs.append(abs(math.log(ku / du)))
            print(line, flush=True)
    if errs:
        print(f"mean |log| {st.mean(errs):.4f} over {len(errs)} cases")


if __name__ == "__main__":
    main()
