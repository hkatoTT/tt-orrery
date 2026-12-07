"""The mread bench (calib/device/files/test_mread_bench.py, kernels/dram_mread_bench.cpp / dram_mread2_bench.cpp) on
orrery: mHC's 120 DRAM-reading cores' reads replayed alone (no writes, no L1 reads), the same banks, order and start
delays as the op; arms by which readers run and where the mix core's lone read (CP: 2 x 4 KB) goes; the x* arms
(kernels/dram_mread2_bench.cpp) read the op's own (bank, address) pairs. The captured programs, each arm's runtime
arguments written as the test writes them (read from the test file), each arm run from a booted chip
(launch.run_program: with dispatch_go_spread 3 every core's go at its route's offset, as on the device). Per arm the
medians (cycles from the chip's earliest kernel entry) of: CP (the mix core's read: its first issue to its landing),
S0 / S (the slices' first group's landing / their last), X / F / W (the other mix cores', the finishers', the write
cores' last landing) and tCP / tS / tX / tF (when those cores issue), next to the device's (the test's MR_JSON output).
The device records are each core's own wall clock: --clock (the measured Galaxy's clock table) puts them on the chip's
common clock (the columns' clocks differ by up to 555 cycles: compared raw, the go looks spread 0..690 cycles by
column).

    PYTHONPATH=<orrery> python tools/orrery_mread.py <case dir with dump/> --test test_mread_bench.py
      [--device mr.json.gz] [--clock calib/data/bh-galaxy-clock.json] [--arms a,b] [--reps 4] [--per] [--cells]
      (timing: ORRERY_TIMING / ORRERY_TIMING_SET as everywhere)
"""
from __future__ import annotations
import argparse, copy, gzip, json, math, statistics, struct
from pathlib import Path
from orrery import launch
from orrery.bundle import Bundle, Program
from orrery.cache import default_timing

M32 = 0xFFFFFFFF
MAGIC = 0xD3A2
METRICS = ("CP", "S0", "S", "X", "F", "W", "tCP", "tS", "tX", "tF")


def load_test(p: Path) -> dict:
    s = p.read_text()
    ns: dict = {}
    exec(s[s.index("PAGE = 1088"):s.index("\ndef program")], ns)
    return ns


def metrics(rows: list) -> dict:
    """rows: per core {role, t0, t1, groups} of one run on one chip -> the metric values"""
    out = {}
    cp = [r["t1"] - r["t0"] for r in rows if r["role"] == "CP"]
    if cp:
        out["CP"] = cp[0]
        out["tCP"] = max(1, [r["t0"] for r in rows if r["role"] == "CP"][0])
    for role in ("S", "X", "F"):
        v = [r["t0"] for r in rows if r["role"] == role]
        if v:
            out["t" + role] = max(1, statistics.median(v))
    s = [r for r in rows if r["role"] == "S"]
    if s:
        out["S0"] = statistics.median(r["groups"][0] for r in s)
        out["S"] = statistics.median(r["t1"] for r in s)
    for role in ("X", "F", "W"):
        v = [r["t1"] for r in rows if r["role"] == role]
        if v:
            out[role] = statistics.median(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--per", action="store_true")
    ap.add_argument("--cells", action="store_true", help="the calibration suite's form: a section line, then one row a "
                    "metric: case, orrery, device")
    ap.add_argument("--clock", type=Path, help="the device's clock table (calib/data/bh-galaxy-clock.json): put the "
                    "device's per-core records on the chip's common clock (each core's own wall clock less its offset) "
                    "before the cross-core metrics (a per-column 'start skew' in raw records is mostly the clocks)")
    a = ap.parse_args()
    CLK = json.loads(a.clock.read_text())["devices"] if a.clock else None
    T = load_test(a.test)
    arms = (a.arms or T["DEFAULT_ARMS"]).split(",")
    timing = default_timing()
    b = Bundle.load(a.case)
    def find(kname):
        ps = [p for p in b.programs if any(k["name"] == kname for k in p.d["kernels"])]
        if not ps:
            return None
        dev0 = min(p.d.get("device_id", 0) for p in ps)
        return next(p for p in ps if p.d.get("device_id", 0) == dev0)
    prog1, prog2 = find("dram_mread_bench"), find("dram_mread2_bench")
    k0 = next(k for k in prog1.d["kernels"] if k["name"] == "dram_mread_bench")
    any_args = next(iter(k0["runtime_args"].values()))
    addr, rec = any_args[0], any_args[4]
    dev = {}
    if a.device:
        op = gzip.open if str(a.device).endswith(".gz") else open
        with op(a.device, "rt") as f:
            dj = json.load(f)
        if a.arms is None:  # (the device's arms, in its order)
            arms = list(dict.fromkeys(e["arm"] for e in dj["arms"]))
        runs = {}
        for e in dj["arms"]:
            runs.setdefault((e["arm"], e["rep"], e["chip"]), []).append(e)
        if CLK:  # (each record less its core's clock offset, then from the chip's earliest corrected entry)
            for (arm, rep, chip), rows in runs.items():
                off = {id(r): CLK[str(chip)][f"{r['x']},{r['y']}"] for r in rows}
                org = min(r["entry"] - off[id(r)] for r in rows)
                for r in rows:
                    o = off[id(r)] + org
                    for k in ("entry", "t0", "t1", "last"):
                        r[k] = r[k] - o
                    r["groups"] = [g - o for g in r.get("groups", [])]
        for (arm, rep, chip), rows in runs.items():
            for m, v in metrics(rows).items():
                dev.setdefault((arm, m), []).append(v)
                dev.setdefault((arm, m, rep), []).append(v)
    slot = -1
    logs = []
    print("mread (cycles)" if a.cells else "mread: per arm the medians (cycles) orrery / device: " + " ".join(METRICS))
    for arm in arms:
        km = {}
        for rep in range(a.reps):
            slot += 1
            exact = arm.startswith("x")
            prog = prog2 if exact else prog1
            kname = "dram_mread2_bench" if exact else "dram_mread_bench"
            magic = MAGIC + (1 if exact else 0)
            d = copy.deepcopy(prog.d)
            for k in d["kernels"]:
                if k["name"] != kname:
                    continue
                k["runtime_args"] = {key: (T["core_args2"](arm, *(int(v) for v in key.split(",")), rec, slot) if exact
                                           else T["core_args"](arm, *(int(v) for v in key.split(",")), addr, rec, slot))
                                     for key in k["runtime_args"]}
            p = Program(prog.path, d, prog.bins)
            res = launch.run_program(b, p, timing, keep_payload=True)
            raw = []
            for cr in res.cores:
                x, y = cr.logical
                if (x, y) not in T["MHC"]:
                    continue
                v = struct.unpack("<32I", res.run.l1_read(cr.tile, rec + 128 * slot, 128))
                if v[0] == (magic << 16) | slot:
                    raw.append(((x, y), v))
            org = min(v[2] for _, v in raw)
            recs = [{"role": T["ROLE"][c], "t0": (v[3] - org) & M32, "t1": (v[4] - org) & M32,
                     "groups": [(g - org) & M32 for g in v[16:16 + v[9]]]} for c, v in raw if v[1]]
            mm = metrics(recs)
            for m, val in mm.items():
                km.setdefault(m, []).append(val)
            if a.per:
                print(f"  REP {arm:8s} {rep}: " + " ".join(f"{m} {mm[m]:.0f}/{statistics.median(dev[(arm, m, rep)]) if (arm, m, rep) in dev else float('nan'):.0f}" for m in METRICS if m in mm), flush=True)
        cells = []
        for m in METRICS:
            if m not in km:
                continue
            kv = statistics.median(km[m])
            if (arm, m) in dev:
                dv = statistics.median(dev[(arm, m)])
                logs.append(abs(math.log(kv / dv)))
                cells.append(f"{m} {kv:.0f}/{dv:.0f}({kv / dv:.2f})")
            else:
                cells.append(f"{m} {kv:.0f}")
        if a.cells:
            for m in METRICS:
                if m in km and (arm, m) in dev:
                    print(f"  {arm} {m}  {statistics.median(km[m]):.0f}  {statistics.median(dev[(arm, m)]):.0f}", flush=True)
        else:
            print(f"  {arm:8s} " + "  ".join(cells), flush=True)
    if logs and not a.cells:
        print(f"FITREP mread mean |log(orrery / device)| {sum(logs) / len(logs):.4f} over {len(logs)} rows")


if __name__ == "__main__":
    main()
