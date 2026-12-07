"""The experts op's routing per mesh column, from a step capture's snapshots: each chip's own tile of the column's
routing landing (w_all, route_build's runtime arg 0, interleaved over the DRAM banks: tile r at bank r % banks), its
token rows' picks (route_build.cpp: columns 0-15 the local expert ids, the weights 256 words on; a weight <= 0 ends
the row). Per column: the tokens each of its local experts got.

    python orrery/moe_routing.py <case> [n]
"""
from __future__ import annotations

import collections
import json
import struct
import sys
from pathlib import Path

from orrery.capture import Capture, read_snapshot

N_BANKS = 8


def routing_addr(cap, n, rg):
    p = cap.program(rg["pid"])
    ks = {k["id"]: k["name"] for k in p.d["kernels"]}
    line = cap.rta_lines(n).get(rg["pid"])
    if not line:
        return None
    r = json.loads(line[1])
    for kid, kv in r["kernels"].items():
        if ks.get(int(kid), ks.get(int(kid) & 0xFFFF)) == "route_build":
            return next(iter(kv["rt"].values()))[0]
    return None


def tile_counts(tile: bytes, local: int = 72) -> collections.Counter:
    w = struct.unpack("<1024I", tile)
    cnt = collections.Counter()
    for r in range(32):
        row = (r // 16) * 2 * 256 + (r % 16) * 16
        for c in range(16):
            if struct.unpack("<i", struct.pack("<I", w[row + 256 + c]))[0] <= 0:
                break
            cnt[w[row + c]] += 1
    return cnt


def tile_rows(cap, rg) -> int:
    """route_build's compile-time arg 1: the column's tile rows of tokens (each builder b reads id tile b)"""
    p = cap.program(rg["pid"])
    k = next((k for k in p.d["kernels"] if k["name"] == "route_build"), None)
    return int(k["compile_time_args"][1]) if k else 0


def summary(cap: Capture, n: int, over: dict | None = None) -> dict:
    """{column: {"counts": sorted token counts of its experts with any, "active", "max", "picks"}}. Each chip holds
    its own mesh row's tiles of the column's routing (the rest come over the fabric, H1): with R tile rows in a column
    of 8 chips, the chip of mesh row r tiles r R / 8 .. (r + 1) R / 8 - 1 (a 32-user decode step: one, tile r; 128 users
    with K = 3: two). over: {device id: [(bank, address, bytes)]}, DRAM records read in place of the snapshot's where they
    hold a tile (orrery.fill.l1_from_dram of a orrery_step --fill-l1-from file: another step's routing, e.g. a
    traced replay's, tools/orrery_route_fill.py); None: the snapshot's only."""
    e = next(x for x in cap.seq if x["n"] == n)
    recs = read_snapshot(cap.root / "dump" / f"snap_{n}.bin")
    coord = {c.id: c.coord for c in cap.spec.chips}
    per_col = collections.defaultdict(collections.Counter)
    rows_col = collections.Counter(coord[d][1] for d in {d for rg in e["ranges"] for d in rg["devices"]})
    for rg in e["ranges"]:
        addr = routing_addr(cap, n, rg)
        if addr is None:
            continue
        for dev in rg["devices"]:
            row, col = coord[dev][0], coord[dev][1]
            tpc = max(1, tile_rows(cap, rg) // max(1, rows_col[col]))
            for t in range(row * tpc, (row + 1) * tpc):
                ov = [(a, d) for b, a, d in (over or {}).get(dev, ()) if b == t % N_BANKS and a <= addr < a + len(d)
                      and addr - a + (t // N_BANKS + 1) * 4096 <= len(d)]
                if ov:  # (the given step's tile: the last record holding it)
                    a, d = ov[-1]
                    off = addr - a + (t // N_BANKS) * 4096
                    per_col[col] += tile_counts(d[off:off + 4096])
                    continue
                for k, dv, x, y, a, d in recs:
                    if k == "D" and dv == dev and a <= addr < a + len(d) and x == t % N_BANKS:
                        off = addr - a + (t // N_BANKS) * 4096
                        per_col[col] += tile_counts(d[off:off + 4096])
    out = {}
    shared = shared_slot(cap, e)
    for col, cnt in sorted(per_col.items()):
        cs = sorted(cnt.values(), reverse=True)
        out[col] = {"counts": cs, "active": len(cs), "max": cs[0] if cs else 0, "picks": sum(cs),
                    "routed": sum(1 for k, v in cnt.items() if v and k != shared)}
    return out


def shared_slot(cap, e) -> int | None:
    """The in-op shared expert's local id (route_build's compile-time arg 0, the local experts: 73 = the column's 72
    routed and the shared one in slot 72, moe.py SHARED_IN_OP_MAX), None without it (72)."""
    for rg in e["ranges"]:
        p = cap.program(rg["pid"])
        k = next((k for k in p.d["kernels"] if k["name"] == "route_build"), None)
        if k:
            local = int(k["compile_time_args"][0])
            return local - 1 if local % 2 else None
    return None


# BFP8 tile bytes: the load's unit (an active expert of the BFP8 weights; the forms' slopes were fitted on them)
BFP8_TILE = 1088
BFP4_TILE = 576


def weight_reads(cap, n: int, summary_: dict, prog_f: float | None = None) -> dict:
    """{column: the column's expert weight reads in BFP8 experts' worth}: each expert with tokens read once in the
    weights' format (the gate | up stream CB's page, CB 1 of the gate | up cores: 1088 BFP8, 576 BFP4 / the
    progressive form's base), and with the progressive form (GLM53_MOE_PROG_F, F = prog_f) its correction (BFP4 tiles)
    for m of them, route_build.cpp's budget: m = floor((F 1088 busiest - 576 chosen) / 576), at most chosen, busiest
    the most routed experts of the mesh's columns (their global picks; the shared expert not among them) and at least
    the column's chosen; F >= 10: F - 10 and the shared expert's correction too; F = 9: the shared expert's only.
    The plain BFP8 weights give the active experts unchanged (1088 / 1088)."""
    e = next(x for x in cap.seq if x["n"] == n)
    tile = BFP8_TILE
    for rg in e["ranges"]:
        p = cap.program(rg["pid"])
        pages = [b["page_size"] for cbs in p.d["circular_buffers"].values() for b in cbs if b["index"] == 1]
        if pages:
            tile = min(pages)
        break
    out = {}
    busiest = max((v.get("routed", v["active"]) for v in summary_.values()), default=0)
    shared = shared_slot(cap, e)
    for col, v in summary_.items():
        chosen = v["active"]
        m = 0
        if prog_f is not None:
            f = prog_f - 10 if prog_f >= 10 else prog_f
            if prog_f != 9:
                b = max(busiest, chosen)
                num, den = int(round(f * 1000)) * BFP8_TILE * b, BFP4_TILE * 1000 * chosen
                m = min(chosen, 0 if num <= den else (num - den) // (BFP4_TILE * 1000))
            if (prog_f == 9 or prog_f >= 10) and shared is not None and chosen > v.get("routed", chosen):
                m += 1  # (the shared expert's correction past the budget; a double count when m took it: rare)
        out[col] = (chosen * tile + m * BFP4_TILE) / BFP8_TILE
    return out


def capture_env(cap) -> tuple[dict | None, str]:
    """The capture's recorded environment (the program dump's dump/env.json) and where it was found: the capture's own
    dump/, else its programs' capture (assembled.json "programs_from": an assembled step's programs come from a mock
    capture, whose env.json the assembly does not copy; a relative path from the directory above the capture's parent,
    as an assembled cap/X names its mock capture cap/Y, or beside the capture). (None, "") when there is none."""
    root = Path(cap.root)
    cands = [root / "dump" / "env.json", root / "env.json"]
    asm = root / "assembled.json"
    if asm.exists():
        pf = json.loads(asm.read_text()).get("programs_from")
        if pf and pf != "None":
            pfp = Path(pf)
            for d in ([pfp] if pfp.is_absolute() else [root.parent.parent / pfp, root.parent / pfp.name]):
                cands.append(d / "dump" / "env.json")
    for c in cands:
        if c.exists():
            return json.loads(c.read_text()), str(c)
    return None, ""


def prog_f_source(cap) -> tuple[float | None, str]:
    """(F, where it came from): `prog_f`'s run log first, else the capture's recorded environment (capture_env:
    GLM53_MOE_PROG_F, when the record holds GLM53_* variables, e.g. with TT_METAL_PROGRAM_DUMP_ENV=GLM53_), else
    (None, ""). The run log alone is not enough: a mock capture does not keep it and a build from the JIT cache does not
    write it, so a progressive form (e.g. F 0.5) would be read as the plain form, its less busy columns' corrections
    uncounted."""
    f = prog_f(cap)
    if f is not None:
        return f, "the run log"
    from orrery import dump_names  # noqa: PLC0415
    env, where = capture_env(cap)
    if env is not None and dump_names.recorded(env, "GLM53_"):
        v = str(env.get("GLM53_MOE_PROG_F", "")).strip()
        if v not in ("", "None"):
            return float(v), f"the capture's env.json ({where})"
        return None, f"the capture's env.json ({where}: no GLM53_MOE_PROG_F, the plain form)"
    return None, ""


def prog_f(cap) -> float | None:
    """The progressive form's F from the capture's run log (TT_METAL_LOG_KERNELS_COMPILE_COMMANDS: route_build's
    -DMOE_PROG_F_MILLI of the build its programs name), None when the log has no such build (the plain form, or a
    build taken from the JIT cache: `prog_f_source` then reads the capture's env.json, else give F by hand)."""
    import gzip  # noqa: PLC0415
    import re  # noqa: PLC0415
    names = set()
    for e in cap.seq:
        for rg in e["ranges"]:
            prog = cap.program(rg["pid"])
            if prog.kernel_names and "route_build" not in prog.kernel_names:
                continue  # (its kernel names from the bundle: no json parsed for them; ~1.4 s on a 32-chip decode step)
            for k in prog.d["kernels"]:
                if k["name"] == "route_build":
                    names.add(k.get("full_name", ""))
        if names:
            break
    if not names:
        return None
    for fn in ("run.log.gz", "run.log"):
        path = cap.root / fn
        if not path.exists():
            continue
        op = gzip.open if fn.endswith(".gz") else open
        with op(path, "rt", errors="replace") as f:
            for line in f:
                if "MOE_PROG_F_MILLI" not in line:
                    continue
                m_ = re.search(r'FULL_KERNEL_NAME="([^"]+)"', line)
                if m_ and m_.group(1) in names:
                    v = re.search(r"-DMOE_PROG_F_MILLI=(\d+)", line)
                    if v:
                        return int(v.group(1)) / 1000
    return None


if __name__ == "__main__":
    cap = Capture.load(Path(sys.argv[1]))
    ns = [int(sys.argv[2])] if len(sys.argv) > 2 else [
        e["n"] for e in cap.seq if any("gu_compute" in k for rg in e["ranges"] for k in cap.program(rg["pid"]).kernel_names)]
    for n in ns:
        s = summary(cap, n)
        print(n, " ".join(f"c{c}: {v['active']} experts, max {v['max']}, picks {v['picks']}" for c, v in s.items()))
