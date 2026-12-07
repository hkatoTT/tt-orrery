"""An orrery run as a Chrome / Perfetto trace (JSON, open in ui.perfetto.dev): a process per core, a track per RISC (its
profiler zones and its waits, each with what woke it), per Tensix unit (busy intervals, consecutive instructions of one
opcode merged), and per NoC (the transactions it issued). Needs run_program(..., trace=True)."""

from __future__ import annotations

import json

from . import zones
from .tensix_names import opcode_name

RISC_NAMES = ("BRISC", "TRISC0", "TRISC1", "TRISC2", "NCRISC")  # orrery's hart numbering
UNITS = ("SYNC", "MATH", "SFPU", "UNPACK0", "UNPACK1", "PACK", "THCON", "CFG", "XMOV")
EFFECTS = ("NoC data", "NoC counter", "Src valid", "command buffer free")
NOC_KINDS = ("read", "write", "multicast", "inline write", "atomic")
PROF_RISC = {"BRISC": 0, "NCRISC": 4, "TRISC_0": 1, "TRISC_1": 2, "TRISC_2": 3}


def waker(b: int, tile_name) -> str:
    kind, v = b >> 28, b & 0x0FFFFFFF
    if kind == 1:
        return f"{tile_name(v // 5)} {RISC_NAMES[v % 5]}"
    if kind == 2:
        return f"{tile_name(v // 3)} Tensix thread {v % 3}"
    if kind == 3:
        return f"{EFFECTS[(v >> 16) & 0xFF]} of {tile_name(v & 0xFFFF)}"
    if kind == 4:
        return f"{tile_name(v // 4)} recheck"
    if kind == 5:
        return "host"
    return "?"


def chrome_trace(res, bundle, prog, path: str, *, mhz: float = 1350.0, roles: dict | None = None) -> int:
    """Writes the trace of `res` (launch.Result of a traced run); returns the events written."""
    us = lambda c: (c - res.t_go) / mhz  # noqa: E731
    by_tile = {cr.tile: cr for cr in res.cores}

    def tile_name(t):
        cr = by_tile.get(t)
        return f"core {cr.logical[0]},{cr.logical[1]}" if cr else f"tile {t}"

    ev = []
    for cr in res.cores:
        role = (roles or {}).get(tuple(cr.logical), "")
        ev.append({"ph": "M", "name": "process_name", "pid": cr.tile,
                   "args": {"name": f"core {cr.logical[0]},{cr.logical[1]} {role}".strip()}})
        ev.append({"ph": "M", "name": "process_sort_index", "pid": cr.tile, "args": {"sort_index": cr.tile}})
        for i, n in enumerate(RISC_NAMES):
            ev.append({"ph": "M", "name": "thread_name", "pid": cr.tile, "tid": i, "args": {"name": n}})
        for i, n in enumerate(UNITS):
            ev.append({"ph": "M", "name": "thread_name", "pid": cr.tile, "tid": 10 + i, "args": {"name": f"Tensix {n}"}})
        for i in range(2):
            ev.append({"ph": "M", "name": "thread_name", "pid": cr.tile, "tid": 20 + i, "args": {"name": f"NoC {i}"}})
    # the profiler zones (the same markers the device writes)
    names = zones.device_zone_ids(bundle.profile_rows()) or zones.elf_zone_ids(bundle.root)
    paddr = prog.hal("PROFILER")[0]
    for cr in res.cores:
        for rv, risc in enumerate(zones.RISCS):
            addr = paddr + 4 * zones.CONTROL_WORDS + rv * 4 * zones.VECTOR_WORDS
            open_ = {}
            for sid, typ, ts in sorted(zones.sim_markers(res.run.l1_read(cr.tile, addr, 4 * zones.VECTOR_WORDS)),
                                       key=lambda m: m[2]):
                name = names.get(sid, f"id{sid}")
                if typ == 0:
                    open_[name] = ts
                elif typ == 1 and name in open_:
                    t0 = open_.pop(name)
                    ev.append({"ph": "X", "name": name, "cat": "zone", "pid": cr.tile, "tid": PROF_RISC[risc],
                               "ts": us(t0), "dur": max((ts - t0) / mhz, 0.001)})
    for t0, t1, tile, kind, track, n, a, b in res.run.trace_events():
        e = {"ph": "X", "pid": tile, "ts": us(t0), "dur": max((t1 - t0) / mhz, 0.001)}
        if kind == 1:
            e.update(name="wait", cat="wait", tid=track, args={"site": hex(a), "woken by": waker(b, tile_name)})
        elif kind == 2:
            e.update(name=opcode_name(a) + (f" +{n - 1}" if n > 1 else ""), cat="tensix", tid=10 + track,
                     args={"first": opcode_name(a), "thread": b, "instructions back to back": n})
        elif kind == 3:
            far = b & 0xFFFFFF
            e.update(name=f"{NOC_KINDS[b >> 24]} {a} B", cat="noc", tid=20 + track,
                     args={"far": f"{far & 63},{(far >> 6) & 63}", "bytes": a})
        ev.append(e)
    if path.endswith(".gz"):
        import gzip  # noqa: PLC0415

        with gzip.open(path, "wt") as f:
            json.dump({"traceEvents": ev, "displayTimeUnit": "ns"}, f)
    else:
        with open(path, "w") as f:
            json.dump({"traceEvents": ev, "displayTimeUnit": "ns"}, f)
    return len(ev)
