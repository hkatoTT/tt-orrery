"""The memory a multi-chip run holds, as one line: the chips' pages (L1 / DRAM slots,
distinct pages, all-zero ones, by non-zero 64-byte lines), the page pool (made, free), the engine's structures
(Sim::mem_stats), Python's traced memory when tracing, and the process's footprint (macOS) or RSS (Linux). For
memory studies (orrery_step.py --mem-census); it reads only, the values are the same."""
from __future__ import annotations

import ctypes as C
import os
import re
import subprocess
import sys
import tracemalloc

from .system import _sigs

_set = [False]


def _lib():
    L = _sigs()
    if not _set[0]:
        L.orrery_mem_census.argtypes = [C.POINTER(C.c_void_p), C.c_uint32, C.POINTER(C.c_uint64), C.c_uint32]
        L.orrery_mem_stats.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
        L.orrery_page_pool.argtypes = [C.POINTER(C.c_uint64)]
        try:  # (newer libraries: the pool's bytes given back, the slots' pages)
            L.orrery_page_pool3.argtypes = [C.POINTER(C.c_uint64)]
            L.orrery_mem_page_ids.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64),
                                            C.POINTER(C.c_uint8), C.c_uint64]
            L.orrery_mem_page_ids.restype = C.c_int64
        except AttributeError:
            pass
        _set[0] = True
    return L


def process_mb() -> str:
    """The footprint (macOS, `footprint`) or the RSS (Linux), MiB."""
    if sys.platform == "darwin":
        o = subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout
        m = re.search(r"Footprint: ([\d.]+) ([KMG]B)", o)
        return f"footprint {float(m.group(1)) * {'KB': 1 / 1024, 'MB': 1, 'GB': 1024}[m.group(2)]:.0f} MB" if m else ""
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith("VmRSS:"):
                return f"RSS {int(ln.split()[1]) / 1024:.0f} MB"
    except OSError:
        pass
    return ""


def line(runs) -> str:
    L = _lib()
    hs = (C.c_void_p * len(runs))(*[r.h for r in runs])
    out = (C.c_uint64 * 10)()
    L.orrery_mem_census(hs, len(runs), out, 10)
    st = [0] * 10
    for r in runs:
        o = (C.c_uint64 * 10)()
        L.orrery_mem_stats(r.h, o)
        st = [x + y for x, y in zip(st, o)]
    pp = (C.c_uint64 * 3)()
    try:
        L.orrery_page_pool3(pp)
    except AttributeError:
        L.orrery_page_pool(pp)
    mb, pg = 2 ** 20, 4096 / 2 ** 20
    tr = f", Python traced {tracemalloc.get_traced_memory()[0] / mb:.0f} MB" if tracemalloc.is_tracing() else ""
    return (f"{process_mb()}, page pool {pp[0] * 4160 / mb:.0f} MB ({pp[1] * 4160 / mb:.0f} MB free, "
            f"{pp[2] / mb:.0f} MB given back){tr}, pages "
            f"{out[2] * pg:.0f} MB (L1 {out[4] * pg:.0f}, DRAM {out[5] * pg:.0f}; slots L1 {out[0]} DRAM {out[1]}, "
            f"all-zero {out[3]}, by non-zero lines 1-4 / 5-16 / 17-48 / 49-64: {out[6]} / {out[7]} / {out[8]} / "
            f"{out[9]}), engine {sum(st) / mb:.0f} MB ({' '.join(f'{x / mb:.0f}' for x in st)})")


def page_ids(r):
    """One chip's slots: (memory << 48 | page index, the page's id, its non-zero 64-byte lines) as numpy arrays."""
    import numpy as np  # noqa: PLC0415
    L = _lib()
    n = L.orrery_mem_page_ids(r.h, None, None, None, 0)
    slots, ids, lines = np.zeros(n, np.uint64), np.zeros(n, np.uint64), np.zeros(n, np.uint8)
    L.orrery_mem_page_ids(r.h, slots.ctypes.data_as(C.POINTER(C.c_uint64)), ids.ctypes.data_as(C.POINTER(C.c_uint64)),
                        lines.ctypes.data_as(C.POINTER(C.c_uint8)), n)
    return slots, ids, lines


def where(runs, top: int = 16) -> str:
    """Where the distinct pages are: by L1 page index (all tiles of all chips) the slots, the distinct pages and their
    mean non-zero lines, the biggest `top`; DRAM's slots and distinct pages; the distinct pages by how many slots
    share each."""
    import numpy as np  # noqa: PLC0415
    S, I, N = zip(*(page_ids(r) for r in runs))
    S, I, N = np.concatenate(S), np.concatenate(I), np.concatenate(N)
    mem = S >> np.uint64(48)
    idx = (S & np.uint64((1 << 48) - 1)).astype(np.int64)
    l1 = mem < 0x8000
    out = []
    uid, first, cnt = np.unique(I, return_index=True, return_counts=True)
    owner_l1 = l1[first]
    out.append(f"distinct {len(uid)} (L1-first {int(owner_l1.sum())}, DRAM-first {int((~owner_l1).sum())}); "
               f"by slots sharing it 1 / 2-4 / 5-32 / 33+: {int((cnt == 1).sum())} / {int(((cnt >= 2) & (cnt <= 4)).sum())}"
               f" / {int(((cnt >= 5) & (cnt <= 32)).sum())} / {int((cnt >= 33).sum())}")
    # L1: per page index, the distinct pages whose first slot is at that index
    fi = idx[first][owner_l1]
    fl = N[first][owner_l1]
    if len(fi):
        k = np.bincount(fi)
        sl = np.bincount(idx[l1], minlength=len(k))
        ln = np.bincount(fi, weights=fl, minlength=len(k))
        order = np.argsort(-k)[:top]
        out.append("L1 by page index (addr KiB: distinct / slots / mean lines): " + ", ".join(
            f"{i * 4}: {k[i]} / {sl[i]} / {ln[i] / max(k[i], 1):.0f}" for i in order if k[i]))
    fd = (~owner_l1)
    out.append(f"DRAM: slots {int((~l1).sum())}, distinct {int(fd.sum())} (mean lines {N[first][fd].mean() if fd.any() else 0:.0f})")
    return "; ".join(out)
