"""Transparent huge pages for orrery's memory on Linux (values do not change: only the OS's page size).

orrery's 32-chip runs touch a few GB of memory, chip by chip, in no order a TLB of 4 KiB pages covers, and a Linux kernel
in transparent_hugepage madvise mode gives huge pages only to memory that asks: without asking orrery gets none. glibc's malloc asks when the
process starts with GLIBC_TUNABLES=glibc.malloc.hugetlb=1 (read at start), so a script that runs orrery calls
reexec_for_thp() first: it starts itself again once with the tunable added. On Linux, 32 chips x 30 enqueues, 1
thread, two runs each in turn on a quiet host: 252.3 -> 241.6 ns an event (-4.2 %, user CPU -3.2 %), 1.5 GB in huge pages,
the RSS 1.89 -> 1.91 GB; the page pool's slabs in 2 MiB pages besides took -0.4 % more at +24 % RSS and are not done.
ORRERY_THP=0: off. Nothing happens on macOS (no transparent huge pages).
"""

from __future__ import annotations

import os
import sys

_TUNABLE = "glibc.malloc.hugetlb=1"


def thp_available() -> bool:
    """The kernel gives transparent huge pages to memory asked for them (mode madvise or always)."""
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            mode = f.read()
    except OSError:
        return False
    return "[madvise]" in mode or "[always]" in mode


def reexec_for_thp() -> None:
    """On Linux with transparent huge pages, unless ORRERY_THP is 0 or the tunable is already set: starts this process
    again (same interpreter, options and arguments; nice and ulimits carry over) with glibc's malloc in huge pages.
    Call it at the top of a script, before anything is printed or written."""
    if not sys.platform.startswith("linux") or os.environ.get("ORRERY_THP", "1") == "0":
        return
    tun = os.environ.get("GLIBC_TUNABLES", "")
    if "glibc.malloc.hugetlb" in tun or not thp_available():
        return
    argv = list(getattr(sys, "orig_argv", [])) or [sys.executable] + sys.argv
    if not argv or (len(argv) > 1 and argv[1] == "-c"):
        return  # (python -c: the code is not in sys.argv on older Pythons; leave it as it is)
    env = dict(os.environ)
    env["GLIBC_TUNABLES"] = f"{tun}:{_TUNABLE}" if tun else _TUNABLE
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable] + argv[1:], env)
