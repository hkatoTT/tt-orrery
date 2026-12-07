"""The init-time scratch part of L1 (what the host writes at device init above MEM_MAP_END: the firmware's local
memory init images, the bank -> NoC tables, the worker logical -> virtual map), rebuilt for a bundle that lacks
the init image (l1_init_<device>.bin). Provisional: the capture's own image replaces it when present.

Blackhole layout, read off the firmware (brisc main: do_crt1 and the table copies):
  0xA180 BRISC / 0xC180 NCRISC / 0xE180, 0xF180, 0x10180 TRISC0-2   local memory .data images
  0x13180 DRAM bank xy (2 NoCs x banks, u16) | L1 bank xy (2 x banks, u16) | DRAM offsets (i32) | L1 offsets (i32)
  0x13980 logical col -> virtual col (u8, 20) | 0x13994 logical row -> virtual row (u8, 12)
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

from . import elf

INIT_IMAGE = {"brisc": 0xA180, "ncrisc": 0xC180, "trisc0": 0xE180, "trisc1": 0xF180, "trisc2": 0x10180}
BANK_TABLES, LOG2VIRT = 0x13180, 0x13980
LOCAL_BASE = 0xFFB00000


def _yaml_dram(path: Path):
    t = path.read_text()
    chans = [[tuple(map(int, c.split("-"))) for c in re.findall(r"\d+-\d+", row)]
             for row in re.findall(r"\[([^\[\]]*\d+-\d+[^\[\]]*)\]", t.split("dram:")[1].split("dram_views")[0])]
    views = [list(map(int, m.group(1).split(","))) for m in re.finditer(r"worker_endpoint:\s*\[([^\]]*)\]", t)]
    return chans, views


def rebuild(bundle_root: Path, static: bytes, unreserved: int, tensix_cols: int, gddr_rows, dram_cols, harvest_cols,
            tensix_columns, tensix_rows, n_l1_banks: int, l1_bank_cores: list[tuple[int, int]]) -> bytes:
    img = bytearray(static) + bytearray(unreserved - len(static))
    fw = bundle_root / "elf" / "firmware"
    for core, addr in INIT_IMAGE.items():
        for s in elf.segments(fw / core / f"{core}.elf"):
            if s.type == 1 and s.vaddr >= LOCAL_BASE and s.filesz:
                img[addr + s.vaddr - LOCAL_BASE: addr + s.vaddr - LOCAL_BASE + s.filesz] = s.data
    chans, views = _yaml_dram(next((bundle_root / "soc").glob("blackhole*.yaml")))

    def virt_dram(px, py):
        return (17 if px == dram_cols[0] else 18), 12 + list(gddr_rows).index(py)

    def xy(x, y):
        return (y << 6) | x

    dram = []
    for noc in range(2):
        for ch in range(len(chans)):
            vx, vy = virt_dram(*chans[ch][views[ch][noc]])
            dram.append(xy(vx, vy))
    unharvested = [c for i, c in enumerate(tensix_columns) if not (harvest_cols >> i) & 1]
    vcol = {lx: (list(range(1, 8)) + list(range(10, 17)))[lx] for lx in range(len(unharvested))}
    l1 = [xy(vcol[lx], tensix_rows[ly]) for _ in range(2) for (lx, ly) in l1_bank_cores]
    blob = struct.pack(f"<{len(dram)}H", *dram) + struct.pack(f"<{len(l1)}H", *l1)
    blob += struct.pack(f"<{len(chans)}i", *([0] * len(chans))) + struct.pack(f"<{n_l1_banks}i", *([0] * n_l1_banks))
    img[BANK_TABLES:BANK_TABLES + len(blob)] = blob
    cols = bytes(vcol[lx] for lx in range(len(unharvested))).ljust(20, b"\0")
    rows = bytes(tensix_rows).ljust(12, b"\0")
    img[LOG2VIRT:LOG2VIRT + 20] = cols
    img[LOG2VIRT + 20:LOG2VIRT + 32] = rows
    return bytes(img)
