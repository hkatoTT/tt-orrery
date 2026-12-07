"""A minimal ELF32 little-endian reader: program headers (to place firmware and its local memory init images) and
the symbol table."""

from __future__ import annotations

import struct
from dataclasses import dataclass


@dataclass
class Segment:
    type: int
    offset: int
    vaddr: int
    paddr: int
    filesz: int
    memsz: int
    flags: int
    data: bytes


def segments(path) -> list[Segment]:
    b = open(path, "rb").read()
    assert b[:4] == b"\x7fELF" and b[4] == 1 and b[5] == 1, "ELF32 little-endian expected"
    e_phoff, = struct.unpack_from("<I", b, 28)
    e_phentsize, e_phnum = struct.unpack_from("<HH", b, 42)
    out = []
    for i in range(e_phnum):
        t, off, va, pa, fs, ms, fl, al = struct.unpack_from("<8I", b, e_phoff + i * e_phentsize)
        out.append(Segment(t, off, va, pa, fs, ms, fl, b[off:off + fs]))
    return out


def symbols(path) -> dict[str, int]:
    b = open(path, "rb").read()
    e_shoff, = struct.unpack_from("<I", b, 32)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", b, 46)
    secs = [struct.unpack_from("<10I", b, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    out = {}
    for s in secs:
        if s[1] != 2:  # SHT_SYMTAB
            continue
        strtab = secs[s[6]]
        for j in range(s[5] // 16):
            name, value, size, info, other, shndx = struct.unpack_from("<IIIBBH", b, s[4] + 16 * j)
            nb = b[strtab[4] + name:b.index(b"\0", strtab[4] + name)]
            if nb:
                out[nb.decode()] = value
    return out
