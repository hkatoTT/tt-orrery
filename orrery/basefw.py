"""The Ethernet base firmware's parts of an active Ethernet core's L1 image, and the stub that replaces them.

A capture reads an active Ethernet core's L1 after tt-metal's Ethernet firmware has started, so a raw image also holds
the Blackhole Ethernet base firmware, which the board's management controller loads before tt-metal runs and which is
distributed in binary form under its own license. orrery neither ships nor needs it: `strip` replaces its parts by a
stub (docs/capture.md, section 7). Addresses from tt-metal's public headers
(tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h, eth_fw_api.h):

    0x70000 .. 0x80000  MEM_SYSENG_RESERVED_BASE, 64 KB: the base firmware's code and data, its boot results,
                        mailboxes and function table -> zeros, then the stub:
      0x70000           one `ret` (jalr x0, 0(ra))
      0x7CF00           MEM_SYSENG_ETH_API_TABLE: eth_api_table_t's 5 function pointers -> 0x70000
      0x7CC04           eth_status_t.port_status (MEM_SYSENG_ETH_STATUS + 4) -> PORT_UP (1)
    0x40000 .. 0x42000  the copy of ERISC0's 8 KB local memory that tt-metal's active Ethernet firmware saves
                        (MEM_ERISC_L1_TEMP_STORAGE): its first 0x700 bytes (MEM_ERISC_BASE_FW_LOCAL_SIZE, the base
                        firmware's local data) and its stack above ncrisc_halt.stack_save (MEM_AERISC_MAILBOX_BASE + 4:
                        the base firmware's stack, with the frame tt-metal's enter_reset saved) -> zeros

tt-metal's firmware calls the base firmware only through the function table (from its context switch: the message
service, the link status check, the dynamic NoC init), so each call returns at once.

    python3 -m orrery.basefw CAPTURE [CAPTURE ..] [--check]   rewrite the captures' dump/l1_init_eth_*.bin in place
                                                              (--check: only report; exit 1 if any holds it)
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

SYSENG, SYSENG_END = 0x70000, 0x80000
STUB, RET = 0x70000, 0x00008067
API_TABLE, API_ENTRIES = 0x7CF00, 5
PORT_STATUS, PORT_UP = 0x7CC04, 1
LMEM_SAVE, LMEM_SIZE, BASE_FW_LOCAL = 0x40000, 0x2000, 0x700
STACK_SAVE = 0x104
LOCAL = 0xFFB00000


def strip(img: bytes) -> bytes:
    """The image with the base firmware's parts replaced by the stub (an image without them comes back the same)."""
    if len(img) < SYSENG_END:
        return img
    b = bytearray(img)
    b[SYSENG:SYSENG_END] = bytes(SYSENG_END - SYSENG)
    struct.pack_into("<I", b, STUB, RET)
    struct.pack_into(f"<{API_ENTRIES}I", b, API_TABLE, *([STUB] * API_ENTRIES))
    struct.pack_into("<I", b, PORT_STATUS, PORT_UP)
    b[LMEM_SAVE:LMEM_SAVE + BASE_FW_LOCAL] = bytes(BASE_FW_LOCAL)
    ss = struct.unpack_from("<I", b, STACK_SAVE)[0]
    if LOCAL <= ss < LOCAL + LMEM_SIZE:
        o = LMEM_SAVE + ss - LOCAL
        b[o:LMEM_SAVE + LMEM_SIZE] = bytes(LMEM_SAVE + LMEM_SIZE - o)
    return bytes(b)


def holds_base_fw(img: bytes) -> bool:
    """Whether the image still holds anything of the base firmware (anything but the stub in its parts)."""
    return strip(img) != img


def strip_capture(root: str | Path, check: bool = False) -> tuple[int, int]:
    """Rewrite a capture's Ethernet images with the stub (check: leave them); (images, images that held it)."""
    imgs = sorted((Path(root) / "dump").glob("l1_init_eth_*.bin"))
    held = 0
    for p in imgs:
        img = p.read_bytes()
        s = strip(img)
        if s != img:
            held += 1
            if not check:
                p.write_bytes(s)
    return len(imgs), held


def main(argv: list[str]) -> int:
    check = "--check" in argv
    roots = [a for a in argv if a != "--check"]
    if not roots:
        print("usage: python3 -m orrery.basefw CAPTURE [CAPTURE ..] [--check]")
        return 2
    bad = 0
    for r in roots:
        n, held = strip_capture(r, check)
        what = "still hold the base firmware" if check else "had the base firmware, now replaced by the stub"
        print(f"{r}: {n} Ethernet images, {held} {what}")
        bad += held if check else 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
