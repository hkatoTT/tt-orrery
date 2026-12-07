"""orrery.basefw: the Ethernet base firmware's parts of an Ethernet image and the stub (no orrery run)."""

from __future__ import annotations

import random
import struct
from pathlib import Path

from orrery import basefw

ROOT = Path(__file__).resolve().parents[1]


def _raw(seed: int = 1) -> bytes:
    rnd = random.Random(seed)
    b = bytearray(rnd.randbytes(0x80000))
    struct.pack_into("<I", b, basefw.STACK_SAVE, basefw.LOCAL + 0x1EC0)
    return bytes(b)


def test_strip_regions():
    raw = _raw()
    s = basefw.strip(raw)
    assert len(s) == len(raw)
    words = [a for a in range(basefw.SYSENG, basefw.SYSENG_END, 4) if struct.unpack_from("<I", s, a)[0]]
    assert words == [0x70000, 0x7CC04] + [basefw.API_TABLE + 4 * i for i in range(basefw.API_ENTRIES)]
    assert struct.unpack_from("<I", s, basefw.STUB)[0] == basefw.RET
    assert struct.unpack_from("<5I", s, basefw.API_TABLE) == (basefw.STUB,) * 5
    assert struct.unpack_from("<I", s, basefw.PORT_STATUS)[0] == basefw.PORT_UP
    assert not any(s[0x40000:0x40700]) and not any(s[0x40000 + 0x1EC0:0x42000])
    assert s[0x40700:0x40000 + 0x1EC0] == raw[0x40700:0x40000 + 0x1EC0]  # (tt-metal's own local data stays)
    assert s[:0x40000] == raw[:0x40000] and s[0x42000:0x70000] == raw[0x42000:0x70000]


def test_strip_idempotent():
    s = basefw.strip(_raw(2))
    assert basefw.strip(s) == s and not basefw.holds_base_fw(s) and basefw.holds_base_fw(_raw(2))


def test_strip_capture(tmp_path):
    (tmp_path / "dump").mkdir()
    (tmp_path / "dump" / "l1_init_eth_0.bin").write_bytes(_raw(3))
    (tmp_path / "dump" / "l1_init_eth_1.bin").write_bytes(basefw.strip(_raw(4)))
    assert basefw.strip_capture(tmp_path, check=True) == (2, 1)
    assert basefw.main([str(tmp_path), "--check"]) == 1
    assert basefw.strip_capture(tmp_path) == (2, 1)
    assert basefw.main([str(tmp_path), "--check"]) == 0


def test_shipped_captures_hold_no_base_firmware():
    imgs = sorted((ROOT / "examples" / "captures").glob("*/dump/l1_init_eth_*.bin"))
    assert imgs
    assert [p.name for p in imgs if basefw.holds_base_fw(p.read_bytes())] == []
