"""mHC's start replayed as DRAM reads only: every core of
mHC's decode write-read op that reads DRAM in its first 1.6 us reads the same banks in the same order, the same sizes,
after the same start delay (cycles; from orrery's mock run of the op, chip 0), from one DRAM tensor (pages chosen so
that page % 8 is the bank). Inside the op the mix core's two 4 KB reads of bank 0 land 1.0 us after their issue
on the device, 2.75 us in orrery, while the device lands the slice cores' reads 0.6-0.9 us later than orrery. This bench
asks whether the reads alone (no writes, no L1 reads) give the same, and which other readers the mix read waits for.

Roles (logical): CP = the mix core (0, 0) (2 reads of 4 pages to bank 0 by default); S = 32 slices (x 1-8, rows 0-3,
16 reads of 2 pages, 4 transaction ids of 4); X = the 3 other mix cores (0, 1-3) (21 reads of 4 pages, the same pages
for the three); F = 4 finishers (9, 0-3) (8 reads of 4 pages, the same for the four); W = 80 write cores (1 read of 2
pages each). Every arm runs the same program (every role's cores; an arm's idle cores read nothing): arms
    full, sc (S + CP), scx (S + CP + X), scw (S + CP + W), nos (CP + X + F + W), cp (CP alone), full_b4 (CP's reads to
    bank 4), full_t0 (CP starts with the slices: delay 300)
x* arms: xfull, xsc, xnos, xcp = those arms with every read at the op's own DRAM (bank, address) and size
(kernels/dram_mread2_bench.cpp). Each core times itself on the wall clock (kernels/dram_mread_bench.cpp) and writes a 32-word record into an L1 shard.

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_mread_bench.py -s
"""

from __future__ import annotations

import gzip
import json
import os
import statistics
import traceback

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE, MESH_SHAPE  # noqa: E402

K, N = 16384, 7168  # the DRAM source (bfloat8_b tiles, 1,088-B pages)
PAGE = 1088
NREC = 40
NARGS = 7 + 24  # (every core the same runtime-arg count: generic_op's cache)
M32 = 0xFFFFFFFF
MAGIC = 0xD3A2
CB = 0
RING = 32 * PAGE
KERNEL = "tests/orrery_calib/kernels/dram_mread_bench.cpp"
MHC = {(0, 0): (518, 4, '00'), (1, 0): (639, 2, '0120345167021233'), (2, 0): (477, 2, '0120345167021233'), (3, 0): (466, 2, '0120345167021233'), (4, 0): (319, 2, '0120345167021233'), (5, 0): (176, 2, '0120345167021233'), (6, 0): (168, 2, '0120345167021233'), (7, 0): (10, 2, '0120345167021233'), (8, 0): (134, 2, '0120345167021233'), (9, 0): (95, 4, '01234567'), (10, 0): (723, 2, '0'), (11, 0): (860, 2, '4'), (0, 1): (536, 4, '012345670123401234567'), (1, 1): (626, 2, '4564701523465677'), (2, 1): (465, 2, '4564701523465677'), (3, 1): (454, 2, '4564701523465677'), (4, 1): (305, 2, '4564701523465677'), (5, 1): (164, 2, '4564701523465677'), (6, 1): (160, 2, '4564701523465677'), (7, 1): (0, 2, '4564701523465677'), (8, 1): (123, 2, '4564701523465677'), (9, 1): (88, 4, '01234567'), (10, 1): (716, 2, '6'), (11, 1): (707, 2, '2'), (0, 2): (634, 4, '012345670123401234567'), (1, 2): (725, 2, '0120345167021233'), (2, 2): (566, 2, '0120345167021233'), (3, 2): (413, 2, '0120345167021233'), (4, 2): (407, 2, '0120345167021233'), (5, 2): (270, 2, '0120345167021233'), (6, 2): (258, 2, '0120345167021233'), (7, 2): (99, 2, '0120345167021233'), (8, 2): (224, 2, '0120345167021233'), (9, 2): (189, 4, '01234567'), (10, 2): (818, 2, '4'), (11, 2): (807, 2, '0'), (0, 3): (625, 4, '012345670123401234567'), (1, 3): (711, 2, '4564701523465677'), (2, 3): (557, 2, '4564701523465677'), (3, 3): (409, 2, '4564701523465677'), (4, 3): (401, 2, '4564701523465677'), (5, 3): (258, 2, '4564701523465677'), (6, 3): (246, 2, '4564701523465677'), (7, 3): (90, 2, '4564701523465677'), (8, 3): (212, 2, '4564701523465677'), (9, 3): (48, 4, '01234567'), (10, 3): (805, 2, '2'), (11, 3): (794, 2, '6'), (0, 4): (1061, 2, '0'), (1, 4): (1051, 2, '2'), (2, 4): (896, 2, '4'), (3, 4): (746, 2, '6'), (4, 4): (740, 2, '0'), (5, 4): (595, 2, '2'), (6, 4): (452, 2, '0'), (7, 4): (427, 2, '4'), (8, 4): (551, 2, '0'), (9, 4): (540, 2, '4'), (10, 4): (795, 2, '0'), (11, 4): (785, 2, '4'), (0, 5): (1058, 2, '7'), (1, 5): (1043, 2, '1'), (2, 5): (882, 2, '3'), (3, 5): (739, 2, '5'), (4, 5): (729, 2, '7'), (5, 5): (590, 2, '1'), (6, 5): (446, 2, '6'), (7, 5): (419, 2, '2'), (8, 5): (543, 2, '6'), (9, 5): (533, 2, '2'), (10, 5): (783, 2, '6'), (11, 5): (778, 2, '2'), (0, 6): (1041, 2, '6'), (1, 6): (1035, 2, '0'), (2, 6): (878, 2, '2'), (3, 6): (736, 2, '4'), (4, 6): (718, 2, '6'), (5, 6): (574, 2, '0'), (6, 6): (576, 2, '4'), (7, 6): (410, 2, '0'), (8, 6): (535, 2, '4'), (9, 6): (529, 2, '0'), (10, 6): (778, 2, '4'), (11, 6): (774, 2, '0'), (0, 7): (1036, 2, '5'), (1, 7): (1024, 2, '7'), (2, 7): (869, 2, '1'), (3, 7): (718, 2, '3'), (4, 7): (713, 2, '5'), (5, 7): (569, 2, '6'), (6, 7): (561, 2, '2'), (7, 7): (404, 2, '6'), (8, 7): (523, 2, '2'), (9, 7): (648, 2, '6'), (10, 7): (767, 2, '2'), (11, 7): (760, 2, '6'), (0, 8): (1027, 2, '4'), (1, 8): (1016, 2, '6'), (2, 8): (859, 2, '0'), (3, 8): (850, 2, '2'), (4, 8): (700, 2, '4'), (5, 8): (561, 2, '4'), (6, 8): (551, 2, '0'), (7, 8): (388, 2, '4'), (8, 8): (515, 2, '0'), (9, 8): (638, 2, '4'), (10, 8): (765, 2, '0'), (11, 8): (751, 2, '4'), (0, 9): (1015, 2, '3'), (1, 9): (1007, 2, '5'), (2, 9): (850, 2, '7'), (3, 9): (844, 2, '1'), (4, 9): (693, 2, '3'), (5, 9): (551, 2, '2'), (6, 9): (542, 2, '6'), (7, 9): (381, 2, '2'), (8, 9): (505, 2, '6'), (9, 9): (626, 2, '2'), (10, 9): (751, 2, '6'), (11, 9): (891, 2, '2')}  # fmt: skip
MHCX = {(0, 0): (518, 4096, '0:5fde80 0:5c7880'), (1, 0): (639, 2048, '0:5cae80 1:5cae80 2:5cae80 0:5ffe80 3:5cae80 4:5cae80 5:5cae80 1:5ffe80 6:5cae80 7:5cae80 0:5cb680 2:5ffe80 1:5cb680 2:5cb680 3:5cb680 3:5ffe80'), (2, 0): (477, 2048, '0:5cde80 1:5cde80 2:5cde80 0:600e80 3:5cde80 4:5cde80 5:5cde80 1:600e80 6:5cde80 7:5cde80 0:5ce680 2:600e80 1:5ce680 2:5ce680 3:5ce680 3:600e80'), (3, 0): (466, 2048, '0:5d0e80 1:5d0e80 2:5d0e80 0:601e80 3:5d0e80 4:5d0e80 5:5d0e80 1:601e80 6:5d0e80 7:5d0e80 0:5d1680 2:601e80 1:5d1680 2:5d1680 3:5d1680 3:601e80'), (4, 0): (319, 2048, '0:5d3e80 1:5d3e80 2:5d3e80 0:602e80 3:5d3e80 4:5d3e80 5:5d3e80 1:602e80 6:5d3e80 7:5d3e80 0:5d4680 2:602e80 1:5d4680 2:5d4680 3:5d4680 3:602e80'), (5, 0): (176, 2048, '0:5d6e80 1:5d6e80 2:5d6e80 0:603e80 3:5d6e80 4:5d6e80 5:5d6e80 1:603e80 6:5d6e80 7:5d6e80 0:5d7680 2:603e80 1:5d7680 2:5d7680 3:5d7680 3:603e80'), (6, 0): (168, 2048, '0:5d9e80 1:5d9e80 2:5d9e80 0:604e80 3:5d9e80 4:5d9e80 5:5d9e80 1:604e80 6:5d9e80 7:5d9e80 0:5da680 2:604e80 1:5da680 2:5da680 3:5da680 3:604e80'), (7, 0): (10, 2048, '0:5dce80 1:5dce80 2:5dce80 0:605e80 3:5dce80 4:5dce80 5:5dce80 1:605e80 6:5dce80 7:5dce80 0:5dd680 2:605e80 1:5dd680 2:5dd680 3:5dd680 3:605e80'), (8, 0): (134, 2048, '0:5dfe80 1:5dfe80 2:5dfe80 0:606e80 3:5dfe80 4:5dfe80 5:5dfe80 1:606e80 6:5dfe80 7:5dfe80 0:5e0680 2:606e80 1:5e0680 2:5e0680 3:5e0680 3:606e80'), (9, 0): (95, 4096, '0:5fae80 1:5fae80 2:5fae80 3:5fae80 4:5fae80 5:5fae80 6:5fae80 7:5fae80'), (10, 0): (723, 2048, '0:648680'), (11, 0): (860, 2048, '4:64be80'), (0, 1): (536, 4096, '0:5fbe80 1:5fbe80 2:5fbe80 3:5fbe80 4:5fbe80 5:5fbe80 6:5fbe80 7:5fbe80 0:5fce80 1:5fce80 2:5fce80 3:5fce80 4:5fce80 0:5fae80 1:5fae80 2:5fae80 3:5fae80 4:5fae80 5:5fae80 6:5fae80 7:5fae80'), (1, 1): (626, 2048, '4:5cb680 5:5cb680 6:5cb680 4:5ffe80 7:5cb680 0:5cbe80 1:5cbe80 5:5ffe80 2:5cbe80 3:5cbe80 4:5cbe80 6:5ffe80 5:5cbe80 6:5cbe80 7:5cbe80 7:5ffe80'), (2, 1): (465, 2048, '4:5ce680 5:5ce680 6:5ce680 4:600e80 7:5ce680 0:5cee80 1:5cee80 5:600e80 2:5cee80 3:5cee80 4:5cee80 6:600e80 5:5cee80 6:5cee80 7:5cee80 7:600e80'), (3, 1): (454, 2048, '4:5d1680 5:5d1680 6:5d1680 4:601e80 7:5d1680 0:5d1e80 1:5d1e80 5:601e80 2:5d1e80 3:5d1e80 4:5d1e80 6:601e80 5:5d1e80 6:5d1e80 7:5d1e80 7:601e80'), (4, 1): (305, 2048, '4:5d4680 5:5d4680 6:5d4680 4:602e80 7:5d4680 0:5d4e80 1:5d4e80 5:602e80 2:5d4e80 3:5d4e80 4:5d4e80 6:602e80 5:5d4e80 6:5d4e80 7:5d4e80 7:602e80'), (5, 1): (164, 2048, '4:5d7680 5:5d7680 6:5d7680 4:603e80 7:5d7680 0:5d7e80 1:5d7e80 5:603e80 2:5d7e80 3:5d7e80 4:5d7e80 6:603e80 5:5d7e80 6:5d7e80 7:5d7e80 7:603e80'), (6, 1): (160, 2048, '4:5da680 5:5da680 6:5da680 4:604e80 7:5da680 0:5dae80 1:5dae80 5:604e80 2:5dae80 3:5dae80 4:5dae80 6:604e80 5:5dae80 6:5dae80 7:5dae80 7:604e80'), (7, 1): (0, 2048, '4:5dd680 5:5dd680 6:5dd680 4:605e80 7:5dd680 0:5dde80 1:5dde80 5:605e80 2:5dde80 3:5dde80 4:5dde80 6:605e80 5:5dde80 6:5dde80 7:5dde80 7:605e80'), (8, 1): (123, 2048, '4:5e0680 5:5e0680 6:5e0680 4:606e80 7:5e0680 0:5e0e80 1:5e0e80 5:606e80 2:5e0e80 3:5e0e80 4:5e0e80 6:606e80 5:5e0e80 6:5e0e80 7:5e0e80 7:606e80'), (9, 1): (88, 4096, '0:5fae80 1:5fae80 2:5fae80 3:5fae80 4:5fae80 5:5fae80 6:5fae80 7:5fae80'), (10, 1): (716, 2048, '6:648680'), (11, 1): (707, 2048, '2:64c680'), (0, 2): (634, 4096, '0:5fbe80 1:5fbe80 2:5fbe80 3:5fbe80 4:5fbe80 5:5fbe80 6:5fbe80 7:5fbe80 0:5fce80 1:5fce80 2:5fce80 3:5fce80 4:5fce80 0:5fae80 1:5fae80 2:5fae80 3:5fae80 4:5fae80 5:5fae80 6:5fae80 7:5fae80'), (1, 2): (725, 2048, '0:5cc680 1:5cc680 2:5cc680 0:600680 3:5cc680 4:5cc680 5:5cc680 1:600680 6:5cc680 7:5cc680 0:5cce80 2:600680 1:5cce80 2:5cce80 3:5cce80 3:600680'), (2, 2): (566, 2048, '0:5cf680 1:5cf680 2:5cf680 0:601680 3:5cf680 4:5cf680 5:5cf680 1:601680 6:5cf680 7:5cf680 0:5cfe80 2:601680 1:5cfe80 2:5cfe80 3:5cfe80 3:601680'), (3, 2): (413, 2048, '0:5d2680 1:5d2680 2:5d2680 0:602680 3:5d2680 4:5d2680 5:5d2680 1:602680 6:5d2680 7:5d2680 0:5d2e80 2:602680 1:5d2e80 2:5d2e80 3:5d2e80 3:602680'), (4, 2): (407, 2048, '0:5d5680 1:5d5680 2:5d5680 0:603680 3:5d5680 4:5d5680 5:5d5680 1:603680 6:5d5680 7:5d5680 0:5d5e80 2:603680 1:5d5e80 2:5d5e80 3:5d5e80 3:603680'), (5, 2): (270, 2048, '0:5d8680 1:5d8680 2:5d8680 0:604680 3:5d8680 4:5d8680 5:5d8680 1:604680 6:5d8680 7:5d8680 0:5d8e80 2:604680 1:5d8e80 2:5d8e80 3:5d8e80 3:604680'), (6, 2): (258, 2048, '0:5db680 1:5db680 2:5db680 0:605680 3:5db680 4:5db680 5:5db680 1:605680 6:5db680 7:5db680 0:5dbe80 2:605680 1:5dbe80 2:5dbe80 3:5dbe80 3:605680'), (7, 2): (99, 2048, '0:5de680 1:5de680 2:5de680 0:606680 3:5de680 4:5de680 5:5de680 1:606680 6:5de680 7:5de680 0:5dee80 2:606680 1:5dee80 2:5dee80 3:5dee80 3:606680'), (8, 2): (224, 2048, '0:5e1680 1:5e1680 2:5e1680 0:607680 3:5e1680 4:5e1680 5:5e1680 1:607680 6:5e1680 7:5e1680 0:5e1e80 2:607680 1:5e1e80 2:5e1e80 3:5e1e80 3:607680'), (9, 2): (189, 4096, '0:5fae80 1:5fae80 2:5fae80 3:5fae80 4:5fae80 5:5fae80 6:5fae80 7:5fae80'), (10, 2): (818, 2048, '4:648e80'), (11, 2): (807, 2048, '0:64ce80'), (0, 3): (625, 4096, '0:5fbe80 1:5fbe80 2:5fbe80 3:5fbe80 4:5fbe80 5:5fbe80 6:5fbe80 7:5fbe80 0:5fce80 1:5fce80 2:5fce80 3:5fce80 4:5fce80 0:5fae80 1:5fae80 2:5fae80 3:5fae80 4:5fae80 5:5fae80 6:5fae80 7:5fae80'), (1, 3): (711, 2048, '4:5cce80 5:5cce80 6:5cce80 4:600680 7:5cce80 0:5cd680 1:5cd680 5:600680 2:5cd680 3:5cd680 4:5cd680 6:600680 5:5cd680 6:5cd680 7:5cd680 7:600680'), (2, 3): (557, 2048, '4:5cfe80 5:5cfe80 6:5cfe80 4:601680 7:5cfe80 0:5d0680 1:5d0680 5:601680 2:5d0680 3:5d0680 4:5d0680 6:601680 5:5d0680 6:5d0680 7:5d0680 7:601680'), (3, 3): (409, 2048, '4:5d2e80 5:5d2e80 6:5d2e80 4:602680 7:5d2e80 0:5d3680 1:5d3680 5:602680 2:5d3680 3:5d3680 4:5d3680 6:602680 5:5d3680 6:5d3680 7:5d3680 7:602680'), (4, 3): (401, 2048, '4:5d5e80 5:5d5e80 6:5d5e80 4:603680 7:5d5e80 0:5d6680 1:5d6680 5:603680 2:5d6680 3:5d6680 4:5d6680 6:603680 5:5d6680 6:5d6680 7:5d6680 7:603680'), (5, 3): (258, 2048, '4:5d8e80 5:5d8e80 6:5d8e80 4:604680 7:5d8e80 0:5d9680 1:5d9680 5:604680 2:5d9680 3:5d9680 4:5d9680 6:604680 5:5d9680 6:5d9680 7:5d9680 7:604680'), (6, 3): (246, 2048, '4:5dbe80 5:5dbe80 6:5dbe80 4:605680 7:5dbe80 0:5dc680 1:5dc680 5:605680 2:5dc680 3:5dc680 4:5dc680 6:605680 5:5dc680 6:5dc680 7:5dc680 7:605680'), (7, 3): (90, 2048, '4:5dee80 5:5dee80 6:5dee80 4:606680 7:5dee80 0:5df680 1:5df680 5:606680 2:5df680 3:5df680 4:5df680 6:606680 5:5df680 6:5df680 7:5df680 7:606680'), (8, 3): (212, 2048, '4:5e1e80 5:5e1e80 6:5e1e80 4:607680 7:5e1e80 0:5e2680 1:5e2680 5:607680 2:5e2680 3:5e2680 4:5e2680 6:607680 5:5e2680 6:5e2680 7:5e2680 7:607680'), (9, 3): (48, 4096, '0:5fae80 1:5fae80 2:5fae80 3:5fae80 4:5fae80 5:5fae80 6:5fae80 7:5fae80'), (10, 3): (805, 2048, '2:649680'), (11, 3): (794, 2048, '6:64ce80'), (0, 4): (1061, 2048, '0:62fe80'), (1, 4): (1051, 2048, '2:632680'), (2, 4): (896, 2048, '4:634e80'), (3, 4): (746, 2048, '6:637680'), (4, 4): (740, 2048, '0:63a680'), (5, 4): (595, 2048, '2:63ce80'), (6, 4): (452, 2048, '0:63f680'), (7, 4): (427, 2048, '4:641680'), (8, 4): (551, 2048, '0:643e80'), (9, 4): (540, 2048, '4:645e80'), (10, 4): (795, 2048, '0:649e80'), (11, 4): (785, 2048, '4:64d680'), (0, 5): (1058, 2048, '7:62fe80'), (1, 5): (1043, 2048, '1:632e80'), (2, 5): (882, 2048, '3:635680'), (3, 5): (739, 2048, '5:637e80'), (4, 5): (729, 2048, '7:63a680'), (5, 5): (590, 2048, '1:63d680'), (6, 5): (446, 2048, '6:63f680'), (7, 5): (419, 2048, '2:641e80'), (8, 5): (543, 2048, '6:643e80'), (9, 5): (533, 2048, '2:646680'), (10, 5): (783, 2048, '6:649e80'), (11, 5): (778, 2048, '2:64de80'), (0, 6): (1041, 2048, '6:630680'), (1, 6): (1035, 2048, '0:633680'), (2, 6): (878, 2048, '2:635e80'), (3, 6): (736, 2048, '4:638680'), (4, 6): (718, 2048, '6:63ae80'), (5, 6): (574, 2048, '0:63de80'), (6, 6): (576, 2048, '4:63fe80'), (7, 6): (410, 2048, '0:642680'), (8, 6): (535, 2048, '4:644680'), (9, 6): (529, 2048, '0:646e80'), (10, 6): (778, 2048, '4:64a680'), (11, 6): (774, 2048, '0:64e680'), (0, 7): (1036, 2048, '5:630e80'), (1, 7): (1024, 2048, '7:633680'), (2, 7): (869, 2048, '1:636680'), (3, 7): (718, 2048, '3:638e80'), (4, 7): (713, 2048, '5:63b680'), (5, 7): (569, 2048, '6:63de80'), (6, 7): (561, 2048, '2:640680'), (7, 7): (404, 2048, '6:642680'), (8, 7): (523, 2048, '2:644e80'), (9, 7): (648, 2048, '6:646e80'), (10, 7): (767, 2048, '2:64ae80'), (11, 7): (760, 2048, '6:64e680'), (0, 8): (1027, 2048, '4:631680'), (1, 8): (1016, 2048, '6:633e80'), (2, 8): (859, 2048, '0:636e80'), (3, 8): (850, 2048, '2:639680'), (4, 8): (700, 2048, '4:63be80'), (5, 8): (561, 2048, '4:63e680'), (6, 8): (551, 2048, '0:640e80'), (7, 8): (388, 2048, '4:642e80'), (8, 8): (515, 2048, '0:645680'), (9, 8): (638, 2048, '4:647680'), (10, 8): (765, 2048, '0:64b680'), (11, 8): (751, 2048, '4:64ee80'), (0, 9): (1015, 2048, '3:631e80'), (1, 9): (1007, 2048, '5:634680'), (2, 9): (850, 2048, '7:636e80'), (3, 9): (844, 2048, '1:639e80'), (4, 9): (693, 2048, '3:63c680'), (5, 9): (551, 2048, '2:63ee80'), (6, 9): (542, 2048, '6:640e80'), (7, 9): (381, 2048, '2:643680'), (8, 9): (505, 2048, '6:645680'), (9, 9): (626, 2048, '2:647e80'), (10, 9): (751, 2048, '6:64b680'), (11, 9): (891, 2048, '2:64f680')}  # fmt: skip
ROLE = {}
for (x, y) in MHC:
    ROLE[(x, y)] = "CP" if (x, y) == (0, 0) else "X" if x == 0 and y < 4 else "S" if 1 <= x <= 8 and y < 4 else "F" if x == 9 and y < 4 else "W"
ARMS = {"full": "S CP X F W", "sc": "S CP", "scx": "S CP X", "scw": "S CP W", "nos": "CP X F W", "cp": "CP",
        "full_b4": "S CP X F W", "full_t0": "S CP X F W",
        "xfull": "S CP X F W", "xsc": "S CP", "xnos": "CP X F W", "xcp": "CP"}  # (x*: the op's own DRAM addresses)
DEFAULT_ARMS = "full,sc,scx,scw,nos,cp,full_b4,full_t0"
KERNEL2 = "tests/orrery_calib/kernels/dram_mread2_bench.cpp"
NARGS2 = 7 + 48
BASE = {"S": 1000, "CP": 9000, "X": 10000, "F": 11000, "W": 12000}


def core_args(arm: str, x: int, y: int, addr: int, rec: int, slot: int) -> list:
    role = ROLE[(x, y)]
    t, rp, banks = MHC[(x, y)]
    if role not in ARMS[arm].split():
        return [addr, 0, rp, 1, rec, slot, 0] + [0] * 24
    if role == "CP" and arm == "full_b4":
        banks = "44"
    if role == "CP" and arm == "full_t0":
        t = 300
    idx = sorted(c for c in MHC if ROLE[c] == role).index((x, y))
    base = BASE[role] + (0 if role in ("X", "F", "CP") else 64 * idx if role == "S" else 8 * idx)
    pages = [8 * (base + 8 * j) + int(b) for j, b in enumerate(banks)]
    group = 4 if role == "S" else len(banks)
    return [addr, len(banks), rp, group, rec, slot, t] + pages + [0] * (24 - len(pages))


def core_args2(arm: str, x: int, y: int, rec: int, slot: int) -> list:
    """an x* arm: the core's reads at the op's own (bank, address), its own size"""
    role = ROLE[(x, y)]
    t, nbytes, lst = MHCX[(x, y)]
    reads = [(int(b), int(a, 16)) for b, a in (e.split(":") for e in lst.split())]
    if role not in ARMS[arm].split():
        return [0, nbytes, 1, rec, slot, 0, 0] + [0] * 48
    group = 4 if role == "S" else len(reads)
    flat = [v for r in reads for v in r]
    return [len(reads), nbytes, group, rec, slot, t, 0] + flat + [0] * (48 - len(flat))


def program(arm: str, slot: int, rec: int, src):
    rt = ttnn.RuntimeArgs()
    exact = arm.startswith("x")
    for (x, y) in MHC:
        rt[x][y] = core_args2(arm, x, y, rec, slot) if exact else core_args(arm, x, y, src.buffer_address(), rec, slot)
    one = lambda x, y: ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))  # noqa: E731
    cores = ttnn.CoreRangeSet([one(x, y) for (x, y) in sorted(MHC)])
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=KERNEL2 if exact else KERNEL, core_ranges=cores,
            compile_time_args=[CB] if exact else [CB] + ttnn.TensorAccessorArgs(src).get_compile_time_args(), runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)),
    ]  # fmt: skip
    cbs = [ttnn.CBDescriptor(total_size=RING, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat8_b, page_size=PAGE)])]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_mread_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x >= 12 and grid.y >= 10, (grid.x, grid.y)
    arms = os.environ.get("MR_ARMS", DEFAULT_ARMS).split(",")
    reps = int(os.environ.get("MR_REPS", "4"))
    assert all(a in ARMS for a in arms) and len(arms) * reps <= NREC, (arms, reps)
    assert all(len(core_args2("xfull", x, y, 0, 0)) == NARGS2 for (x, y) in MHC)
    gx, gy = grid.x, grid.y
    chips = mesh.get_num_devices()
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs, [NREC, 32], ttnn.ShardOrientation.ROW_MAJOR))  # fmt: skip
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * NREC, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    src = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"MR order {arms} x {reps}; grid {gx}x{gy}, {chips} chips; records at L1 {rec:#x}; DRAM source "
          f"{src.buffer_address():#x}", flush=True)
    store = {"grid": [gx, gy], "rec": rec, "arms": []}

    def records():
        return [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 32) for c in ttnn.get_device_tensors(res)]

    bad = 0
    slot = -1
    for arm in arms:
        for rep in range(reps):
            slot += 1
            ttnn.generic_op([src, res], program(arm, slot, rec, src))
            ttnn.synchronize_device(mesh)
            recs = records()
            cp, s0, s3 = [], [], []
            for ci, t in enumerate(recs):
                rows = {}
                for (x, y) in MHC:
                    v = t[gx * y + x, slot].tolist()
                    if v[0] != (((MAGIC + (1 if arm.startswith("x") else 0)) << 16) | slot):
                        bad += 1
                        continue
                    rows[(x, y)] = v
                if not rows:
                    continue
                org = min(v[2] for v in rows.values())
                for (x, y), v in rows.items():
                    if not v[1]:
                        continue
                    e = {"arm": arm, "rep": rep, "chip": ci, "x": x, "y": y, "role": ROLE[(x, y)], "n": v[1],
                         "entry": (v[2] - org) & M32, "t0": (v[3] - org) & M32, "t1": (v[4] - org) & M32,
                         "last": (v[5] - org) & M32, "groups": [(g - org) & M32 for g in v[16:16 + v[9]]]}
                    store["arms"].append(e)
                    if e["role"] == "CP":
                        cp.append(e["t1"] - e["t0"])
                    if e["role"] == "S":
                        s0.append(e["groups"][0])
                        s3.append(e["t1"])
            line = f"MR {arm:8s} rep {rep}:"
            if cp:
                line += f" CP read {statistics.median(cp):.0f} cycles (p10 {sorted(cp)[len(cp) // 10]:.0f}, p90 {sorted(cp)[9 * len(cp) // 10]:.0f})"
            if s0:
                line += f" | slices group 0 end {statistics.median(s0):.0f}, all end {statistics.median(s3):.0f}"
            print(line, flush=True)
    path = os.environ.get("MR_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT mr: {len(arms)} arms x {reps} runs on {chips} chips; records missing {bad}", flush=True)
    for x in (res, src):
        ttnn.deallocate(x)
