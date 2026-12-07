// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The load / top-k bench on BRISC or NCRISC (tests/test_lsu_bench.py; the cases in lsu_cases.h). No NoC; the records
// and the data area are in an L1 shard on this core.
#include "api/dataflow/dataflow_api.h"
#include "lsu_cases.h"

void kernel_main() { LSU_MAIN(); }
