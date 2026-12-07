"""How the calibration benches open the mesh (the names the benches import; install.py points their imports here).

The defaults are the conditions the shipped device answers were measured under (a 32-chip Blackhole Galaxy): an 8 x 4
mesh, the TorusXY fabric with 8 KB packets, an L1_SMALL region of 32 KB, the dispatcher's kernel config ring 24 KB larger
than tt-metal's default (worker_l1_size 1,436,288 on Blackhole) and a 256 MB trace region. Another machine sets them in
the environment:

    ORRERY_CALIB_MESH          "8,4"        rows, columns
    ORRERY_CALIB_FABRIC        "torus_xy"   tt-metal's FabricConfig: torus_xy, torus_x, torus_y, 2d, 1d, 1d_ring, disabled
    ORRERY_CALIB_PAYLOAD       8192         the fabric routers' largest packet payload (0: tt-metal's default)
    ORRERY_CALIB_L1_SMALL      32768
    ORRERY_CALIB_WORKER_L1     1436288      worker_l1_size (0: tt-metal's default; the ring and the static CBs depend on it)
    ORRERY_CALIB_TRACE_MB      256
"""

from __future__ import annotations

import os

import torch

import ttnn

MESH_SHAPE = tuple(int(v) for v in os.environ.get("ORRERY_CALIB_MESH", "8,4").split(","))
ROWS, COLS = MESH_SHAPE
FABRIC_PAYLOAD = int(os.environ.get("ORRERY_CALIB_PAYLOAD", "8192"))

_FABRIC = {
    "torus_xy": "FABRIC_2D_TORUS_XY",
    "torus_x": "FABRIC_2D_TORUS_X",
    "torus_y": "FABRIC_2D_TORUS_Y",
    "2d": "FABRIC_2D",
    "1d": "FABRIC_1D",
    "1d_ring": "FABRIC_1D_RING",
    "disabled": "DISABLED",
}

DEVICE_PARAMS = {
    "fabric_config": getattr(ttnn.FabricConfig, _FABRIC[os.environ.get("ORRERY_CALIB_FABRIC", "torus_xy")]),
    "l1_small_size": int(os.environ.get("ORRERY_CALIB_L1_SMALL", "32768")),
}
_WORKER_L1 = int(os.environ.get("ORRERY_CALIB_WORKER_L1", "1436288"))
if _WORKER_L1:
    DEVICE_PARAMS["worker_l1_size"] = _WORKER_L1
if FABRIC_PAYLOAD:
    _router = ttnn.FabricRouterConfig()
    _router.max_packet_payload_size_bytes = FABRIC_PAYLOAD
    DEVICE_PARAMS["fabric_router_config"] = _router
DEVICE_PARAMS_TRACE = {**DEVICE_PARAMS, "trace_region_size": int(os.environ.get("ORRERY_CALIB_TRACE_MB", "256")) << 20}

DEVICE_TILIZE_MIN = 1 << 24


def mapper(mesh, dims):
    """dims = (tensor dim split over the mesh rows or None, tensor dim split over a row's chips or None)."""
    return ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=dims)


def put(mesh, t: torch.Tensor, dims, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    """Upload with the given mapping (a large bf16 TILE tensor goes up row-major and is tiled on the device)."""
    if layout == ttnn.TILE_LAYOUT and dtype == ttnn.bfloat16 and t.numel() >= DEVICE_TILIZE_MIN:
        rm = ttnn.from_torch(t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper(mesh, dims))
        tiled = ttnn.to_layout(rm, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(rm)
        return tiled
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=mapper(mesh, dims))
