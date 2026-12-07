"""A pytest plugin for capturing orrery bundles without the device (tt-metal's mock cluster).  Load it with
`-p mock_plugin` (PYTHONPATH must hold this directory, capture/).  It changes nothing unless its switches are set:

  ORRERYCAP_SAVE_DESC=<path>  after the first test's fixtures are up (the cluster is open), the cluster descriptor tt-metal
                  holds (ttnn.cluster.serialize_cluster_descriptor: the chips, their harvesting, the ethernet links) is
                  copied to <path>.  On the device this is the system a mock run needs (TT_METAL_MOCK_CLUSTER_DESC_PATH).
  ORRERYCAP_PAD=<dram KB>,<l1 tiles>  before the first test's body (its fixtures up), a replicated DRAM buffer of that
                  many KB and an L1-interleaved one of that many bf16 tiles are allocated and kept: every later buffer
                  sits elsewhere than without them, the values the same (a design change that only moves buffers,
                  to try carrying snapshots over to moved addresses, orrery_assemble.py)
  Under a mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH set): ttnn.get_pcie_device_ids returns [] (the conftest's
                  mesh_device fixture asks it first; enumerating PCIe would look at the host's chips).
Each node's outcome: ORRERYCAP NODE <node> <outcome> <seconds>s (a line of its own).
"""

from __future__ import annotations

import os
import shutil
import time

import pytest

_state = {"saved": False, "t0": 0.0, "pad": None}


def pytest_configure(config):
    import ttnn

    if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        ttnn.get_pcie_device_ids = lambda: []
        print(f"ORRERYCAP plugin: mock cluster {os.environ['TT_METAL_MOCK_CLUSTER_DESC_PATH']}", flush=True)


def pytest_runtest_setup(item):
    _state["t0"] = time.time()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    dest = os.environ.get("ORRERYCAP_SAVE_DESC")
    if dest and not _state["saved"]:
        _state["saved"] = True
        try:
            import ttnn

            src = ttnn.cluster.serialize_cluster_descriptor()
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            shutil.copyfile(src, dest)
            print(f"\nORRERYCAP DESC saved {dest} ({os.path.getsize(dest)} bytes, from {src})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"\nORRERYCAP DESC failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    pad = os.environ.get("ORRERYCAP_PAD")
    mesh = item.funcargs.get("mesh_device") if hasattr(item, "funcargs") else None
    if pad and _state["pad"] is None and mesh is not None:
        import torch
        import ttnn

        d_kb, l1_tiles = (int(v) for v in pad.split(","))
        rep = ttnn.ReplicateTensorToMesh(mesh) if mesh.get_num_devices() > 1 else None
        bufs = []
        if d_kb > 0:
            bufs.append(ttnn.from_torch(torch.zeros(1, 1, 32, d_kb * 1024 // 64), dtype=ttnn.bfloat16,
                                        layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                        mesh_mapper=rep))
        if l1_tiles > 0:
            bufs.append(ttnn.from_torch(torch.zeros(1, 1, 32, 32 * l1_tiles), dtype=ttnn.bfloat16,
                                        layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
                                        mesh_mapper=rep))
        _state["pad"] = bufs
        addrs = [ttnn.get_device_tensors(b)[0].buffer_address() for b in bufs]
        print(f"\nORRERYCAP PAD dram {d_kb} KB, l1 {l1_tiles} tiles at {[hex(a) for a in addrs]}", flush=True)
    return (yield)


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        print(f"\nORRERYCAP NODE {report.nodeid.split('::')[-1]} {report.outcome} {report.duration:.1f}s", flush=True)
