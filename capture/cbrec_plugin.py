"""cbrec_plugin (pytest plugin `-p cbrec_plugin` with this directory on PYTHONPATH; no model file changed): after each
eager program (outside a trace capture) on the device, read back the bytes of chosen circular buffers of chosen kernels
from every core's L1 on every chip and keep them, for orrery's --fill-l1-from (values decide control flow).  orrery runs
every RISC-V instruction with its values but its Tensix packer writes no values, so a RISC-V loop that reads what the
compute packed (a row maximum, a top-k bound) follows whatever was left at that address; these records put the device's
values there before the program (tools/orrery_cbrec_fill.py maps them onto a capture's enqueues).

Env:
  CBREC=<out>.npz        where to write (also a <out>.json sidecar: the dump's enqueues seen, each with its kernels)
  CBREC_CBS="k1:5,6;k2:5" kernel name (as the program dump names it, exact) : CB indices to read
  CBREC_DUMP=<dir>       the run's program dump (TT_METAL_PROGRAM_DUMP, with TT_METAL_PROGRAM_DUMP_SEQ=1)
  CBREC_MAX=<n>          at most n programs recorded (default 64)
Hook: ttnn.generic_op (every custom op's program goes through it). After each call outside a capture the new lines of
the dump's seq.jsonl are read; an enqueue whose program runs a named kernel is recorded once its call has returned
(ttnn.synchronize_device first). Keys "<kernel>|<dump enqueue n>|<device id>|<x>,<y>|<cb>" (x, y the logical core as the
dump's circular_buffers table names it) -> uint8 bytes. Read only: the call's result is returned as is."""
import json
import os
from pathlib import Path

import numpy as np

_st = {"done": False, "capturing": 0, "recs": {}, "seen": [], "pos": 0, "progs": {}, "nrec": 0, "devmap": None,
       "read": None, "err": 0}


def _spec():
    out = {}
    for part in filter(None, os.environ.get("CBREC_CBS", "").split(";")):
        k, cbs = part.split(":")
        out[k.strip()] = {int(c) for c in cbs.split(",") if c != ""}
    return out


def _find_read():
    import ttnn
    seen, todo = set(), [ttnn, getattr(ttnn, "_ttnn", None)]
    while todo:
        m = todo.pop()
        if m is None or id(m) in seen:
            continue
        seen.add(id(m))
        f = getattr(m, "read_core_l1", None)
        if callable(f):
            return f
        for nm in dir(m):
            if nm.startswith("__"):
                continue
            try:
                sub = getattr(m, nm)
            except Exception:  # noqa: BLE001
                continue
            if type(sub).__name__ == "module" and getattr(sub, "__name__", "").startswith("ttnn"):
                todo.append(sub)
    return None


def _devmap(mesh):
    """device id -> its mesh coordinate as plain ints (row, column). A MeshCoordinateRange's iteration hands out one
    coordinate object that it then moves on, so keeping the objects kept 32 references to the same place: every chip's
    read went to one device (chip 0's bytes recorded on all 32 chips). The read makes a fresh MeshCoordinate from the ints."""
    import ttnn
    out = {}
    try:
        rows, cols = (int(v) for v in mesh.shape)
        for r in range(rows):
            for c in range(cols):
                out[int(mesh.get_device_id(ttnn.MeshCoordinate(r, c)))] = (r, c)
    except Exception as ex:  # noqa: BLE001
        print(f"CBREC: device map failed: {ex!r}", flush=True)
    if out and len(set(out.values())) != len(out):
        print(f"CBREC: WARNING the device map repeats a coordinate: {out}", flush=True)
    return out


def _save():
    out = os.environ.get("CBREC", "")
    if not out:
        return
    np.savez_compressed(out + ".tmp.npz", **_st["recs"])
    os.replace(out + ".tmp.npz", out)
    side = (out[:-4] if out.endswith(".npz") else out) + ".json"
    Path(side).write_text(json.dumps({"seen": _st["seen"], "records": len(_st["recs"]), "errors": _st["err"]}))
    print(f"CBREC: {len(_st['recs'])} records of {_st['nrec']} programs to {out} ({len(_st['seen'])} enqueues seen)",
          flush=True)
    groups = {}  # (a check: a sharded input gives each chip its own bytes; the same bytes on every chip of a place
    for k, a in _st["recs"].items():  # usually mean the reads went to one device)
        kern, n, dev, xy, cb = k.split("|")
        groups.setdefault((kern, n, xy, cb), set()).add(a.tobytes())
    multi = [g for g in groups.values()]
    if multi:
        same = sum(len(g) == 1 for g in multi)
        print(f"CBREC: {same} of {len(multi)} (program, core, CB) places hold the same bytes on every chip", flush=True)


def _program(dump, pid):
    p = _st["progs"].get(pid)
    if p is None:
        d = json.loads((dump / f"program_{pid}.json").read_text())
        p = ([k.get("name") for k in d.get("kernels", [])], d.get("circular_buffers", {}))
        _st["progs"][pid] = p
    return p


def _after(mesh):
    import ttnn
    dump = Path(os.environ.get("CBREC_DUMP", ""))
    seqf = dump / "seq.jsonl"
    if not seqf.exists():
        return
    with open(seqf) as f:
        f.seek(_st["pos"])
        lines = f.readlines()
        if lines and not lines[-1].endswith("\n"):
            lines = lines[:-1]
        _st["pos"] += sum(len(x) for x in lines)
    spec = _spec()
    synced = False
    for line in lines:
        e = json.loads(line)
        kinds = []
        for rg in e["ranges"]:
            names, cbt = _program(dump, rg["pid"])
            kinds += [n for n in names if n not in kinds]
            hit = [n for n in names if n in spec]
            if not hit or e.get("trace") or _st["nrec"] >= int(os.environ.get("CBREC_MAX", "64")):
                continue
            if not synced:
                ttnn.synchronize_device(mesh)
                synced = True
                if _st["devmap"] is None:
                    _st["devmap"] = _devmap(mesh)
                    _st["read"] = _find_read()
                    print(f"CBREC: read_core_l1 {'found' if _st['read'] else 'NOT found'}, {len(_st['devmap'])} chips",
                          flush=True)
            if _st["read"] is None:
                continue
            for kern in hit:
                for dev in rg["devices"]:
                    coord = _st["devmap"].get(int(dev))
                    if coord is None:
                        continue
                    for xy, cbl in cbt.items():
                        for cb in cbl:
                            if cb["index"] not in spec[kern]:
                                continue
                            x, y = (int(v) for v in xy.split(","))
                            size = (int(cb["size"]) + 3) & ~3
                            try:
                                w = _st["read"](mesh, ttnn.CoreCoord(x, y), int(cb["address"]), size,
                                                ttnn.MeshCoordinate(*coord))
                                _st["recs"][f"{kern}|{e['n']}|{dev}|{x},{y}|{cb['index']}"] = (
                                    np.asarray(w, dtype=np.uint32).view(np.uint8)[: int(cb["size"])].copy())
                            except Exception as ex:  # noqa: BLE001
                                _st["err"] += 1
                                if _st["err"] <= 3:
                                    print(f"CBREC: read failed {kern} dev {dev} {xy} cb {cb['index']}: {ex!r}", flush=True)
            _st["nrec"] += 1
        _st["seen"].append({"n": e["n"], "trace": bool(e.get("trace")), "kernels": kinds})


def _patch():
    if _st["done"]:
        return
    _st["done"] = True
    import ttnn
    b0, e0 = ttnn.begin_trace_capture, ttnn.end_trace_capture

    def begin(*a, **k):
        _st["capturing"] += 1
        return b0(*a, **k)

    def end(*a, **k):
        try:
            return e0(*a, **k)
        finally:
            _st["capturing"] -= 1

    ttnn.begin_trace_capture, ttnn.end_trace_capture = begin, end
    g0 = ttnn.generic_op

    def generic_op(io, desc, *a, **k):
        out = g0(io, desc, *a, **k)
        if _st["capturing"] == 0:
            try:
                mesh = next((t.device() for t in io if hasattr(t, "device")), None)
                if mesh is not None:
                    _after(mesh)
            except Exception as ex:  # noqa: BLE001 (the run's own result stands)
                _st["err"] += 1
                print(f"CBREC: {ex!r}", flush=True)
        return out

    ttnn.generic_op = generic_op
    print(f"CBREC: on, kernels {sorted(_spec())}, dump {os.environ.get('CBREC_DUMP')}", flush=True)


def pytest_sessionstart(session):  # noqa: ARG001
    _patch()


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    _save()
