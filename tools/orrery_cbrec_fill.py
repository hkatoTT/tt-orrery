#!/usr/bin/env python3
"""orrery_cbrec_fill.py CAPTURE RECORDS.npz DEVICE_DUMP OUT.npz: device-recorded CB bytes (the pytest plugin cbrec: after
each eager program, the chosen CBs of the chosen kernels read back from every core's L1) onto an orrery capture's enqueues,
as orrery.fill.l1_from records ("<kernel>|<occurrence>|<device id>|<x>,<y>|<cb>", the occurrence "a-b" for a run of
enqueues that take the same record; orrery_step --fill-l1-from).

Why: orrery runs every RISC-V instruction with its values but its Tensix packer writes no values, so a RISC-V loop that
reads what the compute packed (a row maximum, a top-k bound: values decide control flow)
follows whatever was left at that address. With these records the device's values are there before
the program, so the loop takes the device's path.

How the device's programs are matched to the capture's: by the program's signature (a recorded kernel's name and its
circular-buffer table: every core's CB indices and sizes), in order. A device run records eager programs only (a traced
replay is never read back); when the capture has more enqueues of a signature than the device has records (a test's
traced replays run as plain enqueues in a no-device capture), the records are used only if they are all the same bytes
(the same inputs at every call, e.g. a seeded op test), else that signature is left out with a warning.

    python3 tools/orrery_cbrec_fill.py <capture> rec.npz <device dump dir> out.npz [--check]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orrery.fill import npz_items  # noqa: E402


def _sig(kern, cbt):
    return (kern, tuple(sorted((xy, tuple(sorted((c["index"], c["size"]) for c in cbl))) for xy, cbl in cbt.items())))


def _progs(dump: Path):
    seq = [json.loads(x) for x in (dump / "seq.jsonl").read_text().splitlines() if x.strip()]
    memo = {}

    def prog(pid):
        if pid not in memo:
            d = json.loads((dump / f"program_{pid}.json").read_text())
            memo[pid] = ([k.get("name") for k in d.get("kernels", [])], d.get("circular_buffers", {}))
        return memo[pid]
    return seq, prog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("records", type=Path)
    ap.add_argument("device_dump", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    # the device's records: (kernel, device enqueue n) -> {(dev, x, y, cb): bytes}
    recs = collections.defaultdict(dict)
    for key, arr in npz_items(a.records):
        kern, n, dev, xy, cb = key.split("|")
        x, y = (int(v) for v in xy.split(","))
        recs[(kern, int(n))][(int(dev), x, y, int(cb))] = arr
    kerns = sorted({k for k, _ in recs})
    dseq, dprog = _progs(a.device_dump)
    dev_by_sig = collections.defaultdict(list)  # signature -> [device n] (eager, recorded, in order)
    for e in dseq:
        for rg in e["ranges"]:
            names, cbt = dprog(rg["pid"])
            for k in kerns:
                if k in names and (k, e["n"]) in recs:
                    s = _sig(k, cbt)
                    if not dev_by_sig[s] or dev_by_sig[s][-1] != e["n"]:
                        dev_by_sig[s].append(e["n"])
    cseq, cprog = _progs(a.capture / "dump")
    cap_by_sig = collections.defaultdict(list)  # signature -> [(capture occurrence of the kernel, capture n)]
    occ = collections.Counter()
    for e in cseq:
        here = set()
        for rg in e["ranges"]:
            names, cbt = cprog(rg["pid"])
            for k in kerns:
                if k in names and k not in here:
                    here.add(k)
                    cap_by_sig[_sig(k, cbt)].append((occ[k], e["n"]))
        for k in here:
            occ[k] += 1
    out, left = {}, []
    for s, cl in cap_by_sig.items():
        dl = dev_by_sig.get(s, [])
        if not dl:
            left.append(f"{s[0]}: {len(cl)} capture enqueues, no device record of that CB table")
            continue
        full_n = max(len(recs[(s[0], n)]) for n in dl)
        if any(len(recs[(s[0], n)]) < full_n for n in dl):  # (a record cut short: the plugin's CBREC_MAX reached in it)
            dl = [n for n in dl if len(recs[(s[0], n)]) == full_n]
        if len(dl) == len(cl):
            pairs = list(zip(cl, dl))
        else:
            first = recs[(s[0], dl[0])]
            same = all(set(recs[(s[0], n)]) == set(first)
                       and all(np.array_equal(recs[(s[0], n)][q], first[q]) for q in first) for n in dl[1:])
            if not same:
                left.append(f"{s[0]}: {len(cl)} capture enqueues, {len(dl)} device records that differ: left out")
                continue
            pairs = [(c, dl[0]) for c in cl]
        runs = []  # [first occurrence, last, device n]: consecutive occurrences of one record as one key "a-b"
        for (o, _n), dn in pairs:
            if runs and runs[-1][2] == dn and runs[-1][1] == o - 1:
                runs[-1][1] = o
            else:
                runs.append([o, o, dn])
        for o0, o1, dn in runs:
            occ = f"{o0}" if o0 == o1 else f"{o0}-{o1}"
            for (dev, x, y, cb), arr in recs[(s[0], dn)].items():
                out[f"{s[0]}|{occ}|{dev}|{x},{y}|{cb}"] = arr
    np.savez_compressed(a.out, **out)
    print(f"{len(out)} records -> {a.out} ({sum(len(v) for v in cap_by_sig.values())} capture enqueues of "
          f"{', '.join(kerns)} in {len(cap_by_sig)} CB tables; device records in {len(dev_by_sig)})")
    for x in left:
        print(f"WARNING: {x}")


if __name__ == "__main__":
    main()
