#!/usr/bin/env python3
"""Assemble an orrery bundle without the device, in the layout orrery reads
(the multichip loader orrery/capture.py: dump/system.json, l1_init_*, l1_init_eth_*, hostlog, program_*,
bin_*, seq.jsonl, rta_<n>.json or rta.tgz, snap_<n>.bin; disasm/ for the Ethernet firmware's frames). Pure Python, no
ttnn; reads one snapshot file at a time.

    python3 capture/orrery_assemble.py --programs MOCK_CASE --system DEVICE_CASE [--snaps DEVICE_CASE] --out OUT_CASE

  --programs  a no-device capture (mock 8 x 4, or ttsim): the programs, their binaries, the enqueue order and every
              enqueue's runtime args, the Tensix init images, system.json            (linked, not copied)
  --system    a device capture of the same system and tree (same chips, harvesting, links, fabric config): what the
              mock cannot give and the op's design does not change: the active Ethernet cores' init images, the host's
              setup log (routing tables, the fabric routers' launch), disasm/ and elf/ (the Ethernet firmware).
              With no device of the system (e.g. a QuietBox 2), a ttsim capture of it serves (ttsim
              boots the routers in its simulation: their image and launch log are what this takes; ttsim runs them
              in tt-metal's single-ERISC mode, TT_METAL_DISABLE_MULTI_AERISC=1 on a device does the same). If only
              the chips' Tensix harvesting differs (a simulator that fuses other columns than the real chips), the
              bundle keeps the program capture's system.json (its chips as the no-device capture had them) and the
              host log's Tensix records are kept where the program capture's chip has that worker (virtual
              coordinates; the rest are dropped and counted). `orrery_system.py check` compares a capture's system
              with a system file made from tt-metal's own descriptors (`orrery_system.py cluster`).
  --snaps     a device capture with snapshots (TT_METAL_PROGRAM_DUMP_SNAP=1) of a run of the same model step, maybe of an
              earlier design: its snapshots are carried over to the new programs' enqueues, their addresses translated
              (below). Without it the bundle has no snapshots.

Carrying snapshots over to a design whose buffers moved:
  1. The two enqueue sequences are aligned by their programs' kernel names (difflib; an enqueue's signature is its
     ranges' kernel names in order).
  2. For each aligned pair whose programs have the same kernels (names; the compile-time args may differ: some hold
     addresses, which move too), every runtime arg, common runtime arg and compile-time arg of every kernel (on every
     core) is compared position by position where the two lists have the same length: where the old value is an
     address one of the old snapshots holds, the new value at that position is that buffer's new address (votes; the
     majority wins, conflicts are listed).
  3. Each new enqueue gets the snapshot of its aligned old enqueue with the addresses translated. A new enqueue
     without an aligned one gets, for each address its args hold that is a translated buffer, that buffer's last
     snapshotted contents so far (the old run's state at the same point of the step).
  An address with no translation keeps its old value if no buffer of the new run was seen moving (the designs share
  that allocation), else its records are dropped and counted.
  4. The no-device capture's own snapshots (on a mock: only what the host wrote, e.g. positions, page
     tables; or a ttsim capture's) are merged in (--own): fill (default) adds them where nothing was carried over;
     win lets them replace carried-over records; off leaves them out. A mock's own record is what the host last wrote,
     and kernels may have changed the buffer since (semaphores, buffers written once at setup): the carried-over
     records were found right where both exist, hence fill.
Writes OUT_CASE/dump (+ disasm, elf links) and OUT_CASE/assembled.json (what came from where, the translation, counts).
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import os
import struct
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orrery import basefw  # noqa: E402

REC = struct.Struct("<BBHHHQI")


def seq(dump: Path) -> list:
    p = dump / "seq.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


class Rta:
    def __init__(self, dump: Path):
        self.dump = dump
        self.tar = None
        if (dump / "rta.tgz").exists():
            self.tar = tarfile.open(dump / "rta.tgz", "r:gz")
            self.members = {m.name.split("/")[-1]: m for m in self.tar.getmembers()}

    def get(self, n: int):
        p = self.dump / f"rta_{n}.json"
        if p.exists():
            return json.loads(p.read_text())
        if self.tar is not None:
            m = self.members.get(f"rta_{n}.json")
            return json.loads(self.tar.extractfile(m).read()) if m else None
        return None


def programs(dump: Path) -> dict:
    """program id -> (kernel names in order, compile-time args per kernel name) from program_<id>.json (the json's
    kernels part only: it is read whole, but the binaries are not)."""
    out = {}
    for p in dump.glob("program_*.json"):
        d = json.loads(p.read_text())
        ks = d.get("kernels", [])
        out[d["program_id"]] = (tuple(k["name"] for k in ks), tuple(tuple(k["compile_time_args"]) for k in ks),
                                {str(k["id"]): k["name"] for k in ks})
    return out


def read_snap(path: Path):
    b = path.read_bytes() if path.exists() else b""
    i = 0
    while i < len(b):
        k, z, d, x, y, a, ln = REC.unpack_from(b, i)
        i += REC.size
        yield (k, d, x, y, a), b[i:i + ln]
        i += ln


def write_snap(path: Path, recs) -> int:
    n = 0
    with open(path, "wb") as f:
        for (k, d, x, y, a), data in recs:
            f.write(REC.pack(k, 0, d, x, y, a, len(data)))
            f.write(data)
            n += 1
    return n


def signature(entry: dict, progs: dict) -> tuple:
    return tuple(progs[r["pid"]][0] if r["pid"] in progs else ("?",) for r in entry["ranges"])


def same_program(pa, pb) -> bool:
    return pa is not None and pb is not None and pa[0] == pb[0] and pa[1] == pb[1]


def link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.relpath(src.resolve(), dst.parent.resolve()), dst)


def filter_hostlog(src: Path, dst: Path, system: dict, part: dict) -> tuple[int, int]:
    """The host log without its Tensix records to the system part's workers that are not workers of that chip in
    `system` (virtual coordinates): a system part whose chips fuse other columns. Other records (other kinds, the
    dispatch cores) are kept as they are."""
    import gzip  # noqa: PLC0415
    raw = gzip.open(src).read() if src.suffix == ".gz" else src.read_bytes()
    keep = {d["id"]: {tuple(v) for v in d.get("workers", {}).values()} for d in system.get("devices", [])}
    theirs = {d["id"]: {tuple(v) for v in d.get("workers", {}).values()} for d in part.get("devices", [])}
    workers = {c: theirs.get(c, set()) - keep[c] for c in keep}  # (the cores to drop)
    out, i, kept, drop = bytearray(), 0, 0, 0
    while i + 20 <= len(raw):
        op, ct, chip, x, y, addr, ln = struct.unpack_from("<BBHHHQI", raw, i)
        n = 20 + (0 if op & 0x80 else ln)
        rec = raw[i:i + n]
        i += n
        if chr(ct) == "T" and (x, y) in workers.get(chip, ()):
            drop += 1
            continue
        out += rec
        kept += 1
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    with gzip.open(dst, "wb") as f:
        f.write(bytes(out))
    return kept, drop


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--snaps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--own", choices=("fill", "win", "off"), default="fill")
    ap.add_argument("--keep-base-fw", action="store_true",
                    help="link the device capture's Ethernet images as they are (default: write them with the Ethernet "
                         "base firmware replaced by the stub, orrery.basefw, docs/capture.md section 7)")
    args = ap.parse_args()
    pm, ps = Path(args.programs), Path(args.system)
    dm, ds = pm / "dump", ps / "dump"
    out = Path(args.out)
    od = out / "dump"
    od.mkdir(parents=True, exist_ok=True)
    rep = {"programs_from": str(pm), "system_from": str(ps), "snaps_from": args.snaps, "notes": []}

    # the systems must be the same (target aside)
    sm, ss = json.loads((dm / "system.json").read_text()), json.loads((ds / "system.json").read_text())
    for s in (sm, ss):  # (the Ethernet lists come in the host's map order: compared sorted)
        s.pop("target", None)
        for d in s.get("devices", []):
            d["eth"] = sorted(d.get("eth", []), key=lambda e: e["chan"])
            d["active_eth"] = sorted(d.get("active_eth", []), key=lambda e: tuple(e["logical"]))
    # (the worker L1 base is the program capture's own layout: a mock run with another kernel
    # config ring size has another l1_unreserved_base, while the system part brings only Ethernet images, the router
    # init and the host log, none of which depend on it; the full mesh's bundle keeps the program capture's
    # system.json. A submesh's bundle takes the system part's system.json, so there it must still match.)
    lb_m, lb_s = sm.pop("l1_unreserved_base", None), ss.pop("l1_unreserved_base", None)
    if lb_m != lb_s:
        rep["notes"].append(f"l1_unreserved_base {lb_m} (programs) vs {lb_s} (system part): the programs kept")
        print(f"ASSEMBLE note: l1_unreserved_base {lb_m} (programs) differs from the system part ({lb_s}): the programs kept")
    sub_ids = None
    harv_only = False
    if sm != ss:
        # (a system part of the same chips and links whose Tensix harvesting differs, e.g. a ttsim
        # system with other fused columns: the program capture's chips are kept, the host log filtered below)
        strip = lambda s_: {**{k: v for k, v in s_.items() if k != "devices"},  # noqa: E731
                            "devices": sorted(({k: v for k, v in d.items() if k not in ("harvesting_mask", "worker_grid",
                                                "workers")} for d in s_.get("devices", [])), key=lambda d: d["id"])}
        harv_only = strip(sm) == strip(ss) and bool(sm.get("devices"))
    if sm != ss and harv_only:
        hm = {d["id"]: d["harvesting_mask"] for d in sm["devices"]}
        hs = {d["id"]: d["harvesting_mask"] for d in ss["devices"]}
        rep["notes"].append(f"harvesting differs (programs {hm}, system part {hs}): the program capture's chips kept, "
                            f"the host log's Tensix records filtered to its workers")
        print(f"ASSEMBLE harvesting differs (programs {hm}, system part {hs}): the program capture's chips kept")
    elif sm != ss:
        # a no-device capture of a submesh of the system (the mesh opened whole as the device capture's, a submesh run:
        # system.json lists the submesh's devices): each of its devices must be the system's device of the same id;
        # the bundle is then the whole system (its system.json), the chips outside the submesh idle with the device
        # capture's Tensix init images
        by_id = {d["id"]: d for d in ss.get("devices", [])}
        same = all(by_id.get(d["id"]) == d for d in sm.get("devices", [])) and             all(sm.get(k) == ss.get(k) for k in set(sm) | set(ss) if k not in ("devices", "mesh_shape"))
        if not (same and sm.get("devices")):
            diff = [k for k in set(sm) | set(ss) if sm.get(k) != ss.get(k)]
            print(f"ASSEMBLE STOP: the systems differ ({diff})")
            return 2
        if lb_m != lb_s:
            print(f"ASSEMBLE STOP: a submesh capture with another l1_unreserved_base ({lb_m} vs {lb_s})")
            return 2
        sub_ids = {d["id"] for d in sm["devices"]}
        rep["notes"].append(f"submesh {sm.get('mesh_shape')} of {ss.get('mesh_shape')}: devices {sorted(sub_ids)}")
        print(f"ASSEMBLE submesh {sm.get('mesh_shape')} (devices {sorted(sub_ids)}) of the system {ss.get('mesh_shape')}")

    # the no-device capture's files
    n_link = 0
    for p in dm.iterdir():
        if p.name.startswith(("program_", "bin_", "l1_init_", "rta_")) or p.name in ("seq.jsonl", "rta.tgz", "system.json"):
            if p.name.startswith("l1_init_eth_") or (sub_ids is not None and p.name == "system.json"):
                continue
            link(p, od / p.name)
            n_link += 1
    # the device capture's system part
    n_sys = 0
    for p in ds.iterdir():
        if harv_only and p.name in ("hostlog.bin", "hostlog.bin.gz"):
            n_kept, n_drop = filter_hostlog(p, od / "hostlog.bin.gz", sm, ss)
            rep["hostlog_filtered"] = {"kept": n_kept, "dropped_tensix_workers_not_in_programs": n_drop}
            print(f"ASSEMBLE host log: {n_kept} records kept, {n_drop} Tensix records to the system part's workers that "
                  f"the program capture's chip has not dropped")
            n_sys += 1
        elif p.name.startswith("l1_init_eth_") and p.suffix == ".bin" and not args.keep_base_fw:
            (od / p.name).write_bytes(basefw.strip(p.read_bytes()))  # (the base firmware -> the stub)
            n_sys += 1
        elif p.name.startswith("l1_init_eth_") or p.name in ("hostlog.bin", "hostlog.bin.gz"):
            link(p, od / p.name)
            n_sys += 1
        elif sub_ids is not None and (p.name == "system.json" or (
                p.name.startswith("l1_init_") and p.name[8:-4].isdigit() and int(p.name[8:-4]) not in sub_ids
                and not (od / p.name).exists())):  # (a mock opens the whole mesh: it has them, kept)
            link(p, od / p.name)  # (the whole system, and the idle chips' Tensix init images)
            n_sys += 1
    for sub in ("disasm", "elf", "soc"):
        if (ps / sub).exists():
            link(ps / sub, out / sub)
    rep["linked"] = {"programs": n_link, "system": n_sys}
    print(f"ASSEMBLE linked {n_link} files of the no-device capture, {n_sys} of the device's system part")

    if not args.snaps:
        # no device run to carry snapshots from (a new model): the no-device capture's own snapshots (what the host
        # wrote: positions, page tables, small inputs) unless --own off; without them the control data reads zeros
        n_own = 0
        if args.own != "off":
            for p in dm.glob("snap_*.bin"):
                link(p, od / p.name)
                n_own += 1
        rep["own_snapshots"] = n_own
        (out / "assembled.json").write_text(json.dumps(rep, indent=1))
        print(f"ASSEMBLE no device snapshots asked: the no-device capture's own {n_own} linked")
        return 0

    pd = Path(args.snaps)
    dd = pd / "dump"
    seq_o, seq_n = seq(dd), seq(dm)
    progs_o, progs_n = programs(dd), programs(dm)
    rta_o, rta_n = Rta(dd), Rta(dm)
    sig_o = [signature(e, progs_o) for e in seq_o]
    sig_n = [signature(e, progs_n) for e in seq_n]
    sm_ = difflib.SequenceMatcher(None, sig_o, sig_n, autojunk=False)
    pairs = []  # (old index, new index)
    for blk in sm_.get_matching_blocks():
        pairs += [(blk.a + j, blk.b + j) for j in range(blk.size)]
    old_of = {b: a for a, b in pairs}
    rep["enqueues"] = {"old": len(seq_o), "new": len(seq_n), "aligned": len(pairs)}
    print(f"ASSEMBLE enqueues: old {len(seq_o)}, new {len(seq_n)}, aligned by kernel names {len(pairs)}")

    # the addresses the old snapshots hold (any device: a mesh buffer has one address on every chip)
    old_addrs = set()
    for e in seq_o:
        for (k, d, x, y, a), _ in read_snap(dd / f"snap_{e['n']}.bin"):
            old_addrs.add((k, a))
    addr_vals = {a for _, a in old_addrs}
    # L1 records carry the bank offset in the address (an interleaved L1 buffer's bank on core x, y): the args hold
    # the buffer's base; translate by base and keep the record's offset from it
    votes = collections.defaultdict(collections.Counter)
    n_same_prog = 0
    for a_i, b_i in pairs:
        eo, en = seq_o[a_i], seq_n[b_i]
        ro, rn = rta_o.get(eo["n"]), rta_n.get(en["n"])
        if ro is None or rn is None:
            continue
        for xo, xn, go, gn in zip(eo["ranges"], en["ranges"], ro["ranges"], rn["ranges"]):
            po, pn = progs_o.get(xo["pid"]), progs_n.get(xn["pid"])
            if po is None or pn is None or po[0] != pn[0]:
                continue
            for cto, ctn in zip(po[1], pn[1]):  # compile-time args, kernel by kernel (same kernel order)
                if len(cto) == len(ctn):
                    for u, v in zip(cto, ctn):
                        if u in addr_vals:
                            votes[u][v] += 1
            n_same_prog += 1
            ko, kn = go.get("kernels", {}), gn.get("kernels", {})
            # kernels by name (ids may differ between the runs)
            byname_n = {pn[2][kid]: v for kid, v in kn.items() if kid in pn[2]}
            for kid, vo in ko.items():
                vn = byname_n.get(po[2].get(kid))
                if vn is None:
                    continue
                for core, args_o in vo.get("rt", {}).items():
                    args_n = vn.get("rt", {}).get(core)
                    if not args_n or len(args_n) != len(args_o):
                        continue
                    for u, v in zip(args_o, args_n):
                        if u in addr_vals:
                            votes[u][v] += 1
                co, cn = vo.get("crt", []), vn.get("crt", [])
                if len(co) == len(cn):
                    for u, v in zip(co, cn):
                        if u in addr_vals:
                            votes[u][v] += 1
    tr, conflicts = {}, []
    for u, c in votes.items():
        (v, nv), *rest = c.most_common()
        tr[u] = v
        if rest:
            conflicts.append([u, dict(c)])
    moved = sum(1 for u, v in tr.items() if u != v)
    rep["translation"] = {"addresses_in_old_snapshots": len(addr_vals), "translated": len(tr), "moved": moved,
                          "conflicts": conflicts[:20], "n_conflicts": len(conflicts), "same_program_ranges": n_same_prog}
    print(f"ASSEMBLE addresses: {len(addr_vals)} in the old snapshots, {len(tr)} seen in aligned programs' args "
          f"({moved} moved), {len(conflicts)} with conflicting votes")

    def translate(a: int):
        if a in tr:
            return tr[a]
        if moved == 0:
            return a  # nothing moved: the designs share the allocations
        return None

    last = {}  # (kind, dev, x, y, new addr) -> data: the old run's latest contents of each translated buffer
    n_written = n_dropped = n_built = n_own = n_own_new = 0
    for b_i, en in enumerate(seq_n):
        a_i = old_of.get(b_i)
        recs = []
        if a_i is not None:
            for (k, d, x, y, a), data in read_snap(dd / f"snap_{seq_o[a_i]['n']}.bin"):
                na = translate(a)
                if na is None:
                    n_dropped += 1
                    continue
                key = (k, d, x, y, na)
                last[key] = data
                recs.append((key, data))
        else:
            # an enqueue of the new design only: the translated buffers its args point at, as last seen
            rn = rta_n.get(en["n"]) or {"ranges": []}
            vals = set()
            for g in rn["ranges"]:
                for v in g.get("kernels", {}).values():
                    for args_ in v.get("rt", {}).values():
                        vals.update(args_)
                    vals.update(v.get("crt", []))
            for key, data in last.items():
                if key[4] in vals:
                    recs.append((key, data))
            n_built += 1
        own = dict(read_snap(dm / f"snap_{en['n']}.bin")) if args.own != "off" else {}
        if own:
            merged = dict(recs)
            n_own += sum(1 for key in own if key in merged)
            n_own_new += sum(1 for key in own if key not in merged)
            for key, data in own.items():
                if args.own == "win" or key not in merged:
                    merged[key] = data
            recs = list(merged.items())
        n_written += write_snap(od / f"snap_{en['n']}.bin", recs)
    rep["snapshots"] = {"records_written": n_written, "records_dropped_untranslated": n_dropped,
                        "enqueues_built_from_last_contents": n_built, "own_records_over_carried": n_own,
                        "own_records_added": n_own_new}
    print(f"ASSEMBLE snapshots: {n_written} records written, {n_dropped} dropped (untranslated), "
          f"{n_built} new-only enqueues built from the latest contents; the new run's own records ({args.own}): {n_own} "
          f"where a carried-over one exists, {n_own_new} where none")
    (out / "assembled.json").write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
