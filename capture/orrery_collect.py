#!/usr/bin/env python3
"""orrery: gather what the timing simulator needs from one capture run, next to its program dump.

    python3 capture/orrery_collect.py OUT TREE [--keep-base-fw]

OUT is the capture's directory, TREE the tt-metal tree the run used (its kernel and firmware builds, its SFPI
toolchain, its SoC descriptors).  OUT/dump/program_<id>.json (+ bin_*.bin, l1_static_*.bin, seq.jsonl, rta_<n>.json,
snap_<n>.bin, hostlog.bin, system.json) were written by tt-metal's program dump (capture/tt-metal/program-dump.patch:
TT_METAL_PROGRAM_DUMP=OUT/dump, TT_METAL_PROGRAM_DUMP_SEQ=1, TT_METAL_PROGRAM_DUMP_HOSTLOG=1,
TT_METAL_PROGRAM_DUMP_SNAP=1), and the device profiler's logs, when the run had the profiler on, are under OUT/prof.
This copies, under OUT/:
  elf/kernels/<full name>/<processor>/...   every kernel ELF the JSON names (the files on disk, before the loader's
                                            XIP transform; the packed images are the dump's bin_*.bin)
  elf/firmware/...                          the device's firmware output root (brisc / ncrisc / trisc0-2 ELFs)
  disasm/<name>.txt                         objdump -d -t of each ELF with the tree's SFPI toolchain (when found)
  prof/profile_log_device_<i>.csv.gz        the device profile, only the dumped device's rows (header lines kept)
  prof/cpp_device_perf_report_<i>.csv.gz    the per-op report, only the dumped device's rows
  soc/                                      the Blackhole SoC descriptor(s)
  manifest.json                             what was copied, sizes, the tree's HEAD, the objdump used
The active Ethernet cores' images (dump/l1_init_eth_*.bin) are rewritten with the Ethernet base firmware replaced by
the stub (orrery.basefw, docs/capture.md section 7) unless --keep-base-fw.
Many chips: every device's profile rows when the dump has every device's programs (system.json);
the fabric routers' kernel ELFs (the kernel root's newest fabric_erisc_router builds: the routers are launched by the
host, so no program JSON names them); a summary of dump/hostlog.bin (records by kind), which is then gzipped.
Prints a short summary.  Never fails the job: problems are listed in the manifest and printed.
"""

import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orrery import basefw  # noqa: E402


def main():
    keep_base_fw = "--keep-base-fw" in sys.argv
    out, tree = [a for a in sys.argv[1:] if a != "--keep-base-fw"][:2]
    man = {"programs": [], "copied": [], "missing": [], "problems": []}
    try:
        man["tree_head"] = subprocess.run(["git", "-C", tree, "log", "--oneline", "-1"], capture_output=True,
                                          text=True).stdout.strip()
        man["tree_status"] = subprocess.run(["git", "-C", tree, "status", "--short"], capture_output=True,
                                            text=True).stdout.strip().splitlines()[:40]
    except Exception as e:  # noqa: BLE001
        man["problems"].append(f"git: {e}")
    objdump = None
    for cand in glob.glob(os.path.join(tree, "runtime/sfpi/compiler/bin/*objdump")):
        objdump = cand
        break
    man["objdump"] = objdump
    elf_dir = os.path.join(out, "elf")
    dis_dir = os.path.join(out, "disasm")
    os.makedirs(elf_dir, exist_ok=True)
    os.makedirs(dis_dir, exist_ok=True)
    elfs = set()
    fw_roots = set()
    for jp in sorted(glob.glob(os.path.join(out, "dump", "program_*.json"))):
        try:
            d = json.load(open(jp))
        except Exception as e:  # noqa: BLE001
            man["problems"].append(f"{jp}: {e}")
            continue
        names = [k["full_name"] for k in d.get("kernels", [])]
        man["programs"].append({"file": os.path.basename(jp), "kernels": names, "errors": d.get("errors", [])})
        build = d.get("build", {})
        if build.get("firmware_root"):
            fw_roots.add(build["firmware_root"])
        kroot = build.get("kernel_root", "")
        for k in d.get("kernels", []):
            for b in k.get("binaries", []):
                if b.get("elf"):
                    elfs.add((kroot, b["elf"]))
    for kroot, e in sorted(elfs):
        rel = os.path.relpath(e, kroot) if kroot and e.startswith(kroot) else os.path.basename(e)
        dst = os.path.join(elf_dir, "kernels", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(e):
            shutil.copy2(e, dst)
            man["copied"].append(dst)
            # the whole kernel output dir of this processor (the .elf and its siblings: map files, etc.)
            for sib in glob.glob(os.path.join(os.path.dirname(e), "*")):
                if os.path.isfile(sib) and os.path.getsize(sib) < 8 << 20:
                    shutil.copy2(sib, os.path.join(os.path.dirname(dst), os.path.basename(sib)))
        else:
            man["missing"].append(e)
    # the fabric routers' ELFs (the host launches them through slow dispatch: no program JSON names them); the
    # kernel root's builds whose name has fabric_erisc_router, newest first (a few: the cache keeps older configs)
    kroots = {k for k, _ in elfs if k}
    for jp in glob.glob(os.path.join(out, "dump", "program_*.json"))[:1]:
        try:
            kroots.add(json.load(open(jp)).get("build", {}).get("kernel_root", ""))
        except Exception:  # noqa: BLE001
            pass
    routers = []
    for kroot in sorted(k for k in kroots if k and os.path.isdir(k)):
        for d in os.listdir(kroot):
            if "fabric_erisc_router" in d or "fabric_router" in d:
                for dp, _, fs in os.walk(os.path.join(kroot, d)):
                    for f in fs:
                        if f.endswith(".elf"):
                            routers.append((os.path.getmtime(os.path.join(dp, f)), kroot, os.path.join(dp, f)))
    routers.sort(reverse=True)
    man["router_elfs"] = [e for _, _, e in routers[:24]]
    for _, kroot, e in routers[:24]:
        rel = os.path.relpath(e, kroot)
        dst = os.path.join(elf_dir, "kernels", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        for sib in glob.glob(os.path.join(os.path.dirname(e), "*")):
            if os.path.isfile(sib) and os.path.getsize(sib) < 8 << 20:
                shutil.copy2(sib, os.path.join(os.path.dirname(dst), os.path.basename(sib)))
        man["copied"].append(dst)
    for fw in sorted(fw_roots):
        dst = os.path.join(elf_dir, "firmware")
        if os.path.isdir(fw):
            shutil.copytree(fw, dst, dirs_exist_ok=True)
            man["copied"].append(dst)
        else:
            man["missing"].append(fw)
    # disassembly of every ELF copied
    if objdump:
        for e in glob.glob(os.path.join(elf_dir, "**", "*.elf"), recursive=True):
            name = os.path.relpath(e, elf_dir).replace("/", "__")
            try:
                txt = subprocess.run([objdump, "-d", "-t", "-h", e], capture_output=True, text=True,
                                     timeout=120).stdout
                open(os.path.join(dis_dir, name + ".txt"), "w").write(txt)
            except Exception as ex:  # noqa: BLE001
                man["problems"].append(f"objdump {e}: {ex}")
    # the profile: only the dumped devices' rows (the run profiles every chip of the mesh)
    devs = set()
    for jp in glob.glob(os.path.join(out, "dump", "program_*.json")):
        try:
            d = json.load(open(jp))
            devs.add(str(d["device_id"]))
            devs.update(str(x) for x in d.get("devices", []))
        except Exception:  # noqa: BLE001
            pass
    try:  # a dump of every device (system.json): keep every device's rows
        sysd = json.load(open(os.path.join(out, "dump", "system.json")))
        if any(len(json.load(open(jp)).get("devices", [])) for jp in glob.glob(os.path.join(out, "dump", "program_*.json"))[:5]):
            devs.update(str(dv["id"]) for dv in sysd.get("devices", []))
        man["system_devices"] = len(sysd.get("devices", []))
    except Exception as e:  # noqa: BLE001
        man["problems"].append(f"system.json: {e}")
    man["profile_devices"] = sorted(devs)
    os.makedirs(os.path.join(out, "prof"), exist_ok=True)
    # os.walk, not glob: the profiler writes under a hidden directory (prof/.logs), which glob's ** skips
    found = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(out, "prof")) for f in fs]
    prof = sorted(f for f in found if os.path.basename(f) == "profile_log_device.csv")
    rep = sorted(f for f in found if os.path.basename(f) == "cpp_device_perf_report.csv")

    def keep_rows(src, dst, dev_col):
        kept = total = 0
        col = None
        with open(src, errors="replace") as f, gzip.open(dst, "wt") as g:
            for line in f:
                cells = [c.strip() for c in line.split(",")]
                if col is None:
                    g.write(line)  # the ARCH / CHIP_FREQ line and the column names
                    if dev_col in cells:
                        col = cells.index(dev_col)
                    continue
                total += 1
                if len(cells) > col and cells[col] in devs:
                    g.write(line)
                    kept += 1
        return kept, total

    for i, p in enumerate(prof):
        dst = os.path.join(out, "prof", f"profile_log_device_{i}.csv.gz")
        kept, total = keep_rows(p, dst, "PCIe slot")
        man["copied"].append(dst)
        man.setdefault("profiles", []).append({"src": p, "gz": dst, "bytes": os.path.getsize(p), "rows_kept": kept,
                                               "rows": total})
    for i, p in enumerate(rep):
        dst = os.path.join(out, "prof", f"cpp_device_perf_report_{i}.csv.gz")
        kept, total = keep_rows(p, dst, "DEVICE ID")
        man["copied"].append(dst)
        man.setdefault("reports", []).append({"src": p, "gz": dst, "rows_kept": kept, "rows": total})
    # the SoC descriptors
    soc = os.path.join(out, "soc")
    os.makedirs(soc, exist_ok=True)
    for y in glob.glob(os.path.join(tree, "tt_metal/soc_descriptors/blackhole*.yaml")):
        shutil.copy2(y, soc)
    # the host's accesses during the setup (host_setup_log.hpp): records by kind, then gzip
    hl = os.path.join(out, "dump", "hostlog.bin")
    if os.path.exists(hl):
        import struct
        counts, nbytes, nodata = {}, 0, 0
        with open(hl, "rb") as f:
            while True:
                h = f.read(20)
                if len(h) < 20:
                    break
                op, ct, chip, x, y, addr, ln = struct.unpack("<BBHHHQI", h)
                key = f"{op & 0x7F}{chr(ct)}"
                counts[key] = counts.get(key, 0) + 1
                if op & 0x80:
                    nodata += 1
                else:
                    f.seek(ln, 1)
                    nbytes += ln
        man["hostlog"] = {"bytes": os.path.getsize(hl), "data_bytes": nbytes, "records_without_data": nodata,
                          "by_kind": counts}
        subprocess.run(["gzip", "-f", hl])
        print(f"orrery_collect: hostlog {man['hostlog']}")
    if not keep_base_fw:  # (the Ethernet base firmware -> the stub)
        n_eth, n_held = basefw.strip_capture(out)
        man["eth_base_fw"] = {"images": n_eth, "replaced": n_held}
        print(f"orrery_collect: the Ethernet base firmware replaced by the stub in {n_held} of {n_eth} images")
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(f"orrery_collect: {len(man['programs'])} programs, {len(elfs)} kernel ELFs "
          f"({len(man['missing'])} missing), firmware roots {len(fw_roots)}, profiles {len(prof)} "
          f"(devices {','.join(sorted(devs)) or '-'}: {[(x['rows_kept'], x['rows']) for x in man.get('profiles', [])]}), "
          f"objdump {'yes' if objdump else 'no'}, problems {len(man['problems'])}")
    for p in man["programs"]:
        print(f"  {p['file']}: {', '.join(p['kernels'])}" + (f"  ERRORS {p['errors']}" if p.get("errors") else ""))
    for p in man["problems"][:10]:
        print(f"  problem: {p}")


if __name__ == "__main__":
    main()
