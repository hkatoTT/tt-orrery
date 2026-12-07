#!/usr/bin/env python3
"""Put the calibration benches into a tt-metal tree, or take them out (calib/device/README.md).

    python3 calib/device/install.py <tree> [--dir tests/orrery_calib] [--benches cpidiv,noclat|all]
    python3 calib/device/install.py <tree> --remove [--dir ..]
    python3 calib/device/install.py <tree> --check [--dir ..]      what would be written, nothing written

The files (calib/device/files) are written for the default install directory, tests/orrery_calib (the package
tests.orrery_calib: calib_common.py for the mesh, fabric and L1 settings, env-overridable, and _trace.py). On the way in
two rewrites adapt them: another --dir replaces that path and package name, and the fixed output directory
/tmp/orrery_calib becomes $ORRERY_CALIB_OUT (default /tmp/orrery_calib). Nothing else of the tree changes: no C++, no
build. A manifest
(<dir>/.orrery_calib_manifest.json) records every file written with its digest; --remove deletes exactly those whose
content is unchanged (a file changed since is kept and named). A file already at a destination with other content and
not in the manifest stops the install (someone else's file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = HERE / "files"
MANIFEST = ".orrery_calib_manifest.json"
DEF_DIR = "tests/orrery_calib"
DEF_PKG = DEF_DIR.replace("/", ".")
OUT_FIXED = 'Path("/tmp/orrery_calib")'


def rewrite(text: str, dirpath: str) -> str:
    d = dirpath.strip("/")
    text = text.replace(DEF_PKG, d.replace("/", ".")).replace(DEF_DIR, d)
    text = text.replace(OUT_FIXED, 'Path(os.environ.get("ORRERY_CALIB_OUT", "/tmp/orrery_calib"))')
    return text


def bench_files(names: list[str]) -> list[str]:
    spec = json.loads((HERE / "benches.json").read_text())["benches"]
    out = {"calib_common.py", "_trace.py", "__init__.py"}
    for n in names:
        for f in spec[n]["files"]:
            out.add(f)
    return sorted(out)


def digest(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", type=Path)
    ap.add_argument("--dir", default="tests/orrery_calib")
    ap.add_argument("--benches", default="all")
    ap.add_argument("--remove", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not (a.tree / "tt_metal").is_dir():
        sys.exit(f"{a.tree} is not a tt-metal tree (no tt_metal/)")
    dest = a.tree / a.dir
    man_path = dest / MANIFEST
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    if a.remove:
        kept = []
        for rel, d in sorted(man.items()):
            p = dest / rel
            if not p.exists():
                continue
            if digest(p.read_bytes()) != d:
                kept.append(rel)
                continue
            p.unlink()
        if kept:
            print("KEPT (changed since the install): " + ", ".join(kept))
            man_path.write_text(json.dumps({k: man[k] for k in kept}, indent=1))
        else:
            man_path.unlink(missing_ok=True)
            for sub in (dest / "kernels", dest / "__pycache__", dest):
                if sub.is_dir() and not any(p for p in sub.iterdir() if p.name != "__pycache__"):
                    for q in sub.glob("__pycache__/*"):
                        q.unlink()
                    if (sub / "__pycache__").is_dir():
                        (sub / "__pycache__").rmdir()
                    sub.rmdir()
        print(f"removed {len(man) - len(kept)} files from {dest}")
        return
    spec = json.loads((HERE / "benches.json").read_text())["benches"]
    names = list(spec) if a.benches == "all" else a.benches.split(",")
    todo = []
    for rel in bench_files(names):
        src = FILES / rel
        data = b"" if rel == "__init__.py" and not src.exists() else src.read_bytes()
        if rel.endswith(".py"):
            data = rewrite(data.decode(), a.dir).encode()
        p = dest / rel
        if p.exists() and digest(p.read_bytes()) != digest(data) and rel not in man:
            sys.exit(f"STOP: {p} exists with other content and is not ours (not in {MANIFEST})")
        todo.append((rel, p, data))
    if a.check:
        for rel, p, data in todo:
            print(f"{'replace' if p.exists() else 'new':8s} {p} ({len(data)} B)")
        return
    for rel, p, data in todo:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        man[rel] = digest(data)
    man_path.write_text(json.dumps(man, indent=1))
    print(f"installed {len(todo)} files into {dest} (benches: {', '.join(names)}); remove with --remove")


if __name__ == "__main__":
    main()
