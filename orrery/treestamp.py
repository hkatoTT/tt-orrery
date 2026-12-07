"""Which code an orrery tree runs: its library's C++ sources and, in a tree exported whole from git, every file.

Two checks, made once a process when the library is loaded (carrier.lib(); orrery_screen makes them at its start too):

- **The library against the tree's C++.** `make -C engine` bakes a digest of the sources it compiles (engine/src, the table
  generator and its chip's tables: cpp_inputs) into the library (`orrery_source_digest()`). The tree's own library (no
  ORRERY_LIB, or an ORRERY_LIB naming that same file: engine/build or engine/build-par) must carry this tree's digest: a library
  left from before a C++ change, or built in another tree and copied in, stops here. Any other library named by
  ORRERY_LIB (another tree's, a copy kept for a comparison) is the caller's choice and is not checked; a library built
  before the digest existed is not checked either, except in an exported tree.
- **An exported tree** (ORRERY_TREE.json at its root, written by the tree export): every file it lists must be
  as exported, no module of the process may come from a file under the tree it does not list, and the tree's own
  library must carry the digest. Some files copied from another commit (e.g. the approximate mode's files over a tree whose
  ring.py and library are older) stop here.

ORRERY_TREE_CHECK=0 skips both. Nothing here changes a value a run gives.

As a script (the Makefile runs it with the system's python3; it imports nothing of orrery):
  treestamp.py cpp-source <orrery dir> <chip> <out.cpp>   the digest as a C++ source (written only when it changes)
  treestamp.py check [<tree root>]                      both checks, with what was found (loads the library)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

STAMP = "ORRERY_TREE.json"
REPO = Path(__file__).resolve().parents[1]


class TreeMismatch(RuntimeError):
    pass


def cpp_inputs(orrery_dir: Path, chip: str = "bh") -> list[str]:
    """The files the library is compiled from, relative to engine/ (the Makefile's sources and table inputs)."""
    src = sorted(p.name for p in (orrery_dir / "src").iterdir() if p.suffix in (".cpp", ".h") and not p.name.startswith("."))
    # (not "._x.cpp": the AppleDouble files a macOS tar leaves; nothing compiles them)
    return ([f"src/{n}" for n in src] + ["gen/gen_tables.py"]
            + [f"data/{chip}/{n}.json" for n in ("tile_regs", "tensix_isa", "tensix_regs", "chip")])


def cpp_digest(orrery_dir: Path, chip: str = "bh") -> str:
    h = hashlib.blake2b(digest_size=16)
    for rel in cpp_inputs(orrery_dir, chip):
        b = (orrery_dir / rel).read_bytes()
        h.update(rel.encode() + b"\0" + str(len(b)).encode() + b"\0" + b)
    return f"{chip}:{h.hexdigest()}"


def file_digest(path: Path) -> str | None:
    try:
        return hashlib.blake2b(path.read_bytes(), digest_size=16).hexdigest()
    except OSError:
        return None


def write_stamp(root: Path, commit: str, chip: str = "bh") -> dict:
    """ORRERY_TREE.json for a tree exported whole (every file under root, the stamp itself left out)."""
    files = {}
    for dirpath, _dirs, names in os.walk(root):
        for n in names:
            p = Path(dirpath) / n
            rel = p.relative_to(root).as_posix()
            if rel != STAMP and not p.is_symlink():
                files[rel] = file_digest(p)
    stamp = {"commit": commit, "cpp": cpp_digest(root / "engine", chip), "files": dict(sorted(files.items()))}
    (root / STAMP).write_text(json.dumps(stamp, indent=0) + "\n")
    return stamp


def lib_digest(L) -> str | None:
    f = getattr(L, "orrery_source_digest", None)
    if f is None:
        return None
    import ctypes  # noqa: PLC0415

    f.restype, f.argtypes = ctypes.c_char_p, []
    return f().decode()


def _inside(p: Path, d: Path) -> bool:
    try:
        p.relative_to(d)
        return True
    except ValueError:
        return False


def check(L, lib_path: str, explicit: bool, root: Path = REPO) -> list[str]:
    """Raise TreeMismatch when the tree runs code it was not made of (the module's docstring); else what was checked."""
    if os.environ.get("ORRERY_TREE_CHECK", "1") == "0":
        return ["skipped (ORRERY_TREE_CHECK=0)"]
    root = root.resolve()
    orrery = root / "engine"
    said = []
    stamp = None
    sp = root / STAMP
    if sp.exists():
        stamp = json.loads(sp.read_text())
        bad = [(f, "missing" if file_digest(root / f) is None else "differs") for f, d in stamp["files"].items()
               if file_digest(root / f) != d]
        foreign = sorted({str(Path(m.__file__).resolve().relative_to(root)) for m in list(sys.modules.values())
                          if getattr(m, "__file__", None) and _inside(Path(m.__file__).resolve(), root)
                          and Path(m.__file__).resolve().relative_to(root).as_posix() not in stamp["files"]
                          and "__pycache__" not in m.__file__})
        if bad or foreign:
            lines = [f"  {f} {why}" for f, why in bad[:8]] + (["  .."] if len(bad) > 8 else [])
            lines += [f"  {f} loaded but not in the exported tree" for f in foreign[:8]]
            raise TreeMismatch(
                f"orrery tree {root} was exported whole from commit {stamp['commit'][:10]} ({STAMP}), but now:\n"
                + "\n".join(lines) + "\nA partial copy mixes code of two commits. Bring the whole tree to one "
                "commit and rebuild its library; ORRERY_TREE_CHECK=0 skips this check.")
        said.append(f"tree: commit {stamp['commit'][:10]}, {len(stamp['files'])} files as exported")
    own = not explicit or Path(lib_path).resolve() in {(orrery / b / f"liborrery.{x}").resolve() for b in ("build", "build-par")
                                                       for x in ("so", "dylib")}
    if not own:
        said.append(f"library: {lib_path} (ORRERY_LIB names another library: not checked)")
        return said
    have = lib_digest(L)
    if have is None:
        if stamp is not None:
            raise TreeMismatch(f"orrery tree {root} is an exported tree ({STAMP}) but its library {lib_path} was built "
                               "before the source digest: rebuild it (make -C engine; on Linux e.g. CXX=clang++-20); "
                               "ORRERY_TREE_CHECK=0 skips this check.")
        said.append(f"library: {lib_path} (built before the source digest: not checked)")
        return said
    if not (orrery / "src").is_dir():
        said.append(f"library: digest {have} (no C++ sources here)")
        return said
    want = cpp_digest(orrery, have.split(":")[0])
    if have != want:
        raise TreeMismatch(f"the library {lib_path} was built from other C++ sources than this tree's ({have} against "
                           f"{want} of {orrery}): rebuild it (make -C engine; on Linux e.g. CXX=clang++-20), or name another "
                           "library with ORRERY_LIB on purpose; ORRERY_TREE_CHECK=0 skips this check.")
    said.append(f"library: {lib_path}, built from this tree's C++ ({have})")
    return said


def _cpp_source(orrery_dir: str, chip: str, out: str) -> None:
    text = ("// generated by orrery/treestamp.py (make): the digest of the C++ sources this library is built from\n"
            f'extern "C" const char* orrery_source_digest() {{ return "{cpp_digest(Path(orrery_dir), chip)}"; }}\n')
    o = Path(out)
    if not o.exists() or o.read_text() != text:
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(text)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "cpp-source":
        _cpp_source(*sys.argv[2:5])
    elif len(sys.argv) in (2, 3) and sys.argv[1] == "check":
        r = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else REPO
        sys.path.insert(0, str(r))
        from orrery import carrier  # noqa: PLC0415

        carrier.lib()
        for line in carrier.TREE_CHECK:
            print(line)
    else:
        sys.exit(__doc__.split("As a script")[1])
