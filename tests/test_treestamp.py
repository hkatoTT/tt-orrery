"""The tree check (orrery/treestamp.py), without the engine: a small tree in a temporary directory, a stand-in for
the library; and, when this tree's own library carries the digest, that it is this tree's."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orrery import treestamp  # noqa: E402


class _Fn:
    def __init__(self, v):
        self.v = v

    def __call__(self):
        return self.v.encode()


def _lib(digest):
    L = types.SimpleNamespace()
    if digest is not None:
        L.orrery_source_digest = _Fn(digest)
    return L


def _tree(root: Path) -> None:
    for rel, text in [("engine/src/a.cpp", "int a;\n"), ("engine/src/a.h", "int b;\n"), ("engine/gen/gen_tables.py", "#\n"),
                      ("engine/data/bh/tile_regs.json", "{}"), ("engine/data/bh/tensix_isa.json", "{}"),
                      ("engine/data/bh/tensix_regs.json", "{}"), ("engine/data/bh/chip.json", "{}"),
                      ("orrery/x.py", "X = 1\n"), ("orrery/new.py", "Y = 1\n")]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


class TreeStamp(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name).resolve()
        _tree(self.root)
        self.own = str(self.root / "engine" / "build" / "liborrery.so")
        os.environ.pop("ORRERY_TREE_CHECK", None)

    def tearDown(self):
        self.td.cleanup()
        sys.modules.pop("_treestamp_test_mod", None)

    def chk(self, L, path=None, explicit=False):
        return treestamp.check(L, path or self.own, explicit, root=self.root)

    def test_library_digest(self):
        d = treestamp.cpp_digest(self.root / "engine")
        self.assertIn("built from this tree's C++", self.chk(_lib(d))[-1])
        (self.root / "engine/src/._a.cpp").write_text("junk")  # (a macOS tar's AppleDouble file: not a source)
        self.assertEqual(treestamp.cpp_digest(self.root / "engine"), d)
        (self.root / "engine/src/a.h").write_text("int c;\n")  # a C++ change without a rebuild
        with self.assertRaises(treestamp.TreeMismatch):
            self.chk(_lib(d))
        self.assertIn("not checked", self.chk(_lib(d), "/elsewhere/liborrery.so", explicit=True)[-1])
        with self.assertRaises(treestamp.TreeMismatch):  # (a ORRERY_LIB naming this tree's own library is checked)
            self.chk(_lib(d), self.own, explicit=True)
        self.assertIn("not checked", self.chk(_lib(d), str(self.root / "engine/build/liborrery.so.old"), explicit=True)[-1])
        self.assertIn("before the source digest", self.chk(_lib(None))[-1])  # (an old library, no stamp)
        os.environ["ORRERY_TREE_CHECK"] = "0"
        self.assertEqual(self.chk(_lib(d)), ["skipped (ORRERY_TREE_CHECK=0)"])

    def test_exported_tree(self):
        st = treestamp.write_stamp(self.root, "f" * 40)
        d = st["cpp"]
        self.assertIn("as exported", self.chk(_lib(d))[0])
        with self.assertRaises(treestamp.TreeMismatch):  # an exported tree's library must carry the digest
            self.chk(_lib(None))
        (self.root / "orrery/x.py").write_text("X = 2\n")  # a file copied from another commit
        with self.assertRaises(treestamp.TreeMismatch) as e:
            self.chk(_lib(d))
        self.assertIn("orrery/x.py differs", str(e.exception))
        (self.root / "orrery/x.py").write_text("X = 1\n")
        (self.root / "orrery/extra.py").write_text("Z = 1\n")  # a file the commit does not have
        self.chk(_lib(d))  # (not loaded: no matter)
        m = types.ModuleType("_treestamp_test_mod")
        m.__file__ = str(self.root / "orrery/extra.py")
        sys.modules["_treestamp_test_mod"] = m
        with self.assertRaises(treestamp.TreeMismatch) as e:
            self.chk(_lib(d))
        self.assertIn("orrery/extra.py loaded but not in the exported tree", str(e.exception))

    def test_this_tree(self):
        from orrery import carrier  # noqa: PLC0415

        path = os.environ.get("ORRERY_LIB") or str(carrier._ENGINE / "build" / (
            "liborrery.dylib" if os.uname().sysname == "Darwin" else "liborrery.so"))
        if not Path(path).exists():
            self.skipTest("no library built here")
        import ctypes  # noqa: PLC0415

        have = treestamp.lib_digest(ctypes.CDLL(path))
        if have is None:
            self.skipTest("the library predates the digest")
        if os.environ.get("ORRERY_LIB") and not str(Path(path).resolve()).startswith(str(carrier._ENGINE.resolve())):
            self.skipTest("ORRERY_LIB from another tree")
        self.assertEqual(have, treestamp.cpp_digest(carrier._ENGINE, have.split(":")[0]))


if __name__ == "__main__":
    unittest.main()
