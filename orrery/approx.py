"""The approximate mode of a captured step (not the default): instead of simulating every program exactly, it composes
a captured multi-chip MoE decode / prefill step from sampled runs (the experts op sampled per mesh column, local ops on
one chip per harvest pattern). It is specialised to GLM-5.3-Flash-style steps. Its results are compared with the exact
mode, op by op and for the whole step.

The idea: a step repeats few kinds of enqueue (a 32-chip decode step: 868 enqueues, 133 kinds). Each kind is simulated
once (its first enqueue, on every chip of the system, exactly), and every later enqueue of the kind takes that run's
time on each chip; each chip's step is then composed as the dispatcher would (the next go `gap` after the last DONE).

The kind of an enqueue (`level`):
  "program"  the programs' signatures (their json and binaries, ids left out: orrery.capture._program_sig) per
             range: an enqueue whose runtime args or snapshots (addresses, positions, routing) differ takes the first
             one's time.
  "args"     also the runtime args' bytes of each range: only the snapshots (the data that steers control: routing,
             positions) and the state the earlier programs left may differ.

What the approximation leaves out: the differences of data and addresses between enqueues of one kind (the experts op's
routing per layer), and the context (what the earlier programs left in DRAM, the links and the routers; another
program before it in the reduced run).
"""

from __future__ import annotations

import bisect
import collections
import statistics
import time
from pathlib import Path

from .cache import default_timing
from .capture import Capture, MultiChip, snapshot_file
from .capture import run_sequence as _run_sequence
from .ring import CB_KEYS as _CB_KEYS


_FACTS_V = 1  # (the facts cache's format, checked when it is read: the signatures leave out the capture's target,
#              silicon or mock; dfab also from the kernel's ELF in the program's own capture when the disassembly is not
#              there; dunk, the kernels with neither; rtac / cbr, the dispatcher's per-program counts)


def _facts_compute(cap: Capture, prog) -> dict:
    """What the approximate mode reads of a program, from one parse of its json (prog_facts):
      sig / sig_noargs  capture._program_sig (but the capture's target, silicon or mock) and the same without the
                        kernels' runtime args (level "noargs": the
                        programs of one op whose args alone differ from layer to layer, e.g. W1's experts op: its
                        landing's tag and experts in its common args), each with the binaries by their contents' hash
                        (the same classes as _program_sig's shared image ids, and the same in every process)
      cores, groups     the cores and kernel groups (the dispatcher's preload cycles: run_approx dispatch)
      dfab              a kernel whose disassembly names the fabric (_disasm_fabric)
      dunk              the kernels with neither a disassembly nor an ELF to read (their fabric use unknown: taken as
                        local; e.g. a copy of an assembled no-device capture whose links were followed to the system
                        part's elf, without the mock's own kernels)
      kset, nb, bin     the kernel set and program_config's text offset and size (orrery.ring.waits)
      rtac, cbr         orrery.ring's rta_cores and cb_rects (dispatch_w_rta / dispatch_w_cb), which load_facts puts
                        back on the program from the cache: the composition and the runs ask them of every enqueue's
                        programs, and a lazy program would parse its json again for them)"""
    import hashlib  # noqa: PLC0415
    import json as _json  # noqa: PLC0415
    from .bundle import parse_core_ranges  # noqa: PLC0415
    from .capture import _SIG_DROP  # noqa: PLC0415
    d = prog.d
    # (sig leaves out what _program_sig does and the capture's target: a no-device mock's programs and a device
    # capture's, the same binaries, args and layout, align in run_approx base: a mock design on a device base)
    base = {k: v for k, v in d.items() if k not in _SIG_DROP and k != "target"}
    base["l1"] = {k: v for k, v in d.get("l1", {}).items() if k != "tensix_harvesting_mask"}
    base["bins"] = sorted((kid & 0xFFFF, b, hashlib.blake2b(v, digest_size=16).hexdigest())
                          for (kid, b), v in prog.bins.items())
    base["kernel_groups"] = [{f: (v if f != "kernel_ids" else [x & 0xFFFF for x in v]) for f, v in g.items()
                              if f != "launch_msg"} for g in d.get("kernel_groups", [])]
    full = dict(base, kernels=[{f: v for f, v in k.items() if f != "binaries"} for k in d.get("kernels", [])])
    na = dict(base, kernels=[{f: v for f, v in k.items() if f not in ("binaries", "runtime_args", "common_runtime_args")}
                             for k in d.get("kernels", [])])
    pc = d.get("program_config", {})
    from .ring import cb_rects, rta_cores  # noqa: PLC0415
    return {"sig": hashlib.sha256(_json.dumps(full, sort_keys=True).encode()).hexdigest(),
            "sig_noargs": hashlib.sha256(_json.dumps(na, sort_keys=True).encode()).hexdigest(),
            "cores": sum(len(parse_core_ranges(g["cores"])) for g in d.get("kernel_groups", [])),
            "groups": len(d.get("kernel_groups", [])) or 1, "dfab": _disasm_fabric(cap, prog),
            "dunk": sorted(_DISASM_UNKNOWN.get(id(prog), ())),
            "kset": "+".join(sorted({k["name"] for k in d.get("kernels", [])})),
            "nb": int(pc.get("kernel_text_offset", 0)), "bin": int(pc.get("kernel_text_size", 0)),
            "rtac": rta_cores(prog), "cbr": [list(r) for r in cb_rects(prog)]}


def _facts_memos(prog, fx: dict) -> None:
    """(load_facts) ring.rta_cores' and ring.cb_rects' memos on the program from its facts, as those functions keep
    them (the same counts, without parsing the json again)."""
    if "rtac" in fx and "_rta_cores_memo" not in prog.__dict__:
        prog.__dict__["_rta_cores_memo"] = int(fx["rtac"])
    if "cbr" in fx and "_cb_rects_memo" not in prog.__dict__:
        prog.__dict__["_cb_rects_memo"] = tuple(tuple(r) for r in fx["cbr"])


def _facts_stamp(prog) -> list:
    st = prog.path.stat()
    return [st.st_size, st.st_mtime_ns, len(prog.bins), sum(len(v) for v in prog.bins.values())]


def load_facts(cap: Capture) -> dict:
    """Every program's facts (prog_facts) at once: from ORRERY_CACHE_DIR's prog_facts.json where its stamp (the json's
    size and time, the binaries' count and bytes) is the program's, else from one parse each (written back). Returns
    {"cached", "parsed", "s"}. Values are the same either way."""
    import json as _json  # noqa: PLC0415
    import os  # noqa: PLC0415
    t0 = time.perf_counter()
    cdir = cap._orrery_cache_dir() if hasattr(cap, "_orrery_cache_dir") else None
    f = cdir / "prog_facts.json" if cdir else None
    disk = {}
    if f is not None and f.exists():
        try:
            disk = _json.loads(f.read_text())
        except (OSError, ValueError):
            disk = {}
        if disk.get("v") != _FACTS_V:
            disk = {}
    progs = disk.setdefault("progs", {})
    disk["v"] = _FACTS_V
    n_cached = n_parsed = 0
    for prog in cap.bundle.programs:
        if "_orrery_facts" in prog.__dict__:
            continue
        stamp = _facts_stamp(prog)
        hit = progs.get(prog.path.name)
        if hit is not None and hit.get("stamp") == stamp:
            prog.__dict__["_orrery_facts"] = hit["f"]
            _facts_memos(prog, hit["f"])
            n_cached += 1
            continue
        fx = _facts_compute(cap, prog)
        prog.__dict__["_orrery_facts"] = fx
        progs[prog.path.name] = {"stamp": stamp, "f": fx}
        n_parsed += 1
    if f is not None and n_parsed:
        tmp = f.with_suffix(f".{os.getpid()}")
        tmp.write_text(_json.dumps(disk))
        os.replace(tmp, f)
    return {"cached": n_cached, "parsed": n_parsed, "s": time.perf_counter() - t0}


def _rta_cores(prog) -> int:
    from .ring import rta_cores  # noqa: PLC0415

    return rta_cores(prog)


def _cb_cycles(prog, tm: dict) -> int:
    from .ring import cb_write_cycles  # noqa: PLC0415

    return cb_write_cycles(prog, tm)


def prog_facts(cap: Capture, prog) -> dict:
    """The program's facts (_facts_compute), kept on it: a lazy program lets its json go and reads it again when asked
    (bundle._PARSED_MAX), and the composition asks for every chip's range (without it, 170 of a 128-user decode
    composition's 195 s go to parsing the same programs' json again)."""
    fx = prog.__dict__.get("_orrery_facts")
    if fx is None:
        fx = _facts_compute(cap, prog)
        prog.__dict__["_orrery_facts"] = fx
    return fx


def enqueue_kind(cap: Capture, entry: dict, level: str = "program") -> tuple:
    out = []
    for rg in entry["ranges"]:
        sig = prog_facts(cap, cap.program(rg["pid"]))["sig_noargs" if level == "noargs" else "sig"]
        k = [tuple(rg["devices"]), sig]
        if level == "args":
            line = cap.rta_lines(entry["n"]).get(rg["pid"])
            k.append(line[0] if line else None)
        out.append(tuple(k))
    return tuple(sorted(out))


def align_kinds(base_kinds: list, design_kinds: list) -> dict:
    """{design index: base index} of the enqueues of the same kind in the two sequences aligned (difflib's longest
    matching blocks, no junk), None for a design enqueue with no counterpart (a changed or added op). A design
    capture's enqueue numbers move when it adds or drops an op; the kinds (binaries by content) do not."""
    import difflib  # noqa: PLC0415
    out = dict.fromkeys(range(len(design_kinds)))
    sm = difflib.SequenceMatcher(None, base_kinds, design_kinds, autojunk=False)
    for blk in sm.get_matching_blocks():
        for t in range(blk.size):
            out[blk.b + t] = blk.a + t
    return out


def ring_waits(cap: Capture, timing: dict | None = None) -> dict:
    """orrery.ring.waits(cap, cap.seq) with the programs' facts, kept under ORRERY_CACHE_DIR stamped with the
    sequence file, the programs' facts it reads and the ring model's values (the allocator's port runs a few seconds)."""
    import hashlib  # noqa: PLC0415
    import json as _json  # noqa: PLC0415
    import os  # noqa: PLC0415
    from . import ring as _ring  # noqa: PLC0415
    from . import ring_model as gd  # noqa: PLC0415
    model = gd.gap_model()
    timing, _ = _ring.resolve_allocator(cap, timing)  # (the device's trace allocator, as orrery_step: in the key too)
    seqf = cap.root / "dump" / "seq.jsonl"
    cdir = cap._orrery_cache_dir()
    f = cdir / "ring_waits.json" if cdir and seqf.exists() else None
    stamp = None
    if f is not None:
        st = seqf.stat()
        h = hashlib.blake2b(digest_size=16)
        tmr = timing or {}
        rk = {k: tmr[k] for k in ("dispatch_ring_w", "dispatch_ring_beam") if int(tmr.get(k, 0))}
        if rk.get("dispatch_ring_w"):  # (the write model's values: what ring.write_cycles reads)
            rk.update({k: tmr[k] for k in ("dispatch_w_base", "dispatch_w_core", "dispatch_w_group", "dispatch_w_bin_kb",
                                           "dispatch_w_rta") + _CB_KEYS
                       if k in tmr})
        h.update(_json.dumps([_ring.ring_bytes(cap)[0], model.w_us, model.dur_us, model.rate_kb_us, model.floor_us,
                              getattr(model, "default_dur_us", None)] + ([rk] if rk else []), sort_keys=True,
                             default=str).encode())
        for prog in cap.bundle.programs:
            fx = prog_facts(cap, prog)
            h.update(_json.dumps([prog.id, fx["nb"], fx["bin"], fx["kset"]]).encode())
        stamp = [st.st_size, st.st_mtime_ns, h.hexdigest()]
        if f.exists():
            try:
                d = _json.loads(f.read_text())
                if d.get("stamp") == stamp:
                    return {(n, dev): (ago, w) for n, dev, ago, w in d["w"]}
            except (OSError, ValueError):
                pass
    out, _ = _ring.waits(cap, cap.seq, info=lambda p_: prog_facts(cap, p_), timing=timing)
    if f is not None:
        tmp = f.with_suffix(f".{os.getpid()}")
        tmp.write_text(_json.dumps({"stamp": stamp, "w": [[n, dev, ago, w] for (n, dev), (ago, w) in out.items()]}))
        os.replace(tmp, f)
    return out


def enqueue_args(cap: Capture) -> dict:
    """{n: each range's runtime args digest by its devices} (capture.Capture.rta_lines' digests, hex), kept under
    ORRERY_CACHE_DIR stamped with the capture's rta.tgz (reading every enqueue's member is a few seconds)."""
    import json as _json  # noqa: PLC0415
    import os  # noqa: PLC0415
    cdir = cap._orrery_cache_dir()
    tgz = cap.root / "dump" / "rta.tgz"
    f = cdir / "enqueue_args.json" if cdir and tgz.exists() else None
    stamp = cap._rta_stamp() if f is not None else None
    if f is not None and f.exists():
        try:
            d = _json.loads(f.read_text())
            if d.get("stamp") == stamp and d.get("v") == 1:
                return {int(n): tuple((tuple(dv), dg) for dv, dg in v) for n, v in d["args"].items()}
        except (OSError, ValueError):
            pass
    out = {}
    for e in cap.seq:
        lines = cap.rta_lines(e["n"])
        out[e["n"]] = tuple(sorted((tuple(rg["devices"]), (lambda x: x.hex() if isinstance(x, bytes) else x)(
            (lines.get(rg["pid"]) or (None,))[0])) for rg in e["ranges"]))
    if f is not None:
        tmp = f.with_suffix(f".{os.getpid()}")
        tmp.write_text(_json.dumps({"v": 1, "stamp": stamp, "args": {str(n): [[list(dv), dg] for dv, dg in v]
                                                                      for n, v in out.items()}}))
        os.replace(tmp, f)
    return out


def base_plan(base_cap: Capture, design_cap: Capture, level: str = "program", strict: bool = True) -> dict:
    """What a design capture can take from a base design's runs (run_approx base): the two
    sequences aligned by kind (align_kinds), and
      map    {design n: base n} of the aligned enqueues (strict: also the same runtime args, each range's digest by its
             devices, and the same snapshot bytes: an enqueue of an unchanged kind that the design moved elsewhere in
             memory or fed other control data is taken as changed)
      pairs  {design n: base n} of a design enqueue of a changed kind and the base's enqueue it replaces (difflib's
             replace blocks of equal length, place by place): the base's window error is taken off it too
      pid    {(base n, base pid): (design n, design pid)} of the aligned enqueues' ranges (by their devices)
      stats  counts."""
    import difflib  # noqa: PLC0415
    import hashlib  # noqa: PLC0415
    for c in (base_cap, design_cap):
        load_facts(c)
    kb = [enqueue_kind(base_cap, e, level) for e in base_cap.seq]
    kd = [enqueue_kind(design_cap, e, level) for e in design_cap.seq]
    al = align_kinds(kb, kd)

    args_b, args_d = enqueue_args(base_cap), enqueue_args(design_cap)

    def args_of(c, e):
        return (args_b if c is base_cap else args_d)[e["n"]]

    def snap_path(c, e):
        sp = snapshot_file(c.root / "dump", e["n"])
        return sp.resolve() if sp is not None else None

    def snap_digest(rp):
        hit = _SNAP_DIGEST.get(rp)
        if hit is None:
            hit = hashlib.blake2b(rp.read_bytes(), digest_size=16).digest()
            _SNAP_DIGEST[rp] = hit
        return hit

    def same_snap(eb, ed):  # (the same file: equal without reading it, e.g. assembled captures linking one step's)
        pb, pd = snap_path(base_cap, eb), snap_path(design_cap, ed)
        if pb is None or pd is None or pb == pd:
            return pb == pd
        return pb.stat().st_size == pd.stat().st_size and snap_digest(pb) == snap_digest(pd)
    mp, pid, other = {}, {}, 0
    for j, i in al.items():
        if i is None:
            continue
        eb, ed = base_cap.seq[i], design_cap.seq[j]
        if strict and (args_of(base_cap, eb) != args_of(design_cap, ed) or not same_snap(eb, ed)):
            other += 1
            continue
        mp[ed["n"]] = eb["n"]
        bdev = {tuple(rg["devices"]): rg["pid"] for rg in eb["ranges"]}
        for rg in ed["ranges"]:
            if tuple(rg["devices"]) in bdev:
                pid[(eb["n"], bdev[tuple(rg["devices"])])] = (ed["n"], rg["pid"])
    pairs = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, kb, kd, autojunk=False).get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            for t in range(i2 - i1):
                pairs[design_cap.seq[j1 + t]["n"]] = base_cap.seq[i1 + t]["n"]
    return {"map": mp, "pairs": pairs, "pid": pid,
            "stats": {"design": len(kd), "base": len(kb), "aligned": sum(1 for v in al.values() if v is not None),
                      "mapped": len(mp), "other_args_or_snap": other, "pairs": len(pairs),
                      "design_kinds_new": len({k for k in kd if k not in set(kb)})}}


_SNAP_DIGEST: dict = {}


def timing_stamp() -> str:
    """The timing the runs are made under (the defaults, or ORRERY_TIMING / ORRERY_TIMING_SET), as orrery_screen keys its
    bases: a runs cache keeps it ("timing") and is used only under the same (run_approx)."""
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    return hashlib.blake2b(json.dumps(default_timing(), sort_keys=True).encode(), digest_size=8).hexdigest()


def check_timing(c_: dict, what: str) -> None:
    """A runs cache made under another timing stops here (its runs would be taken as this timing's: a cache made under
    other defaults, e.g. orrery_screen --base-seed or approx_step --runs-cache / --base-runs, would mix in silently). A
    cache without the stamp (none kept) is taken as it is."""
    got = c_.get("timing") if isinstance(c_, dict) else None
    now = timing_stamp()
    if got is not None and got != now:
        raise ValueError(f"{what} was made under another timing (its {got}, now {now}: the defaults, ORRERY_TIMING or "
                         "ORRERY_TIMING_SET differ). Run under the timing it was made with "
                         "(the same ORRERY_TIMING / ORRERY_TIMING_SET) or make the cache again")


def _translate_base(base: dict) -> dict:
    """The base's runs under the design's keys (base_plan's map backwards): every run whose enqueues all have their
    design counterparts, each with its records' enqueue numbers (and skipped ranges) the design's and its engine time 0
    (nothing simulated here); "msgs" as it is (the system's message log: times and chips only)."""
    inv = {nb: nd for nd, nb in base["map"].items()}
    out = {}
    for k, v in base["cache"].items():
        if k == "msgs":
            out["msgs"] = v
            continue
        if k == "msgs_for":  # (the whole-system runs the log was taken in: their keys under the design's numbers)
            if all(nb in inv for x in v for nb, _ in x[2]):
                out["msgs_for"] = tuple(x[:2] + (tuple((inv[nb], devs) for nb, devs in x[2]),) + tuple(x[3:]) for x in v)
            continue
        if not (isinstance(k, tuple) and k[0] in ("sys", "local") and
                (len(k) == 3 or (len(k) == 4 and isinstance(k[3], tuple) and
                                 k[3][:1] in (("context",), ("offsets",), ("collctx",))))):
            continue  # (a window: not taken over)
        ens = []
        for nb, devs in k[2]:
            if nb not in inv:
                break
            ens.append((inv[nb], devs))
        else:
            rest = tuple(k[3:])
            if rest and rest[0][:1] == ("offsets",):  # (a skew pass's sample run: its offsets under the design's numbers)
                if any(nb not in inv for nb, _, _ in rest[0][1]):
                    continue
                rest = (("offsets", tuple(sorted((inv[nb], c_, o_) for nb, c_, o_ in rest[0][1]))),)
            out[(k[0], k[1], tuple(ens)) + rest] = _translate_run(v, inv, base["pid"])
    return out


def translate_offsets(offs: dict, base: dict) -> dict:
    """A base run's skew offsets {(base n, chip): cycles} under the design's enqueue numbers (base_plan's map
    backwards, and its pairs backwards: a design enqueue of a changed kind takes the offsets of the base enqueue it
    replaces at the same place); the offsets of base enqueues without a design counterpart are dropped.
    (Without the pairs, a design that changed the experts op would get none, the offsets being kept for the experts op
    samples, and the 2-pass forms would run its samples at no offsets while the base runs its second pass at its
    own.)"""
    inv = {nb: nd for nd, nb in base["map"].items()}
    for nd, nb in base.get("pairs", {}).items():
        inv.setdefault(nb, nd)
    return {(inv[nb], c): o for (nb, c), o in offs.items() if nb in inv}


def _translate_run(v: dict, inv: dict, pidmap: dict) -> dict:
    o = {}
    for c, x in v.items():
        if str(c).startswith("_"):
            if c == "_skipped":
                o[c] = {pidmap.get(kk, (inv.get(kk[0], kk[0]), kk[1])): why for kk, why in x.items()}
            elif c == "_wall":
                o[c] = {kk: 0.0 for kk in x}
            else:
                o[c] = dict(x) if isinstance(x, dict) else x
        else:
            o[c] = [(inv[n], go, end) for n, go, end in x if n in inv]
    return o


# the kernels that talk over the fabric (an enqueue with one of them needs the whole system). A kernel missing here runs
# on the local system (its links dropped) and its op never ends there: run_approx reports such enqueues ("left_out").
# More names: ORRERY_APPROX_FABRIC=name,name (e.g. a new collective's).
FABRIC_KERNELS = ("worker_writer", "multicast_writer", "tt_fabric_mux", "head_pick2_col", "h1_send",
                  "ar2_sender", "ar2_receiver",  # (ar2: the row all-reduce in two stages, GLM53_AR_TWO_STAGE)
                  "head_pick3_col", "head_pick3_row")  # (the LM head's pick across a mesh column / row)


def _fabric_names() -> tuple:
    import os  # noqa: PLC0415
    more = tuple(x for x in os.environ.get("ORRERY_APPROX_FABRIC", "").split(",") if x)
    return FABRIC_KERNELS + more


def is_fabric_program(prog) -> bool:
    names = _fabric_names()
    return any(k in names for k in prog.kernel_names)


_DISASM_FABRIC: dict = {}
_DISASM_UNKNOWN: dict = {}  # (id(prog) -> the kernel names with no disassembly and no ELF: _facts_compute's dunk)


def _disasm_fabric(cap: Capture, prog) -> bool:
    """A kernel of the program whose disassembly (the capture's disasm/kernels__<name>__<hash>__*.txt, the symbols kept)
    names the fabric (e.g. FabricEdmSender, tt_fabric): it sends over the fabric, whatever its name (a new collective's
    kernel need not be in FABRIC_KERNELS). Where the disassembly has no file of the
    kernel, the kernel's ELF in the program's own capture (the directory its program json resolves into: a no-device
    capture assembled on a device capture's system part links the system's disasm and elf, which do not have the mock's
    new kernels; without it such a kernel, e.g. the LM head's head_pick3 on a mock capture, is taken as local and every
    enqueue after it left out). False without either."""
    d = cap.root / "disasm"
    own = None
    for k in prog.d.get("kernels", []):
        fn = str(k.get("full_name", "")).strip("/")
        if "/" not in fn:
            continue
        key = (str(d), fn)
        hit = _DISASM_FABRIC.get(key)
        if hit is None:
            name, h = fn.split("/")[:2]
            hit, found = False, False
            if d.is_dir():
                for f in d.glob(f"kernels__{name}__{h}__*"):
                    found = True
                    try:
                        if b"fabric" in f.read_bytes().lower():
                            hit = True
                            break
                    except OSError:
                        pass
            if not found:
                if own is None:
                    try:
                        own = Path(prog.path).resolve().parent.parent
                    except (OSError, AttributeError, TypeError):
                        own = cap.root
                for f in (own / "elf" / "kernels" / name / h).glob("*/*.elf"):
                    found = True
                    try:
                        if b"fabric" in f.read_bytes().lower():
                            hit = True
                            break
                    except OSError:
                        pass
            if not found:
                _DISASM_FABRIC.setdefault(("unknown", str(d)), set()).add(fn)
            _DISASM_FABRIC[key] = hit
        if not hit and fn in _DISASM_FABRIC.get(("unknown", str(d)), ()):
            _DISASM_UNKNOWN.setdefault(id(prog), set()).add(fn.split("/")[0])
        if hit:
            return True
    return False


# Local kinds that wait for a word a program they do not run with writes (e.g. GLM-5.3-Flash's long-context DSA: its
# split after the QSEND of the query, absorb after the all-to-all and combine; on the local system, without that
# program, its RISCs poll for ever): kind key (kind_key: the programs' signatures without runtime args) -> how many
# fabric enqueues back its context reaches. Such a kind is not run on the local system: its first enqueue runs on the
# whole system right after its context (back to the depth-th fabric enqueue before it, every enqueue between: the
# local_context runs) and every enqueue of the kind takes that run's time. Learned by the approximate mode itself
# (LocalWaits from a run that stalled: approx_step keeps them in ORRERY_CACHE_DIR's local_waits.json and runs again; a
# context run that stalls reaches one fabric enqueue further back), or ORRERY_APPROX_WAITS=key:depth;..
WAIT_KINDS: dict = {x.rsplit(":", 1)[0]: int(x.rsplit(":", 1)[1]) for x in
                    __import__("os").environ.get("ORRERY_APPROX_WAITS", "").split(";") if ":" in x}
LOCAL_STALL = 30_000_000  # (cycles without a program done on a local system: a stall; the longest local op seen, a
#                           1M step's pool scores, 0.52 M; a prefill chunk's MoE ops a few M)


class LocalWaits(Exception):
    """A run stalled (capture.run_sequence stall_cycles): its stuck programs' kinds {kind key: depth} (a local run:
    depth 1; a context run: one deeper than the kind's), their kernel names and where they wait."""

    def __init__(self, kinds: dict, names=(), where=""):
        super().__init__(f"kinds waiting for a program they do not run with: {sorted(set(names))}{where}")
        self.kinds = dict(kinds)
        self.names = sorted(set(names))
        self.where = where


def kset_of(cap: Capture, entry: dict) -> str:
    return "+".join(sorted({k for rg in entry["ranges"] for k in cap.program(rg["pid"]).kernel_names}))


def kind_key(cap: Capture, entry: dict) -> str:
    """The enqueue's programs' signatures without runtime args (their set: an enqueue cut to some chips has the same
    key as the whole one)."""
    return "|".join(sorted({prog_facts(cap, cap.program(rg["pid"]))["sig_noargs"][:16] for rg in entry["ranges"]}))


def local_waits_file():
    import os  # noqa: PLC0415
    d = os.environ.get("ORRERY_CACHE_DIR")
    return Path(d) / "local_waits.json" if d else None


def load_local_waits() -> dict:
    """The learned kinds (local_waits.json in ORRERY_CACHE_DIR), into WAIT_KINDS (the deeper depth kept); returns them."""
    import json as _json  # noqa: PLC0415
    f = local_waits_file()
    got = {}
    if f is not None and f.exists():
        try:
            got = {k: int(v) for k, v in _json.loads(f.read_text()).get("kinds", {}).items()}
        except (OSError, ValueError, AttributeError):
            got = {}
    for k, v in got.items():
        WAIT_KINDS[k] = max(v, WAIT_KINDS.get(k, 0))
    return got


def save_local_waits(kinds: dict, names=()) -> None:
    import json as _json  # noqa: PLC0415
    import os  # noqa: PLC0415
    f = local_waits_file()
    if f is None:
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    old = {}
    if f.exists():
        try:
            old = _json.loads(f.read_text())
        except (OSError, ValueError):
            old = {}
    ks = dict(old.get("kinds", {}))
    for k, v in kinds.items():
        ks[k] = max(int(v), int(ks.get(k, 0)))
    tmp = f.with_suffix(f".{os.getpid()}")
    tmp.write_text(_json.dumps({"kinds": ks, "names": sorted(set(old.get("names", [])) | set(names))}, indent=1))
    os.replace(tmp, f)


def is_fabric(cap: Capture, entry: dict) -> bool:
    return any(is_fabric_program(prog) or prog_facts(cap, prog)["dfab"]
               for prog in (cap.program(rg["pid"]) for rg in entry["ranges"]))


def skew_first_rounds(skew_pass: int, fixed: bool, pass0_rounds: int, rounds: int) -> int:
    """The rounds of samples of a 2-pass form's first pass (approx_step --skew-pass0-rounds; 0: the form's own rounds).
    The same whoever runs it, a base or a design with the base's offsets (--skew-offsets base): a design's first pass
    has to be the base's so that its runs come from the base's cache and its passes take the base's offsets (with the
    form's rounds there, a local design on a base made with --skew-pass0-rounds would run every sample again: a null
    design then reads +0.11 +- 0.05 % against its base). With the base's last offsets (fixed) there is no first
    pass: 0."""
    if not skew_pass or fixed or not pass0_rounds or pass0_rounds == rounds:
        return 0
    return pass0_rounds


def dispatch_model(tm: dict) -> dict | None:
    """The dispatcher's go rule for the composition (run_approx dispatch) from a timing (orrery.cache's
    default_timing): None without dispatch_preload. The defaults are sim.h's Timing."""
    if not tm.get("dispatch_preload", 0):
        return None
    return {"go_mc": tm.get("dispatch_go_mc", 125), "go_uc": tm.get("dispatch_go_uc", 125),
            "w_base": tm.get("dispatch_w_base", 1190), "w_core": tm.get("dispatch_w_core", 45),
            "w_rta": int(tm.get("dispatch_w_rta", 0)),
            "w_cb": {k: tm[k] for k in _CB_KEYS if k in tm} if int(tm.get("dispatch_w_cb", 0)) else None,
            "w_group": tm.get("dispatch_w_group", 1350), "pre_ahead": bool(tm.get("dispatch_pre_ahead", 0)),
            "depth": int(tm.get("dispatch_pre_depth", 0)),
            "ring_pre": bool(tm.get("dispatch_ring_pre", 0)),
            "look": tm.get("noc_issue", 8) + tm.get("noc_hop", 4) + 1}


def nearest_mean(xs: list, ys: list, k: int, x: float) -> float:
    """The mean of ys at the k xs nearest to x (xs sorted; a tie toward the lower x): run_approx post_context's time at
    a distance from the sampled kind's end."""
    lo = hi = bisect.bisect_left(xs, x)
    while hi - lo < min(k, len(xs)):
        if lo > 0 and (hi >= len(xs) or x - xs[lo - 1] <= xs[hi] - x):
            lo -= 1
        else:
            hi += 1
    return sum(ys[lo:hi]) / (hi - lo)


class NeedLive(RuntimeError):
    """run_approx with samp_offsets under the dispatcher's preload: a sample run to simulate whose chips have run
    nothing in this system (the runs before it came from the cache), so their go cannot be held at the offsets. The
    caller runs the whole system's runs before it again, live (approx_step: --skew-pass relives them)."""


def within_slope(rounds: list) -> tuple | None:
    """run_approx load_split: rounds [[(load, time), ..] a round's groups] -> (b x shrink, b,
    t), b the slope of the times on the loads within the rounds (each round's points less their means, through the
    origin; rounds of one point left out), t = b / its standard error (the residuals' variance over N - R - 1 degrees
    of freedom), shrink = max(0, 1 - 1 / t^2): a slope the rounds cannot tell from 0 counts as 0, a clear one nearly
    whole. None when the rounds give no such points."""
    pts, nr = [], 0
    for r in rounds:
        if len(r) < 2:
            continue
        nr += 1
        mx, my = sum(a for a, _ in r) / len(r), sum(b for _, b in r) / len(r)
        pts += [(a - mx, b - my) for a, b in r]
    sxx = sum(a * a for a, _ in pts)
    if not sxx or len(pts) <= nr + 1:
        return None
    b = sum(a * y for a, y in pts) / sxx
    s2 = sum((y - b * a) ** 2 for a, y in pts) / (len(pts) - nr - 1)
    t = b / (s2 / sxx) ** 0.5 if s2 > 0 else float("inf")
    shrink = max(0.0, 1.0 - 1.0 / (t * t)) if t else 0.0
    return b * shrink, b, t


def split_adjust(across: list, within: list, f: tuple, fs: tuple, mean_e: tuple, mean_s: tuple,
                 mode: str = "fit") -> float:
    """run_approx feats_split: a chip's tail moved from its sample's. across: the line's
    coefficients on the parts (the layers' means), within: the fit within the rounds; f / fs: the chip's parts in its
    enqueue and its sample's in the sample's enqueue, mean_e / mean_s: those enqueues' means over their chips. The layer's
    mean moves by the line (mean_e less mean_s); "fit" also moves the chip's deviation from its layer's mean by the
    within fit, "keep" leaves the sample's deviation as it was (the same move for every chip of the enqueue)."""
    adj = sum(b * (a1 - a2) for b, a1, a2 in zip(across, mean_e, mean_s))
    if mode == "fit":
        adj += sum(bw * ((x1 - a1) - (x2 - a2)) for bw, x1, x2, a1, a2 in zip(within, f, fs, mean_e, mean_s))
    return adj


def gap_starts(kinds: list, sampled: set, post_context: int) -> dict:
    """sample_context "gap" (run_approx sample_context -1): per place i of an enqueue of a
    sampled kind, where its context starts: right after the post_context enqueues after its kind's enqueue before it
    (the step's stretch between the two, e.g. a layer's attention between two MoE ops), at most i; the kind's first
    enqueue goes back the median length of the others' stretches."""
    out, last = {}, {}
    for i, k in enumerate(kinds):
        if k in sampled:
            if k in last:
                out[i] = min(i, last[k] + 1 + post_context)
            last[k] = i
    med = sorted(i - j for i, j in out.items())
    med = med[len(med) // 2] if med else 0
    for i, k in enumerate(kinds):
        if k in sampled and i not in out:
            out[i] = max(0, i - med)
    return out


def check_fills(c_, fills_mark: str | None, what: str) -> None:
    """A runs cache of tuple keys made with other data fills (its "fills" mark: approx_step --fill-l1-from's file digest;
    none: the form's own fills) stops here: another step's routing makes other runs of the same enqueues."""
    if isinstance(c_, dict) and any(isinstance(k_, tuple) for k_ in c_) and c_.get("fills") != fills_mark:
        raise ValueError(f"{what} was made with the fills {c_.get('fills') or 'of the form only'}, this run "
                         f"{fills_mark or 'of the form only'} (fills_mark, approx_step --fill-l1-from): its runs are "
                         "not this run's")


def snapc_marker(snap_changed, prelude, catchup: bool = False) -> tuple | None:
    """A runs cache's snapshot mode ("snapc": None for every record at every enqueue): the runs of one mode are
    not taken for another's (run_approx stops). catchup (snap_catchup): "catchup" at its end."""
    if not snap_changed:
        return None
    return (("changed", tuple(prelude or ())) + (() if snap_changed in (True, "all") else (str(snap_changed),))
            + (("catchup",) if catchup else ()))


_CATCHUP_INDEX: dict = {}  # (snap_catchup) the capture's dump directory -> its DRAM records' index (snap_catchup_index)


def _program_unsupported(prog) -> bool:
    """A program the capture cannot run (launch.kernel_config_image's Unsupported: dataflow buffers without
    the rta records' dispatcher config words (cfg)): capture.run_sequence with skip_unsupported leaves it out, its snapshot records with it."""
    return prog.d.get("cfg") is None and bool(prog.d["program_config"].get("dfb_size", 0))


def snap_catchup_index(cap: Capture) -> dict:
    """(snap_catchup) The capture's DRAM snapshot records ('D') by device and place, in its sequence's order:
    {"pos": {n: index}, "dev": {device: {(kind, x, y, address): ([positions], [bytes])}}, "own": {(n, device): {place}}},
    a place's record kept only where its bytes changed (a no-device capture records each place once, at the first
    enqueue that reads it: a mock's copy of the host's write), the records of an enqueue's range whose program the
    capture cannot run left out (orrery_step leaves those programs out, their snapshots with them). All-zero records share
    one bytes object a length. Kept per dump directory for the process (about 10 MB a chip of records, mostly zeros)."""
    key = (str(cap.root), id(cap))  # (a system's capture: the full one or a part of the chips, its own sequence)
    hit = _CATCHUP_INDEX.get(key)
    if hit is not None and hit["cap"] is cap:
        return hit
    from .capture import read_snapshot  # noqa: PLC0415
    zeros: dict = {}
    by_dev: dict = collections.defaultdict(dict)
    own: dict = {}
    pos = {}
    unsup: dict = {}
    for i, e in enumerate(cap.seq):
        pos[e["n"]] = i
        sp = snapshot_file(cap.root / "dump", e["n"])
        if sp is None:
            continue
        skip = set()
        for rg in e["ranges"]:
            u = unsup.get(rg["pid"])
            if u is None:
                u = unsup[rg["pid"]] = _program_unsupported(cap.program(rg["pid"]))
            if u:
                skip.update(rg["devices"])
        for kind, dv, x, y, addr, data in read_snapshot(sp):
            if kind != "D" or dv in skip:
                continue
            place = (kind, x, y, addr)
            own.setdefault((e["n"], dv), set()).add(place)
            z = zeros.get(len(data))
            if z is None:
                z = zeros[len(data)] = bytes(len(data))
            if data == z:
                data = z
            ps, bs = by_dev[dv].setdefault(place, ([], []))
            if not bs or bs[-1] != data:
                ps.append(i)
                bs.append(data)
    out = {"pos": pos, "dev": dict(by_dev), "own": own, "cap": cap}
    _CATCHUP_INDEX[key] = out
    return out


def snap_catchup(cap: Capture, es: list[dict], state: dict) -> dict:
    """(snap_catchup) For a run of enqueues `es` on a system whose snap_changed record of the bytes last written is
    `state` ((device, kind, x, y, address) -> bytes, updated here): per chip, at its first enqueue of the run (at
    position p in the capture's sequence), the DRAM records of the places whose last record before p the system has not
    written so: {(n, device): [(kind, x, y, address, bytes)]}, without the places that enqueue records itself. A run
    that starts in the middle of the step then holds what the host wrote for the buffers that earlier enqueues read
    first, as one exact run of the step does (a no-device capture records a buffer once: a run that left out its first
    reader read zeros there, e.g. the routing's local base page, whose shared-expert flags then said none)."""
    idx = snap_catchup_index(cap)
    out = {}
    for d, (p, n) in snap_catchup_firsts(idx, es).items():
        recs = snap_catchup_chip(idx, d, p, n, state)
        if recs:
            out[(n, d)] = recs
    return out


def snap_catchup_firsts(idx: dict, es: list[dict]) -> dict:
    """(snap_catchup) Each chip's first enqueue of the run `es`: {device: (position in the capture's sequence, n)}."""
    pos = idx["pos"]
    first: dict = {}
    for e in es:
        p = pos.get(e["n"])
        if p is None:
            continue
        for rg in e["ranges"]:
            for d in rg["devices"]:
                if d not in first or p < first[d][0]:
                    first[d] = (p, e["n"])
    return first


def snap_catchup_chip(idx: dict, d: int, p: int, n: int, state: dict) -> list:
    """(snap_catchup) One chip's catch-up records at its enqueue n (position p): the DRAM places whose last record before
    p the system has not written so (`state`, updated here), without the places enqueue n records itself."""
    mine = idx["own"].get((n, d), ())
    recs = []
    for place, (ps, bs) in idx["dev"].get(d, {}).items():
        j = bisect.bisect_left(ps, p) - 1
        if j < 0 or place in mine:
            continue
        k = (d,) + place
        if state.get(k) != bs[j]:
            state[k] = bs[j]
            recs.append(place + (bs[j],))
    return recs


def snap_catchup_extra(cap: Capture, es: list[dict], state: dict, inner=None):
    """(snap_catchup for one exact run: orrery_step --first) An extra(entry, chip) for capture.run_sequence whose records
    are, at each chip's first enqueue of `es` (the run's range; a --prelude before it is not in `es`), that chip's
    catch-up records (snap_catchup_chip), taken when the chip reaches that enqueue: `state` is the run's snap_state, so
    what the prelude's enqueues recorded before on that chip counts as written; then inner's records. The wrapper's
    `records` counts the catch-up records written."""
    idx = snap_catchup_index(cap)
    firsts = {(n, d): p for d, (p, n) in snap_catchup_firsts(idx, es).items()}

    def extra(entry, dev):
        p = firsts.pop((entry["n"], dev), None)
        recs = [] if p is None else snap_catchup_chip(idx, dev, p, entry["n"], state)
        extra.records += len(recs)
        return recs + (inner(entry, dev) if inner is not None else [])
    extra.records = 0
    return extra


def snapc_setup(m, prelude, kinds: str = "", catchup: bool = False) -> None:
    """snap_changed on system m (run_approx snap_changed): the bytes last written per place kept on the system across its
    runs (capture.run_sequence snap_state), and the prelude (enqueue numbers n, their ranges cut to m's chips) run
    once before m's first live run (_seq). Nothing booted here (a lazy system's cap is its own). catchup (run_approx
    snap_catchup): each live run's chips first get the DRAM records of earlier enqueues the system has not written
    (snap_catchup)."""
    if m is None or not hasattr(m, "__dict__") or "_snapc" in m.__dict__:
        return
    cap_ = m.__dict__.get("cap") or getattr(m, "cap", None)
    chips = {c.id for c in cap_.spec.chips}
    pes = []
    by_n = {e["n"]: e for e in cap_.seq}
    for n in prelude or ():
        e = by_n.get(n)
        if e is None:
            continue
        rgs = [dict(rg, devices=[d for d in rg["devices"] if d in chips]) for rg in e["ranges"]]
        rgs = [rg for rg in rgs if rg["devices"]]
        if rgs:
            pes.append(dict(e, ranges=rgs))
    m.__dict__["_snapc"] = {"state": {}, "prelude": pes, "done": False, "runs": 0, "kinds": kinds, "catchup": catchup,
                            "cap": cap_}


def _seq(m, es, **kw):
    """capture.run_sequence, with snap_changed (snapc_setup): the system's own record of the bytes last written, and
    its prelude run first, once (its records not returned; each chip's last DONE kept as the runs' are)."""
    sc = m.__dict__.get("_snapc") if hasattr(m, "__dict__") else None
    if sc is None:
        return _stall_check(m, _run_sequence(m, es, **kw))
    if not sc["done"]:
        sc["done"] = True
        if sc["prelude"]:
            kwp = {k: v for k, v in kw.items() if k in ("extra", "skip_unsupported", "skip_pids", "until", "gap")}
            op = _run_sequence(m, sc["prelude"], snap_changed=True, snap_state=sc["state"],
                               snap_changed_kinds=sc["kinds"], **kwp)
            live = m.__dict__.setdefault("_approx_live_end", {})
            for c_, v_ in op.items():
                if not str(c_).startswith("_") and v_:
                    live[c_] = max(live.get(c_, 0), max(x[2] for x in v_))
    sc["runs"] += 1
    if sc.get("catchup"):
        kw = _catchup_kw(sc, es, kw)
    return _stall_check(m, _run_sequence(m, es, snap_changed=True, snap_state=sc["state"],
                                         snap_changed_kinds=sc["kinds"], **kw))


def _catchup_kw(sc: dict, es: list, kw: dict) -> dict:
    """(_seq with catchup) the run's extra with each chip's catch-up records (snap_catchup) at its first enqueue, before
    the run's own extra records (the fills, written after them)."""
    cu = snap_catchup(sc["cap"], es, sc["state"])
    sc["catchup_records"] = sc.get("catchup_records", 0) + sum(len(v) for v in cu.values())
    if not cu:
        return kw
    ex0 = kw.get("extra")

    def extra(entry, dev):
        return cu.get((entry["n"], dev), []) + (ex0(entry, dev) if ex0 is not None else [])
    return dict(kw, extra=extra)


def _stall_check(m, o: dict) -> dict:
    """A run stopped by stall_cycles: LocalWaits with its stuck programs' kinds (depth 1, or one deeper than a kind
    already waiting: its context run stalled) and their kernel names."""
    if o.get("_stalled"):
        cap_ = m.__dict__.get("cap") or getattr(m, "cap", None)
        by_n = {e["n"]: e for e in cap_.seq}
        st = o.get("_stuck", {})
        stuck = [by_n[v["n"]] for v in st.values() if v.get("n") in by_n]
        kinds = {kind_key(cap_, e): WAIT_KINDS.get(kind_key(cap_, e), 0) + 1 for e in stuck}
        ks = {kset_of(cap_, e) for e in stuck}
        where = "; ".join(f"chip {c} enqueue {v.get('n')} ({len(v.get('cores_left', []))} cores not DONE, e.g. "
                          + ", ".join(f"core {lc}: " + ", ".join(f"{rv} pc 0x{pc:x} waits on "
                                                                 + (", ".join(f"0x{a_:x} (saw {v_})" for a_, v_ in ws[:2]) or "?")
                                                                 for rv, pc, ws in hs) for lc, hs in v.get("waits", [])[:1]) + ")"
                          for c, v in sorted(st.items())[:3])
        if not kinds:
            raise RuntimeError(f"a run stalled with no stuck program found ({where})")
        raise LocalWaits(kinds, ks, f" ({where})" if where else "")
    return o


def run_approx(mc: MultiChip, entries: list[dict], level: str = "program", gap: int = 700,
               local_chips: list[int] | None = None, local_mc: MultiChip | None = None, load_fn=None,
               samples: int = 3, load_fit: str = "slope", sync: str = "none", load_groups=None,
               slopes_fixed: dict | None = None, local_samples: int = 1, rounds: int = 2, runs_cache=None,
               alternate: bool = False, spread_samples: int = 1, local_spread: int = 1, local_pool: str = "mean",
               local_load_fn=None, local_spread_loads: int = 0, strat_member: int = 0,
               strat_seed: int = 1, strat_pool: str = "own", slope_value: float | None = None,
               ring_wait: dict | None = None, coll_skew: tuple | None = None, samp_offsets: dict | None = None,
               use_rounds: set | None = None, dispatch: dict | None = None, samp_prep=None, base: dict | None = None,
               until_after: int | None = None, local_context: int = 0, local_context_depth: int = 1,
               sample_context: int = 0, strat_same: bool = False, coll_context: int = 0, strat_order: str = "random",
               spread_at: str = "ends", local_load_resid: str = "off", local_context_kinds: tuple = (),
               coll_by_prev: bool = False, load_feats_fn=None, feats_split: bool = False, post_context: int = 0,
               post_pool: str = "mean", load_split: str = "off", feats_within: str = "fit", snap_changed: bool = False,
               snap_catchup: bool = False,
               prelude: tuple = (), local_stall: int = 0, fills_mark: str | None = None, **kw) -> dict:
    """Each kind's first enqueue run exactly (run_sequence), the rest composed. Returns per chip id the (n, go, end)
    of every entry (as run_sequence does), and "_approx": {kinds, run (the enqueues simulated), wall_s, the exact
    run's out}. local_chips: a kind without fabric kernels runs on these chips only, and every chip takes the time of
    the one among them with its harvest (else the first): the chips of one harvest are taken as the same. local_mc: a
    system of local_chips alone (their links to the rest dropped) the local kinds run on, apart from the whole system's
    run of the fabric kinds (the other chips' routers do not idle through them). load_fn(entry) -> {chip id: a load
    figure} or None (e.g. the experts op's active experts of the chip's mesh column, moe_routing.py): load_fit "line": a
    kind with loads runs `samples` of its enqueues (the least, the middle and the most loaded) and every other one
    takes, per chip, the straight line through them (least squares) at its load; "slope": it runs one more enqueue
    than its first (the one whose loads differ most from the first's over the chips), and every other one takes, per
    chip, the first's time + b x (its load - the first's load), with one slope b over the chips (least squares through
    the origin of the two runs' differences); "spread": no more enqueue: the kind's one run is
    the enqueue whose loads spread most over the chips (not the first), and the slope b is fitted over its own chips
    (time against load, least squares), every other enqueue taking, per chip, that run's time +
    b x (its load - the run's load).
    sync "after": "none", but a collective right after a kind with loads (the row all-reduce after
    the experts op) is a barrier among its group as in "groups": it waits for the row's slowest column.
    sync "groups": a fabric kind (a collective, or one with a load slope) is taken as a barrier among the chips that sent
    to each other while its run went on (the system's message log): each later enqueue ends on a chip at its group's
    last go there plus the chip's tail in the run (its end less its group's last go then; a kind with a slope adds
    b x its load's change). "collectives": the same for the fabric kinds without loads only. "none": every chip its
    run's time.
    load_groups(chip id) -> (group, place) (with load_fit "spread"): the chips a kind with loads ties among themselves
    only (the experts op: a mesh column; a column's chips alone in the booted system give the same times as all of
    them), and each chip's place in its group. The kind's one run is then on two groups only, the least and
    the most loaded in it (when their loads differ), and every other chip takes the chip of its place in the run group
    whose load is nearest, plus b x the difference.
    slopes_fixed {str(the kind's run enqueue): b}: those slopes instead of fitting them (e.g. a base design's, so that
    the designs compared share them: a slope fitted on two columns carries their place's difference, which moves from
    design to design more than a small design change does).
    local_samples: a kind without fabric kernels runs its first this many enqueues (on the local chips), and every other
    one takes their mean on each chip (one run's time carries the chance of its interleaving, which a small design
    change moves; the mean moves less).
    load_fit "samples" (with load_groups and sync "groups"): a kind with loads is not run in the sequence; after the rest,
    `rounds` runs of it each give every load group a sample, a group running an enqueue of its own choosing (the
    group's enqueues at evenly spaced quantiles of its load; with two rounds or more, round 0 its least loaded one,
    the slope's spread), all groups at once (they are independent). Its time on a chip moves by a few tenths of a
    percent with any small change before it (the order of equal-time steps), as on the device, so
    one sample stands for its kind no better than that; the exact step averages many. Each later enqueue, per group,
    takes one of the samples of the nearest load (group i of the enqueue's j-th place takes the (j x groups + i)-th of
    them, in turn: one enqueue's groups different samples), its chip at the same place, plus the slope (over the
    samples' group means, least squares) times the load's difference, as a tail after the group's last go.
    spread_samples: a fabric kind (without a load fit) runs this many of its enqueues, spread evenly over its place in
    the sequence (the first, the last and between: e.g. the experts op's layers), each in its place among the kept
    runs (the collectives after it follow it there), and every other one takes their mean on each chip. A kind's one
    run carries its layer's routing and that run's chance of interleaving (the experts op of the first layer can answer
    a design change by half of the 42 layers' mean); the mean over layers spread through the
    step answers as their mean does.
    local_spread: the same for a kind without fabric kernels (on the local chips): this many of its enqueues spread over
    the sequence instead of its first local_samples.
    local_pool (with local_samples / local_spread): "mean", every other enqueue of a local kind takes, per chip, the
    mean of its runs; "turns", the enqueue at place j among its kind's takes the runs' j mod S-th (every chip the same
    run): a kind whose work differs by chip and enqueue (a prefill chunk's MoE ops, the tokens each chip's experts got
    in each layer) keeps a run's spread over the chips, which the collective after it waits on, where the mean levels
    it.
    local_load_fn(entry) -> {chip: (x1, x2, ..)} or None: a local kind whose enqueues all give
    features (the work each chip's run does, e.g. a prefill chunk's MoE ops: the tile rows and the active experts of
    the chip's routing table in that layer) takes, on every chip and enqueue, time = a + b1 x1 + b2 x2 + .., the least
    squares over its simulated runs (its first and its local_spread / local_samples ones, on the local chips, each run
    at its own chip's features); an enqueue simulated keeps its own time. A kind whose runs give too few distinct
    points keeps the pool's value. None: the pool's values. local_spread_loads S (with local_load_fn): such a kind
    runs S of its enqueues spread over the sequence (its fit's points), the other local kinds local_spread; 0:
    local_spread.
    load_fit "strat" (with load_groups): as "samples", but each round's group runs an enqueue of a
    fixed pseudo-random order of the kind's enqueues (one order per group, strat_seed), member strat_member taking
    places strat_member x rounds .. + rounds - 1 of it: the members of an ensemble (0, 1, ..) sample different layers
    of each mesh column, all of them after 42 / rounds members. Each later enqueue's group takes one of its own group's
    samples by turns (strat_pool "own") or one of every group's (by turns over the groups too, "all"), plus the slope
    times the load's difference; with sync "none" its time is the sample's time (end less go) on the chip of its place,
    not a tail after the group's last go. strat_pool "mean" (it changes the values; off by default):
    the mean of its own group's samples, each moved to the enqueue's load / parts as "own" moves the one it takes (the
    samples' own chance spread over the columns, which "own" copies round by round into every layer, averaged out).
    slope_value: one slope (cycles per load unit) for every kind with loads, instead of fitting it (e.g. 10,835: an
    exact record's line of the experts op's column time against its active experts, on a 32-chip decode step).
    ring_wait {(n, chip id): (ago, w)} (orrery.ring.waits over the whole sequence, as orrery_step --ring-gaps): in
    the composition, a program goes no sooner than w after the end of the program `ago` launches before it on the chip
    (the kernel config ring's stall); the runs themselves go without it (their reduced sequences are not the step's).
    coll_skew (s, cap) (sync "groups" / "after"): a collective's tail shortens by s cycles a cycle of its group's
    arrival spread (the last go less the first), up to cap (an exact 32-chip decode step's row all-reduce: 18.0 k cycles
    at no spread, 15.6 k from ~9 k on: about 0.27, 9,000): each chip's tail is put back to no spread in the run
    (and averaged over the kind's spread samples, spread_samples) and taken at the composed spread, not the run's.
    samp_offsets {(n, chip id): cycles} (load_fit "samples" / "strat"): each sample run's chips go
    that much after the dispatcher's gap (a column's chips starting apart as the composition put them: the second pass
    of approx_step --skew-pass, the offsets read from the first pass's composed gos); the runs cache keys them apart.
    runs_cache: a path (a pickle, read when there, written after) or a dict (kept in memory: the passes of one process).
    use_rounds {round index} (load_fit "samples" / "strat"): every round runs (or comes from the cache), but only these
    rounds' samples go into the composition (one run of R rounds, composed again per round from its runs cache: R
    one-round members sharing the local runs and the collectives).
    dispatch (dispatch_model(timing) when the timing's dispatch_preload is on): the
    composition's go is the dispatcher's with preload (capi.cpp Run::launch_next / schedule_next_pre), not `gap` after
    the last end: with pt the time the program's launch and config are written (the previous go, or with
    dispatch_pre_ahead the previous program's pt, + its preload dispatch_w_base + w_core x (cores - 1) + w_group x
    (kernel groups - 1); no sooner than the previous go + the engine's lookahead), the go is the latest of the previous
    program's last DONE + dispatch_go_mc (dispatch_go_uc for one core), that DONE + the lookahead, pt, and a ring stall
    (with dispatch_ring_pre a stall on the previous program puts pt at its last DONE + max(lookahead, w), one further back
    holds pt to that program's DONE + w). With dispatch_pre_depth D the previous program's write time is the
    dispatcher's own chain (unclamped by the lookahead), and pt is no sooner than program k - D's end.
    The runs themselves already go so (the dispatcher ignores `gap` under preload). Keep it the engine's rule.
    samp_prep(round {group: enqueue}) (load_fit "samples" / "strat"): called on the live system just before a round of
    samples is simulated (not when it comes from the cache), e.g. approx_step --drisc writing each column's W1 landing
    seals of its sampled layer.
    base (a design capture against a base design's runs; "sys_partial": the sample runs whose enqueues all map taken
    from the base even when other whole-system runs are simulated): base_plan(..) plus "cache" (the base's
    runs cache, made with this form), "window" (w, v), "local_mc" (a system of the local chips on the base capture,
    may be lazy) and "extra" (its run_sequence extra). The runs whose enqueues all map to the base's are the base's
    (_translate_base). The whole system's runs are all the base's or all simulated (a run's time depends on the runs
    before it in the system). The local run, when a local kind changed: each changed enqueue in a
    window of its w enqueues before and v after it in the local sequence, the windows run one after another on the
    design's local system, and the same stretches of the base's local sequence on the base's (_local_windows): an
    enqueue of the windows takes the base's time + (its design window time - its base window time) (a changed one the
    window time, less the base window's error of the enqueue it replaces), every other one the base's time. A design
    with nothing changed gives the base's values.
    until_after: each run's until is the system's now + this (a lazy system: approx_step's base mode).
    local_context N (a local program's time depends on the program before it): the local
    enqueues grouped by (the kind before it in the sequence, its kind); a group of N enqueues or more runs its first
    one after its local_context_depth enqueues before it in the sequence (one more run of these stretches, merged where
    they touch: on the local system when the stretch has no fabric kind, else on the whole system after the rest, the
    local enqueues on the local chips), and every enqueue of the group takes that run's time on the local chip of its
    harvest (a group below N, the kind's time as without it). 0: off.
    load_feats_fn: with load_fit "strat", f(e) -> {chip: (x1, x2, ..)} or None, the load's parts (GLM-5.3-Flash's
    experts op: the weight reads and the items apart): each kind's samples' tails fit on them, a line with
    an intercept from the run's own samples, and an enqueue's chip takes its sample's tail moved by the fit at its parts
    less the sample's (in place of the slope times the load's difference). A design run and its base fit on the same
    samples' places, so their difference is the paired fit's: a design's effect that follows the parts with weights
    other than the load figure's is carried to the layers not sampled (32 users, real routing: the members' spread of
    a gate | up ring split's difference about halved by such a fit on the exact's per-layer effects). None: off.
    feats_split (with load_feats_fn and samples whose rounds run one layer on several groups,
    strat_same): the layer's mean moves by that line (the parts' means over the enqueue's chips, this layer's less the
    sample's) and each chip's deviation from its layer's mean by a second fit within the rounds (each round's samples
    less their round's means): within a layer the groups' times part steeper than across layers, and a collective
    waiting on the mesh's last arrival (GLM-5.3-Flash's row all-reduce after the experts op) takes that spread. False:
    one line.
    coll_by_prev: a fabric kind's enqueues (without loads) are kinds apart by the kind before
    each (e.g. the row all-reduce after the experts op apart from the same program after an attention op): each such
    kind its own first enqueue's run, tail and groups (with coll_context, after its own program before it). False:
    off.
    local_context_kinds ((s, D[, S]), ..): every local kind whose kernels' names (joined with
    "+", sorted) contain s takes, for all its enqueues, the time of its first enqueue run after the D enqueues before it
    in the sequence (the first (s, D) that matches), with local_context's runs (merged with its stretches; on the whole
    system when the stretch holds a fabric kind). S > 1: S of the kind's enqueues spread over the sequence (its first
    and last among them) run so, each after its own D before it, and the kind's j-th enqueue takes run j mod S's time. For a local kind whose time depends on data another op writes in the
    step and no snapshot carries (e.g. a gather by an index table a collective made: run apart, it reads what the
    local system's memory held, and its time can be off by 50 times). (): off.
    sample_context D (load_fit "samples" / "strat"): each sample runs after the D enqueues before
    it in the sequence on its group's chips (the experts op after its layer's router and mHC read, as in the step; a
    sample run after the round before it otherwise), only the sample's own times taken. 0: off. -1 ("gap"): each
    sample after the enqueues between its kind's enqueue before it (that one's post_context enqueues left out) and
    itself, the step's whole stretch between two layers' ops (the kind's first enqueue: the stretches' median
    length): the rounds run one after another on the live system, and an engine the sampled kind leaves running (W1's
    DRISCs copying the next round's layer in the op's end window) then has the step's time before the next sample, not
    only the post_context enqueues (32 users W1: 120-160 us short a round, the op after it slowed by the copy left).
    strat_same (load_fit "strat"): every group takes the same order of the kind's enqueues, so a
    round's groups all run one layer (the mesh columns of a row tie through the experts op's relays: a column next to
    columns running other layers carries their mismatch). Off: each group its own order.
    strat_order (load_fit "strat"): "random", or "spread": the rounds take the kind's
    enqueues evenly spread over the sequence (round r of member m at place floor((r + phase_m) x N / rounds), phase_m =
    frac(0.5 + m x 0.618..), every group the same place: a kind whose time drifts along the step, e.g.
    GLM-5.3-Flash's 8-user experts op falling 531 -> 424 k cycles from the first MoE layer to the last, sampled as a
    stratified sample rather than a random one). strat_pool "near": each later enqueue takes its group's sample nearest
    in the sequence (its stratum's), not one by turns.
    local_load_resid (with local_load_fn): "off" (each enqueue at its fit), or
    "turns": each other enqueue of the kind also takes, chip by chip, the residual (time less fit) of its runs' j mod
    S-th (j its place among the kind's enqueues, every chip the same run): the fit gives each chip's mean, but the
    collective after the kind waits for the slowest chip, and the residuals' spread over the chips (the prefill MoE's
    gate | up: 109 k cycles a (chip, layer), 7 % of it the chip's own) puts the arrival spread back (the fit alone:
    0.86 of the exact's 1.12 M cycles a layer).
    spread_at: where local_spread / spread_samples / local_spread_loads take a kind's runs:
    "ends" (its first and last enqueues and evenly between), or "mid" (the middles of m equal parts of its
    enqueues; the first runs anyway as the kind's first, keeps its own time and is left out of the pool the others
    take). A kind's first and last enqueues are often atypical (32 users'
    KDA recurrent step on the real weights: 45.8 k cycles at 32 of 34 layers, 49.9 k and 50.7 k at the second and the
    last; the first's local run 50.0 k), and the pool of the spread runs takes them in.
    coll_context D (sync "groups"): each fabric kind's simulated enqueues (its first and its
    spread samples) run once more on the whole system right after their D enqueues before them in the sequence (every
    chip of those, as in the step; stretches that touch merged, after the rest), and the kind's tails come from that
    run: the whole system's run puts the fabric kinds back to back, apart from the local kinds, where a collective's
    tail at no arrival spread is several percent short of the step's (a 32-chip decode step's row all-reduce: 18.3 k
    against the exact's 19.2 k cycles; after its program before it 19.2 k). With coll_skew, the tails put back to no
    spread are those runs' (their own spreads). 0: off.
    post_context D (load_fit "samples" / "strat"): each round of samples also runs the
    D enqueues after its sampled enqueue in the sequence (up to the kind's next enqueue), on every chip, in the same
    whole-system run (a round whose groups run other enqueues of the kind, without strat_same: its first group's D
    after, on every chip; each chip's x from its own group's sample). An enqueue at place j (1 .. D) after
    an enqueue of the sampled kind then takes: without fabric kernels, on each chip, the mean time of the K rounds'
    runs of its (j, kind) nearest in x, the distance from the sampled kind's end (its go less the chip's end of the
    sampled enqueue before it; K = max(3, min(16, points / 8)), nearest_mean); with fabric kernels, its tails from the
    rounds' runs (end less the group's last go, the kind's groups) in place of its first run's. For an engine the
    sampled kind starts beside the programs, whose work runs on after it: W1's DRISCs copy the next layer's weights in
    the experts op's end window, and the mHC after the op is slowed by how much of the copy is left at its go (32
    users, a 12-slot W1 landing: 92 k cycles at x 15 k, 42 k from x 88 k on, the chips parted by tens of k cycles,
    which the next collective waits on); the local system has no DRISC and the kind's first run comes after another op.
    samp_prep is then called with nxt, the round after (or {} after the last), to set the engine for it (approx_step:
    each chip's DRISC table to its group's layer in the next round). 0: off.
    post_pool (with post_context): "mean" (each chip the K nearest runs' mean at its
    x), or "turns": the place's j-th enqueue also takes, chip by chip, the residual (time less that mean at its own x)
    of the chip's run in round j mod R: the mean gives each chip the time at its distance from the trigger, but what an
    engine left running does to a chip differs by chip beyond that distance (W1's copy left at the mHC's go: the row
    all-reduce after it then waits for the row's slowest chip, and the experts op after that for its column's last go:
    8 users, the column's go spread 17 k cycles in the exact, 5 k with the means). A fabric kind there takes round
    j mod R's tails, its chips' together (not their mean over the rounds)). "sample": as
    turns, but the round is the one whose run gave the sample the trigger (the sampled kind's enqueue before) took for
    the chip's group (its fabric kinds: the first group's), so that a layer's op and the enqueues after it come from
    one run (turns takes round j mod R: with strat_pool "near" another round's run than the op's, and the kinds after
    the op differ by layer, so the j-th of a kind is not after the j-th layer); when that round ran no enqueue of the
    place's kind, the round whose sampled enqueue is nearest the trigger in the sequence.
    load_split (load_fit "strat" with a slope, not load_feats_fn): "off" (a later
    enqueue's chip takes its sample's tail + the slope x (its own load - the sample's group's load)), or "shrink": the
    slope moves the enqueue's mean (its chips' mean load less the sampled enqueue's), and each chip's deviation from its
    enqueue's mean moves by a within slope b_w x (its load's deviation less the sample's), b_w fitted within the rounds
    (each round's groups' mean tails and loads less the round's means, through the origin: rounds running one enqueue
    on several groups, strat_same or strat_order "spread") and shrunk by its t (b_w x max(0, 1 - 1 / t^2)): a slope that
    holds across the enqueues (the layers' means drift with their loads) but not between the groups of one enqueue adds
    its load differences there as noise, a wider spread of the groups' ends than the step's, which the collective after
    the kind waits on (8 users: the columns' tails within a layer correlate 0.08 with their active experts, 0.41
    across the layers; the slope 1779 per group widened the mesh's last end less its mean by 5.5 k cycles a layer not
    sampled, the col_row after it +112 us). Kinds without such rounds: as "off".
    feats_within (with feats_split): "fit" (each chip's deviation from its layer's
    mean moved by the within fit at its parts less the sample's), or "keep": the layer's mean moves by the line and every
    chip keeps its sample's deviation from the sample's layer mean. A layer's columns are slow for several reasons at
    once (their loads, their place, what the routing gave them beyond the loads), and a design changes them by those
    reasons together; the within fit moves a sample's deviations to another layer's loads but keeps the sample's other
    reasons, so the layer built that way has its loads from one layer and the rest from another, and the design's change
    of the columns' spread (what a collective after the kind waits on) comes out short. With perfect samples (the
    exact's own tails at the sampled places, oracle runs caches; 32 users, real routing, 21 members): the
    column spread's change at the layers not sampled -15.7 +- 5.3 us a step against the exact with "fit", +0.7 +- 7.4
    with "keep" (a down ring depth design), the base's spread right either way (-1.0 / +1.5 us).
    snap_changed (a no-device capture, as orrery_step's default for one): each system's runs write a
    buffer's snapshot only when its bytes changed since that system's last write of it (capture.run_sequence
    snap_changed, the record kept per system across its runs: snapc_setup), and each system runs `prelude` (enqueue
    numbers n, e.g. the step's input stage before its first collective) once before its first live run, so
    that what those programs make on the device (the positions a long-context step's DSA ops read, unpacked from the
    host's packed row) is there for every later run, as in the exact run, not the mock's older copy. The runs cache
    keeps the mode ("snapc") and is used only under the same. False: every record at every enqueue.
    snap_catchup (with snap_changed): a run that starts in the middle of the step (a round of
    samples, a local or context run) first writes, on each chip at its first enqueue, the DRAM records of the earlier
    enqueues that the system has not written (snap_catchup): a no-device capture records a buffer once, at its first
    reader, and a run without that reader read zeros there (the routing's local base page: no shared expert in the
    rounds' experts op, the step 1.0-1.4 % short). False: off.
    fills_mark: a mark of the run's data fills beyond the form's own (approx_step
    --fill-l1-from: the file's digest); a runs cache keeps it ("fills") and is used only under the same (another step's
    routing makes other runs of the same enqueues). None: the form's own fills only (a cache without the mark).
    local_stall: a run on a local system (not mc) stops when no program has finished for this
    many cycles (capture.run_sequence stall_cycles) and raises LocalWaits with its stuck programs' kernel sets (a
    local kind that waits for a program it does not run with: approx_step keeps it in WAIT_KINDS and runs again; a
    WAIT_KINDS kind is not run on the local system, its time comes from a context run on the whole system after the
    enqueues before it back to its depth-th fabric enqueue, with the local_context runs); the run is not kept in the
    cache. Context runs (on the whole system) stall-check too. 0: off (such a run spins to its until and its programs are left out of
    the composition)."""
    cap = mc.cap
    t0 = time.perf_counter()
    kinds = [enqueue_kind(cap, e, level) for e in entries]
    if coll_by_prev:  # (a fabric kind apart by the kind before it: its run, tail and groups from its own place)
        kinds = [(k, "after", kinds[i - 1]) if i and is_fabric(cap, entries[i])
                 and not (load_fn is not None and load_fn(entries[i])) else k for i, k in enumerate(kinds)]
    first, keep, keep_local = {}, [], []
    local = set()
    # (WAIT_KINDS: local kinds that wait for a program they do not run with; their enqueues timed by context runs)
    waitk = {e["n"]: WAIT_KINDS[kk] for e in entries if WAIT_KINDS and (kk := kind_key(cap, e)) in WAIT_KINDS
             and not is_fabric(cap, e)} if local_chips is not None else {}
    # kinds with a load: their sampled enqueues (by the mean load over the chips)
    loads, sampled = {}, {}
    rep_of = {}  # (load_fit "spread") per kind: the enqueue run for it
    if load_fn is not None:
        by_kind = collections.defaultdict(list)
        for e, k in zip(entries, kinds):
            ld = load_fn(e)
            if ld:
                loads[e["n"]] = ld
                by_kind[k].append((sum(ld.values()) / len(ld), e["n"]))
        n_first = {}
        for e, k in zip(entries, kinds):
            n_first.setdefault(k, e["n"])
        for k, v in by_kind.items():
            if load_fit in ("samples", "first", "strat"):
                continue  # (samples, strat: planned below, with load_groups; first: each chip its first enqueue's time)
            if load_fit == "spread":
                def spread(n):
                    xs = list(loads[n].values())
                    m = sum(xs) / len(xs)
                    return sum((x - m) ** 2 for x in xs)
                rep_of[k] = max((n for _, n in v), key=lambda n: (spread(n), -n))
                continue
            if load_fit == "slope":
                f = loads.get(n_first[k])
                if f is None:
                    continue
                far = max(v, key=lambda x: (sum(abs(loads[x[1]].get(c, 0) - f[c]) for c in f), -x[1]))
                if far[1] != n_first[k] and any(loads[far[1]].get(c, 0) != f[c] for c in f):
                    sampled[k] = [far[1]]
                continue
            v.sort()
            idx = sorted({round(i * (len(v) - 1) / max(1, samples - 1)) for i in range(samples)})
            sampled[k] = [v[i][1] for i in idx]
    # (load_groups) per kind with a representative run: the chips it runs on, and every chip's stand-in among them
    subset = {}
    if load_groups is not None:
        for k, n0 in rep_of.items():
            ld = loads[n0]
            gl = collections.defaultdict(list)
            for c, x in ld.items():
                gl[load_groups(c)[0]].append(x)
            gm = {g: sum(v) / len(v) for g, v in gl.items()}
            lo = min(gm, key=lambda g: (gm[g], str(g)))
            hi = max(gm, key=lambda g: (gm[g], str(g)))
            if gm[lo] == gm[hi]:
                continue  # (no spread over the groups: every chip runs)
            run = {c for c in ld if load_groups(c)[0] in (lo, hi)}
            at = {(load_groups(c)[0], load_groups(c)[1]): c for c in run}
            stand = {}
            for c in ld:
                g, place = load_groups(c)
                if c in run:
                    stand[c] = c
                    continue
                ref_g = lo if abs(gm[g] - gm[lo]) < abs(gm[g] - gm[hi]) else hi
                stand[c] = at.get((ref_g, place))
            if any(v is None for v in stand.values()):
                continue  # (a place missing from a run group: every chip runs)
            subset[k] = {"run": run, "stand": stand}
    samp_plan = {}  # (load_fit "samples") per kind: its rounds, each {group: the enqueue that group runs}
    if load_fit == "samples" and load_groups is not None:
        for k, v in by_kind.items():
            ns = [n for _, n in v]
            groups = sorted({load_groups(c)[0] for n in ns for c in loads[n]}, key=str)
            per_g = {}
            for g in groups:
                lg = sorted(((sum(x for c, x in loads[n].items() if load_groups(c)[0] == g) /
                              max(1, sum(1 for c in loads[n] if load_groups(c)[0] == g)), n) for n in ns))
                # evenly spaced quantiles of the group's loads (the samples where the enqueues are), the first round
                # the least loaded when there are three or more (the slope's spread)
                off = 1 if rounds >= 2 else 0
                pick = [0] * off
                for r in range(off, rounds):
                    i = min(len(lg) - 1, int((r - off + 0.5) / (rounds - off) * len(lg)))
                    free = [j for j in range(len(lg)) if j not in pick]  # (the samples of one kind differ)
                    if free:
                        pick.append(min(free, key=lambda j: (abs(j - i), j)))
                pick = [lg[j][1] for j in pick]
                per_g[g] = pick
            samp_plan[k] = [{g: per_g[g][r] for g in groups} for r in range(rounds)]
    if load_fit == "strat" and load_groups is not None:
        import random  # noqa: PLC0415
        for k, v in by_kind.items():
            ns = [n for _, n in v]  # (the sequence's order: the layers)
            groups = sorted({load_groups(c)[0] for n in ns for c in loads[n]}, key=str)
            rng = random.Random(strat_seed)
            if strat_order == "spread":  # (evenly spread places, the member's phase; every group the same place)
                ph = (0.5 + strat_member * 0.6180339887498949) % 1.0
                at = [min(len(ns) - 1, int((r + ph) * len(ns) / rounds)) for r in range(rounds)]
                samp_plan[k] = [{g: ns[at[r]] for g in groups} for r in range(rounds)]
                continue
            if strat_same:  # (every group the same order: a round's groups all run one layer, as the step's columns do)
                one = rng.sample(range(len(ns)), len(ns))
                perm = {g: one for g in groups}
            else:
                perm = {g: rng.sample(range(len(ns)), len(ns)) for g in groups}
            samp_plan[k] = [{g: ns[perm[g][(strat_member * rounds + r) % len(ns)]] for g in groups}
                            for r in range(rounds)]
    fsamp = {}  # (spread_samples) per fabric kind: its enqueues run besides the first
    lspread = set()  # (local_spread) the local kinds' enqueues run besides the first
    if spread_samples > 1 or local_spread > 1 or local_spread_loads > 1:
        occ = collections.defaultdict(list)
        for e, k in zip(entries, kinds):
            occ[k].append(e)
        for k, es in occ.items():
            if len(es) < 2 or k in rep_of or k in sampled:
                continue
            if load_fit in ("samples", "first", "strat") and es[0]["n"] in loads:
                continue
            fab = is_fabric(cap, es[0])
            m = min(spread_samples if fab else (local_spread if local_chips is not None else 1), len(es))
            if (not fab and local_chips is not None and local_spread_loads and local_load_fn is not None
                    and local_load_fn(es[0])):
                m = min(local_spread_loads, len(es))
            if m < 2:
                continue
            if spread_at == "mid":  # (the middles of m equal parts: the first and last enqueues, often atypical, left out)
                idx = sorted({min(len(es) - 1, int((i + 0.5) * len(es) / m)) for i in range(m)})
            else:
                idx = sorted({round(i * (len(es) - 1) / (m - 1)) for i in range(m)})
            if fab:
                fsamp[k] = [es[i]["n"] for i in idx if i > 0]
            else:
                lspread.update(es[i]["n"] for i in idx if i > 0)
    extra = {n for v in sampled.values() for n in v} | {n for v in fsamp.values() for n in v}
    lsamp = collections.defaultdict(list)  # (local_samples) per local kind: its enqueues run besides the first
    for e, k in zip(entries, kinds):
        if e["n"] in extra and k in first and e["n"] != first[k]:
            keep.append(e)
            continue
        if e["n"] in waitk and k in first:
            continue  # (WAIT_KINDS: the first's context run stands for every enqueue of the kind)
        if ((local_samples > 1 and k in first and first[k] in local and len(lsamp[k]) < local_samples - 1
                and k not in rep_of and not lspread) or (e["n"] in lspread and k in first and first[k] in local)):
            lsamp[k].append(e["n"])
            rgs = [dict(rg, devices=[d for d in rg["devices"] if d in local_chips]) for rg in e["ranges"]]
            e = dict(e, ranges=[rg for rg in rgs if rg["devices"]])
            (keep_local if local_mc is not None else keep).append(e)
            continue
        if k in samp_plan or (sync == "replay" and k not in rep_of and e["n"] not in loads and is_fabric(cap, e)):
            first.setdefault(k, e["n"])  # (samples: run after the rest; replay: every one in the composition)
            continue
        if k not in first and (k not in rep_of or e["n"] == rep_of[k]):
            first[k] = e["n"]
            if k in subset:
                rgs = [dict(rg, devices=[d for d in rg["devices"] if d in subset[k]["run"]]) for rg in e["ranges"]]
                e = dict(e, ranges=[rg for rg in rgs if rg["devices"]])
            if local_chips is not None and not is_fabric(cap, e):
                local.add(e["n"])
                if e["n"] in waitk:
                    continue  # (not on the local system: its context run, below)
                rgs = [dict(rg, devices=[d for d in rg["devices"] if d in local_chips]) for rg in e["ranges"]]
                e = dict(e, ranges=[rg for rg in rgs if rg["devices"]])
                if local_mc is not None:
                    keep_local.append(e)
                    continue
            keep.append(e)
    lsamp_all = {n for v in lsamp.values() for n in v}
    lfeat = {}  # (local_load_fn) per local kind's enqueue: {chip: features}
    if local_load_fn is not None:
        for e, k in zip(entries, kinds):
            if k in first and first[k] in local:
                f_ = local_load_fn(e)
                if f_:
                    lfeat[e["n"]] = f_
    rep = {}
    if local_chips is not None:
        hv = {c.id: c.harvest for c in cap.spec.chips}
        every = set(local_chips) >= {c.id for c in cap.spec.chips}  # (every chip local: each its own run)
        for c in cap.spec.chips:
            same = [x for x in local_chips if hv.get(x) == c.harvest]
            rep[c.id] = c.id if every else (same[0] if same else local_chips[0])
    import os  # noqa: PLC0415
    import pickle  # noqa: PLC0415
    cache = {}
    if isinstance(runs_cache, dict):
        cache = runs_cache
    elif runs_cache and os.path.exists(runs_cache):
        try:
            with open(runs_cache, "rb") as f:
                cache = pickle.load(f)
        except (EOFError, pickle.UnpicklingError, OSError) as ex_:  # (e.g. a file cut short by a full disk)
            import warnings  # noqa: PLC0415
            warnings.warn(f"runs cache {runs_cache} unreadable ({ex_!r}): starting without it", stacklevel=2)
            cache = {}
        check_timing(cache, f"runs cache {runs_cache}")
    if base is not None:
        check_timing(base.get("cache"), "the base's runs (--base-runs)")
    snapc = snapc_marker(snap_changed, prelude, snap_catchup)
    for c_, what_ in ((cache, f"runs cache {runs_cache}"), (base.get("cache") if base is not None else None,
                                                          "the base's runs (--base-runs)")):
        if isinstance(c_, dict) and any(isinstance(k_, tuple) for k_ in c_) and c_.get("snapc") != snapc:
            raise ValueError(f"{what_} was made with snapshots {c_.get('snapc') or 'at every enqueue'}, this run "
                             f"{snapc or 'at every enqueue'} (snap_changed / prelude): its runs are not this run's")
        check_fills(c_, fills_mark, what_)
    if not cache:  # (a new cache: its runs under this timing, the stamp kept with them)
        cache["timing"] = timing_stamp()
    if fills_mark is not None:
        cache["fills"] = fills_mark
    if snapc is not None:
        cache["snapc"] = snapc
        kinds_ = "D" if snap_changed == "dram" else ""  # ("dram": the DRAM records only; the L1 ones at every enqueue)
        snapc_setup(mc, prelude, kinds_, snap_catchup)
        snapc_setup(local_mc, prelude, kinds_, snap_catchup)
        if base is not None:  # (the base's own enqueue numbers: base["prelude"], approx_step from the base capture)
            snapc_setup(base.get("local_mc"), base.get("prelude", ()), kinds_, snap_catchup)
    cache_hits = [0, 0]
    live_t = [0.0, 0.0, 0]  # (diagnostics: the runs simulated in this call: their wall time, engine time, count)
    live_sys = []  # (the whole system's runs simulated in this call, their keys: kept in the cache with base, "live_sys")
    samp_keys_ = set()  # (with base: this call's sample runs' keys)

    def rkey(kind, es, key_extra=None):
        key = (kind, gap, tuple((e["n"], tuple(tuple(rg["devices"]) for rg in e["ranges"])) for e in es))
        return key + (key_extra,) if key_extra else key

    def run_sequence(m, es, key_extra=None, pre=None, **kw2):  # (the runs through the cache: the same enqueues, chips, gap, system)
        key = rkey("local" if m is local_mc and m is not mc else "sys", es, key_extra)
        ns_ = {e["n"] for e in es}

        def own(o_):  # (a copy holding this run's enqueues only: the system's record holds every program it ran, and
            # the composition below extends the lists it gets)
            return {k_: ([r_ for r_ in v_ if r_[0] in ns_] if not str(k_).startswith("_") else
                         (dict(v_) if isinstance(v_, dict) else v_)) for k_, v_ in o_.items()}
        if key in cache:
            cache_hits[0] += 1
            return own(cache[key])
        cache_hits[1] += 1
        if pre is not None:
            pre()
        verbose = os.environ.get("ORRERY_APPROX_VERBOSE") == "1"
        if verbose:
            t_v = time.perf_counter()
            now_v = getattr(getattr(m, "sys", None), "now", 0)
            print(f"  run {key[0]}: {len(es)} enqueues (from {es[0]['n'] if es else '-'}), at {now_v} ...", flush=True)
        if until_after is not None and kw2.get("until") is None:
            kw2["until"] = m.sys.now + until_after
        if local_stall and m is not mc:
            kw2["stall_cycles"] = local_stall
        t_live = time.perf_counter()
        o = own(_seq(m, es, **kw2))
        live_t[0] += time.perf_counter() - t_live
        live_t[1] += o.get("_wall", {}).get("engine_s", 0.0)
        live_t[2] += 1
        if verbose:
            print(f"  ... {time.perf_counter() - t_v:.1f} s, now {getattr(getattr(m, 'sys', None), 'now', 0)}, "
                  f"done {o.get('_done')}", flush=True)
        cache[key] = o
        if m is mc:
            live_sys.append(key)
        live = m.__dict__.setdefault("_approx_live_end", {})  # (each chip's last DONE in the system as it ran)
        for c_, v_ in o.items():
            if not str(c_).startswith("_") and v_:
                live[c_] = max(live.get(c_, 0), max(x[2] for x in v_))
        return own(o)
    lc_of, cdurs = {}, {}  # (local_context) a local enqueue -> its group's run enqueue; per chip the context runs' times
    lc_plan = None  # (local_context) the context runs' enqueues: (on the local system, on the whole system)
    if (local_context or local_context_kinds or waitk) and local_chips is not None:
        fab_i = [is_fabric(cap, e) for e in entries]
        grp = collections.defaultdict(list)
        for i in range(1, len(entries)):
            if local_context and not fab_i[i] and first.get(kinds[i]) in local:
                grp[(kinds[i - 1], kinds[i])].append(i)
        spans_ = []
        for idxs in grp.values():
            if len(idxs) >= local_context:
                spans_.append([max(0, idxs[0] - local_context_depth), idxs[0]])
                for i in idxs:
                    lc_of[entries[i]["n"]] = entries[idxs[0]]["n"]
        if local_context_kinds:  # (named kinds: all their enqueues after their first one's own stretch)
            kidx = collections.defaultdict(list)
            for i, k in enumerate(kinds):
                if not fab_i[i] and first.get(k) in local:
                    kidx[k].append(i)
            for k, idxs in kidx.items():
                e0 = entries[idxs[0]]
                nm = "+".join(sorted({x for rg in e0["ranges"] for x in cap.program(rg["pid"]).kernel_names}))
                spec = next((t_ for t_ in local_context_kinds if t_[0] in nm), None)
                if spec is None:
                    continue
                dd, ss = int(spec[1]), max(1, int(spec[2]) if len(spec) > 2 else 1)
                ss = min(ss, len(idxs))  # (S runs spread over the kind's enqueues, the first and last among them)
                picks = sorted({round(j * (len(idxs) - 1) / (ss - 1)) for j in range(ss)}) if ss > 1 else [0]
                for p_ in picks:
                    spans_.append([max(0, idxs[p_] - dd), idxs[p_]])
                for j, i in enumerate(idxs):  # (the j-th enqueue of the kind: run j mod S's time)
                    lc_of[entries[i]["n"]] = entries[idxs[picks[j % len(picks)]]]["n"]
        if waitk:  # (WAIT_KINDS: the kind's first enqueue after its context, back to its depth-th fabric enqueue)
            wfirst = {}
            for i, k in enumerate(kinds):
                if entries[i]["n"] in waitk:
                    wfirst.setdefault(k, i)
                    lc_of[entries[i]["n"]] = entries[wfirst[k]]["n"]
            for k, i in wfirst.items():
                depth, j = waitk[entries[i]["n"]], i
                while depth > 0 and j > 0:
                    j -= 1
                    depth -= fab_i[j]
                spans_.append([j if j < i else max(0, i - 1), i])
        spans_.sort()
        merged = []
        for a_, b_ in spans_:
            if merged and a_ <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], b_)
            else:
                merged.append([a_, b_])

        def cut(e_):
            rgs_ = [dict(rg, devices=[d for d in rg["devices"] if d in local_chips]) for rg in e_["ranges"]]
            return dict(e_, ranges=[rg for rg in rgs_ if rg["devices"]])
        loc_es, sys_es = [], []
        for a_, b_ in merged:
            if any(entries[j]["n"] in waitk for j in range(a_, b_ + 1)):
                # (a WAIT_KINDS kind's stretch: every enqueue on every chip, a piece of the step as the exact runs it:
                # the kind may wait for its peers on the other chips, e.g. a send that waits for the receivers' credit)
                sys_es += [entries[j] for j in range(a_, b_ + 1)]
            elif any(fab_i[j] for j in range(a_, b_ + 1)):
                sys_es += [entries[j] if fab_i[j] else cut(entries[j]) for j in range(a_, b_ + 1)]
            else:
                loc_es += [cut(entries[j]) for j in range(a_, b_ + 1)]
        lc_plan = (loc_es, sys_es)
    pos_of = {e["n"]: i for i, e in enumerate(entries)}
    cc_plan, cc_ns = None, set()  # (coll_context) the stretches' enqueues, and the fabric enqueues timed from them
    if coll_context and sync in ("groups", "collectives", "after"):
        spans_ = []
        for k_, n0_ in first.items():
            if n0_ in local or n0_ in loads or k_ in samp_plan or k_ in sampled or not is_fabric(cap, entries[pos_of[n0_]]):
                continue
            for m_ in [n0_] + fsamp.get(k_, []):
                i_ = pos_of[m_]
                spans_.append([max(0, i_ - coll_context), i_])
                cc_ns.add(m_)
        spans_.sort()
        merged_ = []
        for a_, b_ in spans_:
            if merged_ and a_ <= merged_[-1][1] + 1:
                merged_[-1][1] = max(merged_[-1][1], b_)
            else:
                merged_.append([a_, b_])
        cc_plan = [entries[j] for a_, b_ in merged_ for j in range(a_, b_ + 1)] or None

    def post_es(n):  # (post_context: the enqueues after a sampled enqueue, up to D, stopping at its kind's next)
        i_ = pos_of[n]
        out_ = []
        for j in range(i_ + 1, min(len(entries), i_ + 1 + post_context)):
            if kinds[j] == kinds[i_]:
                break
            out_.append(entries[j])
        return out_

    gap_from = gap_starts(kinds, set(samp_plan), post_context) if sample_context < 0 else {}

    def ctx_start(i_):  # (sample_context: the first enqueue of the sample at place i_'s context)
        return gap_from[i_] if sample_context < 0 else max(0, i_ - sample_context)

    def round_es(rnd):  # (a round of samples: each group's sample on its chips, after its sample_context enqueues)
        ctx_, main_ = [], []
        for g, n in rnd.items():
            def cut_g(e_):
                rgs_ = [dict(rg, devices=[d for d in rg["devices"] if load_groups(d)[0] == g]) for rg in e_["ranges"]]
                return dict(e_, ranges=[rg for rg in rgs_ if rg["devices"]])
            if sample_context:
                i_ = pos_of[n]
                ctx_ += [cut_g(entries[j]) for j in range(ctx_start(i_), i_)]
            main_.append(cut_g(entries[pos_of[n]]))
        post_ = post_es(post_src(rnd)) if post_context and rnd else []
        return [e_ for e_ in ctx_ if e_["ranges"]] + main_ + post_

    def post_src(rnd):  # (post_context: the round's enqueue whose D enqueues after it run on every chip: the first
        # group's; with strat_same every group's. A round whose groups run other enqueues of the kind (other layers)
        # runs one layer's post enqueues on all chips: a collective among chips of several groups then runs one
        # enqueue on all of them, and each chip's place after the kind is timed from its own group's sample)
        return next(iter(rnd.values()))
    if sample_context < 0 and not strat_same:  # (gap: each group's context is its own layer's stretch cut to its chips,
        # whose collectives (the row all-reduce) span the groups and never end there; one layer a round only)
        raise ValueError("run_approx: sample_context gap (-1) goes with strat_same (every group one layer a round)")
    if sample_context and samp_offsets:
        raise ValueError("run_approx: sample_context with samp_offsets (approx_step --skew-pass) not supported")
    post_kinds = {}  # (post_context) an enqueue -> its (place after the sampled kind's enqueue before it, kind)
    post_fab = set()  # (post_context) the (place, kind)s with fabric kernels: their tails from the rounds' runs
    post_pts = collections.defaultdict(list)  # (post_context) per (place, kind): [(x, its time)] from the rounds' runs
    post_runs = collections.defaultdict(list)  # (post_context) per fabric (place, kind): [{chip: (go, end)}], a round each
    post_chip = collections.defaultdict(dict)  # (post_context) per (place, kind): {chip: [(round, x, time)]}, rounds' order
    post_round_n = {}  # (post_pool "sample") per round: the sampled enqueue its post enqueues ran after
    post_runs_ri = collections.defaultdict(list)  # (post_pool "sample") per fabric (place, kind): post_runs' rounds
    if post_context:
        if sync == "replay":
            raise ValueError("run_approx: post_context with sync 'replay' not supported")
        last_i = None
        for i_, (e_, k_) in enumerate(zip(entries, kinds)):
            if k_ in samp_plan:
                last_i = i_
            elif last_i is not None and i_ - last_i <= post_context:
                post_kinds[e_["n"]] = (i_ - last_i, k_)
                if is_fabric(cap, e_):
                    post_fab.add((i_ - last_i, k_))

    def offs_key(es):  # (samp_offsets: a sample run's offsets, part of its runs cache key)
        return ("offsets", tuple(sorted((e_["n"], c_, int(samp_offsets.get((e_["n"], c_), 0))) for e_ in es
                                        for rg in e_["ranges"] for c_ in rg["devices"])))
    sub_ns = {first[k] for k in subset}
    # (the message log belongs to the whole-system runs it was taken in (msgs_for: their keys): a log is used only with
    # those runs, both from the cache or both from the base. A log of other runs (a runs cache of a form whose kinds
    # differ, e.g. coll_by_prev's against a cache without it: its sequence another; a member's own cache against the
    # base's runs) is taken again, with those runs live. A cache without msgs_for: its log with the runs in it)
    msgs_for = tuple(rkey("sys", es0) for es0 in ([e for e in keep if e["n"] not in sub_ns],
                                                 [e for e in keep if e["n"] in sub_ns]) if es0)

    def log_ok(c_):
        return ("msgs" in c_ and all(k_ in c_ for k_ in msgs_for) and c_.get("msgs_for", msgs_for) == msgs_for)
    own_log = log_ok(cache)
    base_stats = None
    if base is not None:
        sub0 = sub_ns
        sys_lists = [[e for e in keep if e["n"] not in sub0]] + ([[e for e in keep if e["n"] in sub0]] if sub0 else [])
        samp_lists = []
        for k, plan in samp_plan.items():
            for rnd in plan:
                samp_lists.append(round_es(rnd))
        tr = _translate_base(base)
        sys_keys = [rkey("sys", es0) for es0 in sys_lists]
        sys_keys += [rkey("sys", es0, offs_key(es0)) if samp_offsets else rkey("sys", es0) for es0 in samp_lists]
        if lc_plan is not None and lc_plan[1]:
            sys_keys.append(rkey("sys", lc_plan[1], ("context", local_context_depth)))
        cc_key = rkey("sys", cc_plan, ("collctx", coll_context)) if cc_plan else None
        sys_ok = all(k in tr or k in cache for k in sys_keys)
        if cc_key is not None and sys_ok and cc_key not in tr and cc_key not in cache:
            # (coll_context: a stretch holding a changed enqueue (a local kind before a collective) has no base
            # counterpart; with every other whole-system run the base's, the collectives' records of the base's stretch
            # run are taken (their predecessors' change left out, as the local windows leave the collectives), not the
            # whole system again)
            inv_ = {nb: nd for nd, nb in base["map"].items()}
            for kb, vb in base["cache"].items():
                if isinstance(kb, tuple) and len(kb) == 4 and kb[0] == "sys" and kb[3] == ("collctx", coll_context):
                    cache[cc_key] = _translate_run(vb, inv_, base["pid"])
                    break
        elif cc_key is not None:
            sys_keys.append(cc_key)
            sys_ok = all(k in tr or k in cache for k in sys_keys)
        seed_ = cache.pop("seed_sys", None)
        if seed_ and not sys_ok:
            # (a later member's runs cache seeded with member 0's own whole-system runs (orrery_screen, a design of
            # collectives whose member 0 simulated none of its samples): taken only when every whole-system run comes
            # from them or the base, so that nothing runs live, as none of them would have run after anything but
            # member 0's same runs; else this member's runs live, as without the seed)
            for k_ in seed_[0]:
                cache.pop(k_, None)
            if seed_[1]:
                cache.pop("msgs", None)
                cache.pop("msgs_for", None)
            own_log = log_ok(cache)
            sys_ok = all(k in tr or k in cache for k in sys_keys)
        samp_keys = set(sys_keys[len(sys_lists):len(sys_lists) + len(samp_lists)])
        samp_keys_ |= samp_keys
        partial = 0
        for k, v in tr.items():
            if k in ("msgs", "msgs_for"):
                continue  # (the log: below, with the runs it was taken in)
            if k[0] == "sys":
                if sys_ok:
                    cache.setdefault(k, v)
                elif base.get("sys_partial") and k in samp_keys and k not in cache:
                    # (sys_partial: the samples whose enqueues are the base's, from the base, after this design's own
                    # runs before them in the system: a design of collectives only keeps the base's samples, their
                    # history the design's last run only)
                    cache[k] = v
                    partial += 1
            else:
                cache.setdefault(k, v)
        if sys_ok and not own_log and log_ok(tr):  # (the base's log, with the base's runs it was taken in)
            cache["msgs"] = tr["msgs"]
            for k_ in msgs_for:
                cache[k_] = tr[k_]
            own_log = True
        base_stats = {"sys_from_base": sys_ok, "sys_same_as_base": all(k in tr for k in sys_keys),
                      "sys_runs": len(sys_keys), "sys_partial": partial, **base.get("stats", {})}
    msgs_stale = False
    if sync in ("groups", "collectives", "after"):
        if own_log:
            cache["msgs_for"] = msgs_for
        else:  # (no log of these runs: taken again, the runs live; msgs_retaken when a log of others was there)
            msgs_stale = "msgs" in cache
            cache.pop("msgs", None)
            cache.pop("msgs_for", None)
            for k_ in msgs_for:
                cache.pop(k_, None)
    if sync in ("groups", "collectives", "after") and "msgs" not in cache:
        mc.sys.msg_log(True, gap=1000)
        mc.sys.take_msgs()
    # (a kind run on a part of the chips goes after the rest, alone: the other chips would otherwise go on to the next
    # collectives early and send through the part's chips while it runs)
    out = run_sequence(mc, [e for e in keep if e["n"] not in sub_ns], gap=lambda n, chip: gap, **kw)
    engine_sub = 0.0
    if sub_ns:
        out2 = run_sequence(mc, [e for e in keep if e["n"] in sub_ns], gap=lambda n, chip: gap, **kw)
        engine_sub = out2["_wall"]["engine_s"]
        for c in cap.spec.chips:
            if out2.get(c.id):
                out[c.id] = out.get(c.id, []) + out2[c.id]
        out["_wall"] = {k: out["_wall"].get(k, 0) + v for k, v in out2["_wall"].items()}
        out["_skipped"] = {**out["_skipped"], **out2["_skipped"]}
        out["_done"] = out["_done"] and out2["_done"]
    samples = {}  # (load_fit "samples") per kind: [{"n", "g", "load", "tail": {place: t}, "dur": {place: t}}]
    by_n_ = {e["n"]: e for e in entries}
    feats_memo = {}

    def feats_of(e_):  # (load_feats_fn: each enqueue's parts per chip, once)
        if e_["n"] not in feats_memo:
            feats_memo[e_["n"]] = load_feats_fn(e_) or {}
        return feats_memo[e_["n"]]

    def feats_mean(e_):  # (feats_split: the parts' means over the enqueue's chips)
        fv_ = list(feats_of(e_).values())
        return [sum(f_[j] for f_ in fv_) / len(fv_) for j in range(len(fv_[0]))]
    if samp_plan:
        by_n = {e["n"]: e for e in entries}
        for k, plan in samp_plan.items():
            samples[k] = []

            def prep_of(ri_, rnd_, plan_=plan):  # (samp_prep before a round simulated; post_context: and the round after)
                if samp_prep is None:
                    return None
                if not post_context:
                    return lambda: samp_prep(rnd_)
                return lambda: samp_prep(rnd_, nxt=plan_[ri_ + 1] if ri_ + 1 < len(plan_) else {})
            for ri, rnd in enumerate(plan):
                es = round_es(rnd)
                if samp_offsets:
                    okey = offs_key(es)
                    # (each chip's go held to the system's now + the dispatcher's delay + its offset, through the ring
                    # stall's wait on the chip's last DONE: under dispatch_preload the dispatcher does not read gap)
                    live = mc.__dict__.get("_approx_live_end", {}) if not isinstance(mc, type(None)) else {}
                    hit_ = rkey("sys", es, okey) in cache  # (from the cache: the system not asked, a lazy one not booted)
                    t0_ = 0 if hit_ else getattr(getattr(mc, "sys", None), "now", 0) + (dispatch["go_mc"] if dispatch else gap)
                    miss_ = [] if hit_ else [c_ for e_ in es for rg in e_["ranges"] for c_ in rg["devices"] if c_ not in live]
                    if miss_ and dispatch:  # (the go is held through the chips' last DONE in this system: none)
                        raise NeedLive(f"samp_offsets: {len(miss_)} chips have run nothing in this system (their runs "
                                       f"came from the cache), so their go cannot be held (approx_step relives them)")
                    o3 = run_sequence(mc, es, key_extra=okey, pre=prep_of(ri, rnd),
                                      ring_wait=lambda n, chip, ns_=set(rnd.values()): (
                                          (1, max(0, t0_ + int(samp_offsets.get((n, chip), 0)) - live[chip]))
                                          if chip in live and n in ns_ else None),  # (post_context's: as in the step)
                                      gap=lambda n, chip: gap + int(samp_offsets.get((n, chip), 0)), **kw)
                else:
                    o3 = run_sequence(mc, es, pre=prep_of(ri, rnd),
                                      gap=lambda n, chip: gap, **kw)
                engine_sub += o3["_wall"]["engine_s"]
                # (a diagnostic, approx_step --drisc-log: each round's programs as the system ran them, (n, go, end) by
                # chip in the system's cycles, beside its plan; kept on mc's own dict, so a lazy system is not booted)
                mc.__dict__.setdefault("_approx_rounds", []).append(
                    {"kind": str(k), "ri": ri, "rnd": {str(g_): n_ for g_, n_ in rnd.items()},
                     "progs": {str(c_): [list(x_) for x_ in v_] for c_, v_ in o3.items() if not str(c_).startswith("_")}})
                out["_wall"] = {kk: out["_wall"].get(kk, 0) + vv for kk, vv in o3["_wall"].items()}
                out["_skipped"] = {**out["_skipped"], **o3["_skipped"]}
                out["_done"] = out["_done"] and o3["_done"]
                if post_context and rnd and (use_rounds is None or ri in use_rounds):
                    n_s = post_src(rnd)
                    post_round_n[ri] = n_s
                    for e_p in post_es(n_s):
                        pk_ = post_kinds.get(e_p["n"])
                        if pk_ is None:
                            continue
                        if pk_ in post_fab:
                            post_runs_ri[pk_].append(ri)
                            post_runs[pk_].append({c_: next((go_, end_) for m_, go_, end_ in reversed(v_) if m_ == e_p["n"])
                                                   for c_, v_ in o3.items() if not str(c_).startswith("_")
                                                   and any(m_ == e_p["n"] for m_, _, _ in v_)})
                            continue
                        for c_, v_ in o3.items():
                            if str(c_).startswith("_"):
                                continue
                            n_c = rnd.get(load_groups(c_)[0], n_s)  # (the chip's own group's sample: x from its end)
                            te_ = next((end_ for m_, _, end_ in reversed(v_) if m_ == n_c), None)
                            tp_ = next(((go_, end_) for m_, go_, end_ in reversed(v_) if m_ == e_p["n"]), None)
                            if te_ is not None and tp_ is not None:
                                post_pts[pk_].append((tp_[0] - te_, tp_[1] - tp_[0]))
                                post_chip[pk_].setdefault(c_, []).append((ri, tp_[0] - te_, tp_[1] - tp_[0]))
                for g, n in rnd.items():
                    # (the last run of n on the chip: the system's record holds every program it ran, and a skew
                    # pass runs a sample's enqueue again)
                    got = {c.id: next(((go, end) for m, go, end in reversed(o3.get(c.id, [])) if m == n), None)
                           for c in cap.spec.chips if load_groups(c.id)[0] == g}
                    got = {c: v for c, v in got.items() if v is not None}
                    if not got or (use_rounds is not None and ri not in use_rounds):
                        continue
                    lg = max(go for go, _ in got.values())
                    ld = [loads[n][c] for c in got if c in loads[n]]
                    if load_feats_fn is not None and feats_of(by_n_[n]):
                        fv = [feats_of(by_n_[n])[c] for c in got if c in feats_of(by_n_[n])]
                        fmean = tuple(sum(f[j] for f in fv) / len(fv) for j in range(len(fv[0]))) if fv else None
                    else:
                        fmean = None
                    samples[k].append({"n": n, "g": g, "load": sum(ld) / max(1, len(ld)), "feats": fmean,
                                       "tail": {load_groups(c)[1]: end - lg for c, (go, end) in got.items()},
                                       "dur": {load_groups(c)[1]: end - go for c, (go, end) in got.items()}})
    msgs = None
    sys_progs = {c.id: list(out.get(c.id, [])) for c in cap.spec.chips}
    if sync in ("groups", "collectives", "after"):
        if "msgs" in cache:
            msgs = cache["msgs"]
        else:
            msgs, lost = mc.sys.take_msgs()
            mc.sys.msg_log(False)
            cache["msgs"] = msgs
            cache["msgs_for"] = msgs_for
    engine = out["_wall"]["engine_s"]
    if keep_local:
        lkey = rkey("local", keep_local)
        if base is not None and lkey not in cache:
            wkey = lkey + (("windows",) + tuple(base["window"]),)
            if wkey not in cache:
                cache[wkey] = _local_windows(base, keep_local, local_chips, local_mc, run_sequence, gap,
                                             dict(kw, stall_cycles=local_stall) if local_stall else kw)
                cache_hits[1] += 1
            lout = {k_: (list(v_) if not str(k_).startswith("_") else (dict(v_) if isinstance(v_, dict) else v_))
                    for k_, v_ in cache[wkey].items()}
            base_stats["local_windows"] = lout.get("_windows")
        else:
            lout = run_sequence(local_mc, keep_local, gap=lambda n, chip: gap, **kw)
        engine += lout["_wall"]["engine_s"]
        for x in local_chips:
            out[x] = sorted(out.get(x, []) + lout.get(x, []), key=lambda p: p[1])
        out["_skipped"] = {**out["_skipped"], **lout["_skipped"]}
        out["_done"] = out["_done"] and lout["_done"]
    cc_progs = {}  # (coll_context) per chip: {n: (go, end)} in the stretches' run
    if cc_plan:
        occ = run_sequence(mc, cc_plan, key_extra=("collctx", coll_context), gap=lambda n, chip: gap, **kw)
        engine += occ["_wall"]["engine_s"]
        for c_, v_ in occ.items():
            if not str(c_).startswith("_"):
                cc_progs[c_] = {n_: (go_, end_) for n_, go_, end_ in v_}
    lc_stats = None
    if lc_plan is not None:
        loc_es, sys_es = lc_plan
        lm_ = local_mc if local_mc is not None else mc
        for m_, es_ in ((lm_, loc_es), (mc, sys_es)):
            if not es_:
                continue
            oc = run_sequence(m_, es_, key_extra=("context", local_context_depth), gap=lambda n, chip: gap,
                              **(dict(kw, stall_cycles=local_stall) if local_stall else kw))
            engine += oc["_wall"]["engine_s"]
            for c_, v_ in oc.items():
                if not str(c_).startswith("_"):
                    for n_, go_, end_ in v_:
                        cdurs.setdefault(c_, {})[n_] = end_ - go_
        lc_stats = {"groups": len(set(lc_of.values())), "enqueues": len(lc_of), "local_run": len(loc_es),
                    "system_run": len(sys_es)}
    if base is not None:  # (the whole-system runs this design run simulated, and whether a sample among them: a later
        # member may start from the others, orrery_screen seed_from_member0; over the calls of one process, e.g. passes)
        old_ = cache.get("live_sys") or ((), False)
        cache["live_sys"] = (tuple(dict.fromkeys(tuple(old_[0]) + tuple(live_sys))),
                             bool(old_[1]) or any(k_ in samp_keys_ for k_ in live_sys))
    if runs_cache and not isinstance(runs_cache, dict) and cache_hits[1]:
        tmp_ = f"{runs_cache}.{os.getpid()}"  # (written whole, then renamed: a reader never sees a part of it)
        with open(tmp_, "wb") as f:
            pickle.dump(cache, f)
        os.replace(tmp_, runs_cache)
    wall = time.perf_counter() - t0
    res = {"_approx": {"cache_hits": cache_hits[0], "cache_runs": cache_hits[1],"kinds": len(first), "run": len(keep) + len(keep_local), "local": len(local),
                       "sampled": sum(len(v) for v in sampled.values()),
                       "spread_samples": sum(len(v) for v in fsamp.values()), "wall_s": wall,
                       "engine_s": engine, "engine_system_s": out["_wall"]["engine_s"],
                       "engine_local_s": engine - out["_wall"]["engine_s"], "engine_subset_s": engine_sub,
                       "live": {"runs": live_t[2], "wall_s": live_t[0], "engine_s": live_t[1]}}}
    durs = {c.id: {n: end - go for n, go, end in out.get(c.id, [])} for c in cap.spec.chips}
    lfit = {}  # (local_load_fn) per local kind: the coefficients (a, b1, ..) of its least squares
    lres = {}  # (local_load_resid) per local kind: {run's enqueue: {chip: its time less the fit at its features}}
    if lfeat:
        import numpy as np  # noqa: PLC0415
        lstats = {}
        for k, n0 in first.items():
            if n0 not in local or n0 not in lfeat:
                continue
            runs_ = [n0] + lsamp.get(k, [])
            if any(m not in lfeat for m in runs_):
                continue
            pts = [(tuple(lfeat[m][c]), durs[c][m]) for m in runs_ for c in lfeat[m] if m in durs.get(c, {})]
            xs = {x for x, _ in pts}
            if len(xs) < 2:
                continue
            X = np.array([(1.0, *x) for x, _ in pts])
            y = np.array([float(t) for _, t in pts])
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            res_ = y - X @ coef
            lfit[k] = coef
            if local_load_resid == "turns":
                lres[k] = {m: {c: durs[c][m] - float(coef[0] + sum(b * x for b, x in zip(coef[1:], lfeat[m][c])))
                               for c in lfeat[m] if m in durs.get(c, {})} for m in runs_}
            lstats[str(n0)] = {"coef": [round(float(v), 1) for v in coef], "points": len(pts), "distinct": len(xs),
                               "r2": round(float(1 - res_.var() / y.var()), 4) if y.var() > 0 else None}
        res["_approx"]["local_load_fits"] = lstats
    slopes = {}  # (load_fit "slope") per kind: b
    if load_fit == "slope":
        for k, v in sampled.items():
            n0, n1 = first[k], v[0]
            pts = [(loads[n1][c] - loads[n0][c], durs[c][n1] - durs[c][n0]) for c in loads[n0]
                   if c in loads[n1] and n0 in durs.get(c, {}) and n1 in durs.get(c, {})]
            sxx = sum(x * x for x, _ in pts)
            slopes[k] = sum(x * y for x, y in pts) / sxx if sxx else 0.0
    if load_fit == "spread":
        for k, n0 in rep_of.items():
            pts = [(loads[n0][c], durs[c][n0]) for c in loads[n0] if n0 in durs.get(c, {})]
            mx = sum(x for x, _ in pts) / max(1, len(pts))
            my = sum(y for _, y in pts) / max(1, len(pts))
            sxx = sum((x - mx) ** 2 for x, _ in pts)
            slopes[k] = sum((x - mx) * (y - my) for x, y in pts) / sxx if sxx else 0.0
    for k, v in samples.items():
        pts = [(x["load"], sum(x["tail"].values()) / len(x["tail"])) for x in v]
        mx = sum(x for x, _ in pts) / max(1, len(pts))
        my = sum(y for _, y in pts) / max(1, len(pts))
        sxx = sum((x - mx) ** 2 for x, _ in pts)
        slopes[k] = sum((x - mx) * (y - my) for x, y in pts) / sxx if sxx else 0.0
    if slope_value is not None:
        for k in list(slopes) + [k for k in sampled if k not in slopes]:
            slopes[k] = float(slope_value)
    if slopes_fixed:
        for k in list(slopes):
            if str(first[k]) in slopes_fixed:
                slopes[k] = float(slopes_fixed[str(first[k])])
    split_within = {}  # (load_split "shrink") per kind: the within slope, shrunk
    split_mean = {}  # (load_split) per enqueue: its chips' mean load
    if load_split == "shrink":
        for k, v in samples.items():
            if k in slopes and load_feats_fn is None:
                by_r = collections.defaultdict(list)
                for x in v:
                    by_r[x["n"]].append((x["load"], sum(x["tail"].values()) / len(x["tail"])))
                w_ = within_slope(list(by_r.values()))
                if w_ is not None:
                    split_within[k] = w_
        res["_approx"]["load_split"] = {str(first[k]): [round(v_[0], 1), round(v_[1], 1), round(v_[2], 2)]
                                        for k, v_ in split_within.items()}

    def mean_load(n_):
        if n_ not in split_mean:
            v_ = list(loads.get(n_, {}).values())
            split_mean[n_] = sum(v_) / len(v_) if v_ else 0.0
        return split_mean[n_]
    feat_fit = {}  # (load_feats_fn) per kind: (intercept, b1, b2, ..) of the samples' tails on the load's parts
    feat_within = {}  # (feats_split) per kind: (b1, b2, ..) within the rounds
    if load_feats_fn is not None:
        import numpy as np  # noqa: PLC0415
        for k, v in samples.items():
            pts = [(x["feats"], sum(x["tail"].values()) / len(x["tail"])) for x in v if x.get("feats")]
            if pts and len(pts) > len(pts[0][0]) + 1:
                X = np.array([[1.0, *f] for f, _ in pts])
                coef = np.linalg.lstsq(X, np.array([y for _, y in pts]), rcond=None)[0]
                feat_fit[k] = [float(c_) for c_ in coef]
                if feats_split:  # (within the rounds: each round's samples less their round's means)
                    rn = [x["n"] for x in v if x.get("feats")]
                    F_ = np.array([f for f, _ in pts])
                    Y_ = np.array([y for _, y in pts])
                    keep_ = np.array([rn.count(q) > 1 for q in rn])
                    for q in set(rn):
                        m_ = np.array([q_ == q for q_ in rn])
                        F_[m_] -= F_[m_].mean(0)
                        Y_[m_] -= Y_[m_].mean()
                    if keep_.sum() > F_.shape[1]:
                        feat_within[k] = [float(b) for b in np.linalg.lstsq(F_[keep_], Y_[keep_], rcond=None)[0]]
        res["_approx"]["feat_fit"] = {str(first[k]): [round(c_, 1) for c_ in v] for k, v in feat_fit.items()}
        if feats_split:
            res["_approx"]["feat_within"] = {str(first[k]): [round(c_, 1) for c_ in v] for k, v in feat_within.items()}
    if base_stats is not None:
        res["_approx"]["base"] = base_stats
    if lc_stats is not None:
        res["_approx"]["local_context"] = lc_stats
    if msgs_stale:  # (the cached message log was another run's: taken again with the whole system's runs live)
        res["_approx"]["msgs_retaken"] = True
    res["_approx"]["slopes"] = {str(first[k]): b for k, b in slopes.items()}
    res["_approx"]["subset"] = {str(first[k]): len(v["run"]) for k, v in subset.items()}
    res["_approx"]["samples"] = {str(first[k]): [(x["n"], str(x["g"]), x["load"]) for x in v] for k, v in samples.items()}
    res["_approx"]["sample_tails"] = {str(first[k]): [(x["n"], str(x["g"]), sum(x["tail"].values()) / len(x["tail"]))
                                                      for x in v] for k, v in samples.items()}
    # the fabric kinds' groups (sync "groups"): the chips that sent to each other while the kind's run went on (the
    # message log), and each chip's tail (its end less its group's last go in that run)
    tails = {}  # first enqueue -> {chip: tail}
    post_tail = {}  # (post_context) per fabric (place, kind): {chip: tail} from the rounds' runs
    post_tail_r = {}  # (post_pool "turns") per fabric (place, kind): [{chip: tail}], the rounds' order
    skew_norm = set()  # (coll_skew) the kinds whose tails are at no spread
    group_of = {}  # first enqueue -> {chip: group}
    if msgs is not None:
        spans = {c: sorted((go, end, n) for n, go, end in v) for c, v in sys_progs.items()}  # (the whole system's)
        by_n = {e["n"]: e for e in entries}
        sync_ns = {n0 for k, n0 in first.items() if n0 not in local and is_fabric(cap, by_n[n0])
                   and k not in samp_plan and (k not in sampled and (k not in slopes or sync == "groups"))}
        parent = {}

        def find(x):
            while parent.get(x, x) != x:
                parent[x] = parent.get(parent[x], parent[x])
                x = parent[x]
            return x
        ids = [c.id for c in cap.spec.chips]  # (the log names chips by their place in the system)
        for t, a, b in msgs:
            a, b = ids[a], ids[b]
            sp = spans.get(a)
            if not sp:
                continue
            i = bisect.bisect_right(sp, (t, float("inf"), 0)) - 1
            # (the landing time: within the sender's run of n, or up to a link's latency after it)
            if i < 0 or sp[i][2] not in sync_ns or t > sp[i][1] + 1000:
                continue
            n = sp[i][2]
            ra, rb = find((n, a)), find((n, b))
            if ra != rb:
                parent[ra] = rb
        def run_of(m):  # (an enqueue's (go, end) per chip: the coll_context stretches' run when it has it)
            if m in cc_ns and any(m in v for v in cc_progs.values()):
                return {c: v[m] for c, v in cc_progs.items() if m in v}
            return {c: next((go, end) for n, go, end in v if n == m) for c, v in sys_progs.items()
                    if any(n == m for n, _, _ in v)}
        for n0 in sync_ns:
            run = run_of(n0)
            members = {c: find((n0, c)) for c in run if any(n == n0 for n, _, _ in sys_progs.get(c, []))}
            run = {c: v for c, v in run.items() if c in members}
            gl = {}
            for c, g in members.items():
                gl[g] = max(gl.get(g, 0), run[c][0])
            group_of[n0] = members
            tails[n0] = {c: run[c][1] - gl[g] for c, g in members.items()}
            if coll_skew:  # (each chip's tail at no spread, the mean over the kind's runs: its first and spread samples)
                sk_s, sk_cap = coll_skew
                k0_ = next((k for k, v in first.items() if v == n0), None)
                acc = collections.defaultdict(list)
                for m in [n0] + fsamp.get(k0_, []):
                    rm = run_of(m)
                    gl2, gf2 = {}, {}
                    for c, g in members.items():
                        if c in rm:
                            gl2[g] = max(gl2.get(g, 0), rm[c][0])
                            gf2[g] = min(gf2.get(g, 1 << 62), rm[c][0])
                    for c, g in members.items():
                        if c in rm:
                            acc[c].append(rm[c][1] - gl2[g] + sk_s * min(gl2[g] - gf2[g], sk_cap))
                tails[n0] = {c: sum(v) / len(v) for c, v in acc.items()}
                skew_norm.add(n0)
            k0 = next((k for k, v in first.items() if v == n0), None)
            if k0 in subset:  # (the chips not run: their own group, the tail of their stand-in)
                for c, ref in subset[k0]["stand"].items():
                    if c not in members and ref in tails[n0]:
                        group_of[n0][c] = ("load group", load_groups(c)[0])
                        tails[n0][c] = tails[n0][ref]
        for pk_, runs_ in post_runs.items():  # (post_context: a fabric kind's tails after the sampled kind, its rounds')
            n0 = first.get(pk_[1])
            if n0 not in group_of:
                continue
            acc = collections.defaultdict(list)
            for r_ in runs_:
                gl2, gf2 = {}, {}
                for c, g in group_of[n0].items():
                    if c in r_:
                        gl2[g] = max(gl2.get(g, 0), r_[c][0])
                        gf2[g] = min(gf2.get(g, 1 << 62), r_[c][0])
                for c, g in group_of[n0].items():
                    if c in r_:
                        acc[c].append(r_[c][1] - gl2[g] + (coll_skew[0] * min(gl2[g] - gf2[g], coll_skew[1])
                                                           if n0 in skew_norm else 0))
            post_tail[pk_] = {c: sum(v) / len(v) for c, v in acc.items()}
            if post_pool in ("turns", "sample"):  # (each round's tails, its chips together: the j-th enqueue takes round j
                # mod R's; sample: the round whose run gave the trigger's sample)
                post_tail_r[pk_] = [{c: v[i] for c, v in acc.items() if len(v) > i}
                                    for i in range(max(map(len, acc.values()), default=0))]
        if cc_ns:
            res["_approx"]["coll_context"] = {"depth": coll_context, "enqueues": len(cc_ns),
                                              "stretch": len(cc_plan or []),
                                              "tails": {str(n0): round(sum(tails[n0].values()) / max(1, len(tails[n0])))
                                                        for n0 in sync_ns if n0 in tails}}
        res["_approx"]["sync_groups"] = {str(n0): len(set(m.values())) for n0, m in group_of.items()}
        res["_approx"]["sync_members"] = {str(n0): sorted(sorted(c for c in m if m[c] == g) for g in set(m.values()))
                                          for n0, m in group_of.items()}
    tchip = {}
    for c in cap.spec.chips:
        progs = out.get(c.id, [])
        if not progs and not rep:
            res[c.id] = []
            continue
        starts = [go for _, go, _ in progs] + [go for x in local_chips or [] for _, go, _ in out.get(x, [])[:1]]
        tchip[c.id] = min(starts) - gap  # (the first go is `gap` after the system's start; the two systems start together)
    seqs = {c: [] for c in tchip}
    lplace, lcount = {}, collections.Counter()  # (local_pool "turns") each enqueue's place among its kind's
    for e, k in zip(entries, kinds):
        lplace[e["n"]] = lcount[k]
        lcount[k] += 1
    place_of = {}  # (samples) per kind: each enqueue's place among the kind's enqueues
    alt_place = {}  # (alternate) per kind: each enqueue's place
    for e, k in zip(entries, kinds):
        if k in samples:
            pk = place_of.setdefault(k, {})
            pk[e["n"]] = len(pk)
    gidx = {}  # (samples) a group's index (its order in the plan)
    for k, plan in samp_plan.items():
        for i, g in enumerate(plan[0]):
            gidx.setdefault(k, {})[g] = i
    # (sync "replay") the collectives of a stretch between two kinds with loads, run in one call with every chip's gap
    # before each holding the composed local work since the one before it on that chip
    seg = {"pending": [], "items": collections.defaultdict(list), "acc": collections.defaultdict(int), "gaps": {}}
    rep_images = collections.OrderedDict()
    replay_stats = {"calls": 0, "programs": 0, "engine_s": 0.0}

    def flush():
        pending, items, gaps = seg["pending"], seg["items"], seg["gaps"]
        res_sim, delta = {}, 0
        cum = {}  # the cycles taken out of the gaps before each collective (common to its chips), summed
        if pending:
            firsts = {}
            for c, its in items.items():
                k0 = next((i for i, it in enumerate(its) if it[0] == "rep"), None)
                if k0 is not None:
                    firsts[c] = (its[k0][1], tchip[c] + gaps[(its[k0][1], c)])
            lo = min(v[1] for v in firsts.values())
            g2 = dict(gaps)
            for c, (n, want) in firsts.items():
                g2[(n, c)] = gap + want - lo
            # Only the chips' offsets matter to a collective, not the idle time before it (the routers spin through
            # it, the most of a replay's work): each later one's gaps less their least but `gap`, put back after
            k_sum = 0
            for i, e in enumerate(pending):
                cs = [c for c in items if (e["n"], c) in g2]
                if i and cs:
                    k = min(g2[(e["n"], c)] for c in cs) - gap
                    for c in cs:
                        g2[(e["n"], c)] -= k
                    k_sum += k
                cum[e["n"]] = k_sum
            now0 = mc.sys.now
            o = _seq(mc, pending, gap=lambda n, chip: g2[(n, chip)], dedup_every=0, images=rep_images, **kw)
            replay_stats["calls"] += 1
            replay_stats["programs"] += sum(len(rg["devices"]) for e in pending for rg in e["ranges"])
            replay_stats["engine_s"] += o["_wall"]["engine_s"]
            res["_skipped"].update(o["_skipped"])
            res_sim = {(c, n): (g + cum[n], d + cum[n]) for c in tchip for n, g, d in o.get(c, []) if n in cum}
            delta = now0 + gap - lo
        for c, its in items.items():
            t = tchip[c]
            for it in its:
                if it[0] == "loc":
                    seqs[c].append((it[1], t + gap, t + gap + it[2]))
                    t = t + gap + it[2]
                elif (c, it[1]) in res_sim:
                    g, d = res_sim[(c, it[1])]
                    seqs[c].append((it[1], g - delta, d - delta))
                    t = d - delta
            tchip[c] = t
        seg["pending"], seg["items"], seg["acc"], seg["gaps"] = [], collections.defaultdict(list), \
            collections.defaultdict(int), {}

    res["_skipped"] = dict(out["_skipped"])

    pre_of = {}  # (dispatch) (n, chip) -> (the program's preload cycles, its cores)
    last_pt = {}  # (dispatch) per chip: the composed write time (pt) of the last program's launch and config
    last_chain = {}  # (dispatch, dispatch_pre_depth) per chip: the dispatcher's own chain of write times, unclamped

    pre_key = (dispatch["w_base"], dispatch["w_core"], dispatch["w_group"], bool(dispatch.get("w_rta")),
               tuple(sorted(dispatch["w_cb"].items())) if dispatch.get("w_cb") else None) if dispatch else None

    def prog_pre(pid):  # (a program's preload cycles and cores: the same at every enqueue and chip; kept on the program
        # for every call of a process, the round split's compositions too)
        prog = cap.program(pid)
        memo = prog.__dict__.setdefault("_orrery_pre", {})
        hit = memo.get(pre_key)
        if hit is None:
            fx = prog_facts(cap, prog)
            cores, ng = fx["cores"], fx["groups"]
            nc = _rta_cores(prog) if dispatch.get("w_rta") else cores
            v = dispatch["w_base"] + dispatch["w_core"] * max(0, nc - 1) + dispatch["w_group"] * max(0, ng - 1)
            if dispatch.get("w_cb"):  # (dispatch_w_cb: its CB config's multicasts, as capture's pre_extra)
                v += _cb_cycles(prog, dispatch["w_cb"])
            hit = memo[pre_key] = (v, cores)
        return hit

    def pre_cycles(n, c):
        if (n, c) not in pre_of:
            pre_of[(n, c)] = next((prog_pre(rg["pid"]) for rg in by_n_all[n]["ranges"] if c in rg["devices"]), (0, 1))
        return pre_of[(n, c)]
    by_n_all = {e["n"]: e for e in entries}

    def go_at(c, n):  # (the dispatcher's go: gap after the previous end, and no sooner than a ring stall allows)
        if dispatch and seqs[c]:  # (preload: capi.cpp launch_next's go, the run_approx docstring)
            pre, cores = pre_cycles(n, c)
            prev_go, prev_end = seqs[c][-1][1], tchip[c]
            depth = dispatch.get("depth", 0)
            src = (last_chain.get(c, prev_go) if depth else last_pt.get(c, prev_go) if dispatch["pre_ahead"]
                   else prev_go)
            chain = src + pre
            if depth >= 2 and len(seqs[c]) >= depth:  # (program k - D's end: seqs[c][-1] is k - 1)
                chain = max(chain, seqs[c][-depth][2])
            pt = max(prev_go + dispatch["look"], chain)
            rw = ring_wait.get((n, c)) if ring_wait and dispatch["ring_pre"] else None
            if rw and rw[0] == 1:  # (its ring slot the previous program's: written at that program's last DONE)
                pt = prev_end + max(dispatch["look"], rw[1])
                chain = max(chain, prev_end + rw[1])
            elif rw and len(seqs[c]) >= rw[0] >= 2:
                r = seqs[c][-(rw[0] - 1) - 1][2] + rw[1]
                pt, chain = max(pt, r), max(chain, r)
            last_chain[c] = chain
            g = max(prev_end + (dispatch["go_mc"] if cores > 1 else dispatch["go_uc"]), prev_end + dispatch["look"], pt)
            last_pt[c] = pt
        else:
            g = tchip[c] + gap
        if ring_wait:
            rw = ring_wait.get((n, c))
            if rw and len(seqs[c]) >= rw[0] >= 1:
                g = max(g, seqs[c][-rw[0]][2] + rw[1])
        return g
    post_fit = {}  # (post_context) per (place, kind): (the runs' x sorted, their times, K)
    for pk_, v_ in post_pts.items():
        v_ = sorted(v_)
        post_fit[pk_] = ([x_ for x_, _ in v_], [d_ for _, d_ in v_], max(3, min(16, len(v_) // 8)))

    def post_time(pk_, x):  # (the mean time of the K runs nearest in x)
        return nearest_mean(*post_fit[pk_], x)
    if feats_within not in ("fit", "keep"):
        raise ValueError(f"run_approx: feats_within {feats_within!r}")
    if post_pool not in ("mean", "turns", "sample"):
        raise ValueError(f"run_approx: post_pool {post_pool!r}")
    post_res = {}  # (post_pool "turns") per (place, kind): {chip: [its residual in each round, the rounds' order]}
    post_seen = collections.Counter()  # (post_pool "turns") per (place, kind): its enqueues composed so far
    post_res_ri = {}  # (post_pool "sample") per (place, kind): {chip: {round: its residual}}
    if post_pool == "turns":
        for pk_, by_c in post_chip.items():
            if pk_ in post_fit:
                post_res[pk_] = {c_: [t_ - post_time(pk_, x_) for _, x_, t_ in sorted(v_)] for c_, v_ in by_c.items()}
    if post_pool == "sample":
        for pk_, by_c in post_chip.items():
            if pk_ in post_fit:
                post_res_ri[pk_] = {c_: {r_: t_ - post_time(pk_, x_) for r_, x_, t_ in v_} for c_, v_ in by_c.items()}
    trig_at = [None]  # (post_pool "sample") the sampled kind, per group the enqueue its sample ran, the trigger enqueue

    def near_round(rounds_, g_=None):  # (post_pool "sample": of these rounds, the one that ran the sample the trigger
        # took for group g_ (the first group's when None or not there); when that round has no run of this place's kind
        # (a layer of another kind after the op), the one whose sampled enqueue is nearest the trigger in the sequence)
        k_t, n_by_g, n_e = trig_at[0]
        n_t = n_by_g.get(g_, next(iter(n_by_g.values()), None))
        for r_ in rounds_:
            if post_round_n.get(r_) == n_t:
                return r_
        pl_ = place_of.get(k_t, {})
        if n_e not in pl_:
            return None
        cand = [r_ for r_ in rounds_ if post_round_n.get(r_) in pl_]
        return min(cand, key=lambda r_: (abs(pl_[post_round_n[r_]] - pl_[n_e]), pl_[post_round_n[r_]]), default=None)
    if post_fit:
        res["_approx"]["post_context"] = {
            f"{j_}:{str(first.get(k_))}": {"points": len(v_[0]), "x": [v_[0][0], v_[0][len(v_[0]) // 2], v_[0][-1]],
                                           "t": [round(post_time((j_, k_), v_[0][0])),
                                                 round(post_time((j_, k_), v_[0][len(v_[0]) // 2])),
                                                 round(post_time((j_, k_), v_[0][-1]))]}
            for (j_, k_), v_ in post_fit.items()}
    trig_end = {}  # (post_context) per chip: the composed end of the sampled kind's last enqueue
    prev_load = False  # (sync "after") the entry before was a kind with loads
    for e, k in zip(entries, kinds):
        n0 = first[k]
        gos, ends = {}, {}
        after_load, prev_load = prev_load, e["n"] in loads
        if sync == "replay" and k not in samples and n0 not in local and n0 not in loads and is_fabric(cap, e):
            seg["pending"].append(e)
            for c in tchip:
                if any(c in rg["devices"] for rg in e["ranges"]):
                    seg["gaps"][(e["n"], c)] = seg["acc"][c] + gap
                    seg["acc"][c] = 0
                    seg["items"][c].append(("rep", e["n"]))
            continue
        if k in samples and samples[k]:
            if sync == "replay":
                flush()
            sm = samples[k]
            own = {(x["n"], x["g"]): x for x in sm}
            trig_g = {}  # (post_pool "sample") per group: the enqueue whose sample it took
            last = {}
            for c in tchip:
                if not any(c in rg["devices"] for rg in e["ranges"]):
                    continue
                gos[c] = go_at(c, e["n"])
                g = load_groups(c)[0]
                last[g] = max(last.get(g, 0), gos[c])
            for c in gos:
                g, place = load_groups(c)
                ld0 = loads.get(e["n"], {}).get(c)
                ld = ld0
                x = own.get((e["n"], g))
                pool = None  # (strat_pool "mean": the group's samples, each moved to this enqueue, averaged)
                if x is None and load_fit == "strat":  # (by turns: its own group's samples, or every group's)
                    near = [y for y in sm if place in y["tail"] and (strat_pool == "all" or y["g"] == g)]
                    if strat_pool == "near":  # (its group's sample nearest in the sequence: its stratum's)
                        pe = place_of[k][e["n"]]
                        x = min(near, key=lambda y: (abs(place_of[k][y["n"]] - pe), place_of[k][y["n"]]))
                    elif strat_pool == "all":  # (layer j's group i takes sample j + i: each group goes round them all)
                        x = near[(place_of[k][e["n"]] + gidx[k].get(g, 0)) % len(near)]
                    else:
                        x = near[place_of[k][e["n"]] % len(near)]
                        if strat_pool == "mean":
                            pool = near
                if x is None:  # (the samples of the nearest load, taken in turn: one enqueue's groups different ones)
                    near = [y for y in sm if place in y["tail"]]
                    if ld is not None:
                        dmin = min(abs(y["load"] - ld) for y in near)
                        near = [y for y in near if abs(y["load"] - ld) == dmin]
                    x = near[(place_of[k][e["n"]] * len(gidx[k]) + gidx[k].get(g, 0)) % len(near)]
                if ld is None:
                    ld = x["load"]
                trig_g.setdefault(g, x["n"])

                def moved(x, ld=ld):  # (the sample's time at its place moved to this enqueue's load / parts)
                    adj = slopes.get(k, 0.0) * (ld - x["load"])
                    if k in split_within and x["n"] != e["n"]:  # (load_split: the enqueue's mean by the slope, the
                        # chip's deviation from it by the within slope)
                        me_, ms_ = mean_load(e["n"]), mean_load(x["n"])
                        adj = slopes.get(k, 0.0) * (me_ - ms_) + split_within[k][0] * ((ld - me_) - (x["load"] - ms_))
                    if k in feat_fit and x.get("feats") and c in feats_of(e):  # (the parts' fit in place of the slope)
                        adj = sum(b * (f - fs) for b, f, fs in zip(feat_fit[k][1:], feats_of(e)[c], x["feats"]))
                        if k in feat_within:  # (feats_split: the layer's mean by the line, the chip's deviation within)
                            adj = split_adjust(feat_fit[k][1:], feat_within[k], feats_of(e)[c], x["feats"],
                                               feats_mean(e), feats_mean(by_n_[x["n"]]), feats_within)
                    if load_fit == "strat" and sync in ("none", "after"):  # (no waits: the sample's time at its place)
                        return x["dur"][place] + adj
                    return x["tail"][place] + adj
                if pool:
                    t_ = sum(moved(y, ld0 if ld0 is not None else y["load"]) for y in pool) / len(pool)
                else:
                    t_ = moved(x)
                if load_fit == "strat" and sync in ("none", "after"):
                    ends[c] = gos[c] + int(round(t_))
                else:
                    ends[c] = last[g] + int(round(t_))
            for c in gos:
                seqs[c].append((e["n"], gos[c], ends[c]))
                tchip[c] = ends[c]
                trig_end[c] = ends[c]
            trig_at[0] = (k, trig_g, e["n"])
            continue
        for c in tchip:
            if not any(c in rg["devices"] for rg in e["ranges"]):
                continue
            dur = durs[c]
            ref = subset[k]["stand"].get(c, c) if k in subset else c
            if k in slopes and e["n"] in loads and c in loads[e["n"]] and ref in loads.get(n0, {}) and n0 in durs[ref]:
                m0 = n0
                if alternate and load_fit == "slope" and sampled.get(k):
                    pk = alt_place.setdefault(k, {})
                    pk.setdefault(e["n"], len(pk))
                    g = load_groups(c)[0] if load_groups is not None else 0
                    m1 = sampled[k][0]
                    if (pk[e["n"]] + (g if isinstance(g, int) else 0)) % 2 and m1 in durs[ref] \
                            and ref in loads.get(m1, {}):
                        m0 = m1
                d = int(round(durs[ref][m0] + slopes[k] * (loads[e["n"]][c] - loads[m0][ref])))
            elif k in sampled and e["n"] in loads and c in loads[e["n"]]:
                pts = [(loads[m][c], dur[m]) for m in sampled[k] + [n0] if m in dur and c in loads.get(m, {})]
                pts = sorted(set(pts))
                if len(pts) >= 2 and len({x for x, _ in pts}) >= 2:
                    mx = sum(x for x, _ in pts) / len(pts)
                    my = sum(y for _, y in pts) / len(pts)
                    sxx = sum((x - mx) ** 2 for x, _ in pts)
                    b = sum((x - mx) * (y - my) for x, y in pts) / sxx
                    d = int(round(my + b * (loads[e["n"]][c] - mx)))
                else:
                    d = dur.get(n0)
            elif k in fsamp:
                ms = [dur[m] for m in ([] if spread_at == "mid" else [n0]) + fsamp[k] if m in dur] or (
                    [dur[n0]] if n0 in dur else [])
                d = int(round(sum(ms) / len(ms))) if ms else None
            elif n0 in local:
                src = durs[rep[c]]
                ms = [src[m] for m in ([] if spread_at == "mid" and lsamp.get(k) else [n0]) + lsamp.get(k, []) if m in src] \
                    or ([src[n0]] if n0 in src else [])
                d = int(round(sum(ms) / len(ms))) if ms else None
                if local_pool == "turns" and lsamp.get(k):  # (the j-th enqueue of the kind: the runs' j mod S-th)
                    mlist = [n0] + lsamp[k]
                    m_ = mlist[lplace.get(e["n"], 0) % len(mlist)]
                    if m_ in src:
                        d = src[m_]
                if k in lfit and c in lfeat.get(e["n"], {}):  # (local_load_fn: the kind's fit at this chip's features)
                    cf = lfit[k]
                    d_ = cf[0] + sum(b * x for b, x in zip(cf[1:], lfeat[e["n"]][c]))
                    if k in lres:  # (local_load_resid "turns": the j-th enqueue takes run j mod S's residual, by chip)
                        mlist = [n0] + lsamp.get(k, [])
                        d_ += lres[k][mlist[lplace.get(e["n"], 0) % len(mlist)]].get(c, 0.0)
                    d = max(1, int(round(d_)))
            else:
                d = dur.get(n0)
            if e["n"] in dur and (e["n"] in extra or e["n"] == n0 or e["n"] in lsamp_all):
                d = dur[e["n"]]  # (an enqueue simulated: its own time)
            if lc_of and e["n"] in lc_of and (lc_of[e["n"]] in cdurs.get(c, {}) or
                                              lc_of[e["n"]] in cdurs.get(rep.get(c, c), {})):
                # (local_context: its group's run after its own kind before it; the chip's own when the run had it,
                # a WAIT_KINDS stretch on every chip, else its harvest's local chip's)
                d = cdurs[c if lc_of[e["n"]] in cdurs.get(c, {}) else rep.get(c, c)][lc_of[e["n"]]]
            if d is None:  # (left out: skipped or not run on this chip)
                continue
            if sync == "replay":
                seg["items"][c].append(("loc", e["n"], d))
                seg["acc"][c] += gap + d
                continue
            gos[c] = go_at(c, e["n"])
            pk_ = post_kinds.get(e["n"])
            if pk_ in post_fit and c in trig_end:  # (post_context: the rounds' time at this distance from the trigger)
                d_ = post_time(pk_, gos[c] - trig_end[c])
                if pk_ in post_res and post_res[pk_].get(c):  # (post_pool "turns": the chip's residual in round j mod R)
                    r_ = post_res[pk_][c]
                    d_ += r_[post_seen[pk_] % len(r_)]
                elif pk_ in post_res_ri and post_res_ri[pk_].get(c) and trig_at[0]:  # (sample: the trigger's round's)
                    ri_ = near_round(post_res_ri[pk_][c], load_groups(c)[0] if load_groups is not None else None)
                    if ri_ is not None:
                        d_ += post_res_ri[pk_][c][ri_]
                d = max(1, int(round(d_)))
            ends[c] = gos[c] + d
        if post_kinds.get(e["n"]) in post_res:
            post_seen[post_kinds[e["n"]]] += 1
        if n0 in group_of and (sync != "after" or after_load):  # (the group's last go, then the chip's tail)
            grp, tl = group_of[n0], tails[n0]
            if post_kinds.get(e["n"]) in post_tail:  # (post_context: its tails from the rounds' runs after the trigger)
                pk_ = post_kinds[e["n"]]
                tl = {**tl, **post_tail[pk_]}
                if post_tail_r.get(pk_) and post_pool == "sample" and trig_at[0]:  # (the trigger's round's tails)
                    ri_ = near_round(post_runs_ri[pk_])
                    if ri_ is not None:
                        tl = {**tl, **post_tail_r[pk_][post_runs_ri[pk_].index(ri_)]}
                elif post_tail_r.get(pk_):  # (post_pool "turns": round j mod R's tails)
                    tl = {**tl, **post_tail_r[pk_][post_seen[pk_] % len(post_tail_r[pk_])]}
                    post_seen[pk_] += 1
            last, firstg = {}, {}
            for c in gos:
                if c in grp:
                    last[grp[c]] = max(last.get(grp[c], 0), gos[c])
                    firstg[grp[c]] = min(firstg.get(grp[c], 1 << 62), gos[c])
            for c in gos:
                if c in grp:
                    # (a kind with a load: the tail moves with the chip's load as its time does)
                    adj = 0
                    ref = subset[k]["stand"].get(c, c) if k in subset else c
                    if k in slopes and e["n"] in loads and c in loads[e["n"]] and ref in loads.get(n0, {}):
                        adj = int(round(slopes[k] * (loads[e["n"]][c] - loads[n0][ref])))
                    if n0 in skew_norm:  # (the tail at the composed arrival spread)
                        adj -= int(round(coll_skew[0] * min(last[grp[c]] - firstg[grp[c]], coll_skew[1])))
                    ends[c] = last[grp[c]] + int(round(tl[c])) + adj
        for c in gos:
            seqs[c].append((e["n"], gos[c], ends[c]))
            tchip[c] = ends[c]
    if sync == "replay":
        flush()
        res["_approx"]["replay"] = replay_stats
        res["_approx"]["engine_s"] += replay_stats["engine_s"]
    for c, v in seqs.items():
        res[c] = v
    res["_done"] = out["_done"]
    # (the enqueues a chip has in the sequence and not in the composition, the skipped programs' aside: a kind whose
    # run did not give its chip a time, e.g. a fabric kind taken as local and stuck on the local system)
    skipped_p = set(res.get("_skipped", {}))
    # (a program a run skipped as one the capture cannot run (launch.Unsupported, e.g. dataflow buffers without
    # the rta records' dispatcher config words (cfg)): orrery_step skips every enqueue of it too, so its enqueues no run had (a local kind's later ones,
    # timed from its first) are not left out)
    unsup = {pid for (_, pid), why in res.get("_skipped", {}).items() if not str(why).startswith("left out")}
    want = collections.Counter()
    n_unsup = 0
    for e in entries:
        for rg in e["ranges"]:
            if (e["n"], rg["pid"]) in skipped_p:
                continue
            if rg["pid"] in unsup:
                n_unsup += len(rg["devices"])
                continue
            for d_ in rg["devices"]:
                want[d_] += 1
    left = {c: want[c] - len(seqs.get(c, [])) for c in want if want[c] > len(seqs.get(c, []))}
    res["_approx"]["left_out"] = left
    if unsup:
        res["_approx"]["unsupported"] = {"programs": len(unsup), "enqueue_chips_not_run": n_unsup}
    return res


def _local_windows(base: dict, keep_local: list, local_chips: list, local_mc, run_sequence, gap: int, kw: dict) -> dict:
    """run_approx base's local run when local kinds changed: each changed design enqueue (no base counterpart) in a
    window of base["window"] = (w, v) enqueues around it in the design's local sequence (w before, v after: a program's
    time depends on the programs before it), and the same for a base enqueue the design dropped
    (around the design enqueue after it); overlapping windows merged. The design windows run one after another on the
    design's local system (run_sequence: kept in the runs cache), the base's stretches between the windows' first and
    last mapped enqueues (with the base's own enqueues between them) on the base's local system. Each window enqueue
    with a base counterpart: the base's time + (its design window time - the counterpart's base window time); a changed
    one: its design window time + (the base's time - the base window time) of the enqueue it replaces (base pairs), if
    any; every other enqueue the base's time. Returns run_sequence's form ({chip: [(n, go, end)]}, ...), "_windows"
    the windows' sizes."""
    bkeys = [k for k in base["cache"] if isinstance(k, tuple) and len(k) == 3 and k[0] == "local" and k[1] == gap]
    if len(bkeys) != 1:
        raise ValueError(f"run_approx base: the base's runs cache has {len(bkeys)} local runs at gap {gap} (one needed)")
    bk = bkeys[0]
    bres = base["cache"][bk]
    bseq = [nb for nb, _ in bk[2]]
    bdevs = {nb: devs for nb, devs in bk[2]}
    bpos = {nb: i for i, nb in enumerate(bseq)}
    mp = base["map"]
    dseq = [e["n"] for e in keep_local]
    mapped = [mp.get(nd) if mp.get(nd) in bpos else None for nd in dseq]
    w, v = base["window"]
    anchors = [j for j, nb in enumerate(mapped) if nb is None]
    used = {nb for nb in mapped if nb is not None}
    dpos_of_b = {nb: j for j, nb in enumerate(mapped) if nb is not None}
    for i, nb in enumerate(bseq):  # (a base enqueue the design dropped: around the design enqueue after it)
        if nb in used:
            continue
        nxt = next((dpos_of_b[x] for x in bseq[i + 1:] if x in dpos_of_b), None)
        anchors.append(nxt if nxt is not None else len(dseq) - 1)
    spans = []
    for j in sorted(set(anchors)):
        a_, b_ = max(0, j - w), min(len(dseq) - 1, j + v)
        if spans and a_ <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], b_)
        else:
            spans.append([a_, b_])
    bcap = base["local_mc"].cap
    bby_n = {e["n"]: e for e in bcap.seq}
    dwin, bwin = [], []
    for a_, b_ in spans:
        dwin += keep_local[a_:b_ + 1]
        ms = [bpos[mapped[j]] for j in range(a_, b_ + 1) if mapped[j] is not None]
        if ms:
            for i in range(min(ms), max(ms) + 1):
                be = bby_n[bseq[i]]
                keep_ = {d for devs in bdevs[bseq[i]] for d in devs}
                rgs = [dict(rg, devices=[d for d in rg["devices"] if d in keep_]) for rg in be["ranges"]]
                bwin.append(dict(be, ranges=[rg for rg in rgs if rg["devices"]]))
    od = run_sequence(local_mc, dwin, gap=lambda n, chip: gap, **kw) if dwin else {"_wall": {}, "_skipped": {}, "_done": True}
    bwkey = ("basewin", gap, tuple((e["n"], tuple(tuple(rg["devices"]) for rg in e["ranges"])) for e in bwin))
    ob = base["cache"].get(bwkey)
    if ob is None and bwin:
        bkw = dict(kw, extra=base.get("extra"), skip_pids=set())
        if bkw.get("until") is None:
            bkw["until"] = base["local_mc"].sys.now + base.get("until_after", 400_000_000)
        ob = _seq(base["local_mc"], bwin, gap=lambda n, chip: gap, **bkw)
        ob = {k_: v_ for k_, v_ in ob.items() if k_ in ("_wall", "_skipped", "_done") or not str(k_).startswith("_")}
        base["cache"][bwkey] = ob
        base["new_runs"] = base.get("new_runs", 0) + 1
    ob = ob or {"_wall": {}, "_skipped": {}, "_done": True}
    inv_pairs = base.get("pairs", {})
    dwin_ns = {e["n"] for e in dwin}
    out = {"_skipped": {}, "_done": bool(bres.get("_done", True)) and bool(od.get("_done", True)) and bool(ob.get("_done", True)),
           "_wall": {"engine_s": od.get("_wall", {}).get("engine_s", 0.0) + ob.get("_wall", {}).get("engine_s", 0.0)},
           "_windows": {"spans": len(spans), "design": len(dwin), "base": len(bwin), "changed": len(anchors)}}
    for kk, why in bres.get("_skipped", {}).items():  # (the base's skipped ranges of the mapped enqueues)
        if kk in base["pid"]:
            out["_skipped"][base["pid"][kk]] = why
    out["_skipped"].update(od.get("_skipped", {}))
    for c in local_chips:
        bf = {n: (go, end) for n, go, end in bres.get(c, [])}
        dd = {n: end - go for n, go, end in od.get(c, []) if n in dwin_ns}
        db = {n: end - go for n, go, end in ob.get(c, [])}
        rows, last_go = [], 0
        for j, nd in enumerate(dseq):
            nb = mapped[j]
            if nd in dd:
                if nb is not None and nb in db and nb in bf:
                    dur = bf[nb][1] - bf[nb][0] + dd[nd] - db[nb]
                else:
                    cp = inv_pairs.get(nd)
                    dur = dd[nd] + ((bf[cp][1] - bf[cp][0]) - db[cp] if cp in db and cp in bf else 0)
                go = bf[nb][0] if nb is not None and nb in bf else last_go + 1
            elif nb is not None and nb in bf:
                go, dur = bf[nb][0], bf[nb][1] - bf[nb][0]
            else:
                continue  # (not run on this chip)
            rows.append((nd, go, go + dur))
            last_go = go
        out[c] = rows
    return out


def compare(cap: Capture, exact: dict, approx: dict, clk_ghz: float = 1.35) -> dict:
    """Op by op (by the kernels' names) and the step: the approximate durations against the exact ones, every chip.
    exact / approx: per chip id (str or int) the (n, go, end) lists. exact None: the approximate step and ops alone (no
    exact record: e.g. a design screened against its base, tools/orrery_screen.py), the exact fields 0, no errors."""
    alone = exact is None
    if alone:
        exact = approx
    names = {}
    for e in cap.seq:
        for rg in e["ranges"]:
            for d in rg["devices"]:
                names[(d, e["n"])] = "+".join(sorted(set(cap.program(rg["pid"]).kernel_names)))[:60]
    per_op = collections.defaultdict(lambda: [[], []])
    steps = []
    for c in cap.spec.chips:
        ex = {int(n): (go, end) for n, go, end in exact.get(str(c.id), exact.get(c.id, []))}
        ap = {int(n): (go, end) for n, go, end in approx.get(str(c.id), approx.get(c.id, []))}
        common = [n for n in ex if n in ap]
        if not common:
            continue
        for n in common:
            nm = names.get((c.id, n), "?")
            per_op[nm][0].append((ex[n][1] - ex[n][0]) / clk_ghz / 1e3)
            per_op[nm][1].append((ap[n][1] - ap[n][0]) / clk_ghz / 1e3)
        ns = sorted(common)
        steps.append(((ex[ns[-1]][1] - ex[ns[0]][0]) / clk_ghz / 1e3, (ap[ns[-1]][1] - ap[ns[0]][0]) / clk_ghz / 1e3))
    rows = []
    for nm, (e, a) in per_op.items():
        errs = [(y / x - 1) * 100 for x, y in zip(e, a) if x > 0]
        rows.append({"op": nm, "n": len(e), "exact_us": statistics.median(e), "approx_us": statistics.median(a),
                     "sum_exact_ms": sum(e) / 1e3, "sum_approx_ms": sum(a) / 1e3,
                     "err_med_pct": statistics.median(errs) if errs else 0.0,
                     "err_max_pct": max(errs, key=abs) if errs else 0.0})
    rows.sort(key=lambda r: -r["sum_exact_ms"])
    st = {"chips": len(steps)}
    if alone:
        for r in rows:
            r.update(exact_us=0.0, sum_exact_ms=0.0, err_med_pct=0.0, err_max_pct=0.0)
        if steps:
            st["approx_ms"] = statistics.median(s[1] for s in steps) / 1e3
        return {"ops": rows, "step": st}
    if steps:
        st["exact_ms"] = statistics.median(s[0] for s in steps) / 1e3
        st["approx_ms"] = statistics.median(s[1] for s in steps) / 1e3
        errs = [(b / a - 1) * 100 for a, b in steps]
        st["err_med_pct"] = statistics.median(errs)
        st["err_max_pct"] = max(errs, key=abs)
    return {"ops": rows, "step": st}
