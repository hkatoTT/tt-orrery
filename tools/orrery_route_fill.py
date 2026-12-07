"""A device step's decode routing as orrery_step --fill-l1-from records.

A GLM-5.3-Flash decode step's route_only (kernels rt_reader / rt_writer / rt_compute, moe_route.py) computes on the Tensix the
scores sigmoid(logits) (CB 16) and the choice keys scores + bias (CB 17) of its cores' token rows; its RISCs pick each
row's top 8 (rt_common.hpp top_k) and write the row into the column's landing w_all (ids e - base in columns 0..,
bf16(score / sum * 2.5) in 16.., then the shared expert, id 72, 1.0, on the column's quarter of the tokens); the
experts op (route_build, H1) reads w_all: which experts it reads and how many tokens each. A capture's snapshot holds
the eager step's w_all (written over orrery's own route_only rows at the experts op's go), while the profiled traced
replays route other tokens each (the step's next inputs: replay-to-replay correlation of the experts
op's per-column times 0.1-0.2). This writes another step's routing in its place, from that step's router logits
([layers, mesh rows, mesh cols, tokens, experts] fp32: a test's eager dump of them, or one replay of a read-back
of the traced replays), for every MoE layer of the capture in order:
  - "rt_compute|<occ>|<dev>|<x>,<y>|16/17": the scores and keys in rt_common.hpp's layout (a core's rows, `count` of
    them from rt_writer's runtime args 3 / 4, by blocks of 16 experts: expert e of row j at word
    (e / 16 * count + j) * 16 + e % 16), so route_only's scan reads the step's values;
  - "route_build|<occ>|<dev>|D|<bank>|<address>": the column's whole w_all [8 t, 32] fp32 tiles (tile row p in bank p
    at route_build's runtime arg 0), as route_only would have written it on every mesh row.

    PYTHONPATH=. python tools/orrery_route_fill.py <capture> <logits .npz> <out.npz> [--replay I] [--first-call K]
        [--bias 0 | --bias-npz B.npz] [--check]

--replay I: the .npz's logits are [replays, layers, ..] (a dump of the traced replays): take replay I. --first-call: the
dump's call the capture's first MoE layer takes (default: the last as many calls as the capture has). --check: the
rows made here against the device's own w rows in the dump (w: the eager dump), per call.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import capture as cap_mod  # noqa: E402

E, K, PER, SCALE = 288, 8, 72, 2.5


def ordered(b: np.ndarray) -> np.ndarray:
    """fp32 bits -> unsigned keys in the floats' order (rt_common.hpp `ordered`)."""
    b = b.astype(np.uint32)
    return b ^ ((b.view(np.int32) >> 31).astype(np.uint32) | np.uint32(0x80000000))


def round_bf16(u: np.ndarray) -> np.ndarray:
    u = u.astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)


def rows_of(sc: np.ndarray, ch: np.ndarray, c: int, first_token: int, col_tokens: int, shared: bool,
            globals_: bool = False) -> np.ndarray:
    """One chip's token rows [t, 32] uint32 as route_only writes them for mesh column c (stage_row); globals_: also the
    row's K picks over all experts, increasing, as id + 1 two to a word in columns 12 .. 15 (rt_common.hpp's
    `globals`: the progressive form, GLM53_MOE_PROG_F, whose experts op counts every column's chosen experts)."""
    t = sc.shape[0]
    out = np.zeros((t, 32), np.uint32)
    o = ordered(ch.view(np.uint32)).astype(np.int64)
    top = np.argsort(-o, axis=1, kind="stable")[:, :K]
    lo, hi = c * col_tokens // 4, (c + 1) * col_tokens // 4  # (shared_span, SHARED_SPLIT: the column's quarter)
    for i in range(t):
        ids = np.sort(top[i])
        s = np.float32(0.0)
        for e in ids:
            s = np.float32(s + sc[i, e])
        inv = np.float32(1.0) / np.float32(s + np.float32(1e-20))
        q = 0
        for e in ids:
            if c * PER <= e < (c + 1) * PER:
                out[i, q] = e - c * PER
                out[i, 16 + q] = round_bf16(np.array([np.float32(np.float32(sc[i, e] * inv) * np.float32(SCALE))]).view(np.uint32))[0]
                q += 1
        if shared and lo <= first_token + i < hi:
            out[i, q] = PER
            out[i, 16 + q] = 0x3F800000
        if globals_:
            for j, e in enumerate(ids):
                out[i, 12 + j // 2] |= np.uint32((int(e) + 1) << (16 * (j % 2)))
    return out


def tiles(w: np.ndarray) -> list[bytes]:
    """[rows, 32] uint32 -> its fp32 tiles' bytes (32 rows a tile, faces 16 x 16 in row-major order)."""
    pages = []
    for p in range(w.shape[0] // 32):
        t = w[32 * p:32 * p + 32]
        pages.append(np.concatenate([t[:16, :16].ravel(), t[:16, 16:].ravel(), t[16:, :16].ravel(),
                                     t[16:, 16:].ravel()]).astype(np.uint32).tobytes())
    return pages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--replay", type=int, default=None)
    ap.add_argument("--first-call", type=int, default=None)
    ap.add_argument("--bias", type=float, default=0.0)
    ap.add_argument("--bias-npz", default=None, help="the router's per-expert score correction bias by MoE layer id (an "
                    ".npz of '<layer>' -> [E] fp32, e.g. from the checkpoint's e_score_correction_bias): the choice keys "
                    "are scores + that layer's bias, as route_only's (real weights; without it the keys are scores + "
                    "--bias, the synthetic weights' 0). The layer of each call from the dump's 'layer' (eager) or "
                    "'layers' (replays) array")
    ap.add_argument("--no-shared", action="store_true", help="no shared expert in the rows (a capture without the "
                    "column split of the shared expert)")
    ap.add_argument("--globals", action="store_true", help="the rows also carry each token's picks over all experts in "
                    "columns 12 .. 15 (the progressive form's route_only: GLM53_MOE_PROG_F; --check shows "
                    "whether the device's rows have them)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cap = cap_mod.Capture.load(a.capture)
    coord = {v["id"]: tuple(v["coord"]) for v in cap.system["devices"]}
    z = np.load(a.dump)
    logits = z["logits"] if a.replay is None else z["logits"][a.replay]  # [calls, rows, cols, tokens, E]
    bias_of = None
    if a.bias_npz:
        bz = np.load(a.bias_npz)
        lay = z["layer"] if "layer" in z.files else z["layers"]
        bias_of = lambda call: bz[str(int(lay[call]))].astype(np.float32)  # noqa: E731
    def seq_of(kern):
        return [e for e in cap.seq if any(kern in cap.program(rg["pid"]).kernel_names for rg in e["ranges"])]
    rts, rbs = seq_of("rt_compute"), seq_of("route_build")
    if len(rts) != len(rbs):
        raise SystemExit(f"{len(rts)} route_only enqueues, {len(rbs)} experts ops")
    first = a.first_call if a.first_call is not None else len(logits) - len(rts)
    if first < 0 or first + len(rts) > len(logits):
        raise SystemExit(f"{len(rts)} MoE layers in the capture, {len(logits)} in the dump: first {first}")
    print(f"capture {len(rts)} MoE layers <- dump calls {first} .. {first + len(rts) - 1} of {len(logits)}")
    recs, bad = {}, []
    for occ, (ert, erb) in enumerate(zip(rts, rbs)):
        lg = logits[first + occ].astype(np.float32)
        rows, cols, t = lg.shape[0], lg.shape[1], lg.shape[2]
        sc = (1.0 / (1.0 + np.exp(-lg.astype(np.float64)))).astype(np.float32)
        ch = (sc + (bias_of(first + occ) if bias_of else np.float32(a.bias))).astype(np.float32)
        wall = np.zeros((cols, rows * t, 32), np.uint32)
        for r in range(rows):
            for c in range(cols):
                wall[c, r * t:(r + 1) * t] = rows_of(sc[r, c], ch[r, c], c, r * t, rows * t, not a.no_shared, a.globals)
        if a.check and "w" in z.files:
            w = z["w"][first + occ].astype(np.float32).view(np.uint32)  # [rows, cols, 8 t, 32]
            bad.append(int(sum((w[r, c, r * t:(r + 1) * t] != wall[c, r * t:(r + 1) * t]).any(axis=1).sum()
                               for r in range(rows) for c in range(cols))))
        for e, kern in ((ert, "rt_compute"), (erb, "route_build")):
            for rg in e["ranges"]:
                if kern not in cap.program(rg["pid"]).kernel_names:
                    continue
                prog = cap_mod._seq_program(cap, e, rg)
                for dev in rg["devices"]:
                    r, c = coord[dev]
                    if kern == "rt_compute":
                        wk = next(k for k in prog.d["kernels"] if k["name"] == "rt_writer")
                        for xy, args in wk["runtime_args"].items():
                            start, count = int(args[3]), int(args[4])
                            for cb, src in ((16, sc), (17, ch)):
                                words = np.zeros(1024, np.float32)
                                for j in range(count):
                                    row = src[r, c, start + j]
                                    for b in range(E // 16):
                                        o = (b * count + j) * 16
                                        words[o:o + 16] = row[16 * b:16 * b + 16]
                                recs[f"rt_compute|{occ}|{dev}|{xy}|{cb}"] = words.view(np.uint8)
                    else:
                        rk = next(k for k in prog.d["kernels"] if k["name"] == "route_build")
                        addr = int(next(iter(rk["runtime_args"].values()))[0])
                        for p, page in enumerate(tiles(wall[c])):
                            recs[f"route_build|{occ}|{dev}|D|{p % 8}|{addr + (p // 8) * 4096}"] = np.frombuffer(page, np.uint8)
    np.savez_compressed(a.out, **recs)
    print(f"{len(recs)} records -> {a.out}")
    if bad:
        print(f"check: token rows that differ from the device's w rows, per call (of {rows * cols * t}): {bad}")


if __name__ == "__main__":
    main()
