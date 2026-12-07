"""orrery system files (engine/data/systems/<name>.json): the chips and the Ethernet links of a
system, as data. Three ways to make one:

    python3 tools/orrery_system.py capture <dump/system.json> <name>     a captured system as it is (every chip, its
                                                                         harvesting, every connected channel)
    python3 tools/orrery_system.py mesh <name> --rows R --cols C --ports <plan.json> [--torus x|y|xy|none]
                                                                         a mesh from a port plan: which channels of a
                                                                         chip face each way ({"N": [..], "S": [..],
                                                                         "E": [..], "W": [..]}, e.g. read off a
                                                                         capture with `ports`)
    python3 tools/orrery_system.py cluster <cluster_desc.yaml> <name> [--mgd <mesh_graph_descriptor.textproto>]
                                                                         a system from tt-metal's descriptions, no
                                                                         capture needed: UMD's cluster descriptor (the
                                                                         chips, their Tensix harvesting, every Ethernet
                                                                         connection) and the fabric's mesh graph
                                                                         descriptor (the mesh's dims; each chip's mesh
                                                                         coordinate is found from the links)
    python3 tools/orrery_system.py single <name>                         one chip, no links
    python3 tools/orrery_system.py ports <dump/system.json>              the port plan of a captured mesh (which
                                                                         channels connect to the chip one step along
                                                                         each axis), to make other meshes from
    python3 tools/orrery_system.py check <dump/system.json> <system file> does a capture's system match a system file
                                                                         (the same chip ids, Tensix harvesting and
                                                                         Ethernet links; mesh coordinates aside: a
                                                                         capture's mesh view, e.g. QB2's 1 x 4 ring of
                                                                         a 2 x 2 mesh, may lay the chips another way):
                                                                         a no-device capture (mock, ttsim) against the
                                                                         system it stands for; exit 1 on a difference

The link timing is not here: it is the chip's timing table (eth_*), the same for every link.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "engine" / "data" / "systems"


def write(d: dict, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(d, indent=1) + "\n")
    print(f"{p}: {len(d['chips'])} chips, {len(d['links'])} links (each way)")
    return p


def from_capture(path: str, name: str) -> dict:
    import sys  # noqa: PLC0415
    sys.path.insert(0, str(ROOT))
    from orrery.system import SystemSpec  # noqa: PLC0415
    s = SystemSpec.from_capture(path, name)
    d = s.to_json()
    d["source"] = str(path)
    return d


def ports(path: str) -> dict:
    """For each chip of a captured mesh, the channels to its neighbour one step along each axis (both ways, with
    the torus' wrap); the plan is the one most chips share."""
    d = json.loads(Path(path).read_text())
    shape = d["mesh_shape"]
    at = {tuple(v["coord"]): v for v in d["devices"]}
    by_id = {v["id"]: tuple(v["coord"]) for v in d["devices"]}
    plans = {}
    for v in d["devices"]:
        r, c = v["coord"]
        p = {"N": [], "S": [], "E": [], "W": []}
        for e in v["eth"]:
            pc = by_id.get(e["peer"][0])
            if pc is None:
                continue
            dr, dc = (pc[0] - r) % shape[0], (pc[1] - c) % shape[1]
            way = {(shape[0] - 1, 0): "N", (1, 0): "S", (0, 1): "E", (0, shape[1] - 1): "W"}.get((dr, dc))
            if shape[0] == 2 and dr == 1 and dc == 0:
                way = "S" if r == 0 else "N"
            if shape[1] == 2 and dr == 0 and dc == 1:
                way = "E" if c == 0 else "W"
            if way:
                p[way].append(e["chan"])
        key = json.dumps({k: sorted(x) for k, x in p.items()}, sort_keys=True)
        plans.setdefault(key, []).append(v["id"])
    best = max(plans.items(), key=lambda kv: len(kv[1]))
    print(f"{len(plans)} distinct plans; the most common ({len(best[1])} of {len(d['devices'])} chips): {best[0]}")
    for k, ids in plans.items():
        if k != best[0]:
            print(f"  other plan on chips {ids}: {k}")
    return json.loads(best[0])


def mesh(name: str, rows: int, cols: int, plan: dict, torus: str) -> dict:
    chips = [{"id": r * cols + c, "coord": [r, c], "harvest": 0} for r in range(rows) for c in range(cols)]
    links = []
    opp = {"N": "S", "S": "N", "E": "W", "W": "E"}
    for r in range(rows):
        for c in range(cols):
            for way, (dr, dc) in {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}.items():
                rr, cc = r + dr, c + dc
                wrap = not (0 <= rr < rows and 0 <= cc < cols)
                if wrap and not ((dr and "y" in torus) or (dc and "x" in torus)):
                    continue
                rr, cc = rr % rows, cc % cols
                if (rr, cc) == (r, c):
                    continue
                mine, theirs = plan.get(way, []), plan.get(opp[way], [])
                for a, b in zip(mine, theirs):
                    links.append([r * cols + c, a, rr * cols + cc, b])
    return {"name": name, "mesh": [rows, cols], "chips": chips, "links": links,
            "port_plan": plan, "torus": torus}


def _umd_yaml(text: str) -> dict:
    """The parts of a UMD cluster descriptor (tt-metal's tt-cluster-descriptors / umd tests' examples) a system needs:
    {"arch": {chip: name}, "eth": [((chip, chan), (chip, chan)), ..], "harvest": {chip: mask}}. PyYAML when there,
    else a reader of exactly these sections (the descriptors are machine-written: block lists of two `- chip: c`
    / `chan: n` maps, `harvesting:` maps of `harvest_mask: m`)."""
    try:
        import yaml  # noqa: PLC0415
        d = yaml.safe_load(text)
        eth = [((int(a["chip"]), int(a["chan"])), (int(b["chip"]), int(b["chan"])))
               for a, b in (d.get("ethernet_connections") or [])]
        harv = {int(k): int((v or {}).get("harvest_mask", 0)) for k, v in (d.get("harvesting") or {}).items()}
        return {"arch": {int(k): str(v) for k, v in (d.get("arch") or {}).items()}, "eth": eth, "harvest": harv}
    except ImportError:
        pass
    import re  # noqa: PLC0415
    arch, eth, harv, sec, ends, chip = {}, [], {}, None, [], None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not raw.startswith(" ") and not raw.startswith("-"):
            sec = line.split(":", 1)[0].strip()
            continue
        if sec == "arch" and (m := re.match(r"\s+(\d+):\s*(\S+)", line)):
            arch[int(m.group(1))] = m.group(2)
        elif sec == "ethernet_connections":
            if m := re.search(r"chip:\s*(\d+)", line):
                chip = int(m.group(1))
            elif (m := re.search(r"chan:\s*(\d+)", line)) and chip is not None:
                ends.append((chip, int(m.group(1))))
                chip = None
                if len(ends) == 2:
                    eth.append((ends[0], ends[1]))
                    ends = []
        elif sec == "harvesting":
            if m := re.match(r"\s{2}(\d+):\s*$", line):
                chip = int(m.group(1))
            elif (m := re.search(r"harvest_mask:\s*(\d+)", line)) and chip is not None and "_harvest" not in line:
                harv[chip] = int(m.group(1))
    return {"arch": arch, "eth": eth, "harvest": harv}


def _mgd_dims(text: str) -> list[int]:
    """The first mesh's device_topology dims of a fabric mesh graph descriptor (textproto), e.g. [2, 2]."""
    import re  # noqa: PLC0415
    m = re.search(r"device_topology\s*\{\s*dims:\s*\[([^\]]*)\]", text)
    if not m:
        raise SystemExit("mesh graph descriptor: no device_topology dims")
    return [int(x) for x in m.group(1).split(",") if x.strip()]


def mesh_coords(ids: list[int], adj: dict, dims: list[int]) -> dict:
    """Each chip's mesh coordinate (row, col) on a rows x cols mesh such that every two chips on mesh-neighbour
    coordinates (one step along an axis, the wrap included when the axis is 3 or longer only if links make it a
    ring) are linked: a search in chip-id order, the first chip at (0, 0), the first solution in coordinate order (a
    system the links make a mesh of those dims; else none, and the caller stops). Small meshes only (QuietBox-class:
    up to a few dozen chips)."""
    rows, cols = dims
    coords = [(r, c) for r in range(rows) for c in range(cols)]
    if len(ids) != len(coords):
        raise SystemExit(f"{len(ids)} chips but a {rows} x {cols} mesh")
    def nbrs(rc):
        r, c = rc
        out = set()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < rows and 0 <= cc < cols:
                out.add((rr, cc))
        return out
    at, used = {}, set()
    def place(k):
        if k == len(coords):
            return True
        rc = coords[k]
        for i in ids:
            if i in used:
                continue
            if any(o in at and at[o] not in adj.get(i, ()) for o in nbrs(rc)):
                continue
            at[rc] = i
            used.add(i)
            if place(k + 1):
                return True
            del at[rc]
            used.discard(i)
        return False
    if not place(0):
        raise SystemExit(f"the links do not make a {rows} x {cols} mesh")
    return {i: list(rc) for rc, i in at.items()}


def cluster(path: str, name: str, mgd: str | None) -> dict:
    """A system from a UMD cluster descriptor (+ a fabric mesh graph descriptor for the mesh's dims): every chip, its
    Tensix harvesting as UMD gives it (harvest_mask, the value tt-metal reports as the device's harvesting mask), every
    Ethernet connection (both ways). Without --mgd the chips sit on a 1 x N row in id order."""
    u = _umd_yaml(Path(path).read_text())
    ids = sorted(set(u["arch"]) | {c for e in u["eth"] for c, _ in e})
    adj: dict = {}
    for (a, _), (b, _) in u["eth"]:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    dims = _mgd_dims(Path(mgd).read_text()) if mgd else [1, len(ids)]
    co = mesh_coords(ids, adj, dims) if mgd else {i: [0, k] for k, i in enumerate(ids)}
    idx = {i: k for k, i in enumerate(sorted(ids, key=lambda i: tuple(co[i])))}
    chips = [{"id": i, "coord": co[i], "harvest": u["harvest"].get(i, 0)} for i in sorted(ids, key=lambda i: tuple(co[i]))]
    links = []
    for (a, ca), (b, cb) in u["eth"]:
        links.append([idx[a], ca, idx[b], cb])
        links.append([idx[b], cb, idx[a], ca])
    return {"name": name, "mesh": dims, "chips": chips, "links": links,
            "source": {"cluster": str(path), "mesh_graph": str(mgd) if mgd else None},
            "arch": sorted(set(u["arch"].values()))}


def check(capture_json: str, system_file: str) -> list[str]:
    """What differs between a capture's system (dump/system.json) and a system file: chip ids, each chip's Tensix
    harvesting, the Ethernet links (chip id, channel) <-> (chip id, channel). Mesh coordinates are not compared."""
    import sys  # noqa: PLC0415
    sys.path.insert(0, str(ROOT))
    from orrery.system import SystemSpec  # noqa: PLC0415
    a = SystemSpec.from_capture(capture_json)
    b = SystemSpec.load(system_file)
    out = []
    ha, hb = {c.id: c.harvest for c in a.chips}, {c.id: c.harvest for c in b.chips}
    if set(ha) != set(hb):
        out.append(f"chip ids: capture {sorted(ha)}, system file {sorted(hb)}")
    for i in sorted(set(ha) & set(hb)):
        if ha[i] != hb[i]:
            out.append(f"chip {i}: harvesting {ha[i]} in the capture, {hb[i]} in the system file")
    la = {(a.chips[x].id, cx, a.chips[y].id, cy) for x, cx, y, cy in a.links}
    lb = {(b.chips[x].id, cx, b.chips[y].id, cy) for x, cx, y, cy in b.links}
    for t in sorted(la - lb):
        out.append(f"link chip {t[0]} ch {t[1]} -> chip {t[2]} ch {t[3]}: in the capture only")
    for t in sorted(lb - la):
        out.append(f"link chip {t[0]} ch {t[1]} -> chip {t[2]} ch {t[3]}: in the system file only")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("capture"); a.add_argument("system_json"); a.add_argument("name")
    a = sub.add_parser("mesh"); a.add_argument("name"); a.add_argument("--rows", type=int, required=True)
    a.add_argument("--cols", type=int, required=True); a.add_argument("--ports", required=True)
    a.add_argument("--torus", default="none", choices=["none", "x", "y", "xy"])
    a = sub.add_parser("cluster"); a.add_argument("cluster_yaml"); a.add_argument("name"); a.add_argument("--mgd")
    a = sub.add_parser("single"); a.add_argument("name")
    a = sub.add_parser("ports"); a.add_argument("system_json"); a.add_argument("--out")
    a = sub.add_parser("check"); a.add_argument("system_json"); a.add_argument("system_file")
    args = ap.parse_args()
    if args.cmd == "capture":
        write(from_capture(args.system_json, args.name), args.name)
    elif args.cmd == "mesh":
        write(mesh(args.name, args.rows, args.cols, json.loads(Path(args.ports).read_text()), args.torus), args.name)
    elif args.cmd == "cluster":
        write(cluster(args.cluster_yaml, args.name, args.mgd), args.name)
    elif args.cmd == "single":
        write({"name": args.name, "mesh": [1, 1], "chips": [{"id": 0, "coord": [0, 0], "harvest": 0}],
               "links": []}, args.name)
    elif args.cmd == "ports":
        p = ports(args.system_json)
        if args.out:
            Path(args.out).write_text(json.dumps(p) + "\n")
    elif args.cmd == "check":
        diff = check(args.system_json, args.system_file)
        for line in diff:
            print(line)
        print(f"{args.system_json} vs {args.system_file}: {'SAME chips, harvesting and links' if not diff else f'{len(diff)} differences'}")
        raise SystemExit(1 if diff else 0)


if __name__ == "__main__":
    main()
