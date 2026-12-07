"""tools/orrery_system.py cluster: a system from a UMD cluster descriptor and a fabric mesh graph descriptor (no capture,
no PyYAML needed): every Ethernet connection both ways, each chip's mesh coordinate found from the links."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("orrery_system", ROOT / "tools" / "orrery_system.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

# a QuietBox-2-shaped ring 0-1-2-3-0 with two links a neighbour pair (the shape of tt-metal's bh_qb2_p300_cluster_desc)
YAML = """arch:
  0: blackhole
  1: blackhole
  2: blackhole
  3: blackhole
chips:
  {}
ethernet_connections:
  -
    - chip: 0
      chan: 2
    - chip: 3
      chan: 5
  -
    - chip: 0
      chan: 8
    - chip: 1
      chan: 3
  -
    - chip: 1
      chan: 4
    - chip: 2
      chan: 4
  -
    - chip: 2
      chan: 8
    - chip: 3
      chan: 3
harvesting:
  0:
    noc_translation: true
    harvest_mask: 513
    dram_harvesting_mask: 0
  1:
    harvest_mask: 18
  2:
    harvest_mask: 768
  3:
    harvest_mask: 2304
"""
MGD = 'mesh_descriptors {\n  name: "M0"\n  arch: BLACKHOLE\n  device_topology { dims: [ 2, 2 ] }\n}\n'


def test_umd_reader_without_yaml(monkeypatch, tmp_path):
    import builtins
    real = builtins.__import__

    def no_yaml(name, *a, **k):
        if name == "yaml":
            raise ImportError
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_yaml)
    u = S._umd_yaml(YAML)
    assert u["eth"] == [((0, 2), (3, 5)), ((0, 8), (1, 3)), ((1, 4), (2, 4)), ((2, 8), (3, 3))]
    assert u["harvest"] == {0: 513, 1: 18, 2: 768, 3: 2304}
    assert set(u["arch"].values()) == {"blackhole"}


def test_cluster_system(tmp_path):
    (tmp_path / "c.yaml").write_text(YAML)
    (tmp_path / "m.textproto").write_text(MGD)
    d = S.cluster(str(tmp_path / "c.yaml"), "qb", str(tmp_path / "m.textproto"))
    assert d["mesh"] == [2, 2]
    co = {c["id"]: tuple(c["coord"]) for c in d["chips"]}
    assert co[0] == (0, 0) and sorted(co.values()) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):  # (ring neighbours sit on mesh neighbours)
        assert abs(co[a][0] - co[b][0]) + abs(co[a][1] - co[b][1]) == 1
    assert len(d["links"]) == 8  # (each connection both ways)
    idx = {c["id"]: k for k, c in enumerate(d["chips"])}
    assert [idx[0], 2, idx[3], 5] in d["links"] and [idx[3], 5, idx[0], 2] in d["links"]


def test_check_capture_against_system_file(tmp_path):
    """orrery_system.py check: a capture's system.json (mesh view laid another way: QB2's 1 x 4 ring) against the system
    file from the descriptors: the same chips, harvesting and links pass; a harvest or a link that differs is named."""
    import json
    (tmp_path / "c.yaml").write_text(YAML)
    (tmp_path / "m.textproto").write_text(MGD)
    sysd = S.cluster(str(tmp_path / "c.yaml"), "qb", str(tmp_path / "m.textproto"))
    sysd["n_chan"] = 14
    (tmp_path / "qb.json").write_text(json.dumps(sysd))
    harv = {0: 513, 1: 18, 2: 768, 3: 2304}
    peers = {0: [(2, 3, 5), (8, 1, 3)], 1: [(3, 0, 8), (4, 2, 4)], 2: [(4, 1, 4), (8, 3, 3)], 3: [(5, 0, 2), (3, 2, 8)]}
    ring = {1: (0, 0), 0: (0, 1), 3: (0, 2), 2: (0, 3)}  # (a 1 x 4 view: other coordinates than the system file's)
    devs = [{"id": i, "coord": list(ring[i]), "harvesting_mask": harv[i],
             "eth": [{"chan": c, "peer": [p, pc]} for c, p, pc in peers[i]]} for i in range(4)]
    cap = tmp_path / "system.json"
    cap.write_text(json.dumps({"mesh_shape": [1, 4], "devices": devs}))
    assert S.check(str(cap), str(tmp_path / "qb.json")) == []
    devs[2]["harvesting_mask"] = 192
    devs[3]["eth"] = devs[3]["eth"][:1]
    cap.write_text(json.dumps({"mesh_shape": [1, 4], "devices": devs}))
    diff = S.check(str(cap), str(tmp_path / "qb.json"))
    assert any("chip 2: harvesting 192" in d for d in diff)
    assert any("chip 3 ch 3 -> chip 2 ch 8: in the system file only" in d for d in diff)
