"""tools/orrery_clock_check.py: a synthetic profiler log whose kernel entries are exactly the clock table's offsets plus
the go route gives no residual; moving one core's clock shows on that core only."""
import gzip
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("orrery_clock_check", ROOT / "tools/orrery_clock_check.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def _log(path: Path, bump: int) -> None:
    off = {tuple(map(int, k.split(","))): v for k, v in
           json.loads((ROOT / "calib/data/bh-galaxy-clock-phys.json").read_text())["offsets"].items()}
    cores = [(x, y) for x in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14) for y in range(2, 12)]
    lines = ["ARCH: blackhole\n", "PCIe slot, core_x, core_y, RISC processor type, timer_id, time, data, run host ID, "
             "trace id, trace id counter, zone name, type, source line, source file, meta data\n"]
    for p in range(4):
        t0 = 100000 + 50000 * p
        for x, y in cores:
            s = t0 + round(off[(x, y)] + cc.route(x, y, 8.7, 9.1)) + (bump if (x, y) == (5, 6) else 0)
            for t, kind in ((s, "ZONE_START"), (s + 20000, "ZONE_END")):
                lines.append(f"0,{x},{y},BRISC,1,{t},0,1,,,BRISC-KERNEL,{kind},0,,\n")
    with gzip.open(path, "wt") as f:
        f.writelines(lines)


def test_clock_check(tmp_path, capsys):
    for bump, worst in ((0, 1.0), (60, 55.0)):
        p = tmp_path / f"z{bump}.csv.gz"
        _log(p, bump)
        out = tmp_path / f"o{bump}.json"
        import sys
        argv = sys.argv
        sys.argv = ["x", "zlog", str(p), "--json", str(out)]
        try:
            cc.main()
        finally:
            sys.argv = argv
        r = json.loads(out.read_text())
        assert r["programs"] == 4 and r["cores"] == 120
        assert (r["core_median_max"] <= worst) if bump == 0 else (r["core_median_max"] >= worst)
