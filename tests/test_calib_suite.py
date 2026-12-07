"""The calibration suite's parsers of the comparators' prints and its data file (no orrery run)."""

import json

from orrery.calib import suite as S


def test_parse_cells_sections_and_hex():
    txt = """brisc (program 92, 64 cases)
  case                            a          d     orrery   device    k/d  op orrery  op dev
  add dep                0x00001234 0x00000003    3.297    3.301   1.00     1.00    1.00
ncrisc (program 93)
  read 64 B from (0, 4)                 186.0    188.0   0.99
"""
    rows = S.parse_cells(0, 1)(txt)
    assert [(r.case, r.orrery, r.dev) for r in rows] == [("brisc add dep", 3.297, 3.301), ("ncrisc read 64 B from (0, 4)",
                                                                                         186.0, 188.0)]


def test_parse_cells_skips_rows_without_device():
    txt = """brisc (program 0)
  case                                    orrery    B/c    device    B/c    k/d
  write 2 KB to (0, 1)                   217.0    9.4     217.0    9.4   1.00
  kind 0 dests 1 16 B                    183.0    0.1
"""
    assert [(r.case, r.orrery, r.dev) for r in S.parse_cells(0, 2)(txt)] == [("brisc write 2 KB to (0, 1)", 217.0, 217.0)]


def test_parse_nocstream_with_polls():
    """orrery_nocstream.py --one hold prints the polls after the times: the row is read as without them."""
    txt = ("brisc   one issue write self 512 B x64 k2        device    1322.0 (slowest    1322.0)  orrery    1261.0 "
           "(slowest    1261.0)  k/d  0.95 /  0.95  [0.0 s]  polls device   0.00 orrery   0.00\n"
           "brisc   one noc reg read x16 k0                  device     101.0 (slowest     101.0)  orrery      99.0 "
           "(slowest      99.0)  k/d  0.98 /  0.98  [0.0 s]\n")
    assert [(r.case, r.orrery, r.dev) for r in S.parse_nocstream(txt)] == [
        ("brisc one issue write self 512 B x64 k2", 1261.0, 1322.0), ("brisc one noc reg read x16 k0", 99.0, 101.0)]


def test_parse_llk_both_forms():
    txt = """form                         B    orrery c orrery/tile    tensix   k/d
copy_bf16                8/40      14786      43.4      41.1  1.06
form                      U    batch    unit  /instr tensixseq unit  /instr   k/d
empty                   128     17.0    0.00   0.000           18.6
sfpnop                  128   1293.8    9.97   1.247          10.03   1.254  0.99
"""
    rows = S.parse_llk(txt)
    assert [(r.case, r.orrery, r.dev) for r in rows] == [("copy_bf16", 43.4, 41.1), ("sfpnop", 9.97, 10.03)]


def test_parse_xchg_and_rowblocks_and_chan():
    x = """row (program 156; 8 cores)
  case                   orrery item  writes    wait |   device  writes    wait |   k/d
  swap     8 KB x 8         7608.0  6901.0   707.0 |   7435.6  4784.7  2650.1 |  1.02
"""
    assert [(r.case, r.orrery, r.dev) for r in S.parse_xchg(x)] == [("row swap 8 KB x 8", 7608.0, 7435.6)]
    g = """all      138.6  137.1 |  139.1
   dev  134.6  134.3 |  136.7
   err    +3%    +2% |    +2%
"""
    assert [(r.case, r.orrery, r.dev) for r in S.parse_rowblocks(g)] == [
        ("all row 0", 138.6, 134.6), ("all row 1", 137.1, 134.3), ("all slowest", 139.1, 136.7)]
    c = """== orrery /x
  arm g    op (slowest core)   139.3 us  (189036 cycles)
    G rows  y2: 138.7 y3: 137.1  us (median)
== device /y
  arm g    op (slowest core)   140.0 us  (96 chip-runs)
    G rows  y2: 136.1 y3: 134.8  us (median)
"""
    rows = {r.case: (r.orrery, r.dev) for r in S.parse_chan(c)}
    assert rows == {"g op": (139.3, 140.0), "g G y2": (138.7, 136.1), "g G y3": (137.1, 134.8)}


def test_data_expands_vars(tmp_path, monkeypatch):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"vars": {"J": "${env:CALIB_T_J:/def}"},
                             "benches": {"noclat": {"cap": "$J/cap", "dev": "$J/dev.json"},
                                         "icache": [{"cap": "$J/a", "dev": "$J/a.json"}, {"cap": "$J/b", "dev": "$J/b.json"}]}}))
    monkeypatch.setenv("CALIB_T_J", "/x")
    d = S.Data(p)
    assert d.runs("noclat") == [{"cap": "/x/cap", "dev": "/x/dev.json"}]
    assert [r["cap"] for r in d.runs("icache")] == ["/x/a", "/x/b"]
    assert d.runs("chan") == []


def test_registry_evaluable_benches_have_parsers():
    for b in S.BENCHES:
        assert b.state in ("core", "check", "post", "info", "op")
        if b.script:
            assert (S.REPO / "tools" / b.script).exists(), b.script


def test_parse_dramwall_and_dramstride():
    wall = S.parse_dramwall("w0_120_2k k0 w0 2048 x 56: orrery 181.0 / device 176.1 GB/s (1.028)\n"
                            "w0_120_2k k0 row 3: orrery 60.60 / device 66.00 us\n"
                            "mean |log(orrery / device)| over 24 kernels: 0.0673\n")
    assert [(r.case, r.orrery, r.dev) for r in wall] == [("w0_120_2k k0 w0 2048 x 56", 181.0, 176.1),
                                                       ("w0_120_2k k0 row 3", 60.6, 66.0)]
    st = S.parse_dramstride("w_r0_b1                orrery   245.2 span   358.3 (cores   92.2..  356.1) | device   239.6 "
                            "span   353.0 (cores   88.3..  345.6) | k/d 1.02 span 1.01\n"
                            "mean |log| over 18 arms: median a request 0.094, span 0.083\n")
    assert [(r.case, r.orrery, r.dev) for r in st] == [("w_r0_b1 median", 245.2, 239.6), ("w_r0_b1 span", 358.3, 353.0)]


def test_parse_fabar():
    """orrery_fabar.py: the period lines are rows; the send / wait lines and the summary are not"""
    txt = ("f1@1 period: orrery 1.523 / device 1.410 us\n"
           "f1@1 send: orrery 0.412 / device 0.398 us\n"
           "f1@1 wait: orrery 0.701 / device 0.655 us\n"
           "bm2 period: orrery 10.898 / device 11.058 us\n"
           "mean |log| of the periods over 13 cases: 0.0564\n")
    assert [(r.case, r.orrery, r.dev) for r in S.parse_fabar(txt)] == [("f1@1", 1.523, 1.41), ("bm2", 10.898, 11.058)]


def test_timing_names_follow_the_defaults(tmp_path):
    """--timing / --base "default" (or "") is the default set (timing.json); a path names a set file, as given"""
    import importlib.util
    import json
    from pathlib import Path

    from orrery import cache
    from orrery.calib import fit as F

    d = cache.named_timing("")
    assert d and cache.named_timing("default") == d
    alt = dict(d, noc_l1_net_xbar_in=0)
    f = tmp_path / "alt-timing.json"
    f.write_text(json.dumps(alt))
    assert cache.named_timing(str(f)) == alt != d
    assert F.resolve_base("default") == "" and F.resolve_base("") == ""
    assert F.resolve_base(str(f)) == str(f)
    assert F.timing_file(str(f)) == alt
    assert F.timing_file("default") == cache.named_timing("")
    assert F.base_label("default") == "default" and F.base_label(str(f)) == str(f)
    spec = importlib.util.spec_from_file_location("orrery_calib", Path(S.REPO) / "tools" / "orrery_calib.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ap = mod.build_parser()
    assert ap.parse_args(["eval"]).timing == F.DEFAULT
    assert ap.parse_args(["reproduce"]).base == F.DEFAULT
    assert ap.parse_args(["stepfit", "--fitted", "f", "--out", "o"]).base == F.DEFAULT


def test_step_align_keys_and_time_tiebreak(tmp_path):
    """the replay -> eager alignment of the step check (tools/orrery_step_replay.align): by core count alone, ties go
    to the later eager k (the replay's KDA recurrence / finish would take the eager-only interleaved->sharded copies on
    the same 64 cores); with the RISC set in the key and the device's eager / replay kernel times as the tie-break, the
    copies are skipped and two same-key 1-core programs pair by their times"""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("orrery_step_replay", Path(S.REPO) / "tools" / "orrery_step_replay.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    dm, cp = (True,) * 5 + (False, False), (True, True) + (False,) * 5  # (all five RISCs; data movement only)
    # eager: recurrence, finish, tilize, copy, tilize, copy, matmul; the replay has no tilize / copy
    e_keys = [(64, dm), (64, dm), (103, dm), (64, cp), (103, dm), (64, cp), (120, dm)]
    e_t = [36.0, 12.7, 5.0, 6.2, 5.0, 6.4, 35.0]
    r_keys = [(64, dm), (64, dm), (120, dm)]
    r_t = [36.5, 12.8, 35.5]
    m, skipped, matched = R.align([k[0] for k in e_keys], [k[0] for k in r_keys])
    assert m == {0: 3, 1: 5, 2: 6} and matched == 3  # (the old rule: the copies)
    m, skipped, matched = R.align(e_keys, r_keys)
    assert m == {0: 0, 1: 1, 2: 6} and skipped == [2, 3, 4, 5] and matched == 3
    m, skipped, matched = R.align([k[0] for k in e_keys], [k[0] for k in r_keys], e_t, r_t)
    assert m == {0: 0, 1: 1, 2: 6}
    # three same-key 1-core programs in the eager step, two in the replay: the times pick the eager-only one
    m, skipped, _ = R.align([1, 1, 1, 120], [1, 1, 120], [10.4, 1.5, 3.3, 6.6], [10.5, 1.5, 6.7])
    assert m == {0: 0, 1: 1, 2: 3} and skipped == [2]
    # prog_seq: the key from a programs_w*.csv
    p = tmp_path / "w.csv"
    p.write_text("window,k,runtime_id,chip,start_ns,end_ns,kernel_ns,cores,core_max_ns,core_min_ns,"
                 "first_to_last_start_ns,BRISC_ns,NCRISC_ns,TRISC0_ns,TRISC1_ns,TRISC2_ns,ERISC0_ns,ERISC1_ns\n"
                 "1,1,11,0,0,9,6200,64,0,0,0,6100,6000,,,,,\n1,0,10,0,0,9,36000,64,0,0,0,1,2,3,4,5,,\n"
                 "1,0,10,1,0,9,1,9,0,0,0,1,,,,,,\n")
    keys, t = R.prog_seq(str(p))
    assert keys == [(64, dm), (64, cp)] and t == [36000.0, 6200.0]
