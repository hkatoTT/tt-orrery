"""orrery_calib_step.py's per-chip program metric (--per-chip): each chip's own device
time, so that a model whose chips differ as the device's do (the harvested column's side) is not scored as one whose
mean over chips is the same. No orrery run."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import orrery_calib_step as K  # noqa: E402


def test_per_chip_metric_sees_what_the_mean_hides():
    # two chips, one program: the device 100 / 102 us; orrery A flat (101 / 101), orrery B as the device
    flat = {(1, 0): ("op", 100.0, 101.0), (1, 1): ("op", 102.0, 101.0)}
    same = {(1, 0): ("op", 100.0, 100.0), (1, 1): ("op", 102.0, 102.0)}
    assert K.per_chip_metric(same) == 0.0
    want = (100 * abs(math.log(101 / 100)) + 102 * abs(math.log(101 / 102))) / 202
    assert abs(K.per_chip_metric(flat) - want) < 1e-12
    # (the mean over chips: both 101 against 101, the same score)
    assert K.per_chip_metric(flat) > 0.009


def test_per_chip_metric_skips_empty_rows():
    rows = {(1, 0): ("op", 100.0, 110.0), (2, 0): ("op", 0.0, 5.0), (3, 0): ("op", 50.0, 0.0)}
    assert abs(K.per_chip_metric(rows) - abs(math.log(1.1))) < 1e-12
