"""dispatch_w_rta: the dispatcher's per-core write term counts the cores with runtime args of their own only
(orrery.ring.rta_cores / write_cycles; capi.cpp pre_cycles)."""

from orrery import ring


class _Prog:
    def __init__(self, cores, with_args):
        self.d = {"kernels": [{"runtime_args": {c: ([1] * 16 if c in with_args else []) for c in cores}},
                              {"runtime_args": {c: [] for c in cores}}],
                  "program_config": {}}
        self._cores = cores

    def groups(self):
        return [{"core_list": list(self._cores)}]


CORES = [f"{x},{y}" for y in range(10) for x in range(12)]
T = {"dispatch_w_base": 1190, "dispatch_w_core": 45, "dispatch_w_group": 1350}


def test_rta_cores_counts_non_empty_lists():
    assert ring.rta_cores(_Prog(CORES, set())) == 0
    assert ring.rta_cores(_Prog(CORES, set(CORES[:64]))) == 64
    assert ring.rta_cores(_Prog(CORES, set(CORES))) == 120


def test_write_cycles_off_counts_every_core():
    assert ring.write_cycles(_Prog(CORES, set()), T)[0] == 1190 + 45 * 119


def test_write_cycles_rta():
    t = dict(T, dispatch_w_rta=1)
    assert ring.write_cycles(_Prog(CORES, set()), t)[0] == 1190  # (no runtime args: the base only, device bench point EGdm)
    assert ring.write_cycles(_Prog(CORES, set(CORES)), t)[0] == 1190 + 45 * 119  # (EGdm16: as before)
    assert ring.write_cycles(_Prog(CORES, set(CORES[:64])), t)[0] == 1190 + 45 * 63
