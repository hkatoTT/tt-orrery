"""orrery's calibration suite (calib/README.md): the device microbenchmarks that set orrery's timing values, each with its
orrery comparator (tools/orrery_*.py run on the bench's device-free capture), and a fitter that sets the values from the
benches' device answers alone.

    suite.BENCHES   every bench: what it measures, the values it sets, its device runs and captures, its comparator
    suite.Data      where one machine's captures and device answers are (calib/data/<machine>.json, e.g.
                    calib/data/bh-galaxy.json)
    fit.GROUPS      the values fitted together, the benches they are fitted on, their start values and grids
    fit.Fitter      evaluates a timing set on a bench (a subprocess, ORRERY_TIMING / ORRERY_TIMING_SET), fits groups by
                    coordinate descent on mean |log(orrery / device)|, reports each value's plateau

Nothing here is model specific: the benches are single-chip microbenchmarks of the RISC-V cores, the Tensix engine, the
NoC, DRAM and the dispatcher; a new machine needs its own captures and device answers (calib/README.md).
"""
