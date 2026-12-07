# Capturing a workload

The engine runs what a tt-metal run sent to the cores. A **capture** is a directory holding that: the programs as the
dispatcher sent them, the order of the enqueues, the firmware's initial memory images, the host's setup of the fabric,
and the binaries. This page says how to make one.

```mermaid
flowchart TB
    subgraph tt["tt-metal with capture/tt-metal/program-dump.patch"]
        dev["on a device<br/>(device answers in the profile)"]
        mock["on a mock cluster<br/>(no device: TT_METAL_MOCK_CLUSTER_DESC_PATH)"]
        sim["under ttsim<br/>(a simulated device)"]
    end
    dev --> dumpd["OUT/dump/ + OUT/prof/"]
    mock --> dumpm["MOCK/dump/"]
    sim --> dumps["SIM/dump/"]
    dumpd --> col["capture/orrery_collect.py OUT TREE<br/>+ elf/, disasm/, soc/, manifest.json"]
    dumpm --> asm["capture/orrery_assemble.py --programs MOCK --system DEVICE_CAPTURE<br/>(the Ethernet firmware images and host setup log come from a device capture of the same system)"]
    dumps --> asm
    col --> run["tools/orrery_step.py, orrery.launch.run_program, ..."]
    asm --> run
```

## 1. Patch and build tt-metal

`capture/tt-metal/program-dump.patch` adds a program dump to tt-metal: three new headers
(`tt_metal/impl/program/program_dump.hpp`, `tt_metal/llrt/host_setup_log.hpp`, `tt_metal/llrt/mock_shadow.hpp`), a
description (`tt_metal/impl/program/program_dump.md`, the full list of switches and file formats) and small hooks in
the mesh command queues, the firmware initializer and the cluster. It applies to tt-metal `c757b30122`:

```bash
cd $TT_METAL_HOME
git apply /path/to/tt-orrery/capture/tt-metal/program-dump.patch
./build_metal.sh            # or your usual build
```

With `TT_METAL_PROGRAM_DUMP` unset the dump is off: an enqueue costs one `getenv`, and the kernels, the firmware and
everything sent to a device are the same with the dump on or off (it only copies what the host holds or receives).

## 2. Run with the dump on

| variable | meaning |
|---|---|
| `TT_METAL_PROGRAM_DUMP=<dir>` | turns the dump on; everything goes to `<dir>` (use `OUT/dump`) |
| `TT_METAL_PROGRAM_DUMP_SEQ=1` | every enqueue to `seq.jsonl` and `rta_<n>.json`, every device range's program (needed for multi-chip runs) |
| `TT_METAL_PROGRAM_DUMP_HOSTLOG=1` | the host's setup accesses (`hostlog.bin`: routing tables, the fabric routers' launch) |
| `TT_METAL_PROGRAM_DUMP_SNAP=1` | before each enqueue, the small buffers its runtime args point at (`snap_<n>.bin`); `_SNAP_KB` sets the size cap (default 64 KB) |
| `TT_METAL_PROGRAM_DUMP_MAX`, `_MATCH` | without `_SEQ`: only the first `MAX` programs whose kernels' names contain `MATCH` (a single op) |
| `TT_METAL_PROGRAM_DUMP_ON=0` | pause the per-enqueue records (turn them on around the part of the run you want) |

For the device's answer, run with the device profiler on as well (`TT_METAL_DEVICE_PROFILER=1`,
`TT_METAL_PROFILER_DIR=OUT/prof`). Then gather the rest:

```bash
python3 capture/orrery_collect.py OUT $TT_METAL_HOME
```

It copies every kernel ELF the programs name and the firmware ELFs (`elf/`), their disassembly (`disasm/`, with the
tree's SFPI toolchain), the SoC descriptor (`soc/`), the device profile's rows of the dumped devices (`prof/`), and
writes `manifest.json`.

A capture made with `_SEQ` (every enqueue, every chip) is run with `tools/orrery_step.py OUT`; a capture of a single
program (`_MAX` / `_MATCH`) with `orrery.launch.run_program` (see `examples/run_program.py`).

## 3. Without a device

A design can be captured without touching a device:

- **Mock cluster.** tt-metal's mock cluster runs the host side with no chips (`TT_METAL_MOCK_CLUSTER_DESC_PATH=<the
  cluster descriptor of the target system>`): the programs, binaries, runtime args and enqueue order are the real ones;
  the host's writes are kept in a host-side shadow so the initial images and snapshots hold what the host wrote.
  For pytest workloads, `capture/mock_plugin.py` (`-p mock_plugin`, with `capture/` on `PYTHONPATH`) makes tt-metal's
  device enumeration return no PCIe devices under the mock, and `ORRERYCAP_SAVE_DESC=<path>` saves the cluster
  descriptor of a device run for later mock runs.
- **ttsim.** A run under ttsim (Tenstorrent's functional simulator, github.com/tenstorrent/ttsim) captures the same
  way and also boots the fabric routers in simulation.

A mock capture lacks what only the real system gives: the active Ethernet cores' initial images and the host's setup
log. `capture/orrery_assemble.py` takes them from a device (or ttsim) capture of the same system and tree:

```bash
python3 capture/orrery_assemble.py --programs MOCK_CAPTURE --system DEVICE_CAPTURE [--snaps DEVICE_CAPTURE] --out OUT
```

`--snaps` carries the data snapshots of a device run of the same model step over to the new programs (their buffer
addresses translated), so data-dependent kernels read realistic inputs.

## 4. Systems

The chips and their Ethernet links come from the capture's `dump/system.json`. `tools/orrery_system.py` makes system
files (`engine/data/systems/<name>.json`) from a capture, from a mesh description, or from tt-metal's cluster and mesh
graph descriptors, and checks a capture's system against them.

## 5. Data-dependent control flow

The engine runs every RISC-V instruction with its register values, but the Tensix units write no tile data. A kernel
whose control flow reads what the compute produced (a router's top-k expert choice, a row maximum) follows whatever the
memory held. To give such kernels the device's data values:

- `capture/cbrec_plugin.py` (a pytest plugin) reads back chosen circular buffers of chosen kernels after each program
  on the device; `tools/orrery_cbrec_fill.py` maps the records onto a capture's enqueues for
  `tools/orrery_step.py --fill-l1-from`.
- `tools/orrery_route_fill.py` turns a device run's MoE router logits into the routing records the experts op reads.

## 6. The capture's files

| path | content |
|---|---|
| `dump/system.json` | the chips: mesh coordinate, Tensix harvesting, worker grid, Ethernet channels and their peers |
| `dump/program_<id>.json` | a program: kernel groups and cores, launch message, kernel config offsets, kernels (names, binaries, compile-time args, defines, runtime args of every core), circular buffers, semaphores |
| `dump/bin_<id>_<kernel>_<binary>.bin` | each kernel binary as the loader packed it |
| `dump/l1_static_<dev>.bin`, `dump/l1_init_<dev>.bin` | a Tensix core's L1 after the device's init (firmware, mailboxes, bank and coordinate tables) |
| `dump/l1_init_eth_<dev>.{bin,json}` | an active Ethernet core's L1 with its firmware launched |
| `dump/seq.jsonl`, `dump/rta_<n>.json` (or `rta.tgz`) | the enqueues in order (each device range's program) and each enqueue's runtime args |
| `dump/snap_<n>.bin` | the small buffers an enqueue's runtime args point at, before it ran |
| `dump/hostlog.bin(.gz)` | the host's accesses from the firmware's init to the first program |
| `dump/env.json` | the run's `TT_METAL_*` environment |
| `elf/`, `disasm/`, `soc/` | the ELFs, their disassembly, the SoC descriptor |
| `prof/` | the device profile of the same run (when taken): the device's answer |

The example captures in `examples/captures/` keep only what the engine reads (the dump, the firmware ELFs without
debug information, the Ethernet firmware's disassembly, the zone names of the build logs as `elf/zone_names.json`, the
device profile), with the dev host's paths removed.

## 7. The Ethernet base firmware is not shipped

An active Ethernet core's L1 image (`dump/l1_init_eth_<dev>.bin`) is read from the device after tt-metal's Ethernet
firmware has started, so a raw capture also holds Tenstorrent's Ethernet base firmware: the firmware the board's
management controller loads before tt-metal runs, distributed in binary form under its own license
(no modification, no reverse engineering). tt-orrery does not ship it and does not need it. In every Ethernet image
of the example captures, the base firmware's parts are replaced by a stub, at addresses from tt-metal's public
headers (`tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h`, `eth_fw_api.h`):

| region | in a raw capture | in the shipped images |
|---|---|---|
| `0x70000` .. `0x80000` (`MEM_SYSENG_RESERVED_BASE`, 64 KB) | the base firmware's code and data, its boot results, mailboxes and function table | zeros, except: one `ret` instruction at `0x70000`; the function table `eth_api_table_t` at `0x7CF00` with its 5 entries aimed at that `ret`; `eth_status_t.port_status` at `0x7CC04` = `PORT_UP` (1) |
| `0x40000` .. `0x40700` | the base firmware's local data, in the copy of ERISC0's local memory that tt-metal's firmware saves there (`MEM_ERISC_BASE_FW_LOCAL_SIZE`) | zeros |
| `0x40000` + (`stack_save` - `0xFFB00000`) .. `0x42000` | the base firmware's stack in that copy, with the frame tt-metal's `enter_reset` saved | zeros (ERISC0 starts with gp 0 and the stack pointer the engine computes) |

tt-metal's Ethernet firmware calls the base firmware only through that function table (the link status check, the
message service, the dynamic NoC init, from its context switch), and the engine then runs each call as an immediate
return. Everything else in the image is tt-metal's: its firmware, mailboxes, routing tables, the fabric router's
kernel and buffers. On `fab_ar`, the first program on every chip starts 869 cycles (0.64 us) earlier than with the
base firmware's code; the later programs move by up to about 18 us either way as the benchmark's loops on the 32 chips
interleave differently (each chip's span -0.45 to +0.42 %, the median span 3.91 -> 3.90 ms), and the fabric
benchmark's periods stay as close to the device's (mean |ln(orrery / device)| 0.0577 -> 0.0574 over 13 cases).
`checks/step_fab_ar.json` is the record with the stub.

A capture of your own carries the base firmware in its Ethernet images until it is replaced in the same way, which
orrery does by default: `capture/orrery_collect.py` rewrites the capture's Ethernet images with the stub, and
`capture/orrery_assemble.py` writes the assembled bundle's images with it (both take `--keep-base-fw` to keep the
images as read); `python3 -m orrery.basefw CAPTURE` rewrites a capture's images in place (`--check` only reports, and
exits 1 when an image still holds it); and the loader (`orrery.capture.Capture.load`) replaces it in memory when a
capture still has it, with a warning (`ORRERY_ETH_BASE_FW=keep` runs the captured base firmware instead). Replace it
before you share a capture.

