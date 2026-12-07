# The engine: the C++ core of orrery, the compiled-kernel timing simulator.
#   make            the library (build/liborrery.a) and the unit tests (build/test_*)
#   make test       run the unit tests
#   make diff TTSIM=<ttsim src dir with _out/release_bh built>   the differential tests against unmodified ttsim
#   make pgo-train  retrain the profile the library is optimized with (pgo/train.sh; see there)
CHIP ?= bh
CXX ?= c++
# (-fwhole-program-vtables: with LTO, a virtual call whose class has one implementation in the library becomes a direct
# call, inlined where it pays: the cores' bus (Bus, only Tile; both hidden, rv32.h / chip.h) at every load, store and TTI
# of a block; speed only, the same code run)
OPT ?= -O3 -flto -fwhole-program-vtables
CXXFLAGS ?= -std=c++20 $(OPT) -g -fPIC -Wall -Wextra -Wno-unused-parameter
LIBLDFLAGS ?=
BUILD := build
GEN := $(BUILD)/gen/$(CHIP)
SRCS := src/rv32.cpp src/tensix_isa.cpp src/tensix.cpp src/chip.cpp src/sim.cpp src/eth.cpp src/host.cpp src/system.cpp src/capi.cpp
OBJS := $(SRCS:src/%.cpp=$(BUILD)/%.o)
INC := -Isrc -I$(GEN)

UNAME := $(shell uname)
SHLIB := $(BUILD)/liborrery.$(if $(filter Darwin,$(UNAME)),dylib,so)

# Profile-guided optimization (macOS clang): the library's objects are optimized with pgo/orrery.proftext (counts from
# the instrumented library running captured programs, pgo/train.sh), as long as the file is there and PGO is not 0.
# Code the profile does not cover (changed since it was taken) is optimized as without it. Every simulated timing is
# the same either way (only the code layout and inlining change); the speed is what differs.
# On Linux the same with clang (CXX naming clang, e.g. clang++-20) and pgo/orrery_linux.proftext (pgo/train_linux.sh:
# the profile of that compiler; moe_experts_256 -21 %, decode_matmul_x_proj -19 % time); other compilers build without it.
PGO ?= 1
PGO_TEXT := pgo/orrery.proftext
PROFDATA := $(BUILD)/orrery.profdata
PROFDATA_TOOL := xcrun llvm-profdata
PGO_FLAGS :=
PGO_DEP :=
PGO_ON :=
ifneq ($(PGO),0)
ifeq ($(UNAME),Darwin)
PGO_ON := 1
else ifneq ($(findstring clang,$(CXX)),)
PGO_TEXT := pgo/orrery_linux.proftext
# (the llvm-profdata of the compiler's version: clang++-20 -> llvm-profdata-20)
PROFDATA_TOOL := $(subst clang++,llvm-profdata,$(notdir $(CXX)))
PGO_ON := 1
endif
endif
ifneq ($(PGO_ON),)
ifneq ($(wildcard $(PGO_TEXT)),)
PGO_FLAGS := -fprofile-instr-use=$(PROFDATA) -Wno-profile-instr-out-of-date -Wno-profile-instr-unprofiled \
	-Wno-profile-instr-missing
PGO_DEP := $(PROFDATA)
endif
endif

all: $(BUILD)/liborrery.a $(SHLIB) $(BUILD)/test_core $(BUILD)/test_sim $(BUILD)/test_system

# Only the C API (orrery_*: what orrery loads) is exported from the shared library. The C++ symbols stay inside
# it, so at the link LTO internalizes them: direct calls and inlining across the files (they were preemptible: on
# Linux a call between two files went through the PLT, e.g. Sim::schedule_effect at 48 sites). Every simulated timing is the same
# (only how the library is linked); a captured 32-chip decode step, 30 enqueues, 1 thread: -3.5 % an event.
# EXPORT_ALL=1: everything exported.
ifeq ($(EXPORT_ALL),1)
SHLIB_EXPORT :=
else ifeq ($(UNAME),Darwin)
SHLIB_EXPORT := -Wl,-exported_symbols_list,orrery.exp
else
SHLIB_EXPORT := -Wl,--version-script=orrery.map
endif

# The shared library carries the digest of the C++ sources it is built from (orrery_source_digest(): src, the table
# generator and the chip's tables, orrery/treestamp.py), and loading it from Python checks that against the
# tree's sources: a library left from before a C++ change, or copied from another tree, does not run silently. The
# digest's source is written again only when the digest changes (FORCE runs the script; nothing else rebuilds).
STAMP_SRC := $(BUILD)/gen/source_digest.cpp
STAMP_OBJ := $(BUILD)/source_digest.o
$(STAMP_SRC): FORCE
	@python3 ../orrery/treestamp.py cpp-source . $(CHIP) $@

$(STAMP_OBJ): $(STAMP_SRC)
	$(CXX) $(CXXFLAGS) -c $< -o $@

FORCE:

$(SHLIB): $(OBJS) $(STAMP_OBJ) orrery.map orrery.exp
	$(CXX) -shared $(OPT) $(LIBLDFLAGS) $(SHLIB_EXPORT) $(OBJS) $(STAMP_OBJ) -o $@

$(PROFDATA): $(PGO_TEXT)
	@mkdir -p $(BUILD)
	$(PROFDATA_TOOL) merge -o $@ $<

$(GEN)/tile_regs.h $(GEN)/tensix_isa.inc $(GEN)/tensix_opcodes.h $(GEN)/chip_spec.inc $(GEN)/cfg_fields.inc: gen/gen_tables.py data/$(CHIP)/tile_regs.json data/$(CHIP)/tensix_isa.json data/$(CHIP)/tensix_regs.json data/$(CHIP)/chip.json
	python3 gen/gen_tables.py --chip $(CHIP) --data data --out $(GEN)

$(BUILD)/%.o: src/%.cpp src/*.h $(GEN)/tile_regs.h $(GEN)/tensix_isa.inc $(GEN)/tensix_opcodes.h $(GEN)/chip_spec.inc $(GEN)/cfg_fields.inc $(PGO_DEP)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(PGO_FLAGS) $(INC) -c $< -o $@

$(BUILD)/liborrery.a: $(OBJS)
	ar rcs $@ $^

$(BUILD)/test_core: tests/test_core.cpp tests/rvasm.h $(BUILD)/liborrery.a
	$(CXX) $(CXXFLAGS) $(INC) $< $(BUILD)/liborrery.a -o $@

$(BUILD)/test_sim: tests/test_sim.cpp tests/rvasm.h $(BUILD)/liborrery.a
	$(CXX) $(CXXFLAGS) $(INC) $< $(BUILD)/liborrery.a -o $@

$(BUILD)/test_system: tests/test_system.cpp tests/rvasm.h $(BUILD)/liborrery.a
	$(CXX) $(CXXFLAGS) $(INC) $< $(BUILD)/liborrery.a -o $@

test: $(BUILD)/test_core $(BUILD)/test_sim $(BUILD)/test_system
	$(BUILD)/test_core
	$(BUILD)/test_sim
	$(BUILD)/test_system

# The differential tests link unmodified ttsim's objects (built separately, in its own tree) as the oracle.
TTSIM ?=
TTSIM_OBJS = $(addprefix $(TTSIM)/_out/release_bh/,libttsim.o pcie.o common.o rv32.o tensix.o tile.o sim.o)
$(BUILD)/test_diff: tests/test_diff.cpp tests/rvasm.h $(BUILD)/liborrery.a
	@test -n "$(TTSIM)" || (echo "set TTSIM=<ttsim src dir>"; exit 1)
	$(CXX) $(CXXFLAGS) $(INC) $< $(BUILD)/liborrery.a $(TTSIM_OBJS) -o $@

diff: $(BUILD)/test_diff
	$(BUILD)/test_diff

# The oracle library: unmodified ttsim's objects + oracle/ttsim_oracle.cpp, for orrery/oracle.py. ttsim's
# libttsim.cpp is compiled again from its unmodified source with ttsim's own release flags, with two renames: its calls
# to rv32_step and tensix_decode_and_execute go to the oracle's, which count each instruction and call ttsim's. (ttsim
# clocks a tile several times in one clock while Tensix instructions execute, so the pcs seen between clocks miss
# instructions.)
ORACLE := $(BUILD)/libttsim_oracle.$(if $(filter Darwin,$(UNAME)),dylib,so)
TTSIM_FLAGS = -std=c++20 -Wall -Wextra -Wno-unused-parameter -Wundef -Wcast-qual -fPIC -fvisibility=hidden \
	-fno-exceptions -fno-rtti -ffp-contract=off -O2 -DTT_ARCH_VERSION=1 -I$(TTSIM)/_out/bh
$(BUILD)/ttsim_libttsim_counted.o: $(TTSIM)/libttsim.cpp
	@test -n "$(TTSIM)" || (echo "set TTSIM=<ttsim src dir>"; exit 1)
	@mkdir -p $(BUILD)
	$(CXX) $(TTSIM_FLAGS) -Drv32_step=oracle_rv32_step -Dtensix_decode_and_execute=oracle_tensix_decode_and_execute \
		-c $< -o $@
$(ORACLE): oracle/ttsim_oracle.cpp $(BUILD)/ttsim_libttsim_counted.o
	@test -n "$(TTSIM)" || (echo "set TTSIM=<ttsim src dir>"; exit 1)
	$(CXX) -std=c++20 -O2 -fPIC -shared -DTT_ARCH_VERSION=1 -DNUM_CHIPS=1 -DNUM_MMIO_CHIPS=1 -I$(TTSIM) -I$(TTSIM)/_out/bh \
		$< $(BUILD)/ttsim_libttsim_counted.o $(filter-out %/libttsim.o,$(TTSIM_OBJS)) -o $@

oracle: $(ORACLE)

# The build with tile groups (ORRERY_PAR=1: the chip's Tensix tiles run by several threads in look_-cycle windows,
# ORRERY_TILE_GROUPS=G; the carrier loads it when ORRERY_TILE_GROUPS > 1). The same simulated timings; the serial engine is
# 2.5-4.5 % slower (the step's state is found through the thread), so the default build has none of it.
par:
	$(MAKE) BUILD=build-par CXXFLAGS="$(CXXFLAGS) -DORRERY_PAR=1" build-par/liborrery.$(if $(filter Darwin,$(UNAME)),dylib,so)

pgo-train:
	./pgo/train.sh

# Sanitizer builds, each in its own build directory, without PGO, at -O1 -g: `make tsan` (ThreadSanitizer) or `make
# asan` (AddressSanitizer + UndefinedBehaviorSanitizer) builds the libraries and the unit tests there and runs the tests.
# The shared library is for Python too: preload the sanitizer's runtime (macOS: DYLD_INSERT_LIBRARIES of clang's
# libclang_rt.<tsan|asan>_osx_dynamic.dylib; Linux: LD_PRELOAD of libtsan.so / libasan.so + libubsan.so) and point
# ORRERY_LIB at build-<tsan|asan>/liborrery.<dylib|so>.
SAN_tsan := -fsanitize=thread
SAN_asan := -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined
comma := ,
SAN_RPATH := $(if $(filter Darwin,$(UNAME)),-Wl$(comma)-rpath$(comma)$(shell $(CXX) -print-resource-dir)/lib/darwin,)
# (Linux: the tests run with ASLR off, `setarch -R`: GCC 11's TSan stops at the kernel's wider mmap randomization)
SAN_RUN := $(if $(filter Linux,$(UNAME)),setarch $(shell uname -m) -R,)
tsan asan:
	$(MAKE) BUILD=build-$@ PGO=0 OPT="-O1 $(SAN_$@)" LIBLDFLAGS="$(SAN_$@) $(SAN_RPATH)" all
	$(SAN_RUN) build-$@/test_core
	$(SAN_RUN) build-$@/test_sim
	$(SAN_RUN) build-$@/test_system

clean:
	rm -rf $(BUILD)

.PHONY: all test diff oracle clean pgo-train tsan asan par FORCE
