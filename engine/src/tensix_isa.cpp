// SPDX-License-Identifier: Apache-2.0
// orrery: Tensix instruction decoding, driven by the generated table of the chip's ISA JSON.
// The field layout (opcode in bits 31:24, arguments in 23:0, a malformed instruction when a bit
// outside every field is set) follows ttsim's src/tensix_gen_decode.py (Apache-2.0, see NOTICE).
#include "tensix_isa.h"

#include <cstdint>

#include <cstring>

#include "orrery.h"
#include "tensix_isa.inc"

namespace orrery {

namespace {
struct Table {
    const TtOpInfo* by_opcode[256] = {};
    Table() {
        for (const TtOpInfo& op : k_tt_ops_init) by_opcode[op.opcode] = &op;
    }
};
const Table& table() {
    static const Table t;  // built once; read-only afterwards, so threads may share it
    return t;
}
}  // namespace

const TtOpInfo* tt_op(uint8_t opcode) { return table().by_opcode[opcode]; }

int tt_field_index(const TtOpInfo* op, const char* name) {
    for (int i = 0; i < op->nargs; i++)
        if (!strcmp(op->args[i].name, name)) return i;
    return -1;
}

uint32_t TtInst::get(const char* name) const {
    // The callers pass string literals: remember (opcode table entry, name pointer) -> field index, per thread, so
    // the names are compared once per call site and opcode rather than at every instruction.
    struct Slot {
        const TtOpInfo* op;
        const char* name;
        int index;
    };
    static thread_local Slot cache[256] = {};
    Slot& s = cache[(reinterpret_cast<uintptr_t>(name) >> 2 ^ reinterpret_cast<uintptr_t>(op) >> 4) & 255];
    if (s.op != op || s.name != name) {
        int i = tt_field_index(op, name);
        ORRERY_CHECK(i >= 0, "Tensix %s has no field %s", op->name, name);
        s = {op, name, i};
    }
    return arg[s.index];
}

bool tt_decode(uint32_t word, TtInst* out) {
    const TtOpInfo* op = tt_op(uint8_t(word >> 24));
    if (!op) return false;
    out->word = word;
    out->op = op;
    for (int i = 0; i < op->nargs; i++) out->arg[i] = field(word, op->args[i].hi, op->args[i].lo);
    return !(word & op->unused_mask);
}

std::string tt_disasm(const TtInst& in) {
    std::string s = in.op ? in.op->name : "?";
    if (!in.op) return s;
    for (int i = 0; i < in.op->nargs; i++) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%s%s=%u", i ? ", " : " ", in.op->args[i].name, in.arg[i]);
        s += buf;
    }
    return s;
}

}  // namespace orrery
