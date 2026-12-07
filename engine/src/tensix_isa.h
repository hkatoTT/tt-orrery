// SPDX-License-Identifier: Apache-2.0
// orrery: decoding Tensix instructions from the chip's ISA description (data/<chip>/tensix_isa.json,
// from ttsim). The table is data: an opcode's fields come from the JSON, not from code.
#pragma once
#include <cstdint>
#include <string>

#include "tensix_opcodes.h"  // TT_OP_<name>, generated from the ISA JSON

namespace orrery {

constexpr int kTtMaxArgs = 16;

struct TtField {
    const char* name;
    uint8_t hi, lo;
};

struct TtOpInfo {
    const char* name;
    uint8_t opcode;
    uint8_t nargs;
    uint32_t unused_mask;  // bits of the 24-bit argument no field uses; set ones are a malformed instruction
    bool unsupported;      // ttsim marks it unsupported (not used by tt-metal's LLK)
    TtField args[kTtMaxArgs];
};

struct TtInst {
    uint32_t word = 0;
    const TtOpInfo* op = nullptr;
    uint32_t arg[kTtMaxArgs] = {};
    uint32_t get(const char* name) const;  // by field name; fails if the opcode has no such field
};

// The opcode table of the chip the orrery library was built for (bh for now).
const TtOpInfo* tt_op(uint8_t opcode);  // nullptr if no instruction has that opcode
int tt_field_index(const TtOpInfo* op, const char* name);  // -1 if absent
bool tt_decode(uint32_t word, TtInst* out);  // false: unknown opcode or bits set outside every field
std::string tt_disasm(const TtInst& in);

}  // namespace orrery
