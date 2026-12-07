// SPDX-License-Identifier: Apache-2.0
// orrery tests: a few RV32 encoders (the tests need no RISC-V toolchain), shared by the unit and differential tests.
#pragma once
#include <cstdint>
#include <vector>

namespace rvasm {

inline uint32_t R(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
inline uint32_t I(uint32_t op, uint32_t rd, uint32_t f3, uint32_t rs1, int32_t imm) {
    return ((uint32_t(imm) & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
inline uint32_t S(uint32_t f3, uint32_t rs1, uint32_t rs2, int32_t imm, uint32_t op = 0x23) {
    uint32_t u = uint32_t(imm);
    return (((u >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((u & 31) << 7) | op;
}
inline uint32_t B(uint32_t f3, uint32_t rs1, uint32_t rs2, int32_t off) {
    uint32_t o = uint32_t(off) & 0x1FFF;
    return (((o >> 12) & 1) << 31) | (((o >> 5) & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           (((o >> 1) & 0xF) << 8) | (((o >> 11) & 1) << 7) | 0x63;
}
inline uint32_t LUI(uint32_t rd, uint32_t imm20) { return ((imm20 & 0xFFFFF) << 12) | (rd << 7) | 0x37; }
inline uint32_t AUIPC(uint32_t rd, uint32_t imm20) { return ((imm20 & 0xFFFFF) << 12) | (rd << 7) | 0x17; }
inline uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) { return I(0x13, rd, 0, rs1, imm); }
inline uint32_t LW(uint32_t rd, uint32_t rs1, int32_t imm) { return I(0x03, rd, 2, rs1, imm); }
inline uint32_t SW(uint32_t rs1, uint32_t rs2, int32_t imm) { return S(2, rs1, rs2, imm); }
inline uint32_t FLW(uint32_t rd, uint32_t rs1, int32_t imm) { return I(0x07, rd, 2, rs1, imm); }
inline uint32_t FSW(uint32_t rs1, uint32_t rs2, int32_t imm) { return S(2, rs1, rs2, imm, 0x27); }
inline uint32_t JAL(uint32_t rd, int32_t off) {
    uint32_t o = uint32_t(off) & 0x1FFFFF;
    return (((o >> 20) & 1) << 31) | (((o >> 1) & 0x3FF) << 21) | (((o >> 11) & 1) << 20) | (((o >> 12) & 0xFF) << 12) |
           (rd << 7) | 0x6F;
}
inline uint32_t BNE(uint32_t rs1, uint32_t rs2, int32_t off) { return B(1, rs1, rs2, off); }
inline uint32_t AMO(uint32_t funct5, uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return R(funct5 << 2, rs2, rs1, 2, rd, 0x2F);
}
inline uint32_t CSRRW(uint32_t rd, uint32_t csr, uint32_t rs1) { return I(0x73, rd, 1, rs1, int32_t(csr)); }
inline uint32_t CSRRS(uint32_t rd, uint32_t csr, uint32_t rs1) { return I(0x73, rd, 2, rs1, int32_t(csr)); }
// a Tensix instruction as the compiler emits it: the 32-bit word rotated left by 2 (low bits != 3)
inline uint32_t TTI(uint32_t word) { return (word << 2) | (word >> 30); }

inline void LI(std::vector<uint32_t>& p, uint32_t rd, uint32_t v) {
    uint32_t hi = (v + 0x800) >> 12;
    int32_t lo = int32_t(v - (hi << 12));
    p.push_back(LUI(rd, hi));
    p.push_back(ADDI(rd, rd, lo));
}

}  // namespace rvasm
