// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The RISC-V load / top-k bench's cases (tests/test_lsu_bench.py; orrery's L1 loads on each RISC and the
// routing's top-k loop): one RISC runs them in turn on data in its L1 area, each twice
// (cold, warm), timed on the wall clock.
//   op 0  a dependent chain of `n` loads through L1 (each word holds the next one's address, 64 B apart)
//   op 1  `n` loads, four at a time into four registers, then their xor (independent loads in flight)
//   op 2  the routing's top_k<8, 288> (ttnn/kernels/route/rt_common.hpp, the same code without its zones) over 288
//         keys an LCG wrote (fp32 bit patterns of U(0, 1): the routing's scores on the device), `n` rows
//   op 3  the same over 288 zero keys (what orrery's routing reads without --fill-l1)
//   op 4  a dependent chain of `n` loads through the core's local RAM (a 64-word array on the stack, each word
//         the next one's index)
//   op 5  `n` insertions at the front of an 8-word array on the stack, each shifting the 7 words up one (a load
//         and a store of the next word, top_k's insertion: its keys / ids are on the stack)
// Record (16 words at rec + 64 slot): 0 magic 0xC5A0 << 16 | case, 1 op, 2 n, 3 cycles cold, 4 cycles warm, 5 result
// (op 0: the last address, op 1: the xor, op 2 / 3: sum of the ids + 1000 x the insertions of the last row), 6 risc.
#pragma once
#include <cstdint>

namespace lsu {
inline uint32_t ordered(uint32_t b) { return b ^ (static_cast<uint32_t>(static_cast<int32_t>(b) >> 31) | 0x80000000u); }

template <uint32_t k, uint32_t E>
inline uint32_t top_k(const uint32_t* p, uint32_t stride, uint32_t* ids, uint32_t* keys) {
    for (uint32_t i = 0; i < k; ++i) {
        keys[i] = 0;
        ids[i] = 0;
    }
    uint32_t kmin = 0, ins = 0;
    auto offer = [&](uint32_t key, uint32_t e) {
        if (__builtin_expect(key > kmin, 0)) {
            uint32_t pos = k - 1;
            while (pos > 0 && keys[pos - 1] < key) {
                keys[pos] = keys[pos - 1];
                ids[pos] = ids[pos - 1];
                --pos;
            }
            keys[pos] = key;
            ids[pos] = e;
            kmin = keys[k - 1];
            ++ins;
        }
    };
    for (uint32_t b = 0; b < E / 16; ++b) {
        const uint32_t* q = p + b * stride;
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 16; i += 4) {
            const uint32_t b0 = q[i], b1 = q[i + 1], b2 = q[i + 2], b3 = q[i + 3];
            const uint32_t e = 16 * b + i;
            offer(ordered(b0), e);
            offer(ordered(b1), e + 1);
            offer(ordered(b2), e + 2);
            offer(ordered(b3), e + 3);
        }
    }
    return ins;
}

// prepare the area for a case (not timed): the chain, the keys
inline void prepare(uint32_t op, uint32_t area) {
    volatile uint32_t* a = reinterpret_cast<volatile uint32_t*>(area);
    if (op <= 1) {
        for (uint32_t i = 0; i < 64; ++i) a[16 * i] = area + 64 * ((i + 1) % 64);
    } else {
        uint32_t s = 0x12345u;
        for (uint32_t i = 0; i < 288; ++i) {
            s = s * 1664525u + 1013904223u;
            a[i] = op == 2 ? (0x3F800000u | (s >> 9)) - 0x00800000u : 0u;  // U(0.5, 1) as fp32 bits; 0
        }
    }
}

inline uint32_t run(uint32_t op, uint32_t area, uint32_t n) {
    if (op == 0) {
        volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(area);
        for (uint32_t i = 0; i < n; ++i) p = reinterpret_cast<volatile uint32_t*>(*p);
        return reinterpret_cast<uint32_t>(p);
    }
    if (op == 1) {
        volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(area);
        uint32_t x = 0;
        for (uint32_t i = 0; i < n; i += 4) {
            const uint32_t j = (i % 64) * 16;
            const uint32_t a0 = p[j], a1 = p[j + 16], a2 = p[j + 32], a3 = p[j + 48];
            x ^= a0 ^ a1 ^ a2 ^ a3;
        }
        return x;
    }
    if (op == 4) {
        volatile uint32_t loc[64];
        for (uint32_t i = 0; i < 64; ++i) loc[i] = (i + 1) % 64;
        uint32_t j = 0;
        for (uint32_t i = 0; i < n; ++i) j = loc[j];
        return j;
    }
    if (op == 5) {
        volatile uint32_t arr[8];
        for (uint32_t i = 0; i < 8; ++i) arr[i] = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t pos = 7;
            while (pos > 0) {
                arr[pos] = arr[pos - 1];
                --pos;
            }
            arr[0] = i;
        }
        return arr[0] + arr[7];
    }
    uint32_t ids[8], keys[8], ins = 0, sum = 0;
    for (uint32_t r = 0; r < n; ++r) ins = top_k<8, 288>(reinterpret_cast<const uint32_t*>(area), 16, ids, keys);
    for (uint32_t i = 0; i < 8; ++i) sum += ids[i];
    return sum + 1000 * ins;
}

// rec_addr, area (this RISC's), base slot, risc, n cases, then 2 words a case: op, n
#define LSU_MAIN()                                                                                                  \
    do {                                                                                                            \
        const uint32_t rec_addr = get_arg_val<uint32_t>(0);                                                         \
        const uint32_t area = get_arg_val<uint32_t>(1);                                                             \
        const uint32_t base = get_arg_val<uint32_t>(2);                                                             \
        const uint32_t risc = get_arg_val<uint32_t>(3);                                                             \
        const uint32_t nc = get_arg_val<uint32_t>(4);                                                               \
        volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);                \
        for (uint32_t c = 0; c < nc; ++c) {                                                                         \
            const uint32_t op = get_arg_val<uint32_t>(5 + 2 * c);                                                   \
            const uint32_t n = get_arg_val<uint32_t>(6 + 2 * c);                                                    \
            lsu::prepare(op, area);                                                                                 \
            uint32_t t[2], v = 0;                                                                                   \
            for (uint32_t r = 0; r < 2; ++r) {                                                                      \
                const uint32_t t0 = clk[0];                                                                         \
                v = lsu::run(op, area, n);                                                                          \
                t[r] = clk[0] - t0;                                                                                 \
            }                                                                                                       \
            volatile uint32_t* rec = reinterpret_cast<volatile uint32_t*>(rec_addr + 64 * (base + c));             \
            rec[0] = (0xC5A0u << 16) | c;                                                                           \
            rec[1] = op;                                                                                            \
            rec[2] = n;                                                                                             \
            rec[3] = t[0];                                                                                          \
            rec[4] = t[1];                                                                                          \
            rec[5] = v;                                                                                             \
            rec[6] = risc;                                                                                          \
        }                                                                                                           \
    } while (0)
}  // namespace lsu
