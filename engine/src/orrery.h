// SPDX-License-Identifier: Apache-2.0
// orrery: shared helpers (bit fields, errors).
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace orrery {

template <unsigned hi, unsigned lo>
constexpr uint32_t bits(uint32_t x) {
    static_assert(hi >= lo && hi < 32);
    return (x >> lo) & ((2u << (hi - lo)) - 1);
}

inline uint32_t field(uint32_t x, unsigned hi, unsigned lo) { return (x >> lo) & ((2u << (hi - lo)) - 1); }

// Anything the simulator does not model, or that the hardware leaves undefined, stops the run
// with a message; nothing is silently approximated.
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] void fail(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

#define ORRERY_CHECK(cond, ...)               \
    do {                                    \
        if (!(cond)) [[unlikely]] {         \
            ::orrery::fail(__VA_ARGS__);      \
        }                                   \
    } while (0)

}  // namespace orrery
